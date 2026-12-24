#[cfg(unix)]
use std::fmt::Write as _;
#[cfg(unix)]
use std::io::{Read as _, Write as _};
#[cfg(unix)]
use std::net::TcpListener;
use std::path::Path;
#[cfg(unix)]
use std::sync::Arc;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
#[cfg(unix)]
use std::thread;
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
use pi::config::{BashAutoBackgroundSettings, BashSettings, ResolvedBashCurlCacheSettings};
use pi::config::{BashCurlCacheSettings, Config};
#[cfg(unix)]
use pi::model::ContentBlock;
#[cfg(unix)]
use pi::tools::curl_cache::CurlCacheSession;
use pi::tools::curl_cache::{extract_cacheable_curl_urls, prepend_path_dedup, sanitize_url_slug};
#[cfg(unix)]
use pi::tools::{BashTool, ReadTool, Tool, ToolRegistry};
#[cfg(unix)]
use serde_json::json;

#[cfg(unix)]
struct TestHttpServer {
    port: u16,
    hits: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl TestHttpServer {
    fn start(responder: impl Fn(&str, &str) -> (u16, String) + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        listener.set_nonblocking(true).expect("set nonblocking");
        let port = listener.local_addr().expect("local addr").port();
        let hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let hits_bg = Arc::clone(&hits);
        let stop_bg = Arc::clone(&stop);
        let responder = Arc::new(responder);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                        let mut buf = [0u8; 4096];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        if n == 0 {
                            continue;
                        }
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let first_line = req.lines().next().unwrap_or("");
                        let mut parts = first_line.split_whitespace();
                        let method = parts.next().unwrap_or("GET");
                        let target = parts.next().unwrap_or("/");
                        hits_bg.fetch_add(1, Ordering::SeqCst);
                        let (status, body) = responder(method, target);
                        let reason = match status {
                            200 => "OK",
                            404 => "Not Found",
                            _ => "Status",
                        };
                        let resp = format!(
                            "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        let _ = stream.flush();
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            port,
            hits,
            stop,
            handle: Some(handle),
        }
    }

    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }
}

#[cfg(unix)]
impl Drop for TestHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[test]
fn bash_curl_cache_config_defaults_and_camel_case_merge() {
    let defaults = BashCurlCacheSettings::resolve(None);
    assert!(defaults.enabled);
    assert!(defaults.block_repeats);
    assert_eq!(defaults.max_file_bytes, 10 * 1024 * 1024);
    assert_eq!(defaults.max_session_bytes, 64 * 1024 * 1024);

    let base: Config = serde_json::from_str(
        r#"{"bash": {"curlCache": {"enabled": true, "blockRepeats": false, "maxFileBytes": 2048}}}"#,
    )
    .expect("parse camelCase base");
    let overlay: Config = serde_json::from_str(
        r#"{"bash": {"curl_cache": {"block_repeats": true, "max_session_bytes": 8192}}}"#,
    )
    .expect("parse snake_case overlay");

    let merged = Config::merge(base, overlay);
    let resolved =
        BashCurlCacheSettings::resolve(merged.bash.as_ref().and_then(|b| b.curl_cache.as_ref()));
    assert!(resolved.enabled);
    assert!(resolved.block_repeats);
    assert_eq!(resolved.max_file_bytes, 2048);
    assert_eq!(resolved.max_session_bytes, 8192);
}

#[test]
fn command_scanner_extracts_cacheable_urls_and_skips_non_cacheable() {
    assert_eq!(
        extract_cacheable_curl_urls("curl -sL https://example.com/A.sol | grep foo"),
        vec!["https://example.com/A.sol"]
    );
    assert_eq!(
        extract_cacheable_curl_urls(
            r#"curl -fsSL -m10 "https://api.github.com/repos/o/r?per_page=5&sha=main" | jq ."#
        ),
        vec!["https://api.github.com/repos/o/r?per_page=5&sha=main"]
    );
    assert_eq!(
        extract_cacheable_curl_urls(
            "curl -sL https://example.com/A.sol | grep x; curl -sL https://example.com/B.json | python3 -c pass"
        ),
        vec!["https://example.com/A.sol", "https://example.com/B.json"]
    );
    assert_eq!(
        extract_cacheable_curl_urls("out=$(curl -sL -X GET https://example.com/Sub.sol)"),
        vec!["https://example.com/Sub.sol"]
    );
    assert_eq!(
        extract_cacheable_curl_urls("curl -sLg 'https://example.com/[1-3].txt'"),
        vec!["https://example.com/[1-3].txt"]
    );

    let non_cacheable = [
        "curl -sL -X POST https://example.com/A.sol",
        "curl -sL -XPOST https://example.com/A.sol",
        "curl -sL -d '{}' https://example.com/A.sol",
        "curl -sL -H 'Auth: x' https://example.com/A.sol",
        "curl -sL -HAccept:text/plain https://example.com/A.sol",
        "curl -sL -o out.sol https://example.com/A.sol",
        "curl -sL -o/tmp/out https://example.com/A.sol",
        "curl -sLO https://example.com/A.sol",
        "curl -sI https://example.com/A.sol",
        "curl -si https://example.com/A.sol",
        "curl -sN https://example.com/stream",
        "curl --no-buffer https://example.com/stream",
        "curl -sL -w '%{http_code}' https://example.com/A.sol",
        "PI_CURL_CACHE_BYPASS=1 curl -sL https://example.com/A.sol",
        r#"curl -sL "$URL""#,
        "curl -sL 'https://example.com/[1-3].txt'",
        "cat > fetch.sh <<'EOF'\ncurl -sL https://example.com/A.sol\nEOF\n",
        "cat > fetch.sh <<-EOF\n\tcurl -sL https://example.com/A.sol\n\tEOF\n",
        "git commit -m \"$(cat <<'EOF'\nsee curl -sL https://example.com/A.sol\nEOF\n)\"",
    ];
    for cmd in non_cacheable {
        assert!(
            extract_cacheable_curl_urls(cmd).is_empty(),
            "expected non-cacheable command to return empty: {cmd}"
        );
    }
}

#[test]
fn slug_sanitization_and_path_dedup() {
    assert_eq!(
        sanitize_url_slug(
            "https://raw.githubusercontent.com/org/repo/main/LockReleaseTokenPool.sol?raw=1#L10"
        ),
        "LockReleaseTokenPool.sol"
    );
    assert_eq!(sanitize_url_slug("https://example.com/"), "response.body");
    assert_eq!(
        sanitize_url_slug("https://example.com/../../../etc/passwd"),
        "passwd"
    );
    let long = format!("https://example.com/{}.sol", "a".repeat(80));
    let slug = sanitize_url_slug(&long);
    assert!(slug.len() <= 48, "slug too long: {slug}");
    assert!(
        Path::new(&slug)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("sol")),
        "extension dropped: {slug}"
    );

    let bin = Path::new("/tmp/pi-cache/bin");
    assert_eq!(
        prepend_path_dedup(bin, Some("/usr/bin:/tmp/pi-cache/bin:/bin")),
        "/tmp/pi-cache/bin:/usr/bin:/bin"
    );
    assert_eq!(
        prepend_path_dedup(bin, Some("/tmp/pi-cache/bin:/usr/bin:/bin")),
        "/tmp/pi-cache/bin:/usr/bin:/bin"
    );
}

#[cfg(unix)]
#[test]
fn curl_wrapper_caches_urls_with_query_params_and_preserves_bytes() {
    let body = "line1\nfunction _releaseOrMint() {}\nline3\n";
    let server = TestHttpServer::start(move |_method, target| {
        if target == "/Pool.sol?ref=main&raw=1" {
            (200, body.to_string())
        } else {
            (404, "not found".to_string())
        }
    });

    let temp = tempfile::tempdir().expect("tempdir");
    let session = CurlCacheSession::new(
        Some(temp.path().to_path_buf()),
        ResolvedBashCurlCacheSettings::default(),
    );
    let url = server.url("/Pool.sol?ref=main&raw=1");
    let env = session.prepare_child_env(Some("sess-1"), "call_1");
    assert!(!env.is_empty(), "expected curl cache env on unix");

    let run = |cmd: &str, call_id: &str| {
        let env = session.prepare_child_env(Some("sess-1"), call_id);
        let mut proc = std::process::Command::new("sh");
        proc.arg("-c").arg(cmd);
        for (k, v) in env {
            proc.env(k, v);
        }
        proc.output().expect("run sh")
    };

    let cmd = format!(r#"curl -sL "{url}""#);
    let out1 = run(&cmd, "call_1");
    assert!(
        out1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out1.stdout), body);
    assert_eq!(server.hits(), 1);

    let entry = session
        .lookup_url(Some("sess-1"), &url)
        .expect("cached entry");
    assert_eq!(entry.url, url);
    assert_eq!(entry.bytes, body.len() as u64);
    assert_eq!(entry.lines, 3);
    assert_eq!(entry.call_id.as_deref(), Some("call_1"));
    assert!(entry.path.is_file());

    // Second invocation serves from disk without hitting the server.
    let out2 = run(&cmd, "call_2");
    assert!(out2.status.success());
    assert_eq!(String::from_utf8_lossy(&out2.stdout), body);
    assert_eq!(server.hits(), 1);

    // Deleting the cached file invalidates lookup and triggers a clean redownload.
    std::fs::remove_file(&entry.path).expect("remove cached file");
    assert!(session.lookup_url(Some("sess-1"), &url).is_none());
    let out3 = run(&cmd, "call_3");
    assert!(out3.status.success());
    assert_eq!(String::from_utf8_lossy(&out3.stdout), body);
    assert_eq!(server.hits(), 2);
}

#[cfg(unix)]
#[test]
fn curl_wrapper_passes_through_errors_mutating_and_bypass() {
    let server = TestHttpServer::start(|method, target| match (method, target) {
        ("GET", "/ok.txt") => (200, "hello world\n".to_string()),
        ("GET", "/big.txt") => (200, "x".repeat(512)),
        ("GET", "/missing") => (404, r#"{"status":"404"}"#.to_string()),
        ("POST", "/post") => (200, "posted".to_string()),
        _ => (200, "other".to_string()),
    });

    let temp = tempfile::tempdir().expect("tempdir");
    let settings = ResolvedBashCurlCacheSettings {
        max_file_bytes: 128,
        ..ResolvedBashCurlCacheSettings::default()
    };
    let session = CurlCacheSession::new(Some(temp.path().to_path_buf()), settings);

    let run = |cmd: &str, call_id: &str| {
        let env = session.prepare_child_env(Some("sess-2"), call_id);
        let mut proc = std::process::Command::new("sh");
        proc.arg("-c").arg(cmd);
        for (k, v) in env {
            proc.env(k, v);
        }
        proc.output().expect("run sh")
    };

    // 404 is not cached.
    let missing_url = server.url("/missing");
    let r404_1 = run(&format!("curl -sL {missing_url}"), "c1");
    assert!(r404_1.status.success());
    assert_eq!(
        String::from_utf8_lossy(&r404_1.stdout),
        r#"{"status":"404"}"#
    );
    assert!(session.lookup_url(Some("sess-2"), &missing_url).is_none());
    let hits_after_404_1 = server.hits();
    let _ = run(&format!("curl -sL {missing_url}"), "c2");
    assert_eq!(server.hits(), hits_after_404_1 + 1);

    // Mutating / header / -o pass through without caching.
    let post_url = server.url("/post");
    let rpost = run(&format!("curl -sL -XPOST {post_url}"), "c3");
    assert_eq!(String::from_utf8_lossy(&rpost.stdout), "posted");
    assert!(session.lookup_url(Some("sess-2"), &post_url).is_none());

    let ok_url = server.url("/ok.txt");
    let rhdr = run(&format!("curl -sL -H 'X-Test: 1' {ok_url}"), "c4");
    assert_eq!(String::from_utf8_lossy(&rhdr.stdout), "hello world\n");
    assert!(session.lookup_url(Some("sess-2"), &ok_url).is_none());

    let out_file = temp.path().join("explicit.txt");
    let rout = run(
        &format!("curl -sL -o '{}' {ok_url}", out_file.display()),
        "c5",
    );
    assert!(rout.status.success());
    assert_eq!(std::fs::read_to_string(&out_file).unwrap(), "hello world\n");
    assert!(session.lookup_url(Some("sess-2"), &ok_url).is_none());

    // Cache ok_url normally, then bypass with PI_CURL_CACHE_BYPASS=1.
    let _ = run(&format!("curl -sL {ok_url}"), "c6");
    assert!(session.lookup_url(Some("sess-2"), &ok_url).is_some());
    let hits_cached = server.hits();
    let _ = run(&format!("PI_CURL_CACHE_BYPASS=1 curl -sL {ok_url}"), "c7");
    assert_eq!(server.hits(), hits_cached + 1);

    // Oversized body (> 128 bytes) streams to stdout without caching.
    let big_url = server.url("/big.txt");
    let rbig = run(&format!("curl -sL {big_url}"), "c8");
    assert!(rbig.status.success());
    assert_eq!(rbig.stdout.len(), 512);
    assert!(session.lookup_url(Some("sess-2"), &big_url).is_none());
}

#[cfg(unix)]
fn output_text(output: &pi::tools::ToolOutput) -> String {
    output
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text(text) => Some(text.text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(unix)]
fn runtime() -> asupersync::runtime::Runtime {
    asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("build runtime")
}

#[cfg(unix)]
#[test]
fn bash_tool_caches_first_curl_announces_path_and_blocks_repeat_with_readable_file() {
    let mut contract = String::new();
    for i in 1..=58 {
        let _ = writeln!(contract, "// line {i}");
    }
    contract.push_str("  function _releaseOrMint(\n");
    contract.push_str("  function _lockOrBurn(\n");
    let contract_body = contract.clone();

    let server = TestHttpServer::start(move |_method, target| match target {
        "/LockReleaseTokenPool.sol" => (200, contract_body.clone()),
        "/other.json" => (200, r#"{"ok":true}"#.to_string()),
        _ => (404, "not found".to_string()),
    });

    let temp = tempfile::tempdir().expect("tempdir");
    let workspace = temp.path().to_path_buf();
    let cache_root = workspace.join(".cache");
    let bash = BashTool::new(&workspace)
        .with_mediation(Some(BashSettings {
            persistent: Some(false),
            auto_background: Some(BashAutoBackgroundSettings {
                enabled: Some(false),
                threshold_ms: None,
            }),
            ..Default::default()
        }))
        .with_curl_cache_root(cache_root, ResolvedBashCurlCacheSettings::default());
    let read = ReadTool::new(&workspace);

    let pool_url = server.url("/LockReleaseTokenPool.sol");
    let other_url = server.url("/other.json");

    let rt = runtime();
    rt.block_on(async {
        let out1 = bash
            .execute(
                "call_1",
                json!({ "command": format!(r#"curl -sL {pool_url} | grep -n "_releaseOrMint""#) }),
                None,
            )
            .await
            .expect("first bash call");
        assert!(!out1.is_error, "unexpected error: {}", output_text(&out1));
        let text1 = output_text(&out1);
        assert!(
            text1.contains("59:  function _releaseOrMint("),
            "got: {text1}"
        );
        assert!(text1.contains("[Cached download:"), "got: {text1}");
        assert_eq!(server.hits(), 1);

        let cached_path = out1
            .details
            .as_ref()
            .and_then(|d| d["curlCache"]["downloaded"][0]["path"].as_str())
            .expect("cached path in details")
            .to_string();

        // ReadTool reads the exact cached path without scope errors.
        let read_out = read
            .execute("call_read", json!({ "path": cached_path }), None)
            .await
            .expect("read cached path");
        assert!(
            !read_out.is_error,
            "ReadTool rejected cached path: {}",
            output_text(&read_out)
        );
        assert!(output_text(&read_out).contains("function _releaseOrMint("));

        // Compound CCIP-style repeat is blocked before spawn; server hits stay 1.
        let out2 = bash
            .execute(
                "call_2",
                json!({
                    "command": format!(
                        r#"curl -sL {pool_url} | grep -n "_lockOrBurn"; curl -sL {other_url}"#
                    )
                }),
                None,
            )
            .await
            .expect("second bash call");
        assert!(out2.is_error, "expected repeat curl to be blocked");
        let text2 = output_text(&out2);
        assert!(text2.contains("[CURL CACHE BLOCK]"), "got: {text2}");
        assert!(text2.contains(&cached_path), "got: {text2}");
        assert_eq!(
            out2.details
                .as_ref()
                .and_then(|d| d["curlCache"]["blocked"].as_bool()),
            Some(true)
        );
        assert_eq!(server.hits(), 1);

        // Explicit bypass refetches cleanly.
        let out3 = bash
            .execute(
                "call_3",
                json!({
                    "command": format!(
                        r#"PI_CURL_CACHE_BYPASS=1 curl -sL {pool_url} | grep -n "_releaseOrMint""#
                    )
                }),
                None,
            )
            .await
            .expect("bypass bash call");
        assert!(!out3.is_error, "bypass failed: {}", output_text(&out3));
        assert_eq!(server.hits(), 2);
    });
}

#[cfg(unix)]
#[test]
fn bash_tool_single_command_loop_hits_server_once_and_missing_file_redownloads() {
    let server = TestHttpServer::start(|_, _| (200, "alpha\nbeta\n".to_string()));
    let temp = tempfile::tempdir().expect("tempdir");
    let workspace = temp.path().to_path_buf();
    let bash = BashTool::new(&workspace)
        .with_mediation(Some(BashSettings {
            persistent: Some(false),
            auto_background: Some(BashAutoBackgroundSettings {
                enabled: Some(false),
                threshold_ms: None,
            }),
            ..Default::default()
        }))
        .with_curl_cache_root(
            workspace.join(".cache"),
            ResolvedBashCurlCacheSettings::default(),
        );
    let url = server.url("/data.txt");

    runtime().block_on(async {
        let out1 = bash
            .execute(
                "loop_1",
                json!({ "command": format!("for i in 1 2; do curl -sL {url} | wc -l; done") }),
                None,
            )
            .await
            .expect("loop call");
        assert!(!out1.is_error, "got: {}", output_text(&out1));
        assert_eq!(server.hits(), 1);

        let cached_path = out1
            .details
            .as_ref()
            .and_then(|d| d["curlCache"]["downloaded"][0]["path"].as_str())
            .expect("cached path")
            .to_string();
        std::fs::remove_file(&cached_path).expect("delete cached file");

        // Missing file on disk does not block and redownloads cleanly.
        let out2 = bash
            .execute(
                "loop_2",
                json!({ "command": format!("curl -sL {url}") }),
                None,
            )
            .await
            .expect("redownload call");
        assert!(!out2.is_error, "got: {}", output_text(&out2));
        assert_eq!(server.hits(), 2);
    });
}

#[cfg(unix)]
#[test]
fn bash_tool_config_toggles_and_bare_default() {
    let server = TestHttpServer::start(|_, _| (200, "payload\n".to_string()));
    let temp = tempfile::tempdir().expect("tempdir");
    let workspace = temp.path().to_path_buf();
    let url = server.url("/toggle.txt");

    runtime().block_on(async {
        // Bare BashTool::new does not cache or block.
        let bare = BashTool::new(&workspace).with_mediation(Some(BashSettings {
            persistent: Some(false),
            auto_background: Some(BashAutoBackgroundSettings {
                enabled: Some(false),
                threshold_ms: None,
            }),
            ..Default::default()
        }));
        let _ = bare
            .execute("b1", json!({ "command": format!("curl -sL {url}") }), None)
            .await
            .expect("b1");
        let _ = bare
            .execute("b2", json!({ "command": format!("curl -sL {url}") }), None)
            .await
            .expect("b2");
        assert_eq!(server.hits(), 2);

        // ToolRegistry with bash.curlCache.enabled = false does not cache or block.
        let disabled_cfg: Config = serde_json::from_str(
            r#"{"bash": {"persistent": false, "autoBackground": {"enabled": false}, "curlCache": {"enabled": false}}}"#,
        )
        .expect("parse disabled config");
        let registry = ToolRegistry::new(&["bash"], &workspace, Some(&disabled_cfg));
        let reg_bash = registry.get("bash").expect("bash tool");
        let _ = reg_bash
            .execute("d1", json!({ "command": format!("curl -sL {url}") }), None)
            .await
            .expect("d1");
        let _ = reg_bash
            .execute("d2", json!({ "command": format!("curl -sL {url}") }), None)
            .await
            .expect("d2");
        assert_eq!(server.hits(), 4);

        // block_repeats = false serves repeat curls from cache without blocking.
        let non_blocking = BashTool::new(&workspace)
            .with_mediation(Some(BashSettings {
                persistent: Some(false),
                auto_background: Some(BashAutoBackgroundSettings {
                    enabled: Some(false),
                    threshold_ms: None,
                }),
                ..Default::default()
            }))
            .with_curl_cache_root(
                workspace.join(".cache-nb"),
                ResolvedBashCurlCacheSettings {
                    enabled: true,
                    block_repeats: false,
                    ..ResolvedBashCurlCacheSettings::default()
                },
            );
        let r1 = non_blocking
            .execute("nb1", json!({ "command": format!("curl -sL {url}") }), None)
            .await
            .expect("nb1");
        let r2 = non_blocking
            .execute("nb2", json!({ "command": format!("curl -sL {url}") }), None)
            .await
            .expect("nb2");
        assert!(!r1.is_error);
        assert!(!r2.is_error);
        assert_eq!(server.hits(), 5);
    });
}

#[cfg(unix)]
#[test]
fn bash_tool_persistent_session_and_auto_background_preserve_cache_and_path() {
    let server = TestHttpServer::start(|_, _| (200, "persistent-body\n".to_string()));
    let temp = tempfile::tempdir().expect("tempdir");
    let workspace = temp.path().to_path_buf();
    let bash = BashTool::new(&workspace)
        .with_mediation(Some(BashSettings {
            persistent: Some(true),
            auto_background: Some(BashAutoBackgroundSettings {
                enabled: Some(true),
                threshold_ms: Some(5_000),
            }),
            ..Default::default()
        }))
        .with_curl_cache_root(
            workspace.join(".cache-persist"),
            ResolvedBashCurlCacheSettings::default(),
        );
    let url = server.url("/persist.txt");

    runtime().block_on(async {
        let out1 = bash
            .execute(
                "persist_1",
                json!({ "command": format!("curl -sL {url}") }),
                None,
            )
            .await
            .expect("turn 1");
        assert!(!out1.is_error, "turn 1 failed: {}", output_text(&out1));
        assert!(
            output_text(&out1).contains("[Cached download:"),
            "expected notice on auto-background settled foreground call: {}",
            output_text(&out1)
        );
        assert_eq!(server.hits(), 1);

        let out2 = bash
            .execute(
                "persist_2",
                json!({ "command": r#"printf 'PATH=%s\nCALL=%s\n' "$PATH" "$PI_CURL_CACHE_CALL_ID""# }),
                None,
            )
            .await
            .expect("turn 2");
        assert!(!out2.is_error, "turn 2 failed: {}", output_text(&out2));
        let text2 = output_text(&out2);
        let path_line = text2
            .lines()
            .find_map(|l| l.strip_prefix("PATH="))
            .expect("PATH line");
        let cache_bins = path_line
            .split(':')
            .filter(|entry| entry.contains("curl-cache") && entry.ends_with("/bin"))
            .count();
        assert_eq!(cache_bins, 1, "expected deduplicated cache bin in PATH: {path_line}");
        assert!(
            text2.contains("CALL=persist_2"),
            "expected fresh call id on turn 2, got: {text2}"
        );

        let out3 = bash
            .execute(
                "persist_3",
                json!({ "command": format!("curl -sL {url}") }),
                None,
            )
            .await
            .expect("turn 3");
        assert!(out3.is_error);
        assert!(output_text(&out3).contains("[CURL CACHE BLOCK]"));
        assert_eq!(server.hits(), 1);
    });
}

#[cfg(unix)]
#[test]
fn concurrent_and_background_downloads_isolate_notices_by_call_id() {
    let server = TestHttpServer::start(|_, target| (200, format!("body:{target}\n")));
    let temp = tempfile::tempdir().expect("tempdir");
    let workspace = temp.path().to_path_buf();
    let bash = BashTool::new(&workspace)
        .with_mediation(Some(BashSettings {
            persistent: Some(false),
            auto_background: Some(BashAutoBackgroundSettings {
                enabled: Some(false),
                threshold_ms: None,
            }),
            ..Default::default()
        }))
        .with_curl_cache_root(
            workspace.join(".cache-conc"),
            ResolvedBashCurlCacheSettings::default(),
        );
    let url1 = server.url("/one.txt");
    let url2 = server.url("/two.txt");
    let url3 = server.url("/bg.txt");

    runtime().block_on(async {
        let out_conc = bash
            .execute(
                "conc_1",
                json!({
                    "command": format!(
                        "curl -sL {url1} >/dev/null & curl -sL {url2} >/dev/null & wait"
                    )
                }),
                None,
            )
            .await
            .expect("concurrent call");
        assert!(!out_conc.is_error, "got: {}", output_text(&out_conc));
        let downloaded = out_conc
            .details
            .as_ref()
            .and_then(|d| d["curlCache"]["downloaded"].as_array())
            .expect("downloaded array");
        assert_eq!(
            downloaded.len(),
            2,
            "expected both parallel downloads announced"
        );
        assert_eq!(server.hits(), 2);

        // Explicit background job populates the cache for url3.
        let bg_out = bash
            .execute(
                "bg_1",
                json!({
                    "command": format!("curl -sL {url3} >/dev/null"),
                    "background": true
                }),
                None,
            )
            .await
            .expect("background start");
        assert!(
            !bg_out.is_error,
            "bg start failed: {}",
            output_text(&bg_out)
        );

        // Wait briefly for the background job to finish curling loopback.
        for _ in 0..100 {
            if server.hits() >= 3 {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(server.hits(), 3, "background job did not download url3");
        // Wait briefly for atomic .meta rename after HTTP response.
        thread::sleep(Duration::from_millis(100));

        // Unrelated foreground call does NOT get a notice for the background download.
        let fg_ok = bash
            .execute("fg_ok", json!({ "command": "echo ok" }), None)
            .await
            .expect("fg ok");
        assert!(!fg_ok.is_error);
        assert!(
            !output_text(&fg_ok).contains("[Cached download:"),
            "unrelated foreground call should not announce background download: {}",
            output_text(&fg_ok)
        );

        // Later foreground curl of url3 is blocked by the repeat guard.
        let fg_repeat = bash
            .execute(
                "fg_repeat",
                json!({ "command": format!("curl -sL {url3}") }),
                None,
            )
            .await
            .expect("fg repeat");
        assert!(
            fg_repeat.is_error,
            "expected background-cached url3 to be blocked"
        );
        assert!(output_text(&fg_repeat).contains("[CURL CACHE BLOCK]"));
        assert_eq!(server.hits(), 3);
    });
}

#[cfg(unix)]
#[test]
fn review_fixes_double_dash_heredoc_streaming_and_fail_with_body() {
    let server = TestHttpServer::start(|_method, target| match target {
        "/dd.txt" => (200, "double-dash-ok\n".to_string()),
        "/stream" => (200, "data: tick\n".to_string()),
        "/err404" => (404, r#"{"error":"missing-body"}"#.to_string()),
        _ => (200, "ok\n".to_string()),
    });

    let temp = tempfile::tempdir().expect("tempdir");
    let workspace = temp.path().to_path_buf();
    let bash = BashTool::new(&workspace)
        .with_mediation(Some(BashSettings {
            persistent: Some(false),
            auto_background: Some(BashAutoBackgroundSettings {
                enabled: Some(false),
                threshold_ms: None,
            }),
            ..Default::default()
        }))
        .with_curl_cache_root(
            workspace.join(".cache-fixes"),
            ResolvedBashCurlCacheSettings::default(),
        );

    let dd_url = server.url("/dd.txt");
    let stream_url = server.url("/stream");
    let err_url = server.url("/err404");

    runtime().block_on(async {
        // Finding 1: `curl -sL -- URL` succeeds, prints body, and caches.
        let out_dd = bash
            .execute(
                "fix_dd_1",
                json!({ "command": format!("curl -sL -- {dd_url}") }),
                None,
            )
            .await
            .expect("double dash call");
        assert!(!out_dd.is_error, "double-dash failed: {}", output_text(&out_dd));
        assert!(
            output_text(&out_dd).contains("double-dash-ok"),
            "missing body: {}",
            output_text(&out_dd)
        );
        assert!(output_text(&out_dd).contains("[Cached download:"));
        let hits_after_dd = server.hits();
        assert_eq!(hits_after_dd, 1);

        // Finding 3: heredoc containing the cached URL is NOT blocked.
        let out_heredoc = bash
            .execute(
                "fix_heredoc",
                json!({
                    "command": format!("cat > fetch.sh <<'EOF'\ncurl -sL {dd_url}\nEOF\ncat fetch.sh")
                }),
                None,
            )
            .await
            .expect("heredoc call");
        assert!(
            !out_heredoc.is_error,
            "heredoc caused false block: {}",
            output_text(&out_heredoc)
        );
        assert!(output_text(&out_heredoc).contains(&dd_url));
        assert_eq!(server.hits(), 1);

        // Finding 4: `-N` / `--no-buffer` passes through without caching or blocking.
        let out_n1 = bash
            .execute(
                "fix_n1",
                json!({ "command": format!("curl -sN {stream_url}") }),
                None,
            )
            .await
            .expect("stream 1");
        assert!(!out_n1.is_error);
        assert!(!output_text(&out_n1).contains("[Cached download:"));
        let out_n2 = bash
            .execute(
                "fix_n2",
                json!({ "command": format!("curl --no-buffer -s {stream_url}") }),
                None,
            )
            .await
            .expect("stream 2");
        assert!(!out_n2.is_error);
        assert_eq!(server.hits(), 3);

        // Finding 8: `--fail-with-body` preserves error body on non-zero exit.
        let out_fail = bash
            .execute(
                "fix_fail_body",
                json!({ "command": format!("curl -sL --fail-with-body {err_url}") }),
                None,
            )
            .await
            .expect("fail-with-body call");
        assert!(out_fail.is_error, "expected non-zero exit on 404 with --fail-with-body");
        assert!(
            output_text(&out_fail).contains("missing-body"),
            "error body was discarded: {}",
            output_text(&out_fail)
        );
    });
}
