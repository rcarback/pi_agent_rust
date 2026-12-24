use std::io::{Read as _, Write as _};
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

use pi::config::{BashCurlCacheSettings, Config, ResolvedBashCurlCacheSettings};
use pi::tools::curl_cache::{
    CurlCacheSession, extract_cacheable_curl_urls, prepend_path_dedup, sanitize_url_slug,
};

struct TestHttpServer {
    port: u16,
    hits: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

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
        vec![
            "https://example.com/A.sol",
            "https://example.com/B.json"
        ]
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
        "curl -sL -w '%{http_code}' https://example.com/A.sol",
        "PI_CURL_CACHE_BYPASS=1 curl -sL https://example.com/A.sol",
        r#"curl -sL "$URL""#,
        "curl -sL 'https://example.com/[1-3].txt'",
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
        sanitize_url_slug("https://raw.githubusercontent.com/org/repo/main/LockReleaseTokenPool.sol?raw=1#L10"),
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
    assert!(slug.ends_with(".sol"), "extension dropped: {slug}");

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
    assert_eq!(String::from_utf8_lossy(&r404_1.stdout), r#"{"status":"404"}"#);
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
