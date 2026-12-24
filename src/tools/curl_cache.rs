//! Session-scoped `curl` download cache and repeat guard for `BashTool`.
//!
//! On Unix, `BashTool` injects a generated POSIX `sh` `curl` wrapper ahead of
//! `PATH` inside a private per-session directory under the artifact root.
//! Idempotent `curl` GET calls download once to `files/<sha256_16>-<slug>`,
//! write an atomic per-key metadata file in `index/<sha256_16>.meta`, and
//! stream the body to stdout. Subsequent `bash` calls targeting an already
//! cached URL are blocked before spawn with the cached local path.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
#[cfg(unix)]
use std::time::{Duration, SystemTime};

use serde::Serialize;
use serde_json::json;
use sha2::{Digest as _, Sha256};
use uuid::Uuid;

use crate::config::{Config, ResolvedBashCurlCacheSettings};
use crate::model::{ContentBlock, TextContent};
use crate::tools::ToolOutput;

pub const ENV_CACHE_DIR: &str = "PI_CURL_CACHE_DIR";
pub const ENV_REAL_CURL: &str = "PI_REAL_CURL";
pub const ENV_CALL_ID: &str = "PI_CURL_CACHE_CALL_ID";
pub const ENV_BYPASS: &str = "PI_CURL_CACHE_BYPASS";
pub const ENV_MAX_FILE_BYTES: &str = "PI_CURL_CACHE_MAX_FILE_BYTES";
pub const ENV_MAX_SESSION_BYTES: &str = "PI_CURL_CACHE_MAX_SESSION_BYTES";

#[cfg(unix)]
const STALE_SESSION_AGE: Duration = Duration::from_hours(24);
const MAX_SLUG_LEN: usize = 48;
const FALLBACK_SLUG: &str = "response.body";

/// Metadata for a single cached `curl` download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CurlCacheEntry {
    pub key: String,
    pub url: String,
    pub path: PathBuf,
    pub bytes: u64,
    pub lines: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
}

/// Thread-safe session state shared across `BashTool` clones.
pub struct CurlCacheSession {
    root_override: Option<PathBuf>,
    fallback_session_id: String,
    settings: ResolvedBashCurlCacheSettings,
    state: Mutex<CurlCacheInner>,
}

#[derive(Default)]
struct CurlCacheInner {
    #[cfg(unix)]
    initialized_dirs: HashSet<PathBuf>,
    announced_keys: HashMap<PathBuf, HashSet<String>>,
    #[cfg(unix)]
    real_curl: Option<Option<PathBuf>>,
}

impl CurlCacheSession {
    #[must_use]
    pub fn new(root_override: Option<PathBuf>, settings: ResolvedBashCurlCacheSettings) -> Self {
        Self {
            root_override,
            fallback_session_id: Uuid::new_v4().simple().to_string(),
            settings,
            state: Mutex::new(CurlCacheInner::default()),
        }
    }

    #[must_use]
    pub const fn settings(&self) -> &ResolvedBashCurlCacheSettings {
        &self.settings
    }

    fn base_root(&self) -> PathBuf {
        self.root_override.as_ref().map_or_else(
            || Config::global_dir().join("tool-output-artifacts"),
            Clone::clone,
        )
    }

    fn cache_root(&self) -> PathBuf {
        self.base_root().join("curl-cache")
    }

    fn session_dir(&self, session_id: Option<&str>) -> PathBuf {
        let scope = session_id
            .map(sanitize_session_id)
            .filter(|id| !id.is_empty())
            .unwrap_or_else(|| self.fallback_session_id.clone());
        self.cache_root().join(scope)
    }

    /// Ensure the session directory and `bin/curl` wrapper exist on Unix,
    /// returning child environment overrides for a single `bash` invocation.
    #[must_use]
    pub fn prepare_child_env(
        &self,
        session_id: Option<&str>,
        call_id: &str,
    ) -> Vec<(String, String)> {
        if !self.settings.enabled {
            return Vec::new();
        }
        #[cfg(not(unix))]
        {
            let _ = (session_id, call_id);
            Vec::new()
        }
        #[cfg(unix)]
        {
            let session_dir = self.session_dir(session_id);
            let bin_dir = session_dir.join("bin");
            let real_curl = {
                let mut inner = self
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if inner.real_curl.is_none() {
                    let resolved =
                        resolve_real_curl(&bin_dir, std::env::var("PATH").ok().as_deref());
                    inner.real_curl = Some(resolved);
                }
                let Some(real_curl) = inner.real_curl.as_ref().and_then(Clone::clone) else {
                    return Vec::new();
                };
                if !inner.initialized_dirs.contains(&session_dir) {
                    if init_session_dir(&self.cache_root(), &session_dir).is_err() {
                        return Vec::new();
                    }
                    inner.initialized_dirs.insert(session_dir.clone());
                }
                real_curl
            };

            touch_last_used(&session_dir);
            let existing_path = std::env::var("PATH").ok();
            let path_value = prepend_path_dedup(&bin_dir, existing_path.as_deref());

            vec![
                ("PATH".to_string(), path_value),
                (
                    ENV_CACHE_DIR.to_string(),
                    session_dir.to_string_lossy().into_owned(),
                ),
                (
                    ENV_REAL_CURL.to_string(),
                    real_curl.to_string_lossy().into_owned(),
                ),
                (ENV_CALL_ID.to_string(), call_id.to_string()),
                (
                    ENV_MAX_FILE_BYTES.to_string(),
                    self.settings.max_file_bytes.to_string(),
                ),
                (
                    ENV_MAX_SESSION_BYTES.to_string(),
                    self.settings.max_session_bytes.to_string(),
                ),
            ]
        }
    }

    /// Look up a single URL in this session's cache, verifying the backing file exists.
    #[must_use]
    pub fn lookup_url(&self, session_id: Option<&str>, url: &str) -> Option<CurlCacheEntry> {
        if !self.settings.enabled {
            return None;
        }
        let session_dir = self.session_dir(session_id);
        let key = url_cache_key(url);
        let meta_path = session_dir.join("index").join(format!("{key}.meta"));
        let entry = read_valid_meta_file(&key, &meta_path)?;
        if entry.url != url {
            return None;
        }
        Some(entry)
    }

    /// Inspect a bash command for cacheable `curl` invocations whose URLs are
    /// already cached on disk for this session.
    #[must_use]
    pub fn find_cached_repeats(
        &self,
        session_id: Option<&str>,
        command: &str,
    ) -> Vec<CurlCacheEntry> {
        if !self.settings.enabled || !self.settings.block_repeats {
            return Vec::new();
        }
        let urls = extract_cacheable_curl_urls(command);
        if urls.is_empty() {
            return Vec::new();
        }
        let session_dir = self.session_dir(session_id);
        #[cfg(unix)]
        if session_dir.is_dir() {
            touch_last_used(&session_dir);
        }
        #[cfg(not(unix))]
        let _ = session_dir;
        let mut hits = Vec::new();
        for url in urls {
            if let Some(entry) = self.lookup_url(session_id, &url) {
                hits.push(entry);
            }
        }
        hits
    }

    /// Collect cached downloads tagged with `call_id` that have not yet been
    /// announced for this session, marking them announced.
    #[must_use]
    pub fn take_new_downloads_for_call(
        &self,
        session_id: Option<&str>,
        call_id: &str,
    ) -> Vec<CurlCacheEntry> {
        if !self.settings.enabled || call_id.is_empty() {
            return Vec::new();
        }
        let session_dir = self.session_dir(session_id);
        let index_dir = session_dir.join("index");
        let Ok(read_dir) = std::fs::read_dir(&index_dir) else {
            return Vec::new();
        };

        let mut candidates = Vec::new();
        for dir_entry in read_dir.flatten() {
            let path = dir_entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("meta") {
                continue;
            }
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if stem.starts_with('.') {
                continue;
            }
            if let Some(entry) = read_valid_meta_file(stem, &path)
                && entry.call_id.as_deref() == Some(call_id)
            {
                candidates.push(entry);
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        candidates.sort_by(|a, b| a.url.cmp(&b.url));

        let mut inner = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let announced = inner.announced_keys.entry(session_dir).or_default();
        let mut fresh = Vec::new();
        for entry in candidates {
            if announced.insert(entry.key.clone()) {
                fresh.push(entry);
            }
        }
        fresh
    }
}

/// First 16 lowercase hex characters of SHA-256 over the exact URL string.
#[must_use]
pub fn url_cache_key(url: &str) -> String {
    let digest = Sha256::digest(url.as_bytes());
    let mut hex = String::with_capacity(16);
    for byte in &digest[..8] {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

/// Sanitize the final URL path segment into a safe filename slug (<= 48 chars),
/// preserving a short file extension when present.
#[must_use]
pub fn sanitize_url_slug(url: &str) -> String {
    let without_fragment = url.split('#').next().unwrap_or(url);
    let without_query = without_fragment
        .split('?')
        .next()
        .unwrap_or(without_fragment);
    let without_scheme = without_query
        .split_once("://")
        .map_or(without_query, |(_, rest)| rest);
    let path_part = without_scheme.split_once('/').map_or("", |(_, path)| path);
    let raw_segment = path_part
        .rsplit('/')
        .find(|segment| !segment.is_empty() && *segment != "." && *segment != "..")
        .unwrap_or("");

    let mut sanitized = String::with_capacity(raw_segment.len());
    for ch in raw_segment.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '-' || ch == '_' {
            sanitized.push(ch);
        } else {
            sanitized.push('_');
        }
    }
    let trimmed = sanitized.trim_matches(['.', '_']);
    if trimmed.is_empty() {
        return FALLBACK_SLUG.to_string();
    }
    if trimmed.len() <= MAX_SLUG_LEN {
        return trimmed.to_string();
    }

    if let Some((stem, ext)) = trimmed.rsplit_once('.')
        && !stem.is_empty()
        && !ext.is_empty()
        && ext.len() <= 12
    {
        let keep_stem = MAX_SLUG_LEN.saturating_sub(ext.len() + 1);
        if keep_stem > 0 {
            return format!("{}.{ext}", &stem[..keep_stem.min(stem.len())]);
        }
    }
    trimmed[..MAX_SLUG_LEN].to_string()
}

/// Prepend `bin_dir` to `PATH` while removing duplicate occurrences of `bin_dir`.
#[must_use]
pub fn prepend_path_dedup(bin_dir: &Path, existing_path: Option<&str>) -> String {
    let bin_str = bin_dir.to_string_lossy();
    let mut parts: Vec<String> = vec![bin_str.into_owned()];
    if let Some(existing) = existing_path {
        for entry in existing.split(':') {
            if entry.is_empty() || Path::new(entry) == bin_dir {
                continue;
            }
            parts.push(entry.to_string());
        }
    }
    parts.join(":")
}

/// Format a pre-spawn block `ToolOutput` when a bash command re-curls cached URLs.
#[must_use]
pub fn format_block_output(entries: &[CurlCacheEntry]) -> ToolOutput {
    let mut message = String::from(
        "[CURL CACHE BLOCK] Already downloaded in this session. Do not curl the same URL again:\n",
    );
    for entry in entries {
        let _ = writeln!(
            message,
            "- {} -> {} ({} bytes, {} lines)",
            entry.url,
            entry.path.display(),
            entry.bytes,
            entry.lines,
        );
    }
    message.push_str(
        "\nUse read, grep, or bash on the cached file path above. \
         Prefix the command with PI_CURL_CACHE_BYPASS=1 only if the remote resource changed and must be refetched.",
    );

    ToolOutput {
        content: vec![ContentBlock::Text(TextContent::new(message))],
        details: Some(json!({
            "curlCache": {
                "blocked": true,
                "cached": entries,
            }
        })),
        is_error: true,
    }
}

/// Format the concise notice appended after a foreground bash call populates new cache entries.
#[must_use]
pub fn format_download_notice(entries: &[CurlCacheEntry]) -> String {
    let mut notice = String::new();
    for entry in entries {
        if !notice.is_empty() {
            notice.push('\n');
        }
        let _ = write!(
            notice,
            "[Cached download: {} -> {} ({} bytes, {} lines). Use read, grep, or bash on this file instead of curling the URL again.]",
            entry.url,
            entry.path.display(),
            entry.bytes,
            entry.lines,
        );
    }
    notice
}

/// Extract deduplicated literal `http://` or `https://` URLs from cacheable
/// `curl` invocations inside a shell command string.
#[must_use]
pub fn extract_cacheable_curl_urls(command: &str) -> Vec<String> {
    let mut urls = Vec::new();
    let mut seen = HashSet::new();
    let mut bypass_exported = false;
    collect_cacheable_urls(command, &mut bypass_exported, &mut urls, &mut seen);
    urls
}

#[derive(Debug, Clone)]
struct ShellWord {
    text: String,
    has_unquoted_expansion: bool,
}

fn collect_cacheable_urls(
    command: &str,
    bypass_exported: &mut bool,
    urls: &mut Vec<String>,
    seen: &mut HashSet<String>,
) {
    let mut nested = Vec::new();
    let segments = split_shell_segments(command, &mut nested);

    for segment in segments {
        if let Some(url) = inspect_segment(&segment, bypass_exported)
            && seen.insert(url.clone())
        {
            urls.push(url);
        }
    }

    for sub in nested {
        let mut sub_bypass = *bypass_exported;
        collect_cacheable_urls(&sub, &mut sub_bypass, urls, seen);
    }
}

fn inspect_segment(words: &[ShellWord], bypass_exported: &mut bool) -> Option<String> {
    if words.is_empty() {
        return None;
    }

    let mut idx = 0;
    let mut segment_bypass = *bypass_exported;

    if words[0].text == "export" {
        for word in &words[1..] {
            if word.text == "PI_CURL_CACHE_BYPASS=1" {
                *bypass_exported = true;
            } else if word.text == "PI_CURL_CACHE_BYPASS=0" || word.text == "PI_CURL_CACHE_BYPASS="
            {
                *bypass_exported = false;
            }
        }
        return None;
    }

    while idx < words.len() && is_env_assignment(&words[idx].text) {
        if words[idx].text == "PI_CURL_CACHE_BYPASS=1" {
            segment_bypass = true;
        } else if words[idx].text == "PI_CURL_CACHE_BYPASS=0"
            || words[idx].text == "PI_CURL_CACHE_BYPASS="
        {
            segment_bypass = false;
        }
        idx += 1;
    }

    if idx >= words.len() {
        return None;
    }

    // Handle `command curl ...` or `env VAR=val curl ...`.
    if words[idx].text == "command" {
        idx += 1;
        while idx < words.len() && words[idx].text.starts_with('-') {
            if words[idx].text == "--" {
                idx += 1;
                break;
            }
            idx += 1;
        }
    } else if words[idx].text == "env" {
        idx += 1;
        while idx < words.len() {
            if words[idx].text == "PI_CURL_CACHE_BYPASS=1" {
                segment_bypass = true;
                idx += 1;
            } else if is_env_assignment(&words[idx].text) {
                idx += 1;
            } else {
                break;
            }
        }
    }

    if segment_bypass || idx >= words.len() {
        return None;
    }

    let program = &words[idx].text;
    let basename = program.rsplit('/').next().unwrap_or(program);
    if basename != "curl" {
        return None;
    }

    classify_curl_args(&words[idx + 1..])
}

fn is_env_assignment(token: &str) -> bool {
    let Some((name, _)) = token.split_once('=') else {
        return false;
    };
    let mut chars = name.bytes();
    chars
        .next()
        .is_some_and(|first| first == b'_' || first.is_ascii_alphabetic())
        && chars.all(|ch| ch == b'_' || ch.is_ascii_alphanumeric())
}

fn classify_curl_args(args: &[ShellWord]) -> Option<String> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Expect {
        None,
        Value,
        Method,
    }

    let mut expect = Expect::None;
    let mut after_double_dash = false;
    let mut globoff = false;
    let mut url: Option<&ShellWord> = None;

    for word in args {
        let arg = word.text.as_str();
        match expect {
            Expect::Value => {
                expect = Expect::None;
                continue;
            }
            Expect::Method => {
                if arg != "GET" {
                    return None;
                }
                expect = Expect::None;
                continue;
            }
            Expect::None => {}
        }

        if after_double_dash {
            if url.is_some() {
                return None;
            }
            url = Some(word);
            continue;
        }

        if arg == "--" {
            after_double_dash = true;
            continue;
        }

        if let Some(long) = arg.strip_prefix("--") {
            if long == "globoff" {
                globoff = true;
                continue;
            }
            if matches!(
                long,
                "silent"
                    | "show-error"
                    | "location"
                    | "fail"
                    | "fail-with-body"
                    | "insecure"
                    | "compressed"
                    | "ipv4"
                    | "ipv6"
                    | "http1.1"
                    | "http2"
            ) {
                continue;
            }
            if long == "request" {
                expect = Expect::Method;
                continue;
            }
            if let Some(method) = long.strip_prefix("request=") {
                if method == "GET" {
                    continue;
                }
                return None;
            }
            if matches!(
                long,
                "max-time"
                    | "connect-timeout"
                    | "retry"
                    | "retry-delay"
                    | "retry-max-time"
                    | "max-redirs"
                    | "user-agent"
                    | "referer"
            ) {
                expect = Expect::Value;
                continue;
            }
            if let Some((flag, _)) = long.split_once('=')
                && matches!(
                    flag,
                    "max-time"
                        | "connect-timeout"
                        | "retry"
                        | "retry-delay"
                        | "retry-max-time"
                        | "max-redirs"
                        | "user-agent"
                        | "referer"
                )
            {
                continue;
            }
            return None;
        }

        if let Some(cluster) = arg.strip_prefix('-')
            && !cluster.is_empty()
        {
            let bytes = cluster.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                match bytes[i] {
                    b's' | b'S' | b'L' | b'f' | b'k' | b'4' | b'6' => {
                        i += 1;
                    }
                    b'g' => {
                        globoff = true;
                        i += 1;
                    }
                    b'X' => {
                        let rest = &cluster[i + 1..];
                        if rest.is_empty() {
                            expect = Expect::Method;
                        } else if rest != "GET" {
                            return None;
                        }
                        break;
                    }
                    b'm' | b'A' | b'e' => {
                        let rest = &cluster[i + 1..];
                        if rest.is_empty() {
                            expect = Expect::Value;
                        }
                        break;
                    }
                    _ => return None,
                }
            }
            continue;
        }

        if url.is_some() {
            return None;
        }
        url = Some(word);
    }

    if expect != Expect::None {
        return None;
    }

    let url_word = url?;
    if url_word.has_unquoted_expansion {
        return None;
    }
    let raw = url_word.text.as_str();
    if !(raw.starts_with("http://") || raw.starts_with("https://")) {
        return None;
    }
    if raw.contains('\n') || raw.contains('\r') {
        return None;
    }
    if !globoff && raw.contains(['[', ']', '{', '}']) {
        return None;
    }
    Some(raw.to_string())
}

fn split_shell_segments(
    input: &str,
    nested_substitutions: &mut Vec<String>,
) -> Vec<Vec<ShellWord>> {
    let mut segments: Vec<Vec<ShellWord>> = Vec::new();
    let mut current_segment: Vec<ShellWord> = Vec::new();
    let mut current_word = String::new();
    let mut word_active = false;
    let mut word_has_expansion = false;

    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    let mut in_single = false;
    let mut in_double = false;
    let mut skip_redirect_target = false;
    let mut pending_heredocs: VecDeque<(String, bool)> = VecDeque::new();

    let flush_word = |current_word: &mut String,
                      word_active: &mut bool,
                      word_has_expansion: &mut bool,
                      skip_redirect_target: &mut bool,
                      current_segment: &mut Vec<ShellWord>| {
        if *word_active {
            let text = std::mem::take(current_word);
            let exp = *word_has_expansion;
            *word_active = false;
            *word_has_expansion = false;
            if *skip_redirect_target {
                *skip_redirect_target = false;
            } else {
                current_segment.push(ShellWord {
                    text,
                    has_unquoted_expansion: exp,
                });
            }
        }
    };

    let flush_segment = |current_segment: &mut Vec<ShellWord>,
                         segments: &mut Vec<Vec<ShellWord>>| {
        if !current_segment.is_empty() {
            segments.push(std::mem::take(current_segment));
        }
    };

    while i < chars.len() {
        let ch = chars[i];

        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current_word.push(ch);
            }
            i += 1;
            continue;
        }

        if in_double {
            if ch == '"' {
                in_double = false;
                i += 1;
                continue;
            }
            if ch == '\\' && i + 1 < chars.len() {
                current_word.push(chars[i + 1]);
                i += 2;
                continue;
            }
            if ch == '$' {
                if i + 1 < chars.len()
                    && chars[i + 1] == '('
                    && let Some((sub, next_i)) = extract_paren_substitution(&chars, i + 2)
                {
                    nested_substitutions.push(sub);
                    word_has_expansion = true;
                    i = next_i;
                    continue;
                }
                word_has_expansion = true;
            } else if ch == '`' {
                word_has_expansion = true;
            }
            current_word.push(ch);
            i += 1;
            continue;
        }

        // Unquoted context.
        if ch == '#' && !word_active {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }

        if ch == '\\' && i + 1 < chars.len() {
            word_active = true;
            current_word.push(chars[i + 1]);
            i += 2;
            continue;
        }

        if ch == '\'' {
            word_active = true;
            in_single = true;
            i += 1;
            continue;
        }

        if ch == '"' {
            word_active = true;
            in_double = true;
            i += 1;
            continue;
        }

        if ch == '$'
            && i + 1 < chars.len()
            && chars[i + 1] == '('
            && let Some((sub, next_i)) = extract_paren_substitution(&chars, i + 2)
        {
            nested_substitutions.push(sub);
            word_active = true;
            word_has_expansion = true;
            i = next_i;
            continue;
        }

        if ch == '`'
            && let Some((sub, next_i)) = extract_backtick_substitution(&chars, i + 1)
        {
            nested_substitutions.push(sub);
            word_active = true;
            word_has_expansion = true;
            i = next_i;
            continue;
        }

        if ch == '$' {
            word_active = true;
            word_has_expansion = true;
            current_word.push(ch);
            i += 1;
            continue;
        }

        if ch.is_ascii_whitespace() {
            flush_word(
                &mut current_word,
                &mut word_active,
                &mut word_has_expansion,
                &mut skip_redirect_target,
                &mut current_segment,
            );
            if ch == '\n' {
                skip_redirect_target = false;
                flush_segment(&mut current_segment, &mut segments);
                i += 1;
                while let Some((delimiter, strip_tabs)) = pending_heredocs.pop_front() {
                    i = skip_heredoc_body(&chars, i, &delimiter, strip_tabs);
                }
                continue;
            }
            i += 1;
            continue;
        }

        if matches!(ch, '|' | '&' | ';' | '(' | ')') {
            flush_word(
                &mut current_word,
                &mut word_active,
                &mut word_has_expansion,
                &mut skip_redirect_target,
                &mut current_segment,
            );
            skip_redirect_target = false;
            flush_segment(&mut current_segment, &mut segments);
            if (ch == '|' || ch == '&') && i + 1 < chars.len() && chars[i + 1] == ch {
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        if ch == '>' || ch == '<' {
            // Strip numeric fd prefix such as `2>/dev/null`.
            if word_active && current_word.bytes().all(|b| b.is_ascii_digit()) {
                current_word.clear();
                word_active = false;
                word_has_expansion = false;
            } else {
                flush_word(
                    &mut current_word,
                    &mut word_active,
                    &mut word_has_expansion,
                    &mut skip_redirect_target,
                    &mut current_segment,
                );
            }
            // Handle heredocs (`<<` / `<<-`), distinguishing here-strings (`<<<`).
            if ch == '<' && i + 1 < chars.len() && chars[i + 1] == '<' {
                if i + 2 < chars.len() && chars[i + 2] == '<' {
                    i += 3;
                    skip_redirect_target = true;
                    continue;
                }
                i += 2;
                let strip_tabs = if i < chars.len() && chars[i] == '-' {
                    i += 1;
                    true
                } else {
                    false
                };
                if let Some((delimiter, next_i)) = read_heredoc_delimiter(&chars, i) {
                    pending_heredocs.push_back((delimiter, strip_tabs));
                    i = next_i;
                }
                continue;
            }
            // Advance past `>>`, `>&`, `<&`, `<>`, etc.
            i += 1;
            if i < chars.len() && matches!(chars[i], '>' | '<' | '&') {
                let second = chars[i];
                i += 1;
                // `>&2` or `2>&1` targets a file descriptor, not a separate word unless spaced.
                if second == '&' {
                    while i < chars.len()
                        && !chars[i].is_ascii_whitespace()
                        && !matches!(chars[i], '|' | '&' | ';' | '(' | ')')
                    {
                        i += 1;
                    }
                    continue;
                }
            }
            skip_redirect_target = true;
            continue;
        }

        word_active = true;
        current_word.push(ch);
        i += 1;
    }

    flush_word(
        &mut current_word,
        &mut word_active,
        &mut word_has_expansion,
        &mut skip_redirect_target,
        &mut current_segment,
    );
    flush_segment(&mut current_segment, &mut segments);
    segments
}

fn read_heredoc_delimiter(chars: &[char], start: usize) -> Option<(String, usize)> {
    let mut i = start;
    while i < chars.len() && matches!(chars[i], ' ' | '\t') {
        i += 1;
    }
    let mut delimiter = String::new();
    let mut in_single = false;
    let mut in_double = false;
    while i < chars.len() {
        let ch = chars[i];
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                delimiter.push(ch);
            }
            i += 1;
            continue;
        }
        if in_double {
            if ch == '"' {
                in_double = false;
                i += 1;
                continue;
            }
            if ch == '\\' && i + 1 < chars.len() {
                delimiter.push(chars[i + 1]);
                i += 2;
                continue;
            }
            delimiter.push(ch);
            i += 1;
            continue;
        }
        if ch.is_ascii_whitespace() || matches!(ch, '|' | '&' | ';' | '(' | ')' | '>' | '<') {
            break;
        }
        match ch {
            '\'' => in_single = true,
            '"' => in_double = true,
            '\\' if i + 1 < chars.len() => {
                delimiter.push(chars[i + 1]);
                i += 2;
                continue;
            }
            _ => delimiter.push(ch),
        }
        i += 1;
    }
    (!delimiter.is_empty()).then_some((delimiter, i))
}

fn skip_heredoc_body(chars: &[char], start: usize, delimiter: &str, strip_tabs: bool) -> usize {
    let mut i = start;
    while i < chars.len() {
        let line_start = i;
        while i < chars.len() && chars[i] != '\n' {
            i += 1;
        }
        let line_end = if i > line_start && chars[i - 1] == '\r' {
            i - 1
        } else {
            i
        };
        if i < chars.len() && chars[i] == '\n' {
            i += 1;
        }
        let line: String = chars[line_start..line_end].iter().collect();
        let candidate = if strip_tabs {
            line.trim_start_matches('\t')
        } else {
            line.as_str()
        };
        if candidate == delimiter {
            return i;
        }
    }
    chars.len()
}

fn extract_paren_substitution(chars: &[char], start: usize) -> Option<(String, usize)> {
    let mut depth = 1usize;
    let mut i = start;
    let mut in_single = false;
    let mut in_double = false;
    while i < chars.len() {
        let ch = chars[i];
        if in_single {
            if ch == '\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        if in_double {
            if ch == '\\' && i + 1 < chars.len() {
                i += 2;
                continue;
            }
            if ch == '"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if ch == '\\' && i + 1 < chars.len() {
            i += 2;
            continue;
        }
        match ch {
            '\'' => in_single = true,
            '"' => in_double = true,
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    let sub: String = chars[start..i].iter().collect();
                    return Some((sub, i + 1));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_backtick_substitution(chars: &[char], start: usize) -> Option<(String, usize)> {
    let mut i = start;
    while i < chars.len() {
        if chars[i] == '\\' && i + 1 < chars.len() {
            i += 2;
            continue;
        }
        if chars[i] == '`' {
            let sub: String = chars[start..i].iter().collect();
            return Some((sub, i + 1));
        }
        i += 1;
    }
    None
}

fn sanitize_session_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64));
    for ch in raw.chars() {
        if out.len() >= 64 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    out.trim_matches('_').to_string()
}

fn read_valid_meta_file(key: &str, meta_path: &Path) -> Option<CurlCacheEntry> {
    let raw = std::fs::read_to_string(meta_path).ok()?;
    let mut bytes = None;
    let mut lines = None;
    let mut call_id = None;
    let mut path = None;
    let mut url = None;

    for line in raw.lines() {
        if let Some(value) = line.strip_prefix("bytes=") {
            bytes = value.trim().parse::<u64>().ok();
        } else if let Some(value) = line.strip_prefix("lines=") {
            lines = value.trim().parse::<u64>().ok();
        } else if let Some(value) = line.strip_prefix("call_id=") {
            let trimmed = value.trim();
            if !trimmed.is_empty() {
                call_id = Some(trimmed.to_string());
            }
        } else if let Some(value) = line.strip_prefix("path=")
            && !value.is_empty()
        {
            path = Some(PathBuf::from(value));
        } else if let Some(value) = line.strip_prefix("url=")
            && !value.is_empty()
        {
            url = Some(value.to_string());
        }
    }

    let path = path?;
    if !path.is_file() {
        return None;
    }
    Some(CurlCacheEntry {
        key: key.to_string(),
        url: url?,
        path,
        bytes: bytes?,
        lines: lines?,
        call_id,
    })
}

#[cfg(unix)]
fn resolve_real_curl(skip_bin_dir: &Path, path_env: Option<&str>) -> Option<PathBuf> {
    use std::os::unix::fs::PermissionsExt as _;

    let skip_canonical = std::fs::canonicalize(skip_bin_dir).ok();
    let path_str = path_env.unwrap_or("/usr/bin:/bin");
    for dir in path_str.split(':') {
        if dir.is_empty() {
            continue;
        }
        let dir_path = Path::new(dir);
        if dir_path == skip_bin_dir {
            continue;
        }
        if let (Some(skip_canon), Ok(dir_canon)) =
            (&skip_canonical, std::fs::canonicalize(dir_path))
            && &dir_canon == skip_canon
        {
            continue;
        }
        let candidate = dir_path.join("curl");
        let Ok(meta) = std::fs::metadata(&candidate) else {
            continue;
        };
        if meta.is_file() && (meta.permissions().mode() & 0o111) != 0 {
            // Avoid selecting another session's generated curl wrapper.
            if dir_path.file_name().and_then(|n| n.to_str()) == Some("bin")
                && dir_path
                    .parent()
                    .and_then(|p| p.parent())
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                    == Some("curl-cache")
            {
                continue;
            }
            return Some(candidate);
        }
    }
    None
}

#[cfg(unix)]
fn init_session_dir(cache_root: &Path, session_dir: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt as _;

    std::fs::create_dir_all(cache_root)?;
    prune_stale_sessions(cache_root, session_dir);

    for dir in [
        session_dir.to_path_buf(),
        session_dir.join("bin"),
        session_dir.join("files"),
        session_dir.join("index"),
    ] {
        std::fs::create_dir_all(&dir)?;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700));
    }

    let wrapper_path = session_dir.join("bin").join("curl");
    let tmp_path = session_dir
        .join("bin")
        .join(format!(".curl-tmp-{}", Uuid::new_v4().simple()));
    std::fs::write(&tmp_path, CURL_WRAPPER_SCRIPT)?;
    std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o755))?;
    std::fs::rename(&tmp_path, &wrapper_path)?;
    touch_last_used(session_dir);
    Ok(())
}

#[cfg(unix)]
fn touch_last_used(session_dir: &Path) {
    let stamp = session_dir.join(".last_used");
    let _ = std::fs::write(stamp, b"1");
}

#[cfg(unix)]
fn prune_stale_sessions(cache_root: &Path, keep_dir: &Path) {
    let now = SystemTime::now();
    let Ok(entries) = std::fs::read_dir(cache_root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == keep_dir || !path.is_dir() {
            continue;
        }
        let stamp_path = path.join(".last_used");
        let modified = std::fs::metadata(&stamp_path)
            .and_then(|m| m.modified())
            .or_else(|_| std::fs::metadata(&path).and_then(|m| m.modified()));
        if let Ok(mtime) = modified
            && now
                .duration_since(mtime)
                .is_ok_and(|age| age > STALE_SESSION_AGE)
        {
            let _ = std::fs::remove_dir_all(&path);
        }
    }
}

#[cfg(unix)]
const CURL_WRAPPER_SCRIPT: &str = r#"#!/bin/sh
set -u

real_curl="${PI_REAL_CURL:-}"
if [ -z "$real_curl" ] || [ ! -x "$real_curl" ]; then
    echo "pi curl-cache: PI_REAL_CURL is unavailable" >&2
    exit 127
fi

cache_dir="${PI_CURL_CACHE_DIR:-}"
if [ "${PI_CURL_CACHE_BYPASS:-}" = "1" ] || [ -z "$cache_dir" ]; then
    exec "$real_curl" "$@"
fi

pass_through=0
expect=""
after_dd=0
globoff=0
url=""

for arg in "$@"; do
    if [ "$expect" = "value" ]; then
        expect=""
        continue
    fi
    if [ "$expect" = "method" ]; then
        if [ "$arg" != "GET" ]; then
            pass_through=1
            break
        fi
        expect=""
        continue
    fi
    if [ "$after_dd" -eq 1 ]; then
        if [ -n "$url" ]; then
            pass_through=1
            break
        fi
        url="$arg"
        continue
    fi
    if [ "$arg" = "--" ]; then
        after_dd=1
        continue
    fi
    case "$arg" in
        --globoff)
            globoff=1
            continue
            ;;
        --silent|--show-error|--location|--fail|--fail-with-body|--insecure|--compressed|--ipv4|--ipv6|--http1.1|--http2)
            continue
            ;;
        --request)
            expect="method"
            continue
            ;;
        --request=GET)
            continue
            ;;
        --max-time|--connect-timeout|--retry|--retry-delay|--retry-max-time|--max-redirs|--user-agent|--referer)
            expect="value"
            continue
            ;;
        --max-time=*|--connect-timeout=*|--retry=*|--retry-delay=*|--retry-max-time=*|--max-redirs=*|--user-agent=*|--referer=*)
            continue
            ;;
        --*)
            pass_through=1
            break
            ;;
        -?*)
            rest="${arg#-}"
            while [ -n "$rest" ]; do
                ch="${rest%"${rest#?}"}"
                rest="${rest#?}"
                case "$ch" in
                    s|S|L|f|k|4|6)
                        ;;
                    g)
                        globoff=1
                        ;;
                    X)
                        if [ -z "$rest" ]; then
                            expect="method"
                        elif [ "$rest" != "GET" ]; then
                            pass_through=1
                        fi
                        break
                        ;;
                    m|A|e)
                        if [ -z "$rest" ]; then
                            expect="value"
                        fi
                        break
                        ;;
                    *)
                        pass_through=1
                        break
                        ;;
                esac
            done
            if [ "$pass_through" -eq 1 ]; then
                break
            fi
            continue
            ;;
        *)
            if [ -n "$url" ]; then
                pass_through=1
                break
            fi
            url="$arg"
            ;;
    esac
done

if [ "$pass_through" -eq 1 ] || [ -n "$expect" ] || [ -z "$url" ]; then
    exec "$real_curl" "$@"
fi

case "$url" in
    http://*|https://*)
        ;;
    *)
        exec "$real_curl" "$@"
        ;;
esac

case "$url" in
    *"
"*)
        exec "$real_curl" "$@"
        ;;
esac

if [ "$globoff" -eq 0 ]; then
    case "$url" in
        *"["*|*"]"*|*"{"*|*"}"*)
            exec "$real_curl" "$@"
            ;;
    esac
fi

if command -v shasum >/dev/null 2>&1; then
    key="$(printf '%s' "$url" | shasum -a 256 | awk '{print substr($1, 1, 16)}')"
elif command -v sha256sum >/dev/null 2>&1; then
    key="$(printf '%s' "$url" | sha256sum | awk '{print substr($1, 1, 16)}')"
else
    exec "$real_curl" "$@"
fi

if [ -z "$key" ]; then
    exec "$real_curl" "$@"
fi

meta="$cache_dir/index/${key}.meta"
if [ -f "$meta" ]; then
    cached_path="$(awk '/^path=/{print substr($0, 6); exit}' "$meta")"
    if [ -n "$cached_path" ] && [ -f "$cached_path" ]; then
        cat "$cached_path"
        exit 0
    fi
fi

mkdir -p "$cache_dir/files" "$cache_dir/index" 2>/dev/null || exec "$real_curl" "$@"
max_file="${PI_CURL_CACHE_MAX_FILE_BYTES:-10485760}"
max_session="${PI_CURL_CACHE_MAX_SESSION_BYTES:-67108864}"
tmp="$cache_dir/files/.tmp-${key}-$$"
tmp_meta=""
trap 'rm -f "$tmp" "$tmp_meta"' EXIT INT TERM

status="$("$real_curl" --max-filesize "$max_file" -o "$tmp" -w '%{http_code}' "$@")"
rc=$?
if [ "$rc" -eq 63 ]; then
    rm -f "$tmp"
    tmp=""
    trap - EXIT INT TERM
    exec "$real_curl" "$@"
fi
if [ "$rc" -ne 0 ]; then
    if [ -s "$tmp" ]; then
        cat "$tmp"
    fi
    rm -f "$tmp"
    tmp=""
    exit "$rc"
fi

case "$status" in
    2[0-9][0-9])
        ;;
    *)
        cat "$tmp"
        rm -f "$tmp"
        tmp=""
        exit 0
        ;;
esac

bytes="$(wc -c < "$tmp" | tr -d '[:space:]')"

if [ -z "$bytes" ] || [ "$bytes" -gt "$max_file" ]; then
    cat "$tmp"
    rm -f "$tmp"
    tmp=""
    exit 0
fi

session_bytes=0
for f in "$cache_dir/files/"*; do
    if [ -f "$f" ]; then
        fbytes="$(wc -c < "$f" | tr -d '[:space:]')"
        session_bytes=$((session_bytes + fbytes))
    fi
done

if [ $((session_bytes + bytes)) -gt "$max_session" ]; then
    cat "$tmp"
    rm -f "$tmp"
    tmp=""
    exit 0
fi

lines="$(awk 'END{print NR}' "$tmp")"
no_frag="${url%%#*}"
no_query="${no_frag%%\?*}"
no_scheme="${no_query#*://}"
case "$no_scheme" in
    */*) path_part="${no_scheme#*/}" ;;
    *) path_part="" ;;
esac
seg="${path_part##*/}"
if [ -z "$seg" ] || [ "$seg" = "." ] || [ "$seg" = ".." ]; then
    slug="response.body"
else
    slug="$(printf '%s' "$seg" | LC_ALL=C tr -c 'A-Za-z0-9._-' '_' | awk '{
        s = $0
        gsub(/^[._]+|[._]+$/, "", s)
        if (s == "") { print "response.body"; exit }
        if (length(s) <= 48) { print s; exit }
        if (match(s, /\.[^.]{1,12}$/)) {
            ext = substr(s, RSTART, RLENGTH)
            stem = substr(s, 1, 48 - length(ext))
            if (length(stem) > 0) { print stem ext; exit }
        }
        print substr(s, 1, 48)
    }')"
fi

dest="$cache_dir/files/${key}-${slug}"
mv -f "$tmp" "$dest"
tmp=""
tmp_meta="$cache_dir/index/.tmp-${key}-$$.meta"
printf 'bytes=%s\nlines=%s\ncall_id=%s\npath=%s\nurl=%s\n' \
    "$bytes" "$lines" "${PI_CURL_CACHE_CALL_ID:-}" "$dest" "$url" > "$tmp_meta"
mv -f "$tmp_meta" "$meta"
tmp_meta=""
cat "$dest"
exit 0
"#;
