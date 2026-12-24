use pi::config::{BashCurlCacheSettings, Config};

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
