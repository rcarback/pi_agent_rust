//! Integration tests for scrollback-native TUI mode selection, `ask` table
//! formatting, and FrankenTUI scrollback streaming.

use clap::Parser;
use pi::cli::Cli;
use pi::config::{Config, ScreenModeSetting};

#[test]
fn screen_mode_defaults_to_inline_and_merges_fullscreen() {
    let default_cfg: Config = serde_json::from_str("{}").expect("default config");
    assert_eq!(default_cfg.screen_mode(), ScreenModeSetting::Inline);

    let full_cfg: Config =
        serde_json::from_str(r#"{"screenMode":"fullscreen"}"#).expect("fullscreen config");
    assert_eq!(full_cfg.screen_mode(), ScreenModeSetting::Fullscreen);

    let merged = Config::merge(full_cfg, default_cfg);
    assert_eq!(merged.screen_mode(), ScreenModeSetting::Fullscreen);

    let override_cfg: Config =
        serde_json::from_str(r#"{"screenMode":"inline"}"#).expect("inline override");
    let merged_override = Config::merge(merged, override_cfg);
    assert_eq!(merged_override.screen_mode(), ScreenModeSetting::Inline);
}

#[cfg(feature = "ftui")]
#[test]
fn fullscreen_and_inline_flags_conflict_with_each_other_and_classic() {
    let cli = Cli::parse_from(["pi", "--fullscreen"]);
    assert!(cli.fullscreen);
    assert!(!cli.inline);

    let cli = Cli::parse_from(["pi", "--inline"]);
    assert!(cli.inline);
    assert!(!cli.fullscreen);

    assert!(Cli::try_parse_from(["pi", "--fullscreen", "--inline"]).is_err());
    assert!(Cli::try_parse_from(["pi", "--inline", "--fullscreen"]).is_err());
    assert!(Cli::try_parse_from(["pi", "--fullscreen", "--classic"]).is_err());
    assert!(Cli::try_parse_from(["pi", "--inline", "--classic"]).is_err());
}
