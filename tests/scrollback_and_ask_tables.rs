//! Integration tests for scrollback-native TUI mode selection, `ask` table
//! formatting, and FrankenTUI scrollback streaming.

use clap::Parser;
use pi::ask::{AskOption, AskQuestion, format_question_card, render_question_card_at_width};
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

#[test]
fn render_question_card_uses_box_table_and_omits_empty_description_column() {
    let q = AskQuestion {
        id: Some("storage".into()),
        header: Some("storage".into()),
        question: "Which backend?".into(),
        options: vec![
            AskOption {
                label: "SQLite".into(),
                description: None,
            },
            AskOption {
                label: "JSONL".into(),
                description: Some("   ".into()),
            },
        ],
        multi: false,
        recommended: Some(0),
    };
    let (rendered, focused) = render_question_card_at_width(&q, 0, 2, Some((1, &[])), 60);
    assert!(rendered.contains('┌'), "missing top border:\n{rendered}");
    assert!(rendered.contains("│ #"), "missing # header:\n{rendered}");
    assert!(rendered.contains("│ Option"), "missing Option header:\n{rendered}");
    assert!(!rendered.contains("Description"), "empty Description column should be omitted:\n{rendered}");
    assert!(rendered.contains("SQLite (recommended)"), "missing recommended tag:\n{rendered}");
    assert!(rendered.contains("> 2"), "missing focus marker:\n{rendered}");
    let focused_line = rendered.lines().nth(focused.expect("focused line")).expect("line");
    assert!(focused_line.contains("> 2") && focused_line.contains("JSONL"), "wrong focused line: {focused_line}");

    let plain = format_question_card(&q, 0, 2);
    assert!(plain.contains('┌') && plain.contains("SQLite (recommended)"));
}

#[test]
fn render_question_card_wraps_long_descriptions_unbroken_tokens_and_cjk_without_truncation() {
    let url = "https://example.com/very/long/unbroken/path/segment/without/spaces";
    let q = AskQuestion {
        id: None,
        header: None,
        question: "Pick one".into(),
        options: vec![
            AskOption {
                label: "First".into(),
                description: Some(format!("Uses {url} and keeps all words intact")),
            },
            AskOption {
                label: "Second".into(),
                description: Some("漢字テスト alignment check".into()),
            },
        ],
        multi: true,
        recommended: None,
    };
    let (rendered, focused) = render_question_card_at_width(&q, 0, 1, Some((1, &[0])), 36);
    assert!(!rendered.contains('…'), "must not truncate with ellipsis:\n{rendered}");
    for line in rendered
        .lines()
        .filter(|l| l.starts_with(['┌', '├', '└', '│']))
    {
        #[cfg(feature = "tui")]
        let w = unicode_width::UnicodeWidthStr::width(line);
        #[cfg(not(feature = "tui"))]
        let w = line.chars().count();
        assert!(w <= 36, "table line exceeded width 36 ({w}): {line}");
    }
    let compact: String = rendered
        .chars()
        .filter(|c| !matches!(c, '│' | ' ' | '\n'))
        .collect();
    assert!(
        compact.contains("without/spaces") && compact.contains("keepsallwordsintact"),
        "long description text lost:\n{rendered}"
    );
    let focused_line = rendered.lines().nth(focused.expect("focused line")).expect("line");
    assert!(
        focused_line.contains("> [ ] 2") && focused_line.contains("Second"),
        "focused line drifted after wrapped option 1: {focused_line}\nfull:\n{rendered}"
    );
    assert!(rendered.contains("[x] 1"), "missing checked marker:\n{rendered}");
}
