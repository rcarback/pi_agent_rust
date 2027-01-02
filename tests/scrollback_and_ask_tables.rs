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

#[cfg(feature = "ftui")]
fn buffer_rows(buf: &ftui::Buffer, width: u16, height: u16) -> Vec<String> {
    (0..height)
        .map(|y| {
            (0..width)
                .map(|x| {
                    buf.get(x, y)
                        .and_then(|cell| cell.content.as_char())
                        .unwrap_or(' ')
                })
                .collect::<String>()
        })
        .collect()
}

#[cfg(feature = "ftui")]
#[test]
fn ftui_ask_card_renders_styled_bold_table_refits_on_resize_and_freezes_on_answer() {
    use ftui::{Event, KeyCode, KeyEvent, runtime::ProgramSimulator};
    use pi::ask::{AskRequest, AskUiRequest};
    use pi::interactive::PiMsg;
    use pi::interactive_ftui::{AskUiReply, PiFtuiModel, PiFtuiMsg};
    use std::sync::mpsc;

    let (_agent_tx, agent_rx) = mpsc::channel();
    let (reply_tx, reply_rx) = mpsc::channel::<AskUiReply>();
    let model = PiFtuiModel::new(agent_rx)
        .with_alt_screen(true)
        .with_ask_reply_channel(reply_tx);
    let mut sim = ProgramSimulator::new(model);
    sim.init();
    sim.send(PiFtuiMsg::Agent(PiMsg::AskUiRequest(AskUiRequest {
        id: "ask-table-1".to_string(),
        request: AskRequest {
            questions: vec![AskQuestion {
                id: Some("backend".into()),
                header: Some("storage".into()),
                question: "Choose a backend".into(),
                options: vec![
                    AskOption {
                        label: "SQLite".into(),
                        description: Some("Fast embedded database with transactions".into()),
                    },
                    AskOption {
                        label: "JSONL".into(),
                        description: Some("Plain append-only log files".into()),
                    },
                ],
                multi: false,
                recommended: Some(0),
            }],
        },
    })));

    // Narrow frame: table must fit within 44 columns with no ellipsis and BOLD focused row.
    sim.inject_event(Event::Resize {
        width: 44,
        height: 18,
    });
    let narrow_buf = sim.capture_frame(44, 18);
    let narrow_lines = buffer_rows(narrow_buf, 44, 18);
    let narrow_text = narrow_lines.join("\n");
    assert!(
        narrow_text.contains('┌') && narrow_text.contains('┬'),
        "missing box table border:\n{narrow_text}"
    );
    assert!(
        !narrow_text.contains('…'),
        "must not truncate ask option cells:\n{narrow_text}"
    );
    let focused_y = narrow_lines
        .iter()
        .position(|line| line.contains("> 1"))
        .expect("focused row '> 1' not found");
    let has_bold = (0..44).any(|x| {
        narrow_buf
            .get(x, u16::try_from(focused_y).unwrap())
            .is_some_and(|cell| cell.attrs.flags().contains(ftui::StyleFlags::BOLD.into()))
    });
    assert!(
        has_bold,
        "focused ask row must be bold, not dim muted:\n{narrow_text}"
    );
    let narrow_border_width = narrow_lines
        .iter()
        .find(|l| l.contains('┌'))
        .map(|l| l.trim().chars().count())
        .unwrap_or(0);
    assert!(narrow_border_width <= 44, "narrow border overflow: {narrow_border_width}");

    // Resize wider: table must refit to use the wider width.
    sim.inject_event(Event::Resize {
        width: 100,
        height: 18,
    });
    let wide_buf = sim.capture_frame(100, 18);
    let wide_lines = buffer_rows(wide_buf, 100, 18);
    let wide_border_width = wide_lines
        .iter()
        .find(|l| l.contains('┌'))
        .map(|l| l.trim().chars().count())
        .unwrap_or(0);
    assert!(
        wide_border_width > narrow_border_width,
        "wide table ({wide_border_width}) must expand beyond narrow ({narrow_border_width})"
    );

    // Move Down to option 2 and confirm: reply selects JSONL and card freezes without '>' cursor.
    sim.inject_event(Event::Key(KeyEvent::new(KeyCode::Down)));
    sim.inject_event(Event::Key(KeyEvent::new(KeyCode::Enter)));
    let reply = reply_rx.try_recv().expect("ask reply");
    assert_eq!(reply.response.answers[0].selected, vec!["JSONL"]);

    let after_buf = sim.capture_frame(100, 18);
    let after_text = buffer_rows(after_buf, 100, 18).join("\n");
    assert!(
        !after_text.contains("> 1") && !after_text.contains("> 2"),
        "settled ask card must freeze without '>' cursor:\n{after_text}"
    );
    assert!(after_text.contains("SQLite (recommended)"));
}
