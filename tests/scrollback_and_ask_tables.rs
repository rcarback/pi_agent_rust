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

#[cfg(feature = "ftui")]
#[test]
fn inline_flushes_finalized_entries_once_and_keeps_idle_viewport_compact() {
    use ftui::{Event, runtime::ProgramSimulator};
    use pi::interactive::PiMsg;
    use pi::interactive_ftui::{PiFtuiModel, PiFtuiMsg};
    use std::sync::mpsc;

    let (_agent_tx, agent_rx) = mpsc::channel();
    let model = PiFtuiModel::new(agent_rx)
        .with_alt_screen(false)
        .with_scrollback_streaming(true)
        .with_plain_scrollback(true);
    let mut sim = ProgramSimulator::new(model);
    sim.init();
    sim.inject_event(Event::Resize {
        width: 80,
        height: 24,
    });
    sim.send(PiFtuiMsg::Agent(PiMsg::System(
        "Hello from scrollback".to_string(),
    )));
    sim.send(PiFtuiMsg::Agent(PiMsg::TextDelta(
        "Assistant reply line".to_string(),
    )));
    sim.send(PiFtuiMsg::Agent(PiMsg::AgentDone {
        usage: None,
        stop_reason: pi::model::StopReason::Stop,
        error_message: None,
    }));

    let logs_joined = sim.logs().join("\n");
    assert!(
        logs_joined.contains("Hello from scrollback"),
        "system note must flush to scrollback; logs:\n{logs_joined}"
    );
    assert!(
        logs_joined.contains("Assistant reply line"),
        "finalized assistant reply must flush to scrollback; logs:\n{logs_joined}"
    );
    let count_after_first = sim.logs().len();

    // Capturing frames while idle must not duplicate committed history and must
    // keep the live inline region compact (<= 4 occupied rows).
    let buf = sim.capture_frame(80, 18);
    let rows = buffer_rows(buf, 80, 18);
    let live_text = rows.join("\n");
    assert!(
        !live_text.contains("Assistant reply line"),
        "flushed reply must not duplicate inside live bottom region:\n{live_text}"
    );
    let used_rows = rows.iter().filter(|r| !r.trim().is_empty()).count();
    assert!(
        used_rows <= 4,
        "idle inline frame must stay compact (<= 4 rows, got {used_rows}):\n{live_text}"
    );
    sim.inject_event(Event::Tick);
    assert_eq!(
        sim.logs().len(),
        count_after_first,
        "already-flushed entries must never re-emit"
    );
}

#[cfg(feature = "ftui")]
#[test]
fn inline_preserves_chronological_order_across_pending_tool_and_active_ask() {
    use ftui::{Event, KeyCode, KeyEvent, runtime::ProgramSimulator};
    use pi::ask::{AskRequest, AskUiRequest};
    use pi::interactive::PiMsg;
    use pi::interactive_ftui::{AskUiReply, PiFtuiModel, PiFtuiMsg};
    use std::sync::mpsc;

    let (_agent_tx, agent_rx) = mpsc::channel();
    let (reply_tx, _reply_rx) = mpsc::channel::<AskUiReply>();
    let model = PiFtuiModel::new(agent_rx)
        .with_alt_screen(false)
        .with_scrollback_streaming(true)
        .with_plain_scrollback(true)
        .with_ask_reply_channel(reply_tx);
    let mut sim = ProgramSimulator::new(model);
    sim.init();
    sim.inject_event(Event::Resize {
        width: 80,
        height: 24,
    });

    // Pending tool card blocks later finalized entries from flushing out of order.
    sim.send(PiFtuiMsg::Agent(PiMsg::ToolStart {
        name: "bash".to_string(),
        tool_id: "t1".to_string(),
    }));
    sim.send(PiFtuiMsg::Agent(PiMsg::System(
        "After pending tool".to_string(),
    )));
    assert!(
        sim.logs().is_empty(),
        "pending tool must hold back later entries; got: {:?}",
        sim.logs()
    );

    sim.send(PiFtuiMsg::Agent(PiMsg::ToolEnd {
        name: "bash".to_string(),
        tool_id: "t1".to_string(),
        is_error: false,
        output: Some("ok output".to_string()),
    }));
    let joined = sim.logs().join("\n");
    let tool_pos = joined.find("bash").expect("bash card flushed");
    let note_pos = joined
        .find("After pending tool")
        .expect("later note flushed");
    assert!(
        tool_pos < note_pos,
        "chronological order broken:\n{joined}"
    );

    // Active ask card stays in live region during navigation, then flushes frozen on Enter.
    let logs_before_ask = sim.logs().len();
    sim.send(PiFtuiMsg::Agent(PiMsg::AskUiRequest(AskUiRequest {
        id: "ask-inline".to_string(),
        request: AskRequest {
            questions: vec![AskQuestion {
                id: Some("q1".into()),
                header: Some("confirm".into()),
                question: "Proceed?".into(),
                options: vec![
                    AskOption {
                        label: "Yes".into(),
                        description: Some("Continue now".into()),
                    },
                    AskOption {
                        label: "No".into(),
                        description: Some("Abort".into()),
                    },
                ],
                multi: false,
                recommended: Some(0),
            }],
        },
    })));
    sim.inject_event(Event::Key(KeyEvent::new(KeyCode::Down)));
    assert_eq!(
        sim.logs().len(),
        logs_before_ask,
        "active ask card must not flush while interactive"
    );
    let live = buffer_rows(sim.capture_frame(80, 18), 80, 18).join("\n");
    assert!(
        live.contains("> 2") && live.contains("No"),
        "active ask card must stay interactive in live area:\n{live}"
    );

    sim.inject_event(Event::Key(KeyEvent::new(KeyCode::Enter)));
    let ask_logs = sim.logs()[logs_before_ask..].join("\n");
    assert!(
        ask_logs.contains("Proceed?") && ask_logs.contains("→ No"),
        "settled ask card and answer echo must flush to scrollback:\n{ask_logs}"
    );
    assert!(
        !ask_logs.contains("> 2"),
        "flushed ask card must be frozen without '>' cursor:\n{ask_logs}"
    );
}

#[cfg(feature = "ftui")]
#[test]
fn inline_groups_consecutive_read_cards_during_turn_and_flushes_on_turn_end() {
    use ftui::{Event, runtime::ProgramSimulator};
    use pi::interactive::PiMsg;
    use pi::interactive_ftui::{PiFtuiModel, PiFtuiMsg};
    use std::sync::mpsc;

    let (_agent_tx, agent_rx) = mpsc::channel();
    let model = PiFtuiModel::new(agent_rx)
        .with_alt_screen(false)
        .with_scrollback_streaming(true)
        .with_plain_scrollback(true);
    let mut sim = ProgramSimulator::new(model);
    sim.init();
    sim.inject_event(Event::Resize {
        width: 80,
        height: 24,
    });
    sim.send(PiFtuiMsg::Agent(PiMsg::AgentStart));
    for i in 1..=3 {
        let id = format!("r{i}");
        sim.send(PiFtuiMsg::Agent(PiMsg::ToolStart {
            name: "read".to_string(),
            tool_id: id.clone(),
        }));
        sim.send(PiFtuiMsg::Agent(PiMsg::ToolEnd {
            name: "read".to_string(),
            tool_id: id,
            is_error: false,
            output: Some(String::new()),
        }));
    }
    assert!(
        sim.logs().is_empty(),
        "trailing read group should stay held during active turn; got: {:?}",
        sim.logs()
    );
    sim.send(PiFtuiMsg::Agent(PiMsg::AgentDone {
        usage: None,
        stop_reason: pi::model::StopReason::Stop,
        error_message: None,
    }));
    let joined = sim.logs().join("\n");
    assert!(
        joined.contains("read ×3"),
        "grouped read card must flush as read ×3 on turn end:\n{joined}"
    );
}

#[cfg(feature = "ftui")]
#[test]
fn inline_plain_scrollback_emits_no_ansi_and_sgr_resets_per_line() {
    use ftui::{Event, runtime::ProgramSimulator};
    use pi::interactive::PiMsg;
    use pi::interactive_ftui::{PiFtuiModel, PiFtuiMsg};
    use std::sync::mpsc;

    let run = |plain: bool| {
        let (_tx, rx) = mpsc::channel();
        let model = PiFtuiModel::new(rx)
            .with_alt_screen(false)
            .with_scrollback_streaming(true)
            .with_plain_scrollback(plain);
        let mut sim = ProgramSimulator::new(model);
        sim.init();
        sim.inject_event(Event::Resize {
            width: 80,
            height: 24,
        });
        sim.send(PiFtuiMsg::Agent(PiMsg::System(
            "styled \x1b[31mattack\x1b[0m line".to_string(),
        )));
        sim.logs().to_vec()
    };

    let plain_logs = run(true);
    assert!(!plain_logs.is_empty());
    assert!(
        plain_logs.iter().all(|l| !l.contains('\x1b')),
        "plain scrollback must emit zero ESC bytes: {plain_logs:?}"
    );

    let sgr_logs = run(false);
    assert!(!sgr_logs.is_empty());
    assert!(
        sgr_logs
            .iter()
            .any(|l| l.contains("\x1b[") && l.contains("\x1b[0m")),
        "SGR scrollback must emit minimal SGR with reset: {sgr_logs:?}"
    );
}

#[cfg(feature = "ftui")]
#[test]
fn inline_resumed_history_flushes_once_and_clear_resets_watermark_safely() {
    use ftui::{Event, KeyCode, KeyEvent, runtime::ProgramSimulator};
    use pi::interactive::{ConversationMessage, MessageRole, PiMsg};
    use pi::interactive_ftui::{PiFtuiModel, PiFtuiMsg};
    use std::sync::mpsc;

    let (_tx, rx) = mpsc::channel();
    let model = PiFtuiModel::new(rx)
        .with_alt_screen(false)
        .with_scrollback_streaming(true)
        .with_plain_scrollback(true);
    let mut sim = ProgramSimulator::new(model);
    sim.init();
    sim.inject_event(Event::Resize {
        width: 80,
        height: 24,
    });
    sim.send(PiFtuiMsg::Agent(PiMsg::ConversationReset {
        session_id: "resumed-1".to_string(),
        messages: vec![ConversationMessage {
            role: MessageRole::User,
            content: "Resumed user prompt".to_string(),
            thinking: None,
            collapsed: false,
        }],
        usage: pi::model::Usage::default(),
        status: None,
    }));
    assert!(
        sim.logs().join("\n").contains("Resumed user prompt"),
        "resumed history must flush to scrollback"
    );

    // Run `/clear` via editor input: must reset watermark without panic and emit divider.
    for ch in "/clear".chars() {
        sim.inject_event(Event::Key(KeyEvent::new(KeyCode::Char(ch))));
    }
    sim.inject_event(Event::Key(KeyEvent::new(KeyCode::Enter)));
    let _ = sim.capture_frame(80, 18);
    let logs = sim.logs().join("\n");
    assert!(
        logs.contains("new session") && logs.contains("Conversation cleared"),
        "clear must emit divider and cleared note:\n{logs}"
    );
}

#[cfg(feature = "ftui")]
#[test]
fn inline_short_terminal_clamps_height_fullscreen_emits_no_logs_and_env_helpers() {
    use ftui::{Event, runtime::ProgramSimulator};
    use pi::interactive::PiMsg;
    use pi::interactive_ftui::{
        PiFtuiModel, PiFtuiMsg, compute_inline_max_height, should_disable_kitty_keyboard,
        should_use_plain_scrollback,
    };
    use std::sync::mpsc;

    assert_eq!(compute_inline_max_height(6), 4);
    assert_eq!(compute_inline_max_height(24), 18);
    assert_eq!(compute_inline_max_height(12), 8);

    assert!(should_disable_kitty_keyboard(true, Some("xterm-256color")));
    assert!(should_disable_kitty_keyboard(false, Some("dumb")));
    assert!(!should_disable_kitty_keyboard(false, Some("xterm-256color")));

    assert!(should_use_plain_scrollback(Some("1"), Some("xterm-256color")));
    assert!(!should_use_plain_scrollback(Some(""), Some("xterm-256color")));
    assert!(should_use_plain_scrollback(None, Some("dumb")));
    assert!(!should_use_plain_scrollback(None, Some("xterm-256color")));

    // Short 80x6 inline render must not panic.
    let (_tx, rx) = mpsc::channel();
    let inline_model = PiFtuiModel::new(rx)
        .with_alt_screen(false)
        .with_scrollback_streaming(true);
    let mut inline_sim = ProgramSimulator::new(inline_model);
    inline_sim.init();
    inline_sim.inject_event(Event::Resize {
        width: 80,
        height: 6,
    });
    let _ = inline_sim.capture_frame(80, 6);

    // Fullscreen mode must emit zero scrollback logs.
    let (_tx2, rx2) = mpsc::channel();
    let full_model = PiFtuiModel::new(rx2)
        .with_alt_screen(true)
        .with_scrollback_streaming(false);
    let mut full_sim = ProgramSimulator::new(full_model);
    full_sim.init();
    full_sim.send(PiFtuiMsg::Agent(PiMsg::System("Stay in alt screen".into())));
    assert!(full_sim.logs().is_empty());
}
