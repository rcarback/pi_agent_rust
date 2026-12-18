use std::path::PathBuf;
use std::sync::Arc;

use asupersync::sync::Mutex;
use pi::agent::{
    Agent, AgentConfig, AgentSession, MAX_TOOL_ITERATIONS_DEFAULT, MAX_TOOL_ITERATIONS_UNLIMITED,
    MaxToolIterationsPolicy, REPEATED_TOOL_CALL_BREAK_THRESHOLD,
    REPEATED_TOOL_CALL_CALL_SIMILARITY_HIGH, REPEATED_TOOL_CALL_CALL_SIMILARITY_PAIRED,
    REPEATED_TOOL_CALL_FUZZY_BREAK_THRESHOLD, REPEATED_TOOL_CALL_FUZZY_WARN_THRESHOLD,
    REPEATED_TOOL_CALL_RESULT_SIMILARITY_PAIRED, REPEATED_TOOL_CALL_WARN_THRESHOLD,
    RepeatedToolCallAction, RepeatedToolCallDetector, clamp_max_tool_iterations,
    resolve_max_tool_iterations, should_warn_at_iteration_threshold,
};
use pi::auth::AuthStorage;
use pi::autocomplete::{
    AutocompleteCatalog, AutocompleteItemKind, AutocompleteProvider, NamedEntry,
};
use pi::compaction::ResolvedCompactionSettings;
use pi::config::Config;
use pi::models::{CompatConfig, ModelRegistry};
use pi::package_manager::PackageManager;
use pi::providers;
use pi::resources::{LoadSkillsOptions, ResourceCliOptions, ResourceLoader, load_skills};
use pi::session::Session;
use pi::tools::ToolRegistry;

#[test]
fn unlimited_and_unclamped_max_tool_iterations() {
    assert_eq!(
        resolve_max_tool_iterations(Some("0")),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );
    assert_eq!(
        resolve_max_tool_iterations(Some("unlimited")),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );
    assert_eq!(
        resolve_max_tool_iterations(Some("off")),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );
    assert_eq!(
        resolve_max_tool_iterations(Some("none")),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );
    assert_eq!(resolve_max_tool_iterations(Some("5000")), 5000);
    assert_eq!(
        resolve_max_tool_iterations(Some("bad")),
        MAX_TOOL_ITERATIONS_DEFAULT
    );

    assert_eq!(
        clamp_max_tool_iterations(Some(0)),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );
    assert_eq!(clamp_max_tool_iterations(Some(2500)), 2500);
    assert_eq!(clamp_max_tool_iterations(None), MAX_TOOL_ITERATIONS_DEFAULT);

    assert!(!should_warn_at_iteration_threshold(
        1_000_000,
        MAX_TOOL_ITERATIONS_UNLIMITED
    ));
    assert!(!should_warn_at_iteration_threshold(
        usize::MAX / 5,
        MAX_TOOL_ITERATIONS_UNLIMITED
    ));
    assert!(should_warn_at_iteration_threshold(40, 50));
}

#[test]
fn config_parses_and_merges_max_tool_iterations() {
    let base: Config =
        serde_json::from_str(r#"{"maxToolIterations": 0}"#).expect("parse maxToolIterations");
    assert_eq!(base.max_tool_iterations, Some(0));

    let overlay: Config =
        serde_json::from_str(r#"{"max_tool_iterations": 250}"#).expect("parse snake_case");
    let merged = Config::merge(base, overlay);
    assert_eq!(merged.max_tool_iterations, Some(250));
}

#[test]
fn bare_skill_expansion_and_autocomplete() {
    let temp = tempfile::tempdir().expect("tempdir");
    let skill_dir = temp.path().join("writing-plans");
    std::fs::create_dir_all(&skill_dir).expect("mkdir skill");
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: writing-plans\ndescription: Write implementation plans\n---\nPlan carefully.\n",
    )
    .expect("write skill");

    let loaded = load_skills(LoadSkillsOptions {
        cwd: temp.path().to_path_buf(),
        agent_dir: temp.path().join("agent"),
        home_dir: None,
        skill_paths: vec![temp.path().to_path_buf()],
        include_defaults: false,
    });
    assert_eq!(loaded.skills.len(), 1);
    assert_eq!(loaded.skills[0].name, "writing-plans");

    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("build runtime");
    let manager = PackageManager::new(temp.path().to_path_buf());
    let cli = ResourceCliOptions {
        no_skills: false,
        no_prompt_templates: true,
        no_extensions: true,
        no_themes: true,
        skill_paths: vec![temp.path().display().to_string()],
        prompt_paths: Vec::new(),
        extension_paths: Vec::new(),
        theme_paths: Vec::new(),
    };
    let loader = runtime
        .block_on(ResourceLoader::load(
            &manager,
            temp.path(),
            &Config::default(),
            &cli,
        ))
        .expect("load resources");

    let expanded_bare = loader.expand_input("/writing-plans build feature");
    assert!(
        expanded_bare.contains("<skill name=\"writing-plans\""),
        "expected bare skill expansion, got: {expanded_bare}"
    );
    assert!(expanded_bare.contains("Plan carefully."));
    assert!(expanded_bare.contains("build feature"));

    let expanded_prefixed = loader.expand_input("/skill:writing-plans build feature");
    assert_eq!(expanded_bare, expanded_prefixed);

    let catalog = AutocompleteCatalog {
        prompt_templates: Vec::new(),
        skills: vec![NamedEntry {
            name: "writing-plans".to_string(),
            description: Some("Write implementation plans".to_string()),
        }],
        extension_commands: Vec::new(),
        enable_skill_commands: true,
    };
    let mut provider = AutocompleteProvider::new(PathBuf::from("."), catalog);
    let bare_resp = provider.suggest("/wri", 4);
    assert!(
        bare_resp
            .items
            .iter()
            .any(|item| item.insert == "/writing-plans" && item.kind == AutocompleteItemKind::Skill),
        "expected /writing-plans in autocomplete, got: {:?}",
        bare_resp.items
    );
    let prefixed_resp = provider.suggest("/skill:wri", 10);
    assert!(
        prefixed_resp.items.iter().any(|item| {
            item.insert == "/skill:writing-plans" && item.kind == AutocompleteItemKind::Skill
        }),
        "expected /skill:writing-plans in autocomplete, got: {:?}",
        prefixed_resp.items
    );
}

#[test]
fn models_json_per_provider_and_per_model_max_tool_iterations() {
    let temp = tempfile::tempdir().expect("tempdir");
    let models_path = temp.path().join("models.json");
    std::fs::write(
        &models_path,
        r#"{
  "providers": {
    "qwen4-local": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "authHeader": false,
      "maxToolIterations": 0,
      "models": [
        { "id": "qwen4-35b-a3b" },
        { "id": "qwen4-bounded", "maxToolIterations": 250 }
      ]
    },
    "anthropic": {
      "maxToolIterations": 120,
      "modelOverrides": {
        "claude-opus-4-6": {
          "maxToolIterations": 300
        }
      }
    }
  }
}"#,
    )
    .expect("write models.json");

    let auth = AuthStorage::load(temp.path().join("auth.json")).expect("load auth");
    let registry = ModelRegistry::load(&auth, Some(models_path));
    assert!(
        registry.error().is_none(),
        "unexpected registry error: {:?}",
        registry.error()
    );

    let qwen_inherited = registry
        .find("qwen4-local", "qwen4-35b-a3b")
        .expect("qwen4-35b-a3b present");
    assert_eq!(qwen_inherited.max_tool_iterations(), Some(0));

    let qwen_overridden = registry
        .find("qwen4-local", "qwen4-bounded")
        .expect("qwen4-bounded present");
    assert_eq!(qwen_overridden.max_tool_iterations(), Some(250));

    let anthropic_opus = registry
        .find("anthropic", "claude-opus-4-6")
        .expect("anthropic/claude-opus-4-6 present");
    assert_eq!(anthropic_opus.max_tool_iterations(), Some(300));

    let other_anthropic = registry
        .models()
        .iter()
        .find(|entry| entry.model.provider == "anthropic" && entry.model.id != "claude-opus-4-6")
        .expect("another built-in anthropic model");
    assert_eq!(other_anthropic.max_tool_iterations(), Some(120));
}

#[test]
fn settings_json_per_model_and_per_provider_merge_and_precedence() {
    let base: Config = serde_json::from_str(
        r#"{
  "maxToolIterations": 90,
  "maxToolIterationsByProvider": {
    "qwen4-local": 0,
    "anthropic": 120
  },
  "maxToolIterationsByModel": {
    "anthropic/claude-opus-4-6": 300,
    "shared-model": 180
  }
}"#,
    )
    .expect("parse base config");
    let overlay: Config = serde_json::from_str(
        r#"{
  "maxToolIterationsByProvider": {
    "openai": 75
  },
  "maxToolIterationsByModel": {
    "anthropic/claude-opus-4-6": 400
  }
}"#,
    )
    .expect("parse overlay config");

    let merged = Config::merge(base, overlay);
    let policy = MaxToolIterationsPolicy::from_overrides_and_config(None, None, &merged);

    // 1. settings.json provider/model overrides everything below CLI/env.
    assert_eq!(
        policy.resolve("anthropic", "claude-opus-4-6", Some(25)),
        400
    );
    // Case-insensitive provider/model lookup.
    assert_eq!(
        policy.resolve("ANTHROPIC", "CLAUDE-OPUS-4-6", Some(25)),
        400
    );
    // Provider-qualified key does NOT match a different provider.
    assert_eq!(policy.resolve("openrouter", "claude-opus-4-6", None), 90);
    // Bare model key matches any provider when no provider/model key matches.
    assert_eq!(policy.resolve("openai", "shared-model", Some(25)), 180);
    // 2. settings.json per-provider overrides models.json and global.
    assert_eq!(
        policy.resolve("qwen4-local", "qwen4-35b-a3b", Some(25)),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );
    assert_eq!(policy.resolve("openai", "gpt-5", Some(25)), 75);
    assert_eq!(
        policy.resolve("anthropic", "claude-sonnet-4-5", Some(25)),
        120
    );
    // 3. models.json per-model / per-provider overrides global.
    assert_eq!(
        policy.resolve("custom", "model-a", Some(0)),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );
    assert_eq!(policy.resolve("custom", "model-a", Some(60)), 60);
    // 4. Global maxToolIterations applies when nothing more specific matches.
    assert_eq!(policy.resolve("custom", "model-b", None), 90);

    // 5. Built-in default applies when global is unset.
    let empty_policy =
        MaxToolIterationsPolicy::from_overrides_and_config(None, None, &Config::default());
    assert_eq!(
        empty_policy.resolve("custom", "model-b", None),
        MAX_TOOL_ITERATIONS_DEFAULT
    );

    // 6. Env override beats settings.json and models.json.
    let env_policy =
        MaxToolIterationsPolicy::from_overrides_and_config(None, Some("unlimited"), &merged);
    assert_eq!(
        env_policy.resolve("anthropic", "claude-opus-4-6", Some(10)),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );

    // 7. CLI override beats env, settings.json, and models.json.
    let cli_policy =
        MaxToolIterationsPolicy::from_overrides_and_config(Some(15), Some("999"), &merged);
    assert_eq!(
        cli_policy.resolve("qwen4-local", "qwen4-35b-a3b", Some(0)),
        15
    );
}

#[test]
fn agent_session_updates_max_tool_iterations_on_model_switch() {
    let temp = tempfile::tempdir().expect("tempdir");
    let models_path = temp.path().join("models.json");
    std::fs::write(
        &models_path,
        r#"{
  "providers": {
    "qwen4-local": {
      "baseUrl": "http://127.0.0.1:8000/v1",
      "api": "openai-completions",
      "authHeader": false,
      "maxToolIterations": 0,
      "models": [
        { "id": "qwen4-35b-a3b" }
      ]
    },
    "local-capped": {
      "baseUrl": "http://127.0.0.1:8001/v1",
      "api": "openai-completions",
      "authHeader": false,
      "models": [
        { "id": "small-model", "maxToolIterations": 75 }
      ]
    },
    "local-default": {
      "baseUrl": "http://127.0.0.1:8002/v1",
      "api": "openai-completions",
      "authHeader": false,
      "models": [
        { "id": "plain-model" }
      ]
    }
  }
}"#,
    )
    .expect("write models.json");

    let auth = AuthStorage::load(temp.path().join("auth.json")).expect("load auth");
    let registry = ModelRegistry::load(&auth, Some(models_path));
    let initial_entry = registry
        .find("qwen4-local", "qwen4-35b-a3b")
        .expect("initial entry");
    let provider =
        providers::create_provider_with_auth(&initial_entry, None, Some(&auth)).expect("provider");

    let config: Config = serde_json::from_str(
        r#"{
  "maxToolIterations": 120,
  "maxToolIterationsByModel": {
    "local-default/plain-model": 40
  }
}"#,
    )
    .expect("parse config");
    let policy = MaxToolIterationsPolicy::from_overrides_and_config(None, None, &config);

    let agent = Agent::new(
        provider,
        ToolRegistry::new(&[], temp.path(), None),
        AgentConfig::default(),
    );
    let session = Arc::new(Mutex::new(Session::in_memory()));
    let mut agent_session =
        AgentSession::new(agent, session, false, ResolvedCompactionSettings::default())
            .with_auth_storage(auth.clone())
            .with_model_registry(registry.clone())
            .with_max_tool_iterations_policy(policy);

    assert_eq!(
        agent_session.agent.max_tool_iterations(),
        MAX_TOOL_ITERATIONS_UNLIMITED
    );

    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("build runtime");
    runtime.block_on(async {
        agent_session
            .set_provider_model("local-capped", "small-model")
            .await
            .expect("switch to local-capped/small-model");
        assert_eq!(agent_session.agent.max_tool_iterations(), 75);

        agent_session
            .set_provider_model("local-default", "plain-model")
            .await
            .expect("switch to local-default/plain-model");
        assert_eq!(agent_session.agent.max_tool_iterations(), 40);

        agent_session
            .set_provider_model("qwen4-local", "qwen4-35b-a3b")
            .await
            .expect("switch back to qwen4-local/qwen4-35b-a3b");
        assert_eq!(
            agent_session.agent.max_tool_iterations(),
            MAX_TOOL_ITERATIONS_UNLIMITED
        );

        // Explicit CLI override stays pinned across model switches.
        let pinned_policy =
            MaxToolIterationsPolicy::from_overrides_and_config(Some(15), None, &config);
        agent_session.set_max_tool_iterations_policy(pinned_policy);
        assert_eq!(agent_session.agent.max_tool_iterations(), 15);

        agent_session
            .set_provider_model("local-capped", "small-model")
            .await
            .expect("switch under CLI override");
        assert_eq!(agent_session.agent.max_tool_iterations(), 15);
    });
}

#[test]
fn repeated_tool_call_detector_warns_then_breaks_and_resets_on_change() {
    use pi::model::{ContentBlock, TextContent, ToolCall, ToolResultMessage};
    use serde_json::json;

    let make_call = |id: &str, args: serde_json::Value| ToolCall {
        id: id.to_string(),
        name: "bash".to_string(),
        arguments: args,
        thought_signature: None,
    };
    let make_result = |id: &str, text: &str| {
        Arc::new(ToolResultMessage {
            tool_call_id: id.to_string(),
            tool_name: "bash".to_string(),
            content: vec![ContentBlock::Text(TextContent::new(text))],
            details: None,
            is_error: false,
            timestamp: 0,
        })
    };

    let mut detector = RepeatedToolCallDetector::default();
    let args_a = json!({"command": "echo hi", "timeout": 10});
    // Same JSON object with reversed key insertion order must hash identically.
    let args_b: serde_json::Value =
        serde_json::from_str(r#"{"timeout": 10, "command": "echo hi"}"#).expect("parse json");

    assert_eq!(
        detector.observe(
            &[make_call("c1", args_a.clone())],
            &[make_result("c1", "hi")]
        ),
        RepeatedToolCallAction::Continue
    );
    assert_eq!(
        detector.observe(
            &[make_call("c2", args_b.clone())],
            &[make_result("c2", "hi")]
        ),
        RepeatedToolCallAction::Continue
    );
    assert_eq!(
        detector.observe(
            &[make_call("c3", args_a.clone())],
            &[make_result("c3", "hi")]
        ),
        RepeatedToolCallAction::Warn {
            repeats: REPEATED_TOOL_CALL_WARN_THRESHOLD
        }
    );
    assert_eq!(
        detector.observe(&[make_call("c4", args_b)], &[make_result("c4", "hi")]),
        RepeatedToolCallAction::Break {
            repeats: REPEATED_TOOL_CALL_BREAK_THRESHOLD
        }
    );

    // Different tool output resets the streak cleanly.
    assert_eq!(
        detector.observe(
            &[make_call("c5", args_a.clone())],
            &[make_result("c5", "changed")]
        ),
        RepeatedToolCallAction::Continue
    );
    // Empty calls reset the streak cleanly.
    assert_eq!(detector.observe(&[], &[]), RepeatedToolCallAction::Continue);
    assert_eq!(
        detector.observe(&[make_call("c6", args_a)], &[make_result("c6", "changed")]),
        RepeatedToolCallAction::Continue
    );
}

fn make_bash_call(command: String) -> pi::model::ToolCall {
    pi::model::ToolCall {
        id: "call-bash".to_string(),
        name: "bash".to_string(),
        arguments: serde_json::json!({ "command": command }),
        thought_signature: None,
    }
}

fn make_read_call(path: &str, offset: usize, limit: usize) -> pi::model::ToolCall {
    pi::model::ToolCall {
        id: "call-read".to_string(),
        name: "read".to_string(),
        arguments: serde_json::json!({
            "path": path,
            "offset": offset,
            "limit": limit,
        }),
        thought_signature: None,
    }
}

fn make_tool_result(tool_name: &str, text: String) -> Arc<pi::model::ToolResultMessage> {
    Arc::new(pi::model::ToolResultMessage {
        tool_call_id: format!("call-{tool_name}"),
        tool_name: tool_name.to_string(),
        content: vec![pi::model::ContentBlock::Text(pi::model::TextContent::new(
            text,
        ))],
        details: None,
        is_error: false,
        timestamp: 0,
    })
}

#[test]
fn repeated_tool_call_detector_catches_mutated_echo_suffix_loops() {
    let mut detector = RepeatedToolCallDetector::default();
    let base = "cd /repo && git show b60e33f:src/challengeV2/libraries/EdgeChallengeManagerLib.sol | grep -n nextEdgeLevel ; echo ";
    let tags = [
        "FINAL-CHECK",
        "END-OF-CHECKS",
        "COMPLETE",
        "TRULY-END",
        "STOP-HERE",
        "NO-MORE",
    ];
    let mut actions = Vec::new();
    for tag in tags {
        let call = make_bash_call(format!("{base}{tag}"));
        let res = make_tool_result("bash", format!("188: nextEdgeLevel\n{tag}"));
        actions.push(detector.observe(&[call], &[res]));
    }
    assert_eq!(actions[0], RepeatedToolCallAction::Continue);
    assert_eq!(actions[1], RepeatedToolCallAction::Continue);
    assert_eq!(actions[2], RepeatedToolCallAction::Continue);
    assert_eq!(
        actions[3],
        RepeatedToolCallAction::Warn {
            repeats: REPEATED_TOOL_CALL_FUZZY_WARN_THRESHOLD
        }
    );
    assert_eq!(actions[4], RepeatedToolCallAction::Continue);
    assert_eq!(
        actions[5],
        RepeatedToolCallAction::Break {
            repeats: REPEATED_TOOL_CALL_FUZZY_BREAK_THRESHOLD
        }
    );
    assert!((REPEATED_TOOL_CALL_CALL_SIMILARITY_HIGH - 0.80).abs() < f64::EPSILON);
    assert!((REPEATED_TOOL_CALL_CALL_SIMILARITY_PAIRED - 0.72).abs() < f64::EPSILON);
    assert!((REPEATED_TOOL_CALL_RESULT_SIMILARITY_PAIRED - 0.65).abs() < f64::EPSILON);
}

#[test]
fn repeated_tool_call_detector_allows_distinct_read_ranges_and_handles_utf8() {
    let mut detector = RepeatedToolCallDetector::default();
    for i in 0..8 {
        let call = make_read_call(
            "src/challengeV2/EdgeChallengeManagerLib.sol",
            i * 100 + 1,
            100,
        );
        let res = make_tool_result(
            "read",
            format!("line {i} unique body content αβγ🚀 {}", i * 997),
        );
        assert_eq!(
            detector.observe(&[call], &[res]),
            RepeatedToolCallAction::Continue
        );
    }
    // Empty output with multi-byte UTF-8 command does not panic.
    let call = make_bash_call("echo 日本語テスト".to_string());
    let res = make_tool_result("bash", String::new());
    assert_eq!(
        detector.observe(&[call], &[res]),
        RepeatedToolCallAction::Continue
    );
}

#[test]
fn repeated_tool_call_detector_tracks_mixed_exact_and_fuzzy_repeats() {
    let mut detector = RepeatedToolCallDetector::default();
    let base = "git show b60e33f:src/challengeV2/libraries/EdgeChallengeManagerLib.sol | grep -n nextEdgeLevel";
    let cmds = [
        format!("{base} ; echo A"),
        format!("{base} ; echo A"),
        format!("{base} ; echo B"),
        format!("{base} ; echo C"),
        format!("{base} ; echo D"),
        format!("{base} ; echo E"),
    ];
    let mut actions = Vec::new();
    let mut saw_warn = false;
    let mut saw_break = false;
    for cmd in cmds {
        let call = make_bash_call(cmd);
        let res = make_tool_result("bash", "188: nextEdgeLevel".to_string());
        let action = detector.observe(&[call], &[res]);
        match action {
            RepeatedToolCallAction::Warn { .. } => saw_warn = true,
            RepeatedToolCallAction::Break { .. } => saw_break = true,
            RepeatedToolCallAction::Continue => {}
        }
        actions.push(action);
    }
    assert!(saw_warn && saw_break);
    assert_eq!(actions[3], RepeatedToolCallAction::Warn { repeats: 4 });
    assert_eq!(actions[5], RepeatedToolCallAction::Break { repeats: 6 });

    // Both reset() and empty calls reset the fuzzy streak as well.
    detector.reset();
    for tag in ["F", "G", "H"] {
        let call = make_bash_call(format!("{base} ; echo {tag}"));
        let res = make_tool_result("bash", "188: nextEdgeLevel".to_string());
        assert_eq!(
            detector.observe(&[call], &[res]),
            RepeatedToolCallAction::Continue
        );
    }
    assert_eq!(detector.observe(&[], &[]), RepeatedToolCallAction::Continue);
    for tag in ["I", "J", "K"] {
        let call = make_bash_call(format!("{base} ; echo {tag}"));
        let res = make_tool_result("bash", "188: nextEdgeLevel".to_string());
        assert_eq!(
            detector.observe(&[call], &[res]),
            RepeatedToolCallAction::Continue
        );
    }
}

#[test]
fn llm_compaction_disables_thinking_and_bounds_bulky_tool_payloads() {
    use async_trait::async_trait;
    use futures::stream;
    use pi::compaction::{
        CompactionPrivacy, ResolvedCompactionSettings, compact, prepare_compaction,
    };
    use pi::model::{
        AssistantMessage, ContentBlock, StopReason, StreamEvent, TextContent, ThinkingContent,
        ThinkingLevel, ToolCall, Usage,
    };
    use pi::provider::{Context, Provider, StreamOptions};
    use pi::session::{EntryBase, MessageEntry, SessionEntry, SessionMessage};
    use serde_json::json;
    use std::pin::Pin;
    use std::sync::Mutex as StdMutex;

    struct CapturingProvider {
        captured_thinking: StdMutex<Option<Option<ThinkingLevel>>>,
        captured_prompt: StdMutex<Option<String>>,
    }

    #[async_trait]
    impl Provider for CapturingProvider {
        fn name(&self) -> &'static str {
            "capture"
        }
        fn api(&self) -> &'static str {
            "openai-completions"
        }
        fn model_id(&self) -> &'static str {
            "capture-model"
        }
        async fn stream(
            &self,
            context: &Context<'_>,
            options: &StreamOptions,
        ) -> pi::error::Result<
            Pin<Box<dyn futures::Stream<Item = pi::error::Result<StreamEvent>> + Send>>,
        > {
            *self.captured_thinking.lock().unwrap() = Some(options.thinking_level);
            if let Some(pi::model::Message::User(user)) = context.messages.first() {
                let text = match &user.content {
                    pi::model::UserContent::Text(t) => t.clone(),
                    pi::model::UserContent::Blocks(blocks) => blocks
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text(t) => Some(t.text.as_str()),
                            _ => None,
                        })
                        .collect::<Vec<_>>()
                        .join("\n"),
                };
                *self.captured_prompt.lock().unwrap() = Some(text);
            }
            let message = AssistantMessage {
                content: vec![ContentBlock::Text(TextContent::new(
                    "## Goal\nSummarized cleanly.",
                ))],
                stop_reason: StopReason::Stop,
                usage: Usage::default(),
                ..AssistantMessage::default()
            };
            Ok(Box::pin(stream::iter(vec![Ok(StreamEvent::Done {
                reason: StopReason::Stop,
                message,
            })])))
        }
    }

    let huge_tool_output = format!("HEAD_MARKER_{}_TAIL_MARKER", "x".repeat(12_000));
    let huge_write_arg = format!("ARG_HEAD_{}_ARG_TAIL", "y".repeat(8_000));
    let huge_thinking = format!("THINK_HEAD_{}_THINK_TAIL", "z".repeat(6_000));

    let entries = vec![
        SessionEntry::Message(MessageEntry {
            base: EntryBase::new(None, "m1".to_string()),
            message: SessionMessage::User {
                content: pi::model::UserContent::Text("Please audit the contract".to_string()),
                timestamp: Some(1),
            },
        }),
        SessionEntry::Message(MessageEntry {
            base: EntryBase::new(Some("m1".to_string()), "m2".to_string()),
            message: SessionMessage::Assistant {
                message: AssistantMessage {
                    content: vec![
                        ContentBlock::Thinking(ThinkingContent {
                            thinking: huge_thinking,
                            thinking_signature: None,
                        }),
                        ContentBlock::ToolCall(ToolCall {
                            id: "call_1".to_string(),
                            name: "write".to_string(),
                            arguments: json!({"path": "poc.sol", "content": huge_write_arg}),
                            thought_signature: None,
                        }),
                    ],
                    stop_reason: StopReason::ToolUse,
                    usage: Usage::default(),
                    ..AssistantMessage::default()
                },
            },
        }),
        SessionEntry::Message(MessageEntry {
            base: EntryBase::new(Some("m2".to_string()), "m3".to_string()),
            message: SessionMessage::ToolResult {
                tool_call_id: "call_1".to_string(),
                tool_name: "bash".to_string(),
                content: vec![ContentBlock::Text(TextContent::new(huge_tool_output))],
                details: None,
                is_error: false,
                timestamp: Some(3),
            },
        }),
        SessionEntry::Message(MessageEntry {
            base: EntryBase::new(Some("m3".to_string()), "m4".to_string()),
            message: SessionMessage::User {
                content: pi::model::UserContent::Text("Keep this recent turn".to_string()),
                timestamp: Some(4),
            },
        }),
    ];

    let settings = ResolvedCompactionSettings {
        enabled: true,
        reserve_tokens: 1_024,
        keep_recent_tokens: 1,
        context_window_tokens: 4_096,
        ..ResolvedCompactionSettings::default()
    };
    let prep = prepare_compaction(&entries, settings).expect("compaction preparation");
    let provider = Arc::new(CapturingProvider {
        captured_thinking: StdMutex::new(None),
        captured_prompt: StdMutex::new(None),
    });
    let stream_options = StreamOptions {
        thinking_level: Some(ThinkingLevel::High),
        ..StreamOptions::default()
    };

    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("build runtime");
    let result = runtime
        .block_on(compact(
            prep,
            Arc::clone(&provider) as Arc<dyn Provider>,
            &stream_options,
            None,
            &CompactionPrivacy::default(),
        ))
        .expect("compact succeeds");
    assert!(result.summary.contains("Summarized cleanly."));
    assert_eq!(
        *provider.captured_thinking.lock().unwrap(),
        Some(Some(ThinkingLevel::Off))
    );
    let prompt = provider
        .captured_prompt
        .lock()
        .unwrap()
        .clone()
        .expect("captured compaction prompt");
    assert!(prompt.contains("HEAD_MARKER_"));
    assert!(prompt.contains("_TAIL_MARKER"));
    assert!(prompt.contains("ARG_HEAD_"));
    assert!(prompt.contains("_ARG_TAIL"));
    assert!(prompt.contains("THINK_HEAD_"));
    assert!(prompt.contains("_THINK_TAIL"));
    assert!(prompt.contains("chars omitted for compaction"));
    assert!(
        prompt.len() < 10_000,
        "expected compaction prompt to stay bounded, got {} bytes",
        prompt.len()
    );
}

fn load_registry_from_models_json(json: &str) -> ModelRegistry {
    let temp = tempfile::tempdir().expect("tempdir");
    let models_path = temp.path().join("models.json");
    std::fs::write(&models_path, json).expect("write models.json");

    let auth = AuthStorage::load(temp.path().join("auth.json")).expect("load auth");
    let registry = ModelRegistry::load(&auth, Some(models_path));
    assert!(
        registry.error().is_none(),
        "unexpected registry error: {:?}",
        registry.error()
    );
    registry
}

fn context_with_prior_thinking_and_tool_result(
    provider: &str,
    model: &str,
) -> pi::provider::Context<'static> {
    use pi::model::{
        AssistantMessage, ContentBlock, Message, StopReason, TextContent, ThinkingContent,
        ToolCall, ToolResultMessage, Usage, UserContent, UserMessage,
    };
    use std::borrow::Cow;

    pi::provider::Context {
        system_prompt: None,
        messages: Cow::Owned(vec![
            Message::User(UserMessage {
                content: UserContent::Text("Check directory".to_string()),
                timestamp: 0,
            }),
            Message::Assistant(Arc::new(AssistantMessage {
                content: vec![
                    ContentBlock::Thinking(ThinkingContent {
                        thinking: "step 1 thought".to_string(),
                        thinking_signature: None,
                    }),
                    ContentBlock::ToolCall(ToolCall {
                        id: "call_1".to_string(),
                        name: "bash".to_string(),
                        arguments: serde_json::json!({"command": "pwd"}),
                        thought_signature: None,
                    }),
                ],
                api: "openai-completions".to_string(),
                provider: provider.to_string(),
                model: model.to_string(),
                usage: Usage::default(),
                stop_reason: StopReason::ToolUse,
                timestamp: 1,
                ..AssistantMessage::default()
            })),
            Message::ToolResult(Arc::new(ToolResultMessage {
                tool_call_id: "call_1".to_string(),
                tool_name: "bash".to_string(),
                content: vec![ContentBlock::Text(TextContent::new("/workspace"))],
                details: None,
                is_error: false,
                timestamp: 2,
            })),
        ]),
        tools: Cow::Owned(Vec::new()),
    }
}

#[test]
fn compat_replay_reasoning_content_deserializes_and_overrides() {
    let json = r#"{
      "providers": {
        "qwen4-local": {
          "baseUrl": "http://127.0.0.1:8000/v1",
          "api": "openai-completions",
          "compat": { "replayReasoningContent": true },
          "models": [
            { "id": "qwen4-35b-a3b", "name": "Qwen4", "reasoning": true },
            { "id": "qwen4-other-compat", "name": "OtherCompat", "reasoning": true,
              "compat": { "supportsTools": true } },
            { "id": "qwen4-opt-out", "name": "OptOut", "reasoning": true,
              "compat": { "replayReasoningContent": false } }
          ]
        }
      }
    }"#;
    let registry = load_registry_from_models_json(json);
    let inherited = registry
        .find("qwen4-local", "qwen4-35b-a3b")
        .expect("model");
    assert_eq!(
        inherited
            .compat
            .as_ref()
            .and_then(|c| c.replay_reasoning_content),
        Some(true)
    );
    let merged_inherited = registry
        .find("qwen4-local", "qwen4-other-compat")
        .expect("other-compat");
    assert_eq!(
        merged_inherited
            .compat
            .as_ref()
            .and_then(|c| c.replay_reasoning_content),
        Some(true)
    );
    let opt_out = registry
        .find("qwen4-local", "qwen4-opt-out")
        .expect("opt-out");
    assert_eq!(
        opt_out
            .compat
            .as_ref()
            .and_then(|c| c.replay_reasoning_content),
        Some(false)
    );
}

#[test]
fn openai_provider_replays_reasoning_content_when_compat_enabled() {
    use pi::provider::StreamOptions;
    use pi::providers::openai::OpenAIProvider;

    let context = context_with_prior_thinking_and_tool_result("qwen4-local", "qwen4-35b-a3b");
    let default_custom = OpenAIProvider::new("qwen4-35b-a3b").with_provider_name("qwen4-local");
    let req_default_custom = default_custom.build_request(&context, &StreamOptions::default());
    let serialized_default_custom = serde_json::to_value(&req_default_custom).expect("serialize");
    assert!(
        serialized_default_custom["messages"][1]
            .get("reasoning_content")
            .is_none()
    );

    let enabled = OpenAIProvider::new("qwen4-35b-a3b")
        .with_provider_name("qwen4-local")
        .with_compat(Some(CompatConfig {
            supports_reasoning_effort: Some(true),
            replay_reasoning_content: Some(true),
            ..CompatConfig::default()
        }));
    let req_on = enabled.build_request(&context, &StreamOptions::default());
    let serialized_on = serde_json::to_value(&req_on).expect("serialize");
    assert_eq!(
        serialized_on["messages"][1]["reasoning_content"],
        "step 1 thought"
    );

    let morse_context = context_with_prior_thinking_and_tool_result("morse", "qwen4-35b-a3b");
    let default_morse = OpenAIProvider::new("qwen4-35b-a3b").with_provider_name("morse");
    let req_default_morse = default_morse.build_request(&morse_context, &StreamOptions::default());
    let serialized_default_morse = serde_json::to_value(&req_default_morse).expect("serialize");
    assert_eq!(
        serialized_default_morse["messages"][1]["reasoning_content"],
        "step 1 thought"
    );

    let disabled = OpenAIProvider::new("qwen4-35b-a3b")
        .with_provider_name("morse")
        .with_compat(Some(CompatConfig {
            replay_reasoning_content: Some(false),
            ..CompatConfig::default()
        }));
    let req_off = disabled.build_request(&morse_context, &StreamOptions::default());
    let serialized_off = serde_json::to_value(&req_off).expect("serialize");
    assert!(
        serialized_off["messages"][1]
            .get("reasoning_content")
            .is_none()
    );
}
