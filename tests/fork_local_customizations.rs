use std::path::PathBuf;
use std::sync::Arc;

use asupersync::sync::Mutex;
use pi::agent::{
    Agent, AgentConfig, AgentEvent, AgentSession, MAX_TOOL_ITERATIONS_DEFAULT,
    MAX_TOOL_ITERATIONS_UNLIMITED, MaxToolIterationsPolicy, REPEATED_TOOL_CALL_BREAK_THRESHOLD,
    REPEATED_TOOL_CALL_CALL_SIMILARITY_HIGH, REPEATED_TOOL_CALL_CALL_SIMILARITY_PAIRED,
    REPEATED_TOOL_CALL_FUZZY_BREAK_THRESHOLD, REPEATED_TOOL_CALL_FUZZY_WARN_THRESHOLD,
    REPEATED_TOOL_CALL_RESULT_SIMILARITY_PAIRED, REPEATED_TOOL_CALL_WARN_THRESHOLD,
    RepeatedToolCallAction, RepeatedToolCallDetector, clamp_max_tool_iterations,
    fuzzy_repeated_tool_call_steering_text, repeated_tool_call_break_text,
    repeated_tool_call_steering_text, resolve_max_tool_iterations,
    should_warn_at_iteration_threshold,
};
use pi::auth::AuthStorage;
use pi::autocomplete::{
    AutocompleteCatalog, AutocompleteItemKind, AutocompleteProvider, NamedEntry,
};
use pi::compaction::{
    AutoCompactionMethod, AutoCompactionMode, CompactionPreparation, CompactionPrivacy,
    CompactionReader, CompactionRenderMode, FileOperations, IdleCompactionStrategy,
    ResolvedCompactionSettings, ResolvedIdleShakeSettings, ShakeProjection, build_shake_summary,
    compact_auto, compaction_preparation_from_value, compaction_preparation_to_value,
    current_context_tokens_for_messages, current_context_tokens_for_model,
    prepare_idle_compaction_for_model, shake_first_needs_summary,
};
use pi::config::{
    CompactionSettings, Config, IdleShakeSettings, ResolvedToolOutputClipSettings,
    ToolOutputClipSettings,
};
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
    let resource_loader = runtime
        .block_on(ResourceLoader::load(
            &manager,
            temp.path(),
            &Config::default(),
            &cli,
        ))
        .expect("load resources");

    let expanded_bare = resource_loader.expand_input("/writing-plans build feature");
    assert!(
        expanded_bare.contains("<skill name=\"writing-plans\""),
        "expected bare skill expansion, got: {expanded_bare}"
    );
    assert!(expanded_bare.contains("Plan carefully."));
    assert!(expanded_bare.contains("build feature"));

    let expanded_prefixed = resource_loader.expand_input("/skill:writing-plans build feature");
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
            .with_model_registry(registry)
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
fn repeated_tool_call_detector_allows_advancing_read_offsets_with_empty_or_overlapping_output() {
    // (a) 8 consecutive `read` calls with advancing `offset` returning empty/whitespace outputs.
    let mut empty_detector = RepeatedToolCallDetector::default();
    let blank_outputs = ["", "   ", "\n\n", "\t  \n", "", " \t ", "\r\n", "    "];
    for (i, output) in blank_outputs.iter().enumerate() {
        let call = make_read_call(
            "src/challengeV2/EdgeChallengeManagerLib.sol",
            i * 100 + 1,
            100,
        );
        let res = make_tool_result("read", (*output).to_string());
        assert_eq!(
            empty_detector.observe(&[call], &[res]),
            RepeatedToolCallAction::Continue,
            "empty/whitespace read at window {i} must not trigger fuzzy loop guard"
        );
        assert!(!empty_detector.last_match_was_fuzzy());
    }

    // (b) 8 consecutive overlapping 100-line `read` windows stepped by 15 lines.
    let lines: Vec<String> = (1..=300)
        .map(|line_no| {
            format!(
                "{line_no:4}: let state_hash_{line_no} = verify_edge_transition(node_{line_no});"
            )
        })
        .collect();
    let mut overlap_detector = RepeatedToolCallDetector::default();
    for i in 0..8 {
        let start = i * 15;
        let window = lines[start..start + 100].join("\n");
        let call = make_read_call(
            "src/challengeV2/EdgeChallengeManagerLib.sol",
            start + 1,
            100,
        );
        let res = make_tool_result("read", window);
        assert_eq!(
            overlap_detector.observe(&[call], &[res]),
            RepeatedToolCallAction::Continue,
            "overlapping 100-line read window {i} stepped by 15 lines must continue"
        );
        assert!(!overlap_detector.last_match_was_fuzzy());
    }
}

#[test]
fn repeated_tool_call_detector_tracks_last_match_was_fuzzy_and_splits_copy() {
    use async_trait::async_trait;
    use futures::stream;
    use pi::model::{
        AssistantMessage, ContentBlock, Message, StopReason, StreamEvent, ToolCall, Usage,
        UserContent,
    };
    use pi::provider::{Context, Provider, StreamOptions};
    use std::pin::Pin;
    use std::sync::Mutex as StdMutex;

    // 1. Exact SHA-256 streak keeps `last_match_was_fuzzy() == false` on Warn and Break.
    let mut exact_detector = RepeatedToolCallDetector::default();
    let exact_call = make_bash_call("echo deterministic".to_string());
    let exact_res = make_tool_result("bash", "deterministic".to_string());

    assert_eq!(
        exact_detector.observe(
            std::slice::from_ref(&exact_call),
            std::slice::from_ref(&exact_res)
        ),
        RepeatedToolCallAction::Continue
    );
    assert!(!exact_detector.last_match_was_fuzzy());

    assert_eq!(
        exact_detector.observe(
            std::slice::from_ref(&exact_call),
            std::slice::from_ref(&exact_res)
        ),
        RepeatedToolCallAction::Continue
    );
    assert!(!exact_detector.last_match_was_fuzzy());

    assert_eq!(
        exact_detector.observe(
            std::slice::from_ref(&exact_call),
            std::slice::from_ref(&exact_res)
        ),
        RepeatedToolCallAction::Warn {
            repeats: REPEATED_TOOL_CALL_WARN_THRESHOLD
        }
    );
    assert!(!exact_detector.last_match_was_fuzzy());

    assert_eq!(
        exact_detector.observe(&[exact_call], &[exact_res]),
        RepeatedToolCallAction::Break {
            repeats: REPEATED_TOOL_CALL_BREAK_THRESHOLD
        }
    );
    assert!(!exact_detector.last_match_was_fuzzy());

    // 2. Near-duplicate streak sets `last_match_was_fuzzy() == true` on Warn and Break.
    let mut fuzzy_detector = RepeatedToolCallDetector::default();
    let base = "cd /repo && git show b60e33f:src/challengeV2/libraries/EdgeChallengeManagerLib.sol | grep -n nextEdgeLevel ; echo ";
    for (idx, tag) in ["R1", "R2", "R3", "R4", "R5", "R6"].into_iter().enumerate() {
        let call = make_bash_call(format!("{base}{tag}"));
        let res = make_tool_result("bash", format!("188: nextEdgeLevel\n{tag}"));
        let action = fuzzy_detector.observe(&[call], &[res]);
        match idx {
            3 => {
                assert_eq!(
                    action,
                    RepeatedToolCallAction::Warn {
                        repeats: REPEATED_TOOL_CALL_FUZZY_WARN_THRESHOLD
                    }
                );
                assert!(fuzzy_detector.last_match_was_fuzzy());
            }
            5 => {
                assert_eq!(
                    action,
                    RepeatedToolCallAction::Break {
                        repeats: REPEATED_TOOL_CALL_FUZZY_BREAK_THRESHOLD
                    }
                );
                assert!(fuzzy_detector.last_match_was_fuzzy());
            }
            _ => {
                assert_eq!(action, RepeatedToolCallAction::Continue);
                assert!(!fuzzy_detector.last_match_was_fuzzy());
            }
        }
    }
    fuzzy_detector.reset();
    assert!(!fuzzy_detector.last_match_was_fuzzy());

    // 3. Copy helpers distinguish exact vs near-duplicate streaks.
    let exact_warn = repeated_tool_call_steering_text(3);
    assert!(exact_warn.contains("exact same tool call(s) with identical output 3 times"));
    let fuzzy_warn = fuzzy_repeated_tool_call_steering_text(4);
    assert!(fuzzy_warn.contains("near-duplicate tool call(s) 4 times"));
    assert!(!fuzzy_warn.contains("exact same"));
    assert!(!fuzzy_warn.contains("identical output"));

    assert_eq!(
        repeated_tool_call_break_text(4, false),
        "Repeated tool-call loop stopped after 4 identical consecutive rounds"
    );
    assert_eq!(
        repeated_tool_call_break_text(6, true),
        "Repeated tool-call loop stopped after 6 near-duplicate consecutive rounds"
    );

    // 4. Live Agent loop injects near-duplicate warn steering and near-duplicate break error.
    struct ScriptedLoopProvider {
        calls: Vec<ToolCall>,
        cursor: StdMutex<usize>,
        seen_user_prompts: StdMutex<Vec<String>>,
    }

    #[async_trait]
    impl Provider for ScriptedLoopProvider {
        fn name(&self) -> &'static str {
            "scripted"
        }
        fn api(&self) -> &'static str {
            "openai-completions"
        }
        fn model_id(&self) -> &'static str {
            "scripted-model"
        }
        async fn stream(
            &self,
            context: &Context<'_>,
            _options: &StreamOptions,
        ) -> pi::error::Result<
            Pin<Box<dyn futures::Stream<Item = pi::error::Result<StreamEvent>> + Send>>,
        > {
            for msg in context.messages.iter() {
                if let Message::User(user) = msg
                    && let UserContent::Text(text) = &user.content
                {
                    self.seen_user_prompts.lock().unwrap().push(text.clone());
                }
            }
            let mut idx = self.cursor.lock().unwrap();
            let call = self.calls[*idx].clone();
            *idx += 1;
            let message = AssistantMessage {
                content: vec![ContentBlock::ToolCall(call)],
                api: "openai-completions".to_string(),
                provider: "scripted".to_string(),
                model: "scripted-model".to_string(),
                stop_reason: StopReason::ToolUse,
                usage: Usage::default(),
                ..AssistantMessage::default()
            };
            Ok(Box::pin(stream::iter(vec![Ok(StreamEvent::Done {
                reason: StopReason::ToolUse,
                message,
            })])))
        }
    }

    let temp = tempfile::tempdir().expect("tempdir");
    let target_name = "realistic_loop_guard_target_sample.txt";
    std::fs::write(temp.path().join(target_name), "hello loop guard\n").expect("write sample");

    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("build runtime");

    let fuzzy_calls: Vec<ToolCall> = ["a1", "b2", "c3", "d4", "e5", "f6"]
        .into_iter()
        .enumerate()
        .map(|(idx, note)| ToolCall {
            id: format!("fuzzy-{idx}"),
            name: "read".to_string(),
            arguments: serde_json::json!({
                "path": target_name,
                "note": note,
            }),
            thought_signature: None,
        })
        .collect();
    let fuzzy_provider = Arc::new(ScriptedLoopProvider {
        calls: fuzzy_calls,
        cursor: StdMutex::new(0),
        seen_user_prompts: StdMutex::new(Vec::new()),
    });
    let mut fuzzy_agent = Agent::new(
        Arc::clone(&fuzzy_provider) as Arc<dyn Provider>,
        ToolRegistry::new(&["read"], temp.path(), None),
        AgentConfig::default(),
    );
    let stop_msg = runtime
        .block_on(fuzzy_agent.run("inspect sample", |_: AgentEvent| {}))
        .expect("fuzzy loop stops cleanly");
    assert_eq!(
        stop_msg.error_message.as_deref(),
        Some("Repeated tool-call loop stopped after 6 near-duplicate consecutive rounds")
    );
    assert!(
        fuzzy_provider
            .seen_user_prompts
            .lock()
            .unwrap()
            .iter()
            .any(|text| text.contains("near-duplicate tool call(s) 4 times in a row")),
        "expected fuzzy steering prompt in provider context"
    );
}

#[test]
fn repeated_tool_call_detector_bounds_large_image_and_text_results() {
    use pi::model::{ContentBlock, ImageContent, TextContent, ToolCall, ToolResultMessage};

    let non_periodic_ascii = |seed: u64, len: usize| -> String {
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut out = String::with_capacity(len);
        for _ in 0..len {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let ch = b'a' + u8::try_from(state % 26).expect("modulo 26 fits u8");
            out.push(char::from(ch));
        }
        out
    };

    let make_image_call = |tag: &str| ToolCall {
        id: format!("img-{tag}"),
        name: "inspect_image".to_string(),
        arguments: serde_json::json!({
            "path": "/workspace/shot.png",
            "note": tag,
        }),
        thought_signature: None,
    };
    let make_image_result = |data: String| {
        Arc::new(ToolResultMessage {
            tool_call_id: "img".to_string(),
            tool_name: "inspect_image".to_string(),
            content: vec![ContentBlock::Image(ImageContent {
                data,
                mime_type: "image/png".to_string(),
            })],
            details: None,
            is_error: false,
            timestamp: 0,
        })
    };

    // 1. Exact 256 KiB synthetic image rounds warn at 3 and break at 4 cleanly.
    let mut exact_detector = RepeatedToolCallDetector::default();
    let exact_payload = non_periodic_ascii(1, 256 * 1024);
    for round in 1..=4 {
        let action = exact_detector.observe(
            &[make_image_call("same")],
            &[make_image_result(exact_payload.clone())],
        );
        match round {
            3 => {
                assert_eq!(action, RepeatedToolCallAction::Warn { repeats: 3 });
                assert!(!exact_detector.last_match_was_fuzzy());
            }
            4 => {
                assert_eq!(action, RepeatedToolCallAction::Break { repeats: 4 });
                assert!(!exact_detector.last_match_was_fuzzy());
            }
            _ => assert_eq!(action, RepeatedToolCallAction::Continue),
        }
    }

    // 2. Near-duplicate calls (`0.72 <= call_sim < 0.80`) with 256 KiB images sharing
    //    `mime_type`, `data.len()`, and the first 256 bytes (while carrying high-entropy
    //    disjoint tails after byte 256) match via the bounded 256-byte image prefix.
    let tags = ["ab12", "cd34", "ef56", "gh78", "ij90", "klpq"];
    let shared_prefix = non_periodic_ascii(7, 256);
    let mut image_fuzzy_detector = RepeatedToolCallDetector::default();
    for (idx, tag) in tags.into_iter().enumerate() {
        let mut payload = String::with_capacity(256 * 1024);
        payload.push_str(&shared_prefix);
        payload.push_str(&non_periodic_ascii(100 + idx as u64, 256 * 1024 - 256));
        let action =
            image_fuzzy_detector.observe(&[make_image_call(tag)], &[make_image_result(payload)]);
        match idx {
            3 => {
                assert_eq!(action, RepeatedToolCallAction::Warn { repeats: 4 });
                assert!(image_fuzzy_detector.last_match_was_fuzzy());
            }
            5 => {
                assert_eq!(action, RepeatedToolCallAction::Break { repeats: 6 });
                assert!(image_fuzzy_detector.last_match_was_fuzzy());
            }
            _ => assert_eq!(action, RepeatedToolCallAction::Continue),
        }
    }

    // Negative control: when the first 256 bytes of the 256 KiB image change each round
    // under the same `0.72 <= call_sim < 0.80` calls, the paired arm stays below 0.65.
    let mut distinct_image_detector = RepeatedToolCallDetector::default();
    let shared_tail = non_periodic_ascii(999, 256 * 1024 - 256);
    for (idx, tag) in tags.into_iter().enumerate() {
        let mut payload = String::with_capacity(256 * 1024);
        payload.push_str(&non_periodic_ascii(500 + idx as u64, 256));
        payload.push_str(&shared_tail);
        assert_eq!(
            distinct_image_detector.observe(&[make_image_call(tag)], &[make_image_result(payload)]),
            RepeatedToolCallAction::Continue
        );
    }

    // 3. Oversized 192 KiB text outputs cap result shingling at 64 KiB (65,536 bytes):
    //    shared first 64 KiB + high-entropy disjoint 128 KiB tails still trigger the fuzzy breaker.
    let shared_text_prefix = non_periodic_ascii(42, 65_536);
    let mut text_fuzzy_detector = RepeatedToolCallDetector::default();
    for (idx, tag) in tags.into_iter().enumerate() {
        let mut big_text = String::with_capacity(192 * 1024);
        big_text.push_str(&shared_text_prefix);
        big_text.push_str(&non_periodic_ascii(1_000 + idx as u64, 128 * 1024));
        let res = Arc::new(ToolResultMessage {
            tool_call_id: "img".to_string(),
            tool_name: "inspect_image".to_string(),
            content: vec![ContentBlock::Text(TextContent::new(big_text))],
            details: None,
            is_error: false,
            timestamp: 0,
        });
        let action = text_fuzzy_detector.observe(&[make_image_call(tag)], &[res]);
        match idx {
            3 => {
                assert_eq!(action, RepeatedToolCallAction::Warn { repeats: 4 });
                assert!(text_fuzzy_detector.last_match_was_fuzzy());
            }
            5 => {
                assert_eq!(action, RepeatedToolCallAction::Break { repeats: 6 });
                assert!(text_fuzzy_detector.last_match_was_fuzzy());
            }
            _ => assert_eq!(action, RepeatedToolCallAction::Continue),
        }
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

    let mut deepseek_context =
        context_with_prior_thinking_and_tool_result("deepseek", "deepseek-reasoner");
    deepseek_context.tools = std::borrow::Cow::Owned(vec![pi::provider::ToolDef {
        name: "bash".to_string(),
        description: "Execute a shell command".to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": { "command": { "type": "string" } },
            "required": ["command"]
        }),
    }]);

    let default_deepseek = OpenAIProvider::new("deepseek-reasoner")
        .with_provider_name("deepseek")
        .with_reasoning(true);
    let req_default_deepseek =
        default_deepseek.build_request(&deepseek_context, &StreamOptions::default());
    let serialized_default_deepseek =
        serde_json::to_value(&req_default_deepseek).expect("serialize");
    assert_eq!(
        serialized_default_deepseek["messages"][1]["reasoning_content"],
        "step 1 thought"
    );

    let disabled_deepseek = OpenAIProvider::new("deepseek-reasoner")
        .with_provider_name("deepseek")
        .with_reasoning(true)
        .with_compat(Some(CompatConfig {
            replay_reasoning_content: Some(false),
            ..CompatConfig::default()
        }));
    let req_disabled_deepseek =
        disabled_deepseek.build_request(&deepseek_context, &StreamOptions::default());
    let serialized_disabled_deepseek =
        serde_json::to_value(&req_disabled_deepseek).expect("serialize");
    assert!(
        serialized_disabled_deepseek["messages"][1]
            .get("reasoning_content")
            .is_none()
    );
}

#[test]
fn smart_autocompaction_config_defaults_and_camel_case_parsing() {
    assert_eq!(
        AutoCompactionMode::default(),
        AutoCompactionMode::ShakeFirst
    );

    let default_config = Config::default();
    assert_eq!(
        default_config.compaction_mode(),
        AutoCompactionMode::ShakeFirst
    );
    assert_eq!(
        default_config.resolved_tool_output_clip_settings(),
        ResolvedToolOutputClipSettings {
            enabled: true,
            max_bytes: 24_576,
            max_lines: 300,
        }
    );

    let default_resolved = default_config.resolved_compaction_settings(262_144);
    assert_eq!(default_resolved.mode, AutoCompactionMode::ShakeFirst);
    assert!(
        (default_resolved.shake_target_headroom_percent - 15.0).abs() < f64::EPSILON,
        "expected default shake_target_headroom_percent 15.0, got {}",
        default_resolved.shake_target_headroom_percent
    );
    assert_eq!(
        default_resolved.idle_shake,
        ResolvedIdleShakeSettings {
            enabled: true,
            min_context_percent: 15.0,
            min_reclaim_tokens: 25_000,
            min_reclaim_percent: 20.0,
        }
    );

    let parsed: Config = serde_json::from_str(
        r#"{
            "compaction": {
                "thresholdPercent": 85,
                "shakeTargetHeadroomPercent": 15,
                "idleShake": {
                    "enabled": true,
                    "minContextPercent": 50,
                    "minReclaimTokens": 30000,
                    "minReclaimPercent": 25
                }
            },
            "toolOutputClip": {
                "enabled": false,
                "maxBytes": 16384,
                "maxLines": 200
            }
        }"#,
    )
    .expect("parse smart autocompaction camelCase JSON");

    let raw_compaction = parsed.compaction.as_ref().expect("compaction section");
    assert_eq!(raw_compaction.threshold_percent, Some(85.0));
    assert_eq!(raw_compaction.shake_target_headroom_percent, Some(15.0));
    assert_eq!(
        raw_compaction.idle_shake,
        Some(IdleShakeSettings {
            enabled: Some(true),
            min_context_percent: Some(50.0),
            min_reclaim_tokens: Some(30_000),
            min_reclaim_percent: Some(25.0),
        })
    );
    assert_eq!(
        parsed.tool_output_clip,
        Some(ToolOutputClipSettings {
            enabled: Some(false),
            max_bytes: Some(16_384),
            max_lines: Some(200),
        })
    );

    let resolved = parsed.resolved_compaction_settings(262_144);
    assert!(resolved.enabled);
    assert_eq!(resolved.context_window_tokens, 262_144);
    assert_eq!(resolved.threshold_percent, Some(85.0));
    assert_eq!(resolved.mode, AutoCompactionMode::ShakeFirst);
    assert!((resolved.shake_target_headroom_percent - 15.0).abs() < f64::EPSILON);
    assert_eq!(
        resolved.idle_shake,
        ResolvedIdleShakeSettings {
            enabled: true,
            min_context_percent: 50.0,
            min_reclaim_tokens: 30_000,
            min_reclaim_percent: 25.0,
        }
    );
    assert_eq!(
        parsed.resolved_tool_output_clip_settings(),
        ResolvedToolOutputClipSettings {
            enabled: false,
            max_bytes: 16_384,
            max_lines: 200,
        }
    );

    // Field-wise merge across global and project overlays (including snake_case).
    let overlay: Config = serde_json::from_str(
        r#"{
            "compaction": {
                "shake_target_headroom_percent": 20,
                "idle_shake": {
                    "enabled": false,
                    "min_reclaim_tokens": 40000
                }
            },
            "tool_output_clip": {
                "max_lines": 150
            }
        }"#,
    )
    .expect("parse snake_case overlay");
    let merged = Config::merge(parsed, overlay);
    let merged_resolved = merged.resolved_compaction_settings(262_144);
    assert_eq!(merged_resolved.threshold_percent, Some(85.0));
    assert!((merged_resolved.shake_target_headroom_percent - 20.0).abs() < f64::EPSILON);
    assert_eq!(
        merged_resolved.idle_shake,
        ResolvedIdleShakeSettings {
            enabled: false,
            min_context_percent: 50.0,
            min_reclaim_tokens: 40_000,
            min_reclaim_percent: 25.0,
        }
    );
    assert_eq!(
        merged.resolved_tool_output_clip_settings(),
        ResolvedToolOutputClipSettings {
            enabled: false,
            max_bytes: 16_384,
            max_lines: 150,
        }
    );

    // Extension preparation JSON round-trip and defaults when absent.
    let prep = CompactionPreparation {
        first_kept_entry_id: "entry-1".to_string(),
        messages_to_summarize: Vec::new(),
        turn_prefix_messages: Vec::new(),
        is_split_turn: false,
        tokens_before: 100_000,
        retained_tokens: Some(10_000),
        previous_summary: None,
        file_ops: FileOperations::default(),
        settings: merged_resolved.clone(),
    };
    let value = compaction_preparation_to_value(&prep);
    let round_tripped =
        compaction_preparation_from_value(&value).expect("round-trip preparation JSON");
    assert!((round_tripped.settings.shake_target_headroom_percent - 20.0).abs() < f64::EPSILON);
    assert_eq!(
        round_tripped.settings.idle_shake,
        merged_resolved.idle_shake
    );

    let mut legacy_value = value;
    let settings_obj = legacy_value["settings"]
        .as_object_mut()
        .expect("settings object");
    settings_obj.remove("shakeTargetHeadroomPercent");
    settings_obj.remove("idleShake");
    settings_obj.remove("autoMode");
    let defaulted = compaction_preparation_from_value(&legacy_value)
        .expect("legacy preparation defaults new fields");
    assert_eq!(defaulted.settings.mode, AutoCompactionMode::ShakeFirst);
    assert!((defaulted.settings.shake_target_headroom_percent - 15.0).abs() < f64::EPSILON);
    assert_eq!(
        defaulted.settings.idle_shake,
        ResolvedIdleShakeSettings::default()
    );
}

#[test]
fn smart_autocompaction_config_validation_and_shake_target_tokens() {
    use serde::Deserialize as _;
    use serde::de::IntoDeserializer as _;

    let parsed: Config = serde_json::from_str(
        r#"{
            "compaction": {
                "thresholdPercent": 85,
                "shakeTargetHeadroomPercent": 15
            }
        }"#,
    )
    .expect("parse compaction threshold and headroom");
    let resolved = parsed.resolved_compaction_settings(262_144);
    assert_eq!(resolved.trigger_tokens(), 222_822);
    assert_eq!(resolved.shake_target_tokens(), 183_501);

    // Saturating subtraction and non-finite / non-positive headroom handling.
    let mut low_trigger = resolved.clone();
    low_trigger.threshold_tokens = Some(20_000);
    assert_eq!(low_trigger.trigger_tokens(), 20_000);
    assert_eq!(low_trigger.shake_target_tokens(), 0);

    for ignored_headroom in [0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut copy = resolved.clone();
        copy.shake_target_headroom_percent = ignored_headroom;
        assert_eq!(copy.shake_target_tokens(), 222_822);
    }

    // Out-of-range percentages (<= 0, > 100, non-finite) fail deserialization.
    for bad_percent in [
        "0", "0.0", "-1", "-0.01", "100.01", "150", "1e999", "\"NaN\"",
    ] {
        for json in [
            format!(r#"{{"compaction":{{"thresholdPercent":{bad_percent}}}}}"#),
            format!(r#"{{"compaction":{{"shakeTargetHeadroomPercent":{bad_percent}}}}}"#),
            format!(r#"{{"compaction":{{"idleShake":{{"minContextPercent":{bad_percent}}}}}}}"#),
            format!(r#"{{"compaction":{{"idleShake":{{"minReclaimPercent":{bad_percent}}}}}}}"#),
        ] {
            assert!(
                serde_json::from_str::<Config>(&json).is_err(),
                "expected invalid percentage JSON to fail: {json}"
            );
        }
    }

    // True IEEE-754 NaN and +/-Infinity values also fail custom percent deserializers.
    for non_finite in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let headroom_de = serde::de::value::MapDeserializer::<_, serde::de::value::Error>::new(
            [("shakeTargetHeadroomPercent", non_finite)].into_iter(),
        );
        assert!(CompactionSettings::deserialize(headroom_de).is_err());

        for field in ["minContextPercent", "minReclaimPercent"] {
            let idle_de = serde::de::value::MapDeserializer::<_, serde::de::value::Error>::new(
                [(field, non_finite)].into_iter(),
            );
            assert!(IdleShakeSettings::deserialize(idle_de).is_err());
        }
    }
    let _ =
        1.0_f64.into_deserializer() as serde::de::value::F64Deserializer<serde::de::value::Error>;

    // Zero maxBytes or maxLines fail deserialization.
    for bad_clip_json in [
        r#"{"toolOutputClip":{"maxBytes":0}}"#,
        r#"{"toolOutputClip":{"maxLines":0}}"#,
        r#"{"tool_output_clip":{"max_bytes":0}}"#,
        r#"{"tool_output_clip":{"max_lines":0}}"#,
    ] {
        assert!(
            serde_json::from_str::<Config>(bad_clip_json).is_err(),
            "expected zero clip bound to fail: {bad_clip_json}"
        );
    }
}

fn history_line_count(text: &str) -> usize {
    if text.is_empty() {
        0
    } else {
        text.split('\n').count()
    }
}

fn clip_history_text(
    tool_name: &str,
    tool_call_id: &str,
    text: &str,
    is_error: bool,
    settings: &ResolvedToolOutputClipSettings,
    root: &std::path::Path,
    details: Option<serde_json::Value>,
) -> (bool, String, Option<serde_json::Value>) {
    let mut content = vec![pi::model::ContentBlock::Text(pi::model::TextContent::new(
        text,
    ))];
    let mut details = details;
    let changed = pi::tools::clip_tool_output_for_history(
        tool_name,
        tool_call_id,
        &mut content,
        &mut details,
        is_error,
        settings,
        Some(root),
    );
    let clipped = match &content[0] {
        pi::model::ContentBlock::Text(block) => block.text.clone(),
        other => panic!("text block missing after clip, got {other:?}"),
    };
    (changed, clipped, details)
}

fn forty_kib_shell_transcript() -> String {
    let mut lines = Vec::with_capacity(500);
    for index in 0..500 {
        lines.push(format!("L{index:04} {}", "x".repeat(72)));
    }
    let mut text = lines.join("\n");
    let target = 40 * 1024;
    if text.len() < target {
        text.push_str(&"y".repeat(target - text.len()));
    }
    assert_eq!(history_line_count(&text), 500);
    assert!(text.len() >= target, "sample is {} bytes", text.len());
    text
}

fn directory_is_empty(root: &std::path::Path) -> bool {
    std::fs::read_dir(root)
        .expect("read artifact root")
        .next()
        .is_none()
}

#[test]
fn tool_output_clip_bash_keeps_head_tail_and_spills_artifact() {
    let root = tempfile::tempdir().expect("artifact root");
    let original = forty_kib_shell_transcript();
    let (changed, clipped, details) = clip_history_text(
        "Bash",
        "bash-clip-1",
        &original,
        false,
        &ResolvedToolOutputClipSettings::default(),
        root.path(),
        None,
    );
    assert!(changed, "over-cap shell output must clip");
    assert!(
        clipped.len() <= 24_576 + 1_024,
        "clipped bytes {} exceed cap plus a short footer",
        clipped.len()
    );
    assert!(
        history_line_count(&clipped) <= 300,
        "clipped lines {}",
        history_line_count(&clipped)
    );
    assert!(clipped.contains("L0000"), "head line missing");
    assert!(clipped.contains("L0020"), "early head line missing");
    assert!(
        !clipped.contains("L0250"),
        "middle of the shell transcript must be omitted"
    );
    assert!(clipped.contains("L0470"), "trailing shell line missing");
    assert!(clipped.contains("L0499"), "final shell line missing");
    assert!(clipped.contains("500"), "footer must carry total lines");
    assert!(
        clipped.contains(&original.len().to_string()),
        "footer must carry total bytes"
    );
    assert!(
        clipped.contains("omitted"),
        "footer must carry the omitted span"
    );

    let details = details.expect("artifact details");
    let path = details["artifact"]["path"]
        .as_str()
        .expect("artifact path")
        .to_string();
    assert!(
        clipped.contains(&path),
        "footer must carry the artifact path"
    );
    assert!(path.starts_with(root.path().to_string_lossy().as_ref()));
    assert_eq!(
        std::fs::read_to_string(&path).expect("read spilled artifact"),
        original,
        "artifact file must keep the full shell transcript"
    );
}

#[test]
fn tool_output_clip_read_keeps_head_and_error_gets_higher_budget() {
    let root = tempfile::tempdir().expect("artifact root");
    let settings = ResolvedToolOutputClipSettings::default();

    let mut read_output = String::from("READ-HEAD-START\n");
    read_output.push_str(&"m".repeat(50 * 1024));
    read_output.push_str("\nREAD-TAIL-END");
    let (changed, clipped, details) = clip_history_text(
        "read",
        "read-clip-1",
        &read_output,
        false,
        &settings,
        root.path(),
        None,
    );
    assert!(changed);
    assert!(clipped.starts_with("READ-HEAD-START"));
    assert!(
        !clipped.contains("READ-TAIL-END"),
        "read clipping is head-only"
    );
    assert!(
        clipped.len() <= 24_576 + 1_024,
        "clipped bytes {}",
        clipped.len()
    );
    let read_path = details.expect("read artifact")["artifact"]["path"]
        .as_str()
        .expect("read artifact path")
        .to_string();
    assert_eq!(
        std::fs::read_to_string(&read_path).expect("read artifact file"),
        read_output
    );

    let within_error_budget = "e".repeat(32 * 1024);
    let (changed, clipped, details) = clip_history_text(
        "read",
        "read-clip-error-fit",
        &within_error_budget,
        true,
        &settings,
        root.path(),
        None,
    );
    assert!(!changed, "32 KiB error output fits in the 1.5x budget");
    assert_eq!(clipped, within_error_budget);
    assert!(details.is_none());

    let mut over_error_budget = String::from("ERR-HEAD-");
    over_error_budget.push_str(&"z".repeat(45 * 1024));
    over_error_budget.push_str("ERR-TAIL-DROP");
    let (changed, clipped, details) = clip_history_text(
        "read",
        "read-clip-error-over",
        &over_error_budget,
        true,
        &settings,
        root.path(),
        None,
    );
    assert!(changed, "45 KiB error output exceeds the 1.5x cap");
    assert!(clipped.starts_with("ERR-HEAD-"));
    assert!(!clipped.contains("ERR-TAIL-DROP"));
    assert!(
        clipped.len() <= 36_864 + 1_024,
        "error clip bytes {}",
        clipped.len()
    );
    let error_path = details.expect("error artifact")["artifact"]["path"]
        .as_str()
        .expect("error artifact path")
        .to_string();
    assert_eq!(
        std::fs::read_to_string(&error_path).expect("error artifact file"),
        over_error_budget
    );
}

#[test]
fn tool_output_clip_handles_multibyte_utf8_and_line_only_overflow() {
    let root = tempfile::tempdir().expect("artifact root");
    let settings = ResolvedToolOutputClipSettings::default();
    let lines: Vec<String> = (0..400).map(|index| format!("😀{index:03}")).collect();
    let original = lines.join("\n");
    assert!(
        original.len() < 24_576,
        "sample is {} bytes",
        original.len()
    );
    assert_eq!(history_line_count(&original), 400);

    let (changed, clipped, details) = clip_history_text(
        "bash",
        "utf8-lines",
        &original,
        false,
        &settings,
        root.path(),
        None,
    );
    assert!(changed);
    assert!(clipped.is_char_boundary(clipped.len()));
    assert!(clipped.contains('😀'));
    assert!(clipped.contains("😀000"));
    assert!(clipped.contains("😀020"));
    assert!(
        !clipped.contains("😀150"),
        "middle utf-8 line must be omitted"
    );
    assert!(clipped.contains("😀350"));
    assert!(clipped.contains("😀399"));
    assert!(history_line_count(&clipped) <= 300);
    let path = details.expect("line artifact")["artifact"]["path"]
        .as_str()
        .expect("line artifact path")
        .to_string();
    assert_eq!(
        std::fs::read_to_string(&path).expect("line artifact file"),
        original
    );

    let mut misaligned = String::from("Q");
    while misaligned.len() < 30_000 {
        misaligned.push('😀');
    }
    misaligned.push_str("\nTAIL-UTF8-END");
    let cut = 24_576 * 3 / 10;
    assert!(
        !misaligned.is_char_boundary(cut),
        "30% byte split must land inside a 4-byte character"
    );
    let (changed, clipped, details) = clip_history_text(
        "bash",
        "utf8-bytes",
        &misaligned,
        false,
        &settings,
        root.path(),
        None,
    );
    assert!(changed);
    assert!(clipped.starts_with('Q'));
    assert!(clipped.contains("TAIL-UTF8-END"));
    assert!(clipped.len() <= 24_576 + 1_024);
    assert!(clipped.chars().all(|ch| ch != '\u{FFFD}'));
    let path = details.expect("byte artifact")["artifact"]["path"]
        .as_str()
        .expect("byte artifact path")
        .to_string();
    assert_eq!(
        std::fs::read_to_string(&path).expect("byte artifact file"),
        misaligned
    );
}

#[test]
fn tool_output_clip_preserves_existing_artifact_without_overwriting() {
    let root = tempfile::tempdir().expect("artifact root");
    let original = forty_kib_shell_transcript();
    let existing = serde_json::json!({
        "artifact": {"path": "/existing/path.txt", "id": "keep-me"},
        "other": 1
    });
    let (changed, clipped, details) = clip_history_text(
        "bash",
        "bash-existing-artifact",
        &original,
        false,
        &ResolvedToolOutputClipSettings::default(),
        root.path(),
        Some(existing),
    );
    assert!(changed);
    assert!(directory_is_empty(root.path()));
    let details = details.expect("details preserved");
    assert_eq!(details["artifact"]["path"], "/existing/path.txt");
    assert_eq!(details["artifact"]["id"], "keep-me");
    assert_eq!(details["other"], 1);
    assert!(clipped.contains("/existing/path.txt"));
    assert!(clipped.contains("omitted"));
    assert!(!clipped.contains("artifact persistence failed"));
}

#[test]
fn tool_output_clip_disabled_leaves_output_unchanged() {
    let root = tempfile::tempdir().expect("artifact root");
    let original = "z".repeat(80_000);
    let details = serde_json::json!({"keep": true});
    let settings = ResolvedToolOutputClipSettings {
        enabled: false,
        ..ResolvedToolOutputClipSettings::default()
    };
    let (changed, clipped, clipped_details) = clip_history_text(
        "bash",
        "bash-disabled",
        &original,
        false,
        &settings,
        root.path(),
        Some(details.clone()),
    );
    assert!(!changed);
    assert_eq!(clipped, original);
    assert_eq!(clipped_details, Some(details));
    assert!(directory_is_empty(root.path()));
}

#[test]
fn agent_applies_write_time_clipping_to_tool_results_and_never_mutates_previous_turns() {
    use std::pin::Pin;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use futures::Stream;
    use pi::model::{
        AssistantMessage, ContentBlock, Message, StopReason, StreamEvent, TextContent, ToolCall,
        Usage,
    };
    use pi::provider::{Context, Provider, StreamOptions};
    use pi::tools::{Tool, ToolOutput, ToolRegistry, ToolUpdate};

    struct BulkTool {
        output: String,
    }

    #[async_trait]
    impl Tool for BulkTool {
        fn name(&self) -> &str {
            "bash"
        }

        fn label(&self) -> &str {
            "bash"
        }

        fn description(&self) -> &str {
            "returns a bulky shell transcript"
        }

        fn parameters(&self) -> serde_json::Value {
            serde_json::json!({"type": "object", "properties": {}})
        }

        async fn execute(
            &self,
            _tool_call_id: &str,
            _input: serde_json::Value,
            _on_update: Option<Box<dyn Fn(ToolUpdate) + Send + Sync>>,
        ) -> pi::error::Result<ToolOutput> {
            Ok(ToolOutput {
                content: vec![ContentBlock::Text(TextContent::new(self.output.clone()))],
                details: None,
                is_error: false,
            })
        }
    }

    struct TwoTurnProvider {
        calls: AtomicUsize,
    }

    fn assistant_message(content: Vec<ContentBlock>, stop_reason: StopReason) -> AssistantMessage {
        AssistantMessage {
            content,
            api: "clip-test".to_string(),
            provider: "clip-test".to_string(),
            model: "clip-test".to_string(),
            usage: Usage {
                total_tokens: 8,
                output: 8,
                ..Usage::default()
            },
            stop_reason,
            timestamp: 0,
            ..AssistantMessage::default()
        }
    }

    fn tool_use(id: &str) -> AssistantMessage {
        assistant_message(
            vec![ContentBlock::ToolCall(ToolCall {
                id: id.to_string(),
                name: "bash".to_string(),
                arguments: serde_json::json!({"turn": id}),
                thought_signature: None,
            })],
            StopReason::ToolUse,
        )
    }

    fn stop_message(text: &str) -> AssistantMessage {
        assistant_message(
            vec![ContentBlock::Text(TextContent::new(text))],
            StopReason::Stop,
        )
    }

    fn stream_message(
        message: AssistantMessage,
    ) -> pi::error::Result<Pin<Box<dyn Stream<Item = pi::error::Result<StreamEvent>> + Send>>> {
        let partial = AssistantMessage {
            content: Vec::new(),
            stop_reason: StopReason::Stop,
            ..message.clone()
        };
        let reason = message.stop_reason;
        Ok(Box::pin(futures::stream::iter([
            Ok(StreamEvent::Start { partial }),
            Ok(StreamEvent::Done { reason, message }),
        ])))
    }

    #[async_trait]
    impl Provider for TwoTurnProvider {
        fn name(&self) -> &str {
            "clip-test"
        }

        fn api(&self) -> &str {
            "clip-test"
        }

        fn model_id(&self) -> &str {
            "clip-test"
        }

        async fn stream(
            &self,
            _context: &Context<'_>,
            _options: &StreamOptions,
        ) -> pi::error::Result<Pin<Box<dyn Stream<Item = pi::error::Result<StreamEvent>> + Send>>>
        {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            let message = match call {
                0 => tool_use("turn-1"),
                1 => stop_message("turn-1-done"),
                2 => tool_use("turn-2"),
                3 => stop_message("turn-2-done"),
                _ => {
                    return Err(pi::error::Error::api("unexpected provider call"));
                }
            };
            stream_message(message)
        }
    }

    fn recorded_tool_result(agent: &Agent, index: usize) -> (String, Option<serde_json::Value>) {
        let results: Vec<_> = agent
            .messages()
            .iter()
            .filter_map(|message| match message {
                Message::ToolResult(result) => Some(result.clone()),
                _ => None,
            })
            .collect();
        let result = results.get(index).expect("recorded tool result");
        let text = match result.content.first() {
            Some(ContentBlock::Text(block)) => block.text.clone(),
            other => panic!("expected text tool result, got {other:?}"),
        };
        (text, result.details.clone())
    }

    fn remove_spilled_artifact(path: &str) {
        let path = std::path::PathBuf::from(path);
        let _ = std::fs::remove_file(&path);
        let Some(parent) = path.parent() else {
            return;
        };
        if let Some(stem) = path.file_stem() {
            let metadata = parent.join(format!("{}.json", stem.to_string_lossy()));
            let _ = std::fs::remove_file(metadata);
        }
        let _ = std::fs::remove_dir(parent);
    }

    let original = forty_kib_shell_transcript();
    let mut tools = ToolRegistry::new(&[], std::path::Path::new("."), None);
    tools.push(Box::new(BulkTool {
        output: original.clone(),
    }));
    let mut agent = Agent::new(
        std::sync::Arc::new(TwoTurnProvider {
            calls: AtomicUsize::new(0),
        }),
        tools,
        AgentConfig::default(),
    );
    agent.set_tool_output_clip(ResolvedToolOutputClipSettings::default());

    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        agent.run("turn 1", |_| {}).await.expect("turn 1 completes");
        let (first_text, first_details) = recorded_tool_result(&agent, 0);
        assert!(first_text.len() < original.len());
        assert!(first_text.len() <= 24_576 + 1_024);
        assert!(history_line_count(&first_text) <= 300);
        let path = first_details.expect("turn 1 artifact")["artifact"]["path"]
            .as_str()
            .expect("turn 1 artifact path")
            .to_string();
        assert!(first_text.contains(&path));
        assert_eq!(
            std::fs::read_to_string(&path).expect("turn 1 artifact file"),
            original
        );

        agent.run("turn 2", |_| {}).await.expect("turn 2 completes");
        let (first_after, _) = recorded_tool_result(&agent, 0);
        assert_eq!(first_after, first_text);
        let (second_text, second_details) = recorded_tool_result(&agent, 1);
        assert!(second_text.len() <= 24_576 + 1_024);
        assert_ne!(second_text, original);
        let second_path = second_details.expect("turn 2 artifact")["artifact"]["path"]
            .as_str()
            .expect("turn 2 artifact path")
            .to_string();
        remove_spilled_artifact(&path);
        remove_spilled_artifact(&second_path);
    });
}

fn exact_len_text(prefix: &str, fill: &str, total: usize) -> String {
    let mut text = String::with_capacity(total);
    text.push_str(prefix);
    while text.len() + fill.len() <= total {
        text.push_str(fill);
    }
    while text.len() < total {
        text.push('x');
    }
    assert_eq!(text.len(), total);
    text
}

fn padded_marked_text(head: &str, middle: &str, tail: &str, total: usize) -> String {
    assert!(head.len() + middle.len() + tail.len() <= total);
    let mut text = String::with_capacity(total);
    text.push_str(head);
    let middle_at = total / 2;
    while text.len() < middle_at {
        text.push('m');
    }
    text.push_str(middle);
    while text.len() + tail.len() < total {
        text.push('t');
    }
    text.push_str(tail);
    assert_eq!(text.len(), total);
    text
}

fn assistant_tool_call(
    id: &str,
    name: &str,
    arguments: serde_json::Value,
) -> pi::session::SessionMessage {
    use pi::model::{AssistantMessage, ContentBlock, StopReason, ToolCall, Usage};

    pi::session::SessionMessage::Assistant {
        message: AssistantMessage {
            content: vec![ContentBlock::ToolCall(ToolCall {
                id: id.to_string(),
                name: name.to_string(),
                arguments,
                thought_signature: None,
            })],
            api: "test".to_string(),
            provider: "test".to_string(),
            model: "test".to_string(),
            usage: Usage::default(),
            stop_reason: StopReason::ToolUse,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        },
    }
}

fn tool_result_message(
    tool_call_id: &str,
    tool_name: &str,
    text: &str,
    details: Option<serde_json::Value>,
    is_error: bool,
) -> pi::session::SessionMessage {
    use pi::model::{ContentBlock, TextContent};

    pi::session::SessionMessage::ToolResult {
        tool_call_id: tool_call_id.to_string(),
        tool_name: tool_name.to_string(),
        content: vec![ContentBlock::Text(TextContent::new(text))],
        details,
        is_error,
        timestamp: None,
    }
}

#[test]
fn smart_shake_retains_arguments_deduplicates_reads_and_preserves_errors() {
    let bash_output = exact_len_text("BASH-OUTPUT-START\n", "BASH-BULK-PAYLOAD-LINE\n", 4 * 1024);
    let bash_lines = bash_output.lines().count();
    let mut short_result = String::from("SHORT-RESULT-KEEP-VERBATIM-");
    while short_result.len() < 400 {
        short_result.push('s');
    }
    assert_eq!(short_result.len(), 400);
    let error_head = "ERROR-HEAD-MARKER";
    let error_middle = "ERROR-MIDDLE-SHOULD-DROP";
    let error_tail = "ERROR-TAIL-MARKER-UNIQUE";
    let error_output = padded_marked_text(error_head, error_middle, error_tail, 3_500);
    let read_args = serde_json::json!({
        "path": "src/foo.rs",
        "offset": 1,
        "limit": 100
    });
    let preparation = CompactionPreparation {
        first_kept_entry_id: "kept".to_string(),
        messages_to_summarize: vec![
            assistant_tool_call(
                "bash-1",
                "bash",
                serde_json::json!({"command": "cargo test --locked"}),
            ),
            tool_result_message(
                "bash-1",
                "bash",
                &bash_output,
                Some(serde_json::json!({"artifact": {"path": "/tmp/art.txt"}})),
                false,
            ),
            assistant_tool_call("read-1", "read", read_args.clone()),
            tool_result_message("read-1", "read", "READ-OLD-1-BODY", None, false),
            assistant_tool_call("read-2", "read", read_args.clone()),
            tool_result_message("read-2", "read", "READ-OLD-2-BODY", None, false),
            assistant_tool_call("edit-1", "edit", serde_json::json!({"path": "src/foo.rs"})),
            tool_result_message("edit-1", "edit", "edited src/foo.rs", None, false),
            assistant_tool_call("read-final", "read", read_args),
            tool_result_message("read-final", "read", "READ-FINAL-STAYS", None, false),
            assistant_tool_call("note-1", "note", serde_json::json!({"text": "status"})),
            tool_result_message("note-1", "note", &short_result, None, false),
            assistant_tool_call("fail-1", "bash", serde_json::json!({"command": "false"})),
            tool_result_message("fail-1", "bash", &error_output, None, true),
        ],
        turn_prefix_messages: Vec::new(),
        is_split_turn: false,
        tokens_before: 0,
        retained_tokens: Some(0),
        previous_summary: None,
        file_ops: FileOperations::default(),
        settings: ResolvedCompactionSettings::default(),
    };

    let summary = build_shake_summary(&preparation);
    assert!(
        summary.contains("cargo test --locked"),
        "bash command retained: {summary}"
    );
    assert!(
        summary.contains("/tmp/art.txt"),
        "artifact path retained: {summary}"
    );
    assert!(
        summary.contains(&format!("{bash_lines} lines")),
        "bash stub keeps line count: {summary}"
    );
    assert!(
        summary.contains(&format!("{} bytes", bash_output.len())),
        "bash stub keeps byte count: {summary}"
    );
    assert!(
        !summary.contains("BASH-BULK-PAYLOAD-LINE\nBASH-BULK-PAYLOAD-LINE"),
        "bulky passing bash output must be stubbed"
    );
    let superseded = "[superseded read of src/foo.rs:1-100]";
    assert_eq!(
        summary.matches(superseded).count(),
        2,
        "earlier overlapping reads are superseded: {summary}"
    );
    assert!(
        !summary.contains("READ-OLD-1-BODY") && !summary.contains("READ-OLD-2-BODY"),
        "superseded read bodies must not survive: {summary}"
    );
    assert!(
        summary.contains("READ-FINAL-STAYS"),
        "final read of the same range stays: {summary}"
    );
    assert!(
        summary.contains(&short_result),
        "400-byte result stays verbatim: {summary}"
    );
    assert!(
        summary.contains(error_head),
        "error head retained: {summary}"
    );
    assert!(
        summary.contains(error_tail),
        "error tail retained: {summary}"
    );
    assert!(
        !summary.contains(error_middle),
        "error middle must be omitted: {summary}"
    );
    let head_at = summary.find(error_head).expect("error head");
    let tail_at = summary.find(error_tail).expect("error tail") + error_tail.len();
    assert!(
        tail_at - head_at <= 2_048,
        "error excerpt spans {} bytes",
        tail_at - head_at
    );
}

#[test]
fn shake_first_and_method_order_enforce_headroom_target() {
    use std::pin::Pin;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use futures::Stream;
    use pi::model::{AssistantMessage, ContentBlock, StopReason, StreamEvent, TextContent, Usage};
    use pi::provider::{Context, Provider, StreamOptions};
    use pi::session::SessionMessage;
    use pi::token_count::count_tokens_for_model;

    let settings = ResolvedCompactionSettings {
        enabled: true,
        context_window_tokens: 100_000,
        reserve_tokens: 0,
        keep_recent_tokens: 1_000,
        threshold_tokens: None,
        threshold_percent: Some(85.0),
        shake_target_headroom_percent: 15.0,
        idle_shake: ResolvedIdleShakeSettings::default(),
        method_order: Some(vec![
            AutoCompactionMethod::Shake,
            AutoCompactionMethod::Soft,
        ]),
        mode: AutoCompactionMode::ShakeFirst,
        render_mode: CompactionRenderMode::Text,
    };
    assert_eq!(settings.trigger_tokens(), 85_000);
    assert_eq!(settings.shake_target_tokens(), 70_000);
    assert!(shake_first_needs_summary(
        ShakeProjection {
            tokens_before: 90_000,
            projected_tokens: 80_000,
        },
        &settings
    ));
    assert!(!shake_first_needs_summary(
        ShakeProjection {
            tokens_before: 90_000,
            projected_tokens: 68_000,
        },
        &settings
    ));

    let prose =
        prose_with_at_least_tokens("SHAKE-PROSE-MARKER ", 6_000, "scripted", "scripted-model");
    assert!(prose.contains("SHAKE-PROSE-MARKER"));
    let mut preparation = CompactionPreparation {
        first_kept_entry_id: "kept".to_string(),
        messages_to_summarize: vec![SessionMessage::User {
            content: pi::model::UserContent::Text(prose),
            timestamp: Some(0),
        }],
        turn_prefix_messages: Vec::new(),
        is_split_turn: false,
        tokens_before: 300_000,
        retained_tokens: Some(0),
        previous_summary: None,
        file_ops: FileOperations::default(),
        settings,
    };
    let summary_tokens = count_tokens_for_model(
        &build_shake_summary(&preparation),
        "scripted",
        "scripted-model",
    );
    assert!(
        summary_tokens < 78_000,
        "shake summary is {summary_tokens} tokens"
    );
    preparation.retained_tokens = Some(78_000 - summary_tokens);

    struct SoftSummaryProvider {
        calls: Mutex<usize>,
    }

    #[async_trait]
    impl Provider for SoftSummaryProvider {
        fn name(&self) -> &'static str {
            "scripted"
        }
        fn api(&self) -> &'static str {
            "scripted"
        }
        fn model_id(&self) -> &'static str {
            "scripted-model"
        }
        async fn stream(
            &self,
            _context: &Context<'_>,
            _options: &StreamOptions,
        ) -> pi::error::Result<Pin<Box<dyn Stream<Item = pi::error::Result<StreamEvent>> + Send>>>
        {
            *self.calls.lock().expect("call count") += 1;
            let message = AssistantMessage {
                content: vec![ContentBlock::Text(TextContent::new(
                    "SOFT-SUMMARY-ACCEPTED",
                ))],
                api: "scripted".to_string(),
                provider: "scripted".to_string(),
                model: "scripted-model".to_string(),
                usage: Usage::default(),
                stop_reason: StopReason::Stop,
                stop_details: None,
                error_message: None,
                timestamp: 0,
            };
            Ok(Box::pin(futures::stream::iter([Ok(StreamEvent::Done {
                reason: StopReason::Stop,
                message,
            })])))
        }
    }

    let provider = std::sync::Arc::new(SoftSummaryProvider {
        calls: Mutex::new(0),
    });
    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    let result = runtime
        .block_on(compact_auto(
            preparation,
            std::sync::Arc::clone(&provider) as std::sync::Arc<dyn Provider>,
            &StreamOptions::default(),
            None,
            &CompactionPrivacy::default(),
            CompactionReader {
                accepts_images: false,
                source_text_budget: Some(8_192),
            },
        ))
        .expect("ordered auto compaction");
    assert_eq!(result.details.mode.as_deref(), Some("soft"));
    assert!(result.summary.contains("SOFT-SUMMARY-ACCEPTED"));
    assert!(!result.summary.contains("SHAKE-PROSE-MARKER"));
    assert_eq!(*provider.calls.lock().expect("call count"), 1);
}

fn prose_with_at_least_tokens(prefix: &str, target: u64, provider: &str, model: &str) -> String {
    use std::fmt::Write as _;

    let mut text = prefix.to_string();
    let mut index = 0_u32;
    loop {
        let tokens = pi::token_count::count_tokens_for_model(&text, provider, model);
        if tokens >= target {
            return text;
        }
        let remaining = target - tokens;
        let words = if remaining > 4_000 { 1_000 } else { 40 };
        for _ in 0..words {
            let _ = write!(text, "tok{index} ");
            index = index.saturating_add(1);
        }
        assert!(index < 2_000_000, "token target {target} did not converge");
    }
}

fn prose_between_tokens(
    prefix: &str,
    min_tokens: u64,
    max_tokens: u64,
    provider: &str,
    model: &str,
) -> String {
    let text = prose_with_at_least_tokens(prefix, min_tokens, provider, model);
    let tokens = pi::token_count::count_tokens_for_model(&text, provider, model);
    assert!(
        tokens <= max_tokens,
        "{prefix} produced {tokens} tokens, above {max_tokens}"
    );
    text
}

fn count_model_tokens(text: &str, provider: &str, model: &str) -> u64 {
    pi::token_count::count_tokens_for_model(text, provider, model)
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn window_for_percent(tokens: u64, percent: f64) -> u32 {
    let window = (tokens as f64) * 100.0 / percent;
    u32::try_from(window.ceil() as u64).unwrap_or(u32::MAX)
}

fn idle_shake_settings(window: u32) -> ResolvedCompactionSettings {
    ResolvedCompactionSettings {
        enabled: true,
        context_window_tokens: window,
        reserve_tokens: 1_024,
        keep_recent_tokens: 200,
        threshold_tokens: None,
        threshold_percent: None,
        shake_target_headroom_percent: 15.0,
        idle_shake: ResolvedIdleShakeSettings::default(),
        method_order: None,
        mode: AutoCompactionMode::ShakeFirst,
        render_mode: CompactionRenderMode::Text,
    }
}

fn user_text_message(text: &str) -> pi::session::SessionMessage {
    pi::session::SessionMessage::User {
        content: pi::model::UserContent::Text(text.to_string()),
        timestamp: Some(0),
    }
}

fn user_blocks_message(blocks: Vec<pi::model::ContentBlock>) -> pi::session::SessionMessage {
    pi::session::SessionMessage::User {
        content: pi::model::UserContent::Blocks(blocks),
        timestamp: Some(0),
    }
}

fn session_message_entry(
    id: &str,
    message: pi::session::SessionMessage,
) -> pi::session::SessionEntry {
    use pi::session::{EntryBase, MessageEntry, SessionEntry};

    SessionEntry::Message(MessageEntry {
        base: EntryBase {
            id: Some(id.to_string()),
            parent_id: None,
            timestamp: "2026-01-01T00:00:00.000Z".to_string(),
        },
        message,
    })
}

fn single_prompt_tool_run(user: &str, bulk: &str, kept: &str) -> Vec<pi::session::SessionEntry> {
    vec![
        session_message_entry("user", user_text_message(user)),
        session_message_entry(
            "call-bulk",
            assistant_tool_call(
                "call-bulk",
                "bash",
                serde_json::json!({"command": "cargo test --locked"}),
            ),
        ),
        session_message_entry(
            "result-bulk",
            tool_result_message("call-bulk", "bash", bulk, None, false),
        ),
        session_message_entry(
            "call-kept",
            assistant_tool_call(
                "call-kept",
                "read",
                serde_json::json!({"path": "src/kept.rs"}),
            ),
        ),
        session_message_entry(
            "result-kept",
            tool_result_message("call-kept", "read", kept, None, false),
        ),
    ]
}

fn protected_user_after_older_bulk(
    protected: pi::session::SessionMessage,
    older_bulk: &str,
    kept: &str,
) -> Vec<pi::session::SessionEntry> {
    vec![
        session_message_entry("older-user", user_text_message("OLDER-USER-TEXT")),
        session_message_entry(
            "older-call",
            assistant_tool_call(
                "older-call",
                "bash",
                serde_json::json!({"command": "cargo test --locked"}),
            ),
        ),
        session_message_entry(
            "older-result",
            tool_result_message("older-call", "bash", older_bulk, None, false),
        ),
        session_message_entry("protected-user", protected),
        session_message_entry(
            "later-call",
            assistant_tool_call(
                "later-call",
                "read",
                serde_json::json!({"path": "src/kept.rs"}),
            ),
        ),
        session_message_entry(
            "later-result",
            tool_result_message("later-call", "read", kept, None, false),
        ),
    ]
}

#[test]
fn prepare_idle_shake_splits_long_single_prompt_run_and_gates_on_floors() {
    let provider = "openai";
    let model = "gpt-4o";
    let idle = ResolvedIdleShakeSettings::default();
    assert!((idle.min_context_percent - 15.0).abs() < f64::EPSILON);
    assert_eq!(idle.min_reclaim_tokens, 25_000);
    assert!((idle.min_reclaim_percent - 20.0).abs() < f64::EPSILON);

    let user = "USER-PROMPT-KEEP-THIS investigate the parser";
    let bulk = prose_with_at_least_tokens("BULK-TOOL-MARKER ", 70_000, provider, model);
    let kept = prose_with_at_least_tokens("KEPT-TAIL-MARKER ", 800, provider, model);
    let counted = count_model_tokens(user, provider, model)
        + count_model_tokens(&bulk, provider, model)
        + count_model_tokens(&kept, provider, model);
    let entries = single_prompt_tool_run(user, &bulk, &kept);
    let settings = idle_shake_settings(window_for_percent(counted, 55.0));
    let plan = prepare_idle_compaction_for_model(&entries, settings.clone(), provider, model)
        .expect("idle compaction splits a long text prompt");
    assert_eq!(plan.strategy, IdleCompactionStrategy::Shake);
    let prep = plan.preparation;
    assert!(prep.is_split_turn);
    assert_eq!(prep.first_kept_entry_id, "call-kept");
    assert_eq!(
        prep.settings.keep_recent_tokens,
        settings.keep_recent_tokens
    );
    let summary = build_shake_summary(&prep);
    assert!(
        summary.contains(user),
        "user text stays in the shake summary: {summary}"
    );
    assert!(
        summary.contains(&format!("{} bytes", bulk.len())),
        "bulky tool output is stubbed with its byte count: {summary}"
    );
    assert!(
        !summary.contains("BULK-TOOL-MARKER"),
        "bulky tool body is not verbatim"
    );
    assert!(
        !summary.contains("KEPT-TAIL-MARKER"),
        "kept tail stays outside the summary"
    );

    let mut disabled = settings.clone();
    disabled.enabled = false;
    assert!(prepare_idle_compaction_for_model(&entries, disabled, provider, model).is_none());
    let mut idle_off = settings;
    idle_off.idle_shake.enabled = false;
    assert!(prepare_idle_compaction_for_model(&entries, idle_off, provider, model).is_none());

    // About 60_000 reclaimable tokens in a 600_000 window is ~10% of the
    // window (below the 15% default floor) and above a 5% floor.
    let floor_bulk = prose_between_tokens("FLOOR-BULK ", 60_000, 68_000, provider, model);
    let floor_counted = count_model_tokens(user, provider, model)
        + count_model_tokens(&floor_bulk, provider, model)
        + count_model_tokens(&kept, provider, model);
    let floor_entries = single_prompt_tool_run(user, &floor_bulk, &kept);
    let below_floor = idle_shake_settings(600_000);
    assert!(
        floor_counted * 100 < u64::from(below_floor.context_window_tokens) * 15,
        "session text stays under the 15% floor: {floor_counted}"
    );
    assert!(
        floor_counted * 100 > u64::from(below_floor.context_window_tokens) * 5,
        "session text stays above a 5% floor: {floor_counted}"
    );
    assert!(
        count_model_tokens(&floor_bulk, provider, model) > idle.min_reclaim_tokens,
        "bulky output clears the absolute reclaim floor"
    );
    assert!(
        prepare_idle_compaction_for_model(&floor_entries, below_floor.clone(), provider, model)
            .is_none(),
        "~10% context is below the 15% floor"
    );

    let mut lowered = below_floor;
    lowered.idle_shake.min_context_percent = 5.0;
    assert_eq!(
        prepare_idle_compaction_for_model(&floor_entries, lowered, provider, model)
            .map(|plan| plan.strategy),
        Some(IdleCompactionStrategy::Shake),
        "the same session shakes once the context floor drops to 5%"
    );

    let above_floor = idle_shake_settings(window_for_percent(floor_counted, 20.0));
    assert_eq!(
        prepare_idle_compaction_for_model(&floor_entries, above_floor, provider, model)
            .map(|plan| plan.strategy),
        Some(IdleCompactionStrategy::Shake),
        "the same session shakes once context rises above 15%"
    );

    // Modest tool bulk (< 25,000 tokens) with lots of prose: selects normal
    // LLM summary compaction instead of shake.
    let prose = prose_between_tokens("PROSE-KEEP ", 40_000, 43_000, provider, model);
    let modest_bulk = prose_between_tokens("MODEST-BULK ", 16_000, 19_000, provider, model);
    let modest_entries = vec![
        session_message_entry("user", user_text_message(&prose)),
        session_message_entry(
            "call-bulk",
            assistant_tool_call(
                "call-bulk",
                "bash",
                serde_json::json!({"command": "cargo test --locked"}),
            ),
        ),
        session_message_entry(
            "result-bulk",
            tool_result_message("call-bulk", "bash", &modest_bulk, None, false),
        ),
        session_message_entry(
            "call-kept",
            assistant_tool_call(
                "call-kept",
                "read",
                serde_json::json!({"path": "src/kept.rs"}),
            ),
        ),
        session_message_entry(
            "result-kept",
            tool_result_message("call-kept", "read", &kept, None, false),
        ),
    ];
    let modest_counted = count_model_tokens(&prose, provider, model)
        + count_model_tokens(&modest_bulk, provider, model)
        + count_model_tokens(&kept, provider, model);
    let modest_settings = idle_shake_settings(window_for_percent(modest_counted, 50.0));
    assert_eq!(
        prepare_idle_compaction_for_model(&modest_entries, modest_settings, provider, model)
            .map(|plan| plan.strategy),
        Some(IdleCompactionStrategy::Summary),
        "reclaim under 25,000 tokens selects normal LLM compaction instead of shake"
    );

    // Tool bulk under 20% of local segment: also selects normal LLM summary.
    let wide_prose = prose_between_tokens("WIDE-PROSE ", 140_000, 145_000, provider, model);
    let wide_bulk = prose_between_tokens("WIDE-BULK ", 28_000, 31_000, provider, model);
    let wide_entries = vec![
        session_message_entry("user", user_text_message(&wide_prose)),
        session_message_entry(
            "call-bulk",
            assistant_tool_call(
                "call-bulk",
                "bash",
                serde_json::json!({"command": "cargo test --locked"}),
            ),
        ),
        session_message_entry(
            "result-bulk",
            tool_result_message("call-bulk", "bash", &wide_bulk, None, false),
        ),
        session_message_entry(
            "call-kept",
            assistant_tool_call(
                "call-kept",
                "read",
                serde_json::json!({"path": "src/kept.rs"}),
            ),
        ),
        session_message_entry(
            "result-kept",
            tool_result_message("call-kept", "read", &kept, None, false),
        ),
    ];
    let wide_counted = count_model_tokens(&wide_prose, provider, model)
        + count_model_tokens(&wide_bulk, provider, model)
        + count_model_tokens(&kept, provider, model);
    let wide_settings = idle_shake_settings(window_for_percent(wide_counted, 50.0));
    assert_eq!(
        prepare_idle_compaction_for_model(&wide_entries, wide_settings, provider, model)
            .map(|plan| plan.strategy),
        Some(IdleCompactionStrategy::Summary),
        "reclaim under 20% of the live segment selects normal LLM compaction instead of shake"
    );
}

#[test]
fn prepare_idle_shake_protects_latest_user_turn_with_image_or_media() {
    use pi::model::{ContentBlock, ImageContent, MediaContent, TextContent};

    let provider = "openai";
    let model = "gpt-4o";
    let bulk = prose_with_at_least_tokens("OLDER-BULK-MARKER ", 70_000, provider, model);
    let kept = prose_with_at_least_tokens("KEPT-TAIL-MARKER ", 800, provider, model);
    let image_user = user_blocks_message(vec![
        ContentBlock::Text(TextContent::new("IMAGE-USER-PROMPT")),
        ContentBlock::Image(ImageContent {
            data: "AAAA".to_string(),
            mime_type: "image/png".to_string(),
        }),
    ]);
    let with_older = protected_user_after_older_bulk(image_user, &bulk, &kept);
    let counted = count_model_tokens("OLDER-USER-TEXT", provider, model)
        + count_model_tokens(&bulk, provider, model)
        + count_model_tokens("IMAGE-USER-PROMPT", provider, model)
        + count_model_tokens(&kept, provider, model)
        + 1_200;
    let settings = idle_shake_settings(window_for_percent(counted, 55.0));
    let prep = prepare_idle_compaction_for_model(&with_older, settings.clone(), provider, model)
        .expect("older turns can compact without folding the image")
        .preparation;
    assert_eq!(prep.first_kept_entry_id, "protected-user");
    assert!(!prep.is_split_turn);
    let summary = build_shake_summary(&prep);
    assert!(summary.contains("OLDER-USER-TEXT"), "{summary}");
    assert!(!summary.contains("IMAGE-USER-PROMPT"), "{summary}");
    assert!(
        summary.contains(&format!("{} bytes", bulk.len())),
        "older bulky output is shaken: {summary}"
    );

    let image_only = vec![
        session_message_entry(
            "protected-user",
            user_blocks_message(vec![
                ContentBlock::Text(TextContent::new("IMAGE-USER-PROMPT")),
                ContentBlock::Image(ImageContent {
                    data: "AAAA".to_string(),
                    mime_type: "image/png".to_string(),
                }),
            ]),
        ),
        session_message_entry(
            "call-bulk",
            assistant_tool_call(
                "call-bulk",
                "bash",
                serde_json::json!({"command": "cargo test --locked"}),
            ),
        ),
        session_message_entry(
            "result-bulk",
            tool_result_message("call-bulk", "bash", &bulk, None, false),
        ),
        session_message_entry(
            "call-kept",
            assistant_tool_call(
                "call-kept",
                "read",
                serde_json::json!({"path": "src/kept.rs"}),
            ),
        ),
        session_message_entry(
            "result-kept",
            tool_result_message("call-kept", "read", &kept, None, false),
        ),
    ];
    let image_only_settings = idle_shake_settings(window_for_percent(
        count_model_tokens(&bulk, provider, model)
            + count_model_tokens(&kept, provider, model)
            + 1_200,
        55.0,
    ));
    assert!(
        prepare_idle_compaction_for_model(&image_only, image_only_settings, provider, model)
            .is_none(),
        "an image-bearing turn with no older history is not compacted"
    );

    let media_user = user_blocks_message(vec![
        ContentBlock::Text(TextContent::new("MEDIA-USER-PROMPT")),
        ContentBlock::Media(MediaContent {
            data: "AAAA".to_string(),
            mime_type: "audio/wav".to_string(),
            name: Some("clip.wav".to_string()),
        }),
    ]);
    let media_only = vec![
        session_message_entry("protected-user", media_user.clone()),
        session_message_entry(
            "call-bulk",
            assistant_tool_call(
                "call-bulk",
                "bash",
                serde_json::json!({"command": "cargo test --locked"}),
            ),
        ),
        session_message_entry(
            "result-bulk",
            tool_result_message("call-bulk", "bash", &bulk, None, false),
        ),
        session_message_entry(
            "call-kept",
            assistant_tool_call(
                "call-kept",
                "read",
                serde_json::json!({"path": "src/kept.rs"}),
            ),
        ),
        session_message_entry(
            "result-kept",
            tool_result_message("call-kept", "read", &kept, None, false),
        ),
    ];
    assert!(
        prepare_idle_compaction_for_model(&media_only, settings.clone(), provider, model).is_none(),
        "a media-bearing turn with no older history is not compacted"
    );

    let media_with_older = protected_user_after_older_bulk(media_user, &bulk, &kept);
    let media_prep =
        prepare_idle_compaction_for_model(&media_with_older, settings, provider, model)
            .expect("older turns can compact without folding media")
            .preparation;
    assert_eq!(media_prep.first_kept_entry_id, "protected-user");
    assert!(!build_shake_summary(&media_prep).contains("MEDIA-USER-PROMPT"));
}

#[test]
fn prepare_idle_shake_compares_local_tokens_and_ignores_provider_usage_drift() {
    use pi::model::{AssistantMessage, ContentBlock, StopReason, TextContent, Usage};
    use pi::session::{CompactionEntry, EntryBase, SessionEntry, SessionMessage};

    let provider = "qwen4-local";
    let model = "qwen4-35b-a3b";

    let prior_prose = prose_between_tokens("PRIOR-SUMMARY-TEXT ", 30_000, 32_000, provider, model);
    let prior_summary = format!(
        "## Context Checkpoint (shake)\n\n\
         Bulky tool results were dropped from this span; the conversation \
         text below is retained with private values redacted. Re-run a tool if its full output is needed \
         again.\n\n[user]\n{prior_prose}"
    );
    let small_tool_output = "small-tool-line\n".repeat(70); // ~1.1 KB
    let kept = prose_with_at_least_tokens("KEPT-TAIL-MARKER ", 800, provider, model);

    let assistant_with_inflated_usage = |text: &str, total_tokens: u64| SessionMessage::Assistant {
        message: AssistantMessage {
            content: vec![ContentBlock::Text(TextContent::new(text))],
            api: "openai-completions".to_string(),
            provider: provider.to_string(),
            model: model.to_string(),
            usage: Usage {
                input: total_tokens.saturating_sub(200),
                output: 200,
                total_tokens,
                ..Usage::default()
            },
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        },
    };

    let mut settings = idle_shake_settings(256_000);
    settings.keep_recent_tokens = 500;
    settings.idle_shake = ResolvedIdleShakeSettings {
        enabled: true,
        min_context_percent: 45.0,
        min_reclaim_tokens: 8_000,
        min_reclaim_percent: 0.0,
    };

    // Provider reports 127,559 tokens (including system prompt + tool schemas +
    // tokenizer drift), while the local counter sees ~31k tokens and only ~1.1 KB
    // of tool output is droppable. Must NOT choose Shake on phantom drift;
    // because `prior_summary` is a verbatim shake summary, it selects normal
    // LLM Summary compaction to compress the verbatim shake blob.
    let small_entries = vec![
        SessionEntry::Compaction(CompactionEntry {
            base: EntryBase {
                id: Some("comp-1".to_string()),
                parent_id: None,
                timestamp: "2026-01-01T00:00:00.000Z".to_string(),
            },
            summary: prior_summary.clone(),
            first_kept_entry_id: "call-small".to_string(),
            tokens_before: 120_000,
            details: None,
            from_hook: None,
        }),
        session_message_entry(
            "call-small",
            assistant_tool_call(
                "call-small",
                "bash",
                serde_json::json!({"command": "git status"}),
            ),
        ),
        session_message_entry(
            "result-small",
            tool_result_message("call-small", "bash", &small_tool_output, None, false),
        ),
        session_message_entry(
            "call-kept",
            assistant_tool_call(
                "call-kept",
                "read",
                serde_json::json!({"path": "src/kept.rs"}),
            ),
        ),
        session_message_entry(
            "result-kept",
            tool_result_message("call-kept", "read", &kept, None, false),
        ),
        session_message_entry(
            "final-reply",
            assistant_with_inflated_usage("All checked.", 127_559),
        ),
    ];

    assert_eq!(
        prepare_idle_compaction_for_model(&small_entries, settings.clone(), provider, model)
            .map(|plan| plan.strategy),
        Some(IdleCompactionStrategy::Summary),
        "provider-vs-local drift must not trigger shake; prior shake blob escalates to Summary"
    );

    // After a normal (non-shake) LLM summary, a tiny new turn (< 4,000 local
    // tokens) must not thrash either Shake or another LLM Summary even when
    // inflated provider usage still sits over 15%.
    let mut after_llm_entries = small_entries;
    if let SessionEntry::Compaction(entry) = &mut after_llm_entries[0] {
        entry.summary = "## Goal\nInvestigate parser\n\n## Progress\nDone".to_string();
    }
    assert!(
        prepare_idle_compaction_for_model(&after_llm_entries, settings.clone(), provider, model)
            .is_none(),
        "tiny new span after an LLM summary must not thrash idle compaction"
    );

    // When a genuinely bulky tool result (>= 8,000 real local tokens) IS present
    // in the same inflated-usage setup, idle compaction picks Shake.
    let bulky_output = prose_with_at_least_tokens("REAL-BULK-LINE ", 15_000, provider, model);
    let bulky_entries = vec![
        SessionEntry::Compaction(CompactionEntry {
            base: EntryBase {
                id: Some("comp-1".to_string()),
                parent_id: None,
                timestamp: "2026-01-01T00:00:00.000Z".to_string(),
            },
            summary: prior_summary,
            first_kept_entry_id: "call-bulk".to_string(),
            tokens_before: 120_000,
            details: None,
            from_hook: None,
        }),
        session_message_entry(
            "call-bulk",
            assistant_tool_call(
                "call-bulk",
                "bash",
                serde_json::json!({"command": "cargo test --locked"}),
            ),
        ),
        session_message_entry(
            "result-bulk",
            tool_result_message("call-bulk", "bash", &bulky_output, None, false),
        ),
        session_message_entry(
            "call-kept",
            assistant_tool_call(
                "call-kept",
                "read",
                serde_json::json!({"path": "src/kept.rs"}),
            ),
        ),
        session_message_entry(
            "result-kept",
            tool_result_message("call-kept", "read", &kept, None, false),
        ),
        session_message_entry(
            "final-reply",
            assistant_with_inflated_usage("All checked.", 142_000),
        ),
    ];

    assert_eq!(
        prepare_idle_compaction_for_model(&bulky_entries, settings, provider, model)
            .map(|plan| plan.strategy),
        Some(IdleCompactionStrategy::Shake),
        "real local token reclaim above min_reclaim_tokens should select Shake"
    );
}

#[test]
fn current_context_tokens_respects_compaction_boundary_errors_and_model_switches() {
    use pi::model::{AssistantMessage, ContentBlock, Message, StopReason, TextContent, Usage};
    use pi::session::{CompactionEntry, EntryBase, SessionEntry, SessionMessage};

    let provider = "qwen4-local";
    let model = "qwen4-35b-a3b";

    let assistant_entry = |id: &str, p: &str, m: &str, usage: Usage, stop_reason: StopReason| {
        session_message_entry(
            id,
            SessionMessage::Assistant {
                message: AssistantMessage {
                    content: vec![ContentBlock::Text(TextContent::new("ok"))],
                    api: "openai-completions".to_string(),
                    provider: p.to_string(),
                    model: m.to_string(),
                    usage,
                    stop_reason,
                    stop_details: None,
                    error_message: None,
                    timestamp: 0,
                },
            },
        )
    };

    // Before compaction, measured total_tokens is used.
    let pre_compact = vec![
        session_message_entry("u1", user_text_message("hello")),
        assistant_entry(
            "a1",
            provider,
            model,
            Usage {
                input: 199_000,
                output: 1_000,
                total_tokens: 200_000,
                ..Usage::default()
            },
            StopReason::Stop,
        ),
    ];
    assert_eq!(
        current_context_tokens_for_model(&pre_compact, provider, model),
        200_000
    );

    // Immediately after compaction (retaining a1 in kept tail), stale 200k
    // pre-compaction usage MUST NOT leak into the live context reading!
    let mut post_compact = pre_compact;
    post_compact.push(SessionEntry::Compaction(CompactionEntry {
        base: EntryBase {
            id: Some("c1".to_string()),
            parent_id: Some("a1".to_string()),
            timestamp: "2026-01-01T00:00:00.000Z".to_string(),
        },
        summary: "Compact summary of prior work.".to_string(),
        first_kept_entry_id: "u1".to_string(),
        tokens_before: 200_000,
        details: None,
        from_hook: None,
    }));
    let after_compact_tokens = current_context_tokens_for_model(&post_compact, provider, model);
    assert!(
        after_compact_tokens > 0 && after_compact_tokens < 1_000,
        "post-compaction context must ignore stale 200k usage, got {after_compact_tokens}"
    );

    // Once a new assistant reply lands after compaction, its fresh usage wins.
    let mut after_next_turn = post_compact;
    after_next_turn.push(session_message_entry("u2", user_text_message("next")));
    after_next_turn.push(assistant_entry(
        "a2",
        provider,
        model,
        Usage {
            input: 18_000,
            cache_read: 9_500,
            output: 500,
            total_tokens: 28_000,
            ..Usage::default()
        },
        StopReason::Stop,
    ));
    assert_eq!(
        current_context_tokens_for_model(&after_next_turn, provider, model),
        28_000
    );

    // When total_tokens is 0 (e.g. cache-only fields), sum input+output+cache_read+cache_write.
    let cache_only = vec![assistant_entry(
        "a1",
        provider,
        model,
        Usage {
            input: 10_000,
            cache_read: 20_000,
            cache_write: 2_000,
            output: 500,
            total_tokens: 0,
            ..Usage::default()
        },
        StopReason::Stop,
    )];
    assert_eq!(
        current_context_tokens_for_model(&cache_only, provider, model),
        32_500
    );

    // Errored assistant turn with zero usage falls back to local estimate instead of 0.
    let errored = vec![
        session_message_entry(
            "u1",
            user_text_message("investigate parser failure in detail"),
        ),
        assistant_entry("a1", provider, model, Usage::default(), StopReason::Error),
    ];
    assert!(
        current_context_tokens_for_model(&errored, provider, model) > 0,
        "errored turn must not display 0 context"
    );

    // In-memory compacted message list ignores stale pre-compaction usage on kept assistant turn.
    let in_memory_compacted = vec![
        Message::User(pi::model::UserMessage {
            content: pi::model::UserContent::Text(format!(
                "{}Short summary\n</summary>",
                pi::compaction_snap::COMPACTION_SUMMARY_PREFIX
            )),
            timestamp: 0,
        }),
        Message::assistant(AssistantMessage {
            content: vec![ContentBlock::Text(TextContent::new("kept reply"))],
            api: "openai-completions".to_string(),
            provider: provider.to_string(),
            model: model.to_string(),
            usage: Usage {
                input: 199_000,
                output: 1_000,
                total_tokens: 200_000,
                ..Usage::default()
            },
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        }),
    ];
    let in_memory_tokens =
        current_context_tokens_for_messages(&in_memory_compacted, provider, model);
    assert!(
        in_memory_tokens > 0 && in_memory_tokens < 1_000,
        "in-memory post-compaction messages must ignore stale 200k usage, got {in_memory_tokens}"
    );
}

#[test]
fn build_shake_summary_preserves_existing_shake_prefix_without_restacking_header() {
    let make_prep = |previous_summary: Option<String>, user_marker: &str, tool_id: &str| {
        CompactionPreparation {
            first_kept_entry_id: "kept".to_string(),
            messages_to_summarize: vec![
                user_text_message(user_marker),
                assistant_tool_call(tool_id, "bash", serde_json::json!({"command": "echo hi"})),
                tool_result_message(tool_id, "bash", "short ok", None, false),
            ],
            turn_prefix_messages: Vec::new(),
            is_split_turn: false,
            tokens_before: 0,
            retained_tokens: Some(0),
            previous_summary,
            file_ops: FileOperations::default(),
            settings: ResolvedCompactionSettings::default(),
        }
    };

    let s1 = build_shake_summary(&make_prep(None, "TURN-1-USER", "call-1"));
    assert_eq!(s1.matches("## Context Checkpoint (shake)").count(), 1);
    assert!(s1.contains("TURN-1-USER"));

    let s2 = build_shake_summary(&make_prep(Some(s1.clone()), "TURN-2-USER", "call-2"));
    assert!(
        s2.starts_with(&s1),
        "second shake must keep prior shake summary byte-identical as prefix"
    );
    assert_eq!(
        s2.matches("## Context Checkpoint (shake)").count(),
        1,
        "shake header must not be stacked on subsequent shakes: {s2}"
    );
    assert!(
        !s2.contains("## Previous Summary"),
        "subsequent shake must append rather than wrap in Previous Summary: {s2}"
    );
    assert!(s2.contains("TURN-1-USER") && s2.contains("TURN-2-USER"));

    let s3 = build_shake_summary(&make_prep(Some(s2.clone()), "TURN-3-USER", "call-3"));
    assert!(
        s3.starts_with(&s2),
        "third shake must keep prior shake summary byte-identical as prefix"
    );
    assert_eq!(s3.matches("## Context Checkpoint (shake)").count(), 1);
    assert!(s3.contains("TURN-3-USER"));

    // A non-shake prior summary (e.g. from LLM compaction) still gets wrapped
    // once under the shake header, and a later shake appends without re-wrapping.
    let llm_summary = "## Goal\nFix parser\n\n## Progress\nInvestigating".to_string();
    let s_after_llm = build_shake_summary(&make_prep(Some(llm_summary), "TURN-4-USER", "call-4"));
    assert!(s_after_llm.starts_with("## Context Checkpoint (shake)\n"));
    assert!(s_after_llm.contains("## Previous Summary\n\n## Goal\nFix parser"));
    assert!(s_after_llm.contains("TURN-4-USER"));

    let s_after_llm_2 = build_shake_summary(&make_prep(
        Some(s_after_llm.clone()),
        "TURN-5-USER",
        "call-5",
    ));
    assert!(
        s_after_llm_2.starts_with(&s_after_llm),
        "shake after wrapped LLM summary must preserve prefix byte-identically"
    );
    assert_eq!(
        s_after_llm_2
            .matches("## Context Checkpoint (shake)")
            .count(),
        1
    );
    assert!(s_after_llm_2.contains("TURN-5-USER"));
}

mod mid_loop_and_idle_shake {
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use futures::stream;
    use pi::agent::{Agent, AgentConfig, AgentEvent, AgentSession};
    use pi::compaction::{AutoCompactionMode, CompactionRenderMode, ResolvedIdleShakeSettings};
    use pi::config::ResolvedToolOutputClipSettings;
    use pi::model::{
        AssistantMessage, ContentBlock, Message, StopReason, StreamEvent, TextContent, ToolCall,
        Usage, UserContent, UserMessage,
    };
    use pi::provider::{Context, Provider, StreamOptions};
    use pi::session::{CompactionEntry, Session, SessionEntry, SessionMessage};
    use pi::tools::ToolRegistry;

    use super::{
        count_model_tokens, idle_shake_settings, prose_between_tokens, prose_with_at_least_tokens,
        window_for_percent,
    };

    const PROVIDER_ID: &str = "scripted";
    const MODEL_ID: &str = "scripted-model";
    const BULK_MARKER: &str = "BULK-TOOL-MARKER";
    const KEPT_MARKER: &str = "KEPT-TAIL-MARKER";
    const KEPT_TWO_MARKER: &str = "KEPT-TWO-MARKER";
    const FINAL_MARKER: &str = "FINAL-STOP-MARKER";

    #[derive(Clone, Copy)]
    enum SummaryMode {
        Serve,
        Fail,
    }

    #[derive(Clone, Copy)]
    enum FollowUpMode {
        None,
        Hold,
    }

    #[derive(Clone)]
    enum ScriptedTurn {
        Read {
            id: &'static str,
            path: &'static str,
            input_tokens: u64,
            output_tokens: u64,
            cache_read_tokens: u64,
            total_tokens: u64,
        },
        /// Assistant text plus a tool call. The text stays inside the assistant
        /// message, so a non-zero usage total does not count it as trailing.
        TextTool {
            text: String,
            id: &'static str,
            path: &'static str,
            input_tokens: u64,
            output_tokens: u64,
            cache_read_tokens: u64,
            total_tokens: u64,
        },
        Stop {
            text: &'static str,
            input_tokens: u64,
            output_tokens: u64,
            cache_read_tokens: u64,
            total_tokens: u64,
            reason: StopReason,
        },
    }

    #[derive(Clone)]
    struct ContextObservation {
        text_bytes: usize,
        has_bulk: bool,
        has_kept: bool,
        has_kept_two: bool,
        has_final: bool,
        estimated_tokens: u64,
    }

    struct ScriptedProvider {
        turns: Vec<ScriptedTurn>,
        cursor: StdMutex<usize>,
        observations: StdMutex<Vec<ContextObservation>>,
        summary_calls: AtomicUsize,
        fail_summary: bool,
    }

    struct ScriptedCase {
        save_enabled: bool,
        settings: super::ResolvedCompactionSettings,
        files: Vec<(&'static str, String)>,
        turns: Vec<ScriptedTurn>,
        summary: SummaryMode,
        follow_up: FollowUpMode,
        /// Short messages already on the session path. A persisted run whose
        /// pre-run history is longer than the post-compaction transcript drops
        /// the final assistant when persistence trusts `max(start_len, cursor)`.
        seed_messages: usize,
    }

    struct ScriptedRun {
        assistant: AssistantMessage,
        observations: Vec<ContextObservation>,
        events: Vec<AgentEvent>,
        summary_calls: usize,
        session: AgentSession,
        provider: Arc<ScriptedProvider>,
    }

    #[async_trait]
    impl Provider for ScriptedProvider {
        fn name(&self) -> &str {
            PROVIDER_ID
        }

        fn api(&self) -> &str {
            "openai-completions"
        }

        fn model_id(&self) -> &str {
            MODEL_ID
        }

        async fn stream(
            &self,
            context: &Context<'_>,
            _options: &StreamOptions,
        ) -> pi::error::Result<
            Pin<Box<dyn futures::Stream<Item = pi::error::Result<StreamEvent>> + Send>>,
        > {
            if context
                .system_prompt
                .as_deref()
                .is_some_and(|prompt| prompt.contains("context summarization assistant"))
            {
                self.summary_calls.fetch_add(1, Ordering::SeqCst);
                if self.fail_summary {
                    return Err(pi::error::Error::api("summary unavailable"));
                }
                let message = scripted_assistant(
                    vec![ContentBlock::Text(TextContent::new("UNEXPECTED-SUMMARY"))],
                    StopReason::Stop,
                    0,
                    0,
                    0,
                    0,
                );
                return Ok(done_stream(message));
            }

            self.observations
                .lock()
                .expect("observations")
                .push(observe_context(context));
            let turn = {
                let mut cursor = self.cursor.lock().expect("script cursor");
                let turn = self.turns.get(*cursor).cloned().ok_or_else(|| {
                    pi::error::Error::api(format!(
                        "scripted provider has no turn left after {cursor} calls"
                    ))
                })?;
                *cursor = cursor.saturating_add(1);
                turn
            };
            Ok(done_stream(turn_message(turn)))
        }
    }

    fn done_stream(
        message: AssistantMessage,
    ) -> Pin<Box<dyn futures::Stream<Item = pi::error::Result<StreamEvent>> + Send>> {
        let reason = message.stop_reason;
        Box::pin(stream::iter(vec![Ok(StreamEvent::Done {
            reason,
            message,
        })]))
    }

    fn scripted_assistant(
        content: Vec<ContentBlock>,
        stop_reason: StopReason,
        input_tokens: u64,
        output_tokens: u64,
        cache_read_tokens: u64,
        total_tokens: u64,
    ) -> AssistantMessage {
        AssistantMessage {
            content,
            api: "openai-completions".to_string(),
            provider: PROVIDER_ID.to_string(),
            model: MODEL_ID.to_string(),
            stop_reason,
            usage: Usage {
                input: input_tokens,
                output: output_tokens,
                cache_read: cache_read_tokens,
                total_tokens,
                ..Usage::default()
            },
            ..AssistantMessage::default()
        }
    }

    fn read_tool_call(id: &str, path: &str) -> ContentBlock {
        ContentBlock::ToolCall(ToolCall {
            id: id.to_string(),
            name: "read".to_string(),
            arguments: serde_json::json!({ "path": path }),
            thought_signature: None,
        })
    }

    fn turn_message(turn: ScriptedTurn) -> AssistantMessage {
        match turn {
            ScriptedTurn::Read {
                id,
                path,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                total_tokens,
            } => scripted_assistant(
                vec![read_tool_call(id, path)],
                StopReason::ToolUse,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                total_tokens,
            ),
            ScriptedTurn::TextTool {
                text,
                id,
                path,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                total_tokens,
            } => scripted_assistant(
                vec![
                    ContentBlock::Text(TextContent::new(text)),
                    read_tool_call(id, path),
                ],
                StopReason::ToolUse,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                total_tokens,
            ),
            ScriptedTurn::Stop {
                text,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                total_tokens,
                reason,
            } => scripted_assistant(
                vec![ContentBlock::Text(TextContent::new(text))],
                reason,
                input_tokens,
                output_tokens,
                cache_read_tokens,
                total_tokens,
            ),
        }
    }

    fn observe_context(context: &Context<'_>) -> ContextObservation {
        let mut text_bytes: usize = 0;
        let mut has_bulk = false;
        let mut has_kept = false;
        let mut has_kept_two = false;
        let mut has_final = false;
        for message in context.messages.iter() {
            let text = message_text(message);
            text_bytes = text_bytes.saturating_add(text.len());
            has_bulk |= text.contains(BULK_MARKER);
            has_kept |= text.contains(KEPT_MARKER);
            has_kept_two |= text.contains(KEPT_TWO_MARKER);
            has_final |= text.contains(FINAL_MARKER);
        }
        ContextObservation {
            text_bytes,
            has_bulk,
            has_kept,
            has_kept_two,
            has_final,
            estimated_tokens: pi::compaction::estimate_model_context_tokens(
                context.messages.as_ref(),
            ),
        }
    }

    fn message_text(message: &Message) -> String {
        match message {
            Message::User(user) => match &user.content {
                UserContent::Text(text) => text.clone(),
                UserContent::Blocks(blocks) => blocks_text(blocks),
            },
            Message::Assistant(assistant) => blocks_text(&assistant.content),
            Message::ToolResult(result) => blocks_text(&result.content),
            Message::Custom(custom) => custom.content.clone(),
        }
    }

    fn blocks_text(blocks: &[ContentBlock]) -> String {
        let mut text = String::new();
        for block in blocks {
            match block {
                ContentBlock::Text(part) => text.push_str(&part.text),
                ContentBlock::ToolCall(call) => {
                    text.push_str(&call.id);
                    text.push(' ');
                    text.push_str(&call.name);
                }
                ContentBlock::Thinking(_)
                | ContentBlock::Image(_)
                | ContentBlock::Media(_)
                | ContentBlock::RedactedThinking(_) => {}
            }
        }
        text
    }

    fn mid_loop_settings(mode: AutoCompactionMode) -> super::ResolvedCompactionSettings {
        // `reserve_tokens: 0` keeps the 85% threshold at exactly 8_500. The
        // default reserve is larger than this window and would collapse the
        // trigger to zero. Idle shake stays off so a failed or successful
        // mid-loop pass is the only auto-compaction event.
        super::ResolvedCompactionSettings {
            enabled: true,
            context_window_tokens: 10_000,
            reserve_tokens: 0,
            keep_recent_tokens: 1_000,
            threshold_tokens: None,
            threshold_percent: Some(85.0),
            shake_target_headroom_percent: 15.0,
            idle_shake: ResolvedIdleShakeSettings {
                enabled: false,
                ..ResolvedIdleShakeSettings::default()
            },
            method_order: None,
            mode,
            render_mode: CompactionRenderMode::Text,
        }
    }

    fn mid_loop_files() -> Vec<(&'static str, String)> {
        let bulk = prose_between_tokens(BULK_MARKER, 3_000, 4_500, PROVIDER_ID, MODEL_ID);
        let kept = prose_between_tokens(KEPT_MARKER, 1_400, 2_200, PROVIDER_ID, MODEL_ID);
        assert!(
            bulk.len() < 24_576 && kept.len() < 24_576,
            "mid-loop fixtures must stay readable even if clipping were left on: bulk {} kept {}",
            bulk.len(),
            kept.len()
        );
        vec![
            ("bulk.txt", bulk),
            ("kept.txt", kept),
            ("kept-two.txt", KEPT_TWO_MARKER.to_string()),
        ]
    }

    fn mid_loop_turns() -> Vec<ScriptedTurn> {
        vec![
            ScriptedTurn::Read {
                id: "call-bulk",
                path: "bulk.txt",
                input_tokens: 100,
                output_tokens: 0,
                cache_read_tokens: 0,
                total_tokens: 0,
            },
            ScriptedTurn::Read {
                id: "call-kept",
                path: "kept.txt",
                input_tokens: 8_600,
                output_tokens: 0,
                cache_read_tokens: 0,
                total_tokens: 0,
            },
            ScriptedTurn::Read {
                id: "call-kept-two",
                path: "kept-two.txt",
                input_tokens: 200,
                output_tokens: 0,
                cache_read_tokens: 0,
                total_tokens: 0,
            },
            ScriptedTurn::Stop {
                text: FINAL_MARKER,
                input_tokens: 50,
                output_tokens: 0,
                cache_read_tokens: 0,
                total_tokens: 0,
                reason: StopReason::Stop,
            },
        ]
    }

    fn run_scripted(case: ScriptedCase) -> ScriptedRun {
        let temp = tempfile::tempdir().expect("tempdir");
        for (name, contents) in &case.files {
            std::fs::write(temp.path().join(name), contents).expect("write fixture");
        }
        let mut stored = if case.save_enabled {
            Session::create_with_dir(Some(temp.path().join("sessions")))
        } else {
            Session::in_memory()
        };
        for index in 0..case.seed_messages {
            stored.append_model_message(Message::User(UserMessage {
                content: UserContent::Text(format!("seed-{index}")),
                timestamp: 0,
            }));
        }
        let provider = Arc::new(ScriptedProvider {
            turns: case.turns,
            cursor: StdMutex::new(0),
            observations: StdMutex::new(Vec::new()),
            summary_calls: AtomicUsize::new(0),
            fail_summary: matches!(case.summary, SummaryMode::Fail),
        });
        let mut agent = Agent::new(
            Arc::clone(&provider) as Arc<dyn Provider>,
            ToolRegistry::new(&["read"], temp.path(), None),
            AgentConfig::default(),
        );
        agent.set_tool_output_clip(ResolvedToolOutputClipSettings {
            enabled: false,
            max_bytes: 24_576,
            max_lines: 300,
        });
        let mut session = AgentSession::new(
            agent,
            Arc::new(asupersync::sync::Mutex::new(stored)),
            case.save_enabled,
            case.settings,
        );
        if matches!(case.follow_up, FollowUpMode::Hold) {
            session.agent.set_automatic_queue_dispatch(true, false);
            session.agent.queue_follow_up(Message::User(UserMessage {
                content: UserContent::Text("FOLLOW-UP-STAYS-QUEUED".to_string()),
                timestamp: 0,
            }));
        }
        let events = Arc::new(StdMutex::new(Vec::new()));
        let recorded = Arc::clone(&events);
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        let assistant = runtime
            .block_on(
                session.run_text("Read the sample files".to_string(), move |event| {
                    recorded.lock().expect("events").push(event);
                }),
            )
            .unwrap_or_else(|err| panic!("scripted run failed: {err}"));
        let observations = provider.observations.lock().expect("observations").clone();
        let summary_calls = provider.summary_calls.load(Ordering::SeqCst);
        let events = events.lock().expect("events").clone();
        ScriptedRun {
            assistant,
            observations,
            events,
            summary_calls,
            session,
            provider,
        }
    }

    fn continue_scripted(run: &mut ScriptedRun, input: &str) -> AssistantMessage {
        let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
            .build()
            .expect("runtime");
        runtime
            .block_on(run.session.run_text(input.to_string(), |_| {}))
            .unwrap_or_else(|err| panic!("continued scripted run failed: {err}"))
    }

    fn auto_starts(events: &[AgentEvent]) -> Vec<&str> {
        events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::AutoCompactionStart { reason } => Some(reason.as_str()),
                _ => None,
            })
            .collect()
    }

    fn auto_ends(events: &[AgentEvent]) -> Vec<(bool, bool, Option<&str>)> {
        events
            .iter()
            .filter_map(|event| match event {
                AgentEvent::AutoCompactionEnd {
                    aborted,
                    will_retry,
                    error_message,
                    ..
                } => Some((*aborted, *will_retry, error_message.as_deref())),
                _ => None,
            })
            .collect()
    }

    fn session_entries(session: &AgentSession) -> Vec<SessionEntry> {
        session
            .session
            .try_lock()
            .expect("session lock")
            .entries
            .clone()
    }

    fn compaction_entries(entries: &[SessionEntry]) -> Vec<&CompactionEntry> {
        entries
            .iter()
            .filter_map(|entry| match entry {
                SessionEntry::Compaction(compaction) => Some(compaction),
                SessionEntry::Message(_)
                | SessionEntry::ModelChange(_)
                | SessionEntry::ThinkingLevelChange(_)
                | SessionEntry::BranchSummary(_)
                | SessionEntry::Label(_)
                | SessionEntry::SessionInfo(_)
                | SessionEntry::Custom(_) => None,
            })
            .collect()
    }

    fn count_tool_id(entries: &[SessionEntry], id: &str) -> usize {
        entries
            .iter()
            .filter(|entry| match entry {
                SessionEntry::Message(message) => match &message.message {
                    SessionMessage::Assistant { message } => {
                        message.content.iter().any(|block| match block {
                            ContentBlock::ToolCall(call) => call.id == id,
                            ContentBlock::Text(_)
                            | ContentBlock::Thinking(_)
                            | ContentBlock::Image(_)
                            | ContentBlock::Media(_)
                            | ContentBlock::RedactedThinking(_) => false,
                        })
                    }
                    SessionMessage::User { .. }
                    | SessionMessage::ToolResult { .. }
                    | SessionMessage::Custom { .. }
                    | SessionMessage::BashExecution { .. }
                    | SessionMessage::BranchSummary { .. }
                    | SessionMessage::CompactionSummary { .. } => false,
                },
                SessionEntry::Compaction(_)
                | SessionEntry::ModelChange(_)
                | SessionEntry::ThinkingLevelChange(_)
                | SessionEntry::BranchSummary(_)
                | SessionEntry::Label(_)
                | SessionEntry::SessionInfo(_)
                | SessionEntry::Custom(_) => false,
            })
            .count()
    }

    fn count_message_text(entries: &[SessionEntry], needle: &str) -> usize {
        entries
            .iter()
            .filter(|entry| match entry {
                SessionEntry::Message(message) => {
                    session_message_contains(&message.message, needle)
                }
                SessionEntry::Compaction(_)
                | SessionEntry::ModelChange(_)
                | SessionEntry::ThinkingLevelChange(_)
                | SessionEntry::BranchSummary(_)
                | SessionEntry::Label(_)
                | SessionEntry::SessionInfo(_)
                | SessionEntry::Custom(_) => false,
            })
            .count()
    }

    fn session_message_contains(message: &SessionMessage, needle: &str) -> bool {
        match message {
            SessionMessage::User { content, .. } => match content {
                UserContent::Text(text) => text.contains(needle),
                UserContent::Blocks(blocks) => blocks_text(blocks).contains(needle),
            },
            SessionMessage::Assistant { message } => blocks_text(&message.content).contains(needle),
            SessionMessage::ToolResult { content, .. } => blocks_text(content).contains(needle),
            SessionMessage::Custom { content, .. } => content.contains(needle),
            SessionMessage::BashExecution {
                command, output, ..
            } => command.contains(needle) || output.contains(needle),
            SessionMessage::BranchSummary { summary, .. }
            | SessionMessage::CompactionSummary { summary, .. } => summary.contains(needle),
        }
    }

    fn assert_turn_three_compacted(run: &ScriptedRun) {
        assert_eq!(run.observations.len(), 4, "four provider iterations");
        assert!(
            run.observations[1].has_bulk,
            "turn 2 still carries the bulky tool result"
        );
        assert!(
            !run.observations[2].has_bulk,
            "turn 3 must receive the compacted context without the bulky tool body"
        );
        assert!(run.observations[2].has_kept, "turn 3 keeps the recent tail");
        assert!(
            run.observations[2].text_bytes < run.observations[1].text_bytes,
            "turn 3 context is {} bytes, turn 2 is {} bytes",
            run.observations[2].text_bytes,
            run.observations[1].text_bytes
        );
        assert!(
            run.observations[3].has_kept_two,
            "the turn after compaction still sees the kept-two read"
        );
        assert!(!run.observations[3].has_final);
        assert_eq!(run.summary_calls, 0);
        assert_eq!(auto_starts(&run.events), ["mid_loop_threshold"]);
        assert_eq!(auto_ends(&run.events), [(false, false, None)]);
    }

    fn live_messages_contain(session: &AgentSession, needle: &str) -> bool {
        live_marker_count(session, needle) > 0
    }

    fn live_marker_count(session: &AgentSession, needle: &str) -> usize {
        session
            .agent
            .messages()
            .iter()
            .filter(|message| message_text(message).contains(needle))
            .count()
    }

    fn idle_turns(stop_reason: StopReason) -> Vec<ScriptedTurn> {
        idle_turns_with_usage(stop_reason, 0, 0)
    }

    /// `total_tokens` is what preparation and the mid-loop gate prefer. A small
    /// `input` under a large total matches a cache-heavy provider response.
    /// Zero totals fall back to the heuristic.
    fn idle_turns_with_usage(
        stop_reason: StopReason,
        input_tokens: u64,
        total_tokens: u64,
    ) -> Vec<ScriptedTurn> {
        vec![
            ScriptedTurn::Read {
                id: "call-bulk",
                path: "idle-bulk.txt",
                input_tokens: 0,
                output_tokens: 0,
                cache_read_tokens: 0,
                total_tokens: 0,
            },
            ScriptedTurn::Read {
                id: "call-kept",
                path: "idle-kept.txt",
                input_tokens: 0,
                output_tokens: 0,
                cache_read_tokens: 0,
                total_tokens: 0,
            },
            ScriptedTurn::Stop {
                text: FINAL_MARKER,
                input_tokens,
                output_tokens: 0,
                cache_read_tokens: 0,
                total_tokens,
                reason: stop_reason,
            },
        ]
    }

    #[test]
    fn mid_loop_autocompaction_triggers_at_85_percent_and_avoids_400() {
        let run = run_scripted(ScriptedCase {
            save_enabled: true,
            settings: mid_loop_settings(AutoCompactionMode::ShakeFirst),
            files: mid_loop_files(),
            turns: mid_loop_turns(),
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 30,
        });
        assert_eq!(run.assistant.stop_reason, StopReason::Stop);
        assert_turn_three_compacted(&run);
        let entries = session_entries(&run.session);
        let compactions = compaction_entries(&entries);
        assert_eq!(compactions.len(), 1, "one saved compaction entry");
        assert_eq!(
            compactions[0]
                .details
                .as_ref()
                .and_then(|details| details.get("mode"))
                .and_then(serde_json::Value::as_str),
            Some("shake")
        );
        assert_eq!(count_tool_id(&entries, "call-bulk"), 1);
        assert_eq!(count_tool_id(&entries, "call-kept"), 1);
        assert_eq!(count_tool_id(&entries, "call-kept-two"), 1);
        assert_eq!(count_message_text(&entries, FINAL_MARKER), 1);
        assert_eq!(count_message_text(&entries, KEPT_MARKER), 1);
        assert_eq!(count_message_text(&entries, BULK_MARKER), 1);
    }

    #[test]
    fn mid_loop_autocompaction_works_in_memory_when_save_disabled() {
        let mut turns = mid_loop_turns();
        turns.push(ScriptedTurn::Stop {
            text: "SECOND-TURN-MARKER",
            input_tokens: 20,
            output_tokens: 0,
            cache_read_tokens: 0,
            total_tokens: 0,
            reason: StopReason::Stop,
        });
        let mut run = run_scripted(ScriptedCase {
            save_enabled: false,
            settings: mid_loop_settings(AutoCompactionMode::ShakeFirst),
            files: mid_loop_files(),
            turns,
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(run.assistant.stop_reason, StopReason::Stop);
        assert_turn_three_compacted(&run);
        let cursor = run.session.agent.turn_checkpoint_cursor();
        assert!(cursor > 0);
        assert!(cursor <= run.session.agent.messages().len());
        assert_eq!(
            compaction_entries(&session_entries(&run.session)).len(),
            1,
            "in-memory compaction stays on the session"
        );
        assert!(!live_messages_contain(&run.session, BULK_MARKER));
        assert!(live_messages_contain(&run.session, KEPT_MARKER));

        let second = continue_scripted(&mut run, "Continue after compaction");
        assert_eq!(second.stop_reason, StopReason::Stop);
        let observations = run
            .provider
            .observations
            .lock()
            .expect("observations")
            .clone();
        let latest = observations
            .last()
            .expect("second turn records a provider context");
        assert!(
            !latest.has_bulk,
            "second turn must not resurrect the bulky tool result"
        );
        assert!(latest.has_kept, "second turn keeps the retained tail");
        assert!(
            latest.has_final,
            "second turn still sees the completed turn after the compaction cut"
        );
        assert!(!live_messages_contain(&run.session, BULK_MARKER));
        assert!(live_messages_contain(&run.session, KEPT_MARKER));
        assert_eq!(live_marker_count(&run.session, KEPT_MARKER), 1);
    }

    #[test]
    fn mid_loop_compaction_failure_emits_error_and_continues_to_provider() {
        let mut turns = mid_loop_turns();
        turns.truncate(3);
        turns[2] = ScriptedTurn::Stop {
            text: FINAL_MARKER,
            input_tokens: 50,
            output_tokens: 0,
            cache_read_tokens: 0,
            total_tokens: 0,
            reason: StopReason::Stop,
        };
        let run = run_scripted(ScriptedCase {
            save_enabled: true,
            settings: mid_loop_settings(AutoCompactionMode::Summary),
            files: mid_loop_files(),
            turns,
            summary: SummaryMode::Fail,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(run.assistant.stop_reason, StopReason::Stop);
        assert_eq!(run.summary_calls, 1, "one summary attempt on that boundary");
        assert_eq!(
            run.observations.len(),
            3,
            "the next provider turn still runs"
        );
        assert!(run.observations[2].has_bulk);
        assert_eq!(auto_starts(&run.events), ["mid_loop_threshold"]);
        let ends = auto_ends(&run.events);
        assert_eq!(ends.len(), 1);
        assert!(!ends[0].0, "not aborted");
        assert!(!ends[0].1, "no retry");
        assert!(
            ends[0].2.is_some(),
            "AutoCompactionEnd carries the compaction error"
        );
        assert!(compaction_entries(&session_entries(&run.session)).is_empty());
    }

    #[test]
    fn mid_loop_cache_heavy_usage_compacts_when_heuristic_differs_from_total_tokens() {
        let bulk = prose_between_tokens(BULK_MARKER, 3_000, 4_500, PROVIDER_ID, MODEL_ID);
        let kept = prose_with_at_least_tokens(KEPT_MARKER, 12_000, PROVIDER_ID, MODEL_ID);
        let run = run_scripted(ScriptedCase {
            save_enabled: true,
            settings: mid_loop_settings(AutoCompactionMode::ShakeFirst),
            files: vec![
                ("bulk.txt", bulk),
                ("kept-two.txt", KEPT_TWO_MARKER.to_string()),
                ("probe.txt", "probe".to_string()),
            ],
            turns: vec![
                ScriptedTurn::Read {
                    id: "call-bulk",
                    path: "bulk.txt",
                    input_tokens: 100,
                    output_tokens: 0,
                    cache_read_tokens: 0,
                    total_tokens: 100,
                },
                ScriptedTurn::TextTool {
                    text: kept,
                    id: "call-kept-two",
                    path: "kept-two.txt",
                    input_tokens: 200,
                    output_tokens: 0,
                    cache_read_tokens: 0,
                    total_tokens: 200,
                },
                ScriptedTurn::Read {
                    id: "call-probe",
                    path: "probe.txt",
                    input_tokens: 110,
                    output_tokens: 5,
                    cache_read_tokens: 8_500,
                    total_tokens: 8_615,
                },
                ScriptedTurn::Stop {
                    text: FINAL_MARKER,
                    input_tokens: 20,
                    output_tokens: 0,
                    cache_read_tokens: 0,
                    total_tokens: 20,
                    reason: StopReason::Stop,
                },
            ],
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(run.assistant.stop_reason, StopReason::Stop);
        assert_eq!(run.observations.len(), 4, "four provider iterations");
        assert!(
            run.observations[1].has_bulk,
            "the turn before the cache-heavy response still carries the bulky tool result"
        );
        assert!(
            run.observations[2].has_bulk && run.observations[2].has_kept,
            "the cache-heavy request still sees both the bulky result and the retained text"
        );
        assert_ne!(
            run.observations[2].estimated_tokens, 8_615,
            "heuristic pre-compaction size must differ from measured usage"
        );
        assert!(
            !run.observations[3].has_bulk,
            "the turn after the 85% boundary receives the compacted context"
        );
        assert!(
            run.observations[3].has_kept,
            "compaction keeps the recent assistant text"
        );
        assert!(
            run.observations[3].estimated_tokens >= 8_615,
            "rebuilt heuristic {} would lose a comparison against measured usage 8615",
            run.observations[3].estimated_tokens
        );
        assert!(
            run.observations[3].estimated_tokens < run.observations[2].estimated_tokens,
            "rebuilt heuristic {} is not below the pre-compaction heuristic {}",
            run.observations[3].estimated_tokens,
            run.observations[2].estimated_tokens
        );
        assert_eq!(run.summary_calls, 0);
        assert_eq!(auto_starts(&run.events), ["mid_loop_threshold"]);
        assert_eq!(auto_ends(&run.events), [(false, false, None)]);
        let entries = session_entries(&run.session);
        let compactions = compaction_entries(&entries);
        assert_eq!(compactions.len(), 1, "the boundary compaction was saved");
        assert_eq!(
            compactions[0]
                .details
                .as_ref()
                .and_then(|details| details.get("mode"))
                .and_then(serde_json::Value::as_str),
            Some("shake")
        );
    }

    #[test]
    fn idle_adaptive_shake_commits_when_above_floors_and_skips_when_small_or_queued() {
        let bulk = prose_with_at_least_tokens(BULK_MARKER, 40_000, PROVIDER_ID, MODEL_ID);
        let kept = prose_with_at_least_tokens(KEPT_MARKER, 800, PROVIDER_ID, MODEL_ID);
        assert!(
            bulk.len() < 900_000,
            "idle bulk must stay under the read tool byte cap, got {}",
            bulk.len()
        );
        let counted = count_model_tokens("Read the sample files", PROVIDER_ID, MODEL_ID)
            + count_model_tokens(&bulk, PROVIDER_ID, MODEL_ID)
            + count_model_tokens(&kept, PROVIDER_ID, MODEL_ID);
        let settings = idle_shake_settings(window_for_percent(counted, 55.0));
        let files = vec![("idle-bulk.txt", bulk), ("idle-kept.txt", kept)];

        let committed = run_scripted(ScriptedCase {
            save_enabled: true,
            settings: settings.clone(),
            files: files.clone(),
            // Preparation and the mid-loop gate both prefer `total_tokens`.
            // This total is about 55% of the window, above the idle floors
            // and below the automatic trigger. Earlier turns report zero
            // usage and fall back to the heuristic of the same span.
            turns: idle_turns_with_usage(StopReason::Stop, 200, counted),
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(committed.assistant.stop_reason, StopReason::Stop);
        assert_eq!(committed.observations.len(), 3);
        assert_eq!(
            committed.summary_calls, 0,
            "bulky idle turn uses zero-LLM shake"
        );
        assert_eq!(auto_starts(&committed.events), ["idle_compaction"]);
        assert_eq!(auto_ends(&committed.events), [(false, false, None)]);
        let committed_entries = session_entries(&committed.session);
        let compactions = compaction_entries(&committed_entries);
        assert_eq!(compactions.len(), 1);
        assert_eq!(
            compactions[0]
                .details
                .as_ref()
                .and_then(|details| details.get("mode"))
                .and_then(serde_json::Value::as_str),
            Some("shake")
        );
        assert!(live_messages_contain(
            &committed.session,
            pi::compaction_snap::COMPACTION_SUMMARY_PREFIX
        ));
        assert!(live_messages_contain(&committed.session, KEPT_MARKER));
        assert!(!live_messages_contain(&committed.session, BULK_MARKER));

        let queued = run_scripted(ScriptedCase {
            save_enabled: true,
            settings: settings.clone(),
            files: files.clone(),
            turns: idle_turns(StopReason::Stop),
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::Hold,
            seed_messages: 0,
        });
        assert_eq!(queued.session.agent.queued_message_count(), 1);
        assert_idle_skipped(&queued);
        assert!(live_messages_contain(&queued.session, BULK_MARKER));

        let errored = run_scripted(ScriptedCase {
            save_enabled: true,
            settings: settings.clone(),
            files: files.clone(),
            turns: idle_turns(StopReason::Error),
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(errored.assistant.stop_reason, StopReason::Error);
        assert_idle_skipped(&errored);
        assert!(live_messages_contain(&errored.session, BULK_MARKER));

        let aborted = run_scripted(ScriptedCase {
            save_enabled: true,
            settings,
            files,
            turns: idle_turns(StopReason::Aborted),
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(aborted.assistant.stop_reason, StopReason::Aborted);
        assert_idle_skipped(&aborted);
        assert!(live_messages_contain(&aborted.session, BULK_MARKER));

        let small = run_scripted(ScriptedCase {
            save_enabled: true,
            settings: idle_shake_settings(200_000),
            files: vec![
                ("idle-bulk.txt", "tiny bulk".to_string()),
                ("idle-kept.txt", "tiny kept".to_string()),
            ],
            turns: idle_turns(StopReason::Stop),
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(small.assistant.stop_reason, StopReason::Stop);
        assert_idle_skipped(&small);

        let mut inflated_settings = idle_shake_settings(256_000);
        inflated_settings.keep_recent_tokens = 500;
        inflated_settings.idle_shake = ResolvedIdleShakeSettings {
            enabled: true,
            min_context_percent: 45.0,
            min_reclaim_tokens: 8_000,
            min_reclaim_percent: 0.0,
        };
        let inflated_small = run_scripted(ScriptedCase {
            save_enabled: true,
            settings: inflated_settings,
            files: vec![
                ("idle-bulk.txt", "small-line\n".repeat(70)),
                ("idle-kept.txt", "tiny kept".to_string()),
            ],
            turns: idle_turns_with_usage(StopReason::Stop, 200, 127_559),
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(inflated_small.assistant.stop_reason, StopReason::Stop);
        assert_idle_skipped(&inflated_small);
    }

    #[test]
    fn idle_boundary_compaction_runs_normal_summary_when_over_15_percent_without_bulky_tools() {
        // Prose-heavy session over 15% of the window with only tiny tool results:
        // must trigger normal LLM compaction (not shake, and not skip).
        let long_prose =
            prose_with_at_least_tokens("PROSE-DISCUSSION ", 12_000, PROVIDER_ID, MODEL_ID);
        let kept = prose_with_at_least_tokens(KEPT_MARKER, 800, PROVIDER_ID, MODEL_ID);
        let counted = count_model_tokens(&long_prose, PROVIDER_ID, MODEL_ID)
            + count_model_tokens(&kept, PROVIDER_ID, MODEL_ID)
            + 500;
        // Place context around 20% of the window (well above 15%, below 85%).
        let mut settings = idle_shake_settings(window_for_percent(counted, 20.0));
        settings.idle_shake = ResolvedIdleShakeSettings::default();
        assert!(
            (settings.idle_shake.min_context_percent - 15.0).abs() < f64::EPSILON,
            "default idle compaction threshold must be 15%"
        );

        let run = run_scripted(ScriptedCase {
            save_enabled: true,
            settings,
            files: vec![
                ("idle-bulk.txt", "short ok".to_string()),
                ("idle-kept.txt", kept),
            ],
            turns: vec![
                ScriptedTurn::TextTool {
                    text: long_prose,
                    id: "call-1",
                    path: "idle-bulk.txt",
                    input_tokens: 0,
                    output_tokens: 0,
                    cache_read_tokens: 0,
                    total_tokens: 0,
                },
                ScriptedTurn::Read {
                    id: "call-2",
                    path: "idle-kept.txt",
                    input_tokens: 0,
                    output_tokens: 0,
                    cache_read_tokens: 0,
                    total_tokens: 0,
                },
                ScriptedTurn::Stop {
                    text: FINAL_MARKER,
                    input_tokens: counted.saturating_sub(200),
                    output_tokens: 200,
                    cache_read_tokens: 0,
                    total_tokens: counted,
                    reason: StopReason::Stop,
                },
            ],
            summary: SummaryMode::Serve,
            follow_up: FollowUpMode::None,
            seed_messages: 0,
        });
        assert_eq!(run.assistant.stop_reason, StopReason::Stop);
        assert_eq!(
            run.summary_calls, 1,
            "prose-heavy idle turn must use normal LLM compaction"
        );
        assert_eq!(auto_starts(&run.events), ["idle_compaction"]);
        assert_eq!(auto_ends(&run.events), [(false, false, None)]);
        let run_entries = session_entries(&run.session);
        let compactions = compaction_entries(&run_entries);
        assert_eq!(compactions.len(), 1);
        assert_ne!(
            compactions[0]
                .details
                .as_ref()
                .and_then(|details| details.get("mode"))
                .and_then(serde_json::Value::as_str),
            Some("shake"),
            "normal compaction must not be tagged as shake"
        );
    }

    #[test]
    fn ui_events_emit_live_context_usage_updates_on_message_and_compaction_end() {
        let assistant = AssistantMessage {
            content: vec![ContentBlock::Text(TextContent::new("done"))],
            api: "openai-completions".to_string(),
            provider: "qwen4-local".to_string(),
            model: "qwen4-35b-a3b".to_string(),
            usage: Usage {
                input: 30_000,
                cache_read: 11_000,
                output: 1_000,
                total_tokens: 42_000,
                ..Usage::default()
            },
            stop_reason: StopReason::Stop,
            stop_details: None,
            error_message: None,
            timestamp: 0,
        };
        let msg_end = pi::interactive_ftui::agent_event_to_pi_msgs(&AgentEvent::MessageEnd {
            message: Message::assistant(assistant),
        });
        assert!(
            msg_end
                .iter()
                .any(|msg| matches!(msg, pi::interactive::PiMsg::ContextUsageUpdated(42_000))),
            "MessageEnd with non-zero usage must emit ContextUsageUpdated(42_000), got {msg_end:?}"
        );

        let compact_end =
            pi::interactive_ftui::agent_event_to_pi_msgs(&AgentEvent::AutoCompactionEnd {
                result: Some(serde_json::json!({
                    "summary": "short",
                    "firstKeptEntryId": "e1",
                    "tokensBefore": 120_000,
                    "tokensAfter": 14_500
                })),
                aborted: false,
                will_retry: false,
                error_message: None,
            });
        assert!(
            compact_end
                .iter()
                .any(|msg| matches!(msg, pi::interactive::PiMsg::ContextUsageUpdated(14_500))),
            "AutoCompactionEnd with tokensAfter must emit ContextUsageUpdated(14_500), got {compact_end:?}"
        );

        let manual_end =
            pi::interactive_ftui::agent_event_to_pi_msgs(&AgentEvent::ManualCompactionEnd {
                result: Some(serde_json::json!({
                    "summary": "short",
                    "firstKeptEntryId": "e1",
                    "tokensBefore": 120_000,
                    "tokensAfter": 9_200
                })),
                aborted: false,
                skipped: Some(false),
                error_message: None,
            });
        assert!(
            manual_end
                .iter()
                .any(|msg| matches!(msg, pi::interactive::PiMsg::ContextUsageUpdated(9_200))),
            "ManualCompactionEnd with tokensAfter must emit ContextUsageUpdated(9_200), got {manual_end:?}"
        );
    }

    fn assert_idle_skipped(run: &ScriptedRun) {
        assert!(
            auto_starts(&run.events).is_empty(),
            "{:?}",
            auto_starts(&run.events)
        );
        assert!(auto_ends(&run.events).is_empty());
        assert!(compaction_entries(&session_entries(&run.session)).is_empty());
        assert_eq!(run.summary_calls, 0);
    }
}

#[test]
fn is_context_overflow_matches_configured_context_limit_error() {
    let msg = r#"OpenAI API error (HTTP 400): {"error":{"message":"prompt length (232191) plus max output tokens (32768) exceeds configured context limit of 262144 tokens","type":"invalid_request_error"}}"#;
    assert!(
        pi::error::is_context_overflow(msg, None, None),
        "expected is_context_overflow to match local server configured context limit wording"
    );
}

#[test]
fn openai_stream_surfaces_midstream_error_frame_on_eof_without_done() {
    use futures::StreamExt as _;
    use pi::model::{ContentBlock, Message, StopReason, StreamEvent, UserContent, UserMessage};
    use pi::provider::{Context, Provider as _, StreamOptions};
    use pi::providers::openai::OpenAIProvider;
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock sse server");
    let addr = listener.local_addr().expect("local addr");
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut req_buf = [0u8; 4096];
        let _ = stream.read(&mut req_buf);
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"partial thinking\",\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"edit\",\"arguments\":\"{\\\"path\\\":\\\"a.md\\\"}\"}}]}}]}\n\n",
            "data: {\"error\":{\"message\":\"incomplete <think> block\",\"type\":\"server_error\"}}\n\n"
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(response.as_bytes()).expect("write sse");
        let _ = stream.flush();
    });

    let provider = OpenAIProvider::new("qwen4-35b-a3b")
        .with_provider_name("qwen4-local")
        .with_base_url(format!("http://{addr}/v1/chat/completions"));
    let context = Context::owned(
        None,
        vec![Message::User(UserMessage {
            content: UserContent::Text("hello".to_string()),
            timestamp: 1,
        })],
        Vec::new(),
    );
    let options = StreamOptions {
        api_key: Some("test-key".to_string()),
        ..StreamOptions::default()
    };

    let runtime = asupersync::runtime::RuntimeBuilder::current_thread()
        .build()
        .expect("runtime");
    let events: Vec<StreamEvent> = runtime.block_on(async {
        let mut stream = provider
            .stream(&context, &options)
            .await
            .expect("open sse stream");
        let mut out = Vec::new();
        while let Some(item) = stream.next().await {
            let ev = item.expect("mid-stream provider error must surface in Done, not Err(EOF)");
            out.push(ev);
        }
        out
    });
    server.join().expect("server thread");

    let Some(StreamEvent::Done { reason, message }) = events.last() else {
        panic!("expected terminal Done event with StopReason::Error, got {events:?}");
    };
    assert_eq!(*reason, StopReason::Error);
    assert_eq!(message.stop_reason, StopReason::Error);
    assert_eq!(
        message.error_message.as_deref(),
        Some("incomplete <think> block")
    );
    assert!(
        message.content.iter().any(|b| matches!(
            b,
            ContentBlock::Thinking(t) if t.thinking == "partial thinking"
        )),
        "partial thinking delivered before the error must be retained"
    );
    assert!(
        !events
            .iter()
            .any(|ev| matches!(ev, StreamEvent::ToolCallEnd { .. })),
        "staged tool calls must be withheld after a mid-stream error"
    );
}

#[test]
fn openai_build_request_skips_errored_and_aborted_assistant_messages_and_non_object_tool_calls() {
    use pi::model::{
        AssistantMessage, ContentBlock, Message, StopReason, TextContent, ToolCall, Usage,
        UserContent, UserMessage,
    };
    use pi::provider::{Context, StreamOptions};
    use pi::providers::openai::OpenAIProvider;

    let provider = OpenAIProvider::new("qwen4-35b-a3b").with_provider_name("qwen4-local");
    let make_assistant = |stop_reason: StopReason, content: Vec<ContentBlock>| {
        Message::assistant(AssistantMessage {
            content,
            api: "openai-completions".to_string(),
            provider: "qwen4-local".to_string(),
            model: "qwen4-35b-a3b".to_string(),
            usage: Usage::default(),
            stop_reason,
            error_message: (stop_reason == StopReason::Error)
                .then(|| "API error: Invalid OpenAI tool call".to_string()),
            timestamp: 2,
            stop_details: None,
        })
    };

    let context = Context::owned(
        None,
        vec![
            Message::User(UserMessage {
                content: UserContent::Text("first".to_string()),
                timestamp: 1,
            }),
            make_assistant(
                StopReason::Error,
                vec![
                    ContentBlock::Text(TextContent::new("partial before error")),
                    ContentBlock::ToolCall(ToolCall {
                        id: "call_err".to_string(),
                        name: "bash".to_string(),
                        arguments: serde_json::Value::Null,
                        thought_signature: None,
                    }),
                ],
            ),
            make_assistant(
                StopReason::Aborted,
                vec![
                    ContentBlock::Text(TextContent::new("aborted turn")),
                    ContentBlock::ToolCall(ToolCall {
                        id: "call_abort".to_string(),
                        name: "bash".to_string(),
                        arguments: serde_json::json!({"command": "ls"}),
                        thought_signature: None,
                    }),
                ],
            ),
            make_assistant(
                StopReason::Stop,
                vec![
                    ContentBlock::Text(TextContent::new("good turn")),
                    ContentBlock::ToolCall(ToolCall {
                        id: "call_null".to_string(),
                        name: "bash".to_string(),
                        arguments: serde_json::Value::Null,
                        thought_signature: None,
                    }),
                    ContentBlock::ToolCall(ToolCall {
                        id: "call_ok".to_string(),
                        name: "bash".to_string(),
                        arguments: serde_json::json!({"command": "pwd"}),
                        thought_signature: None,
                    }),
                ],
            ),
            Message::User(UserMessage {
                content: UserContent::Text("continue".to_string()),
                timestamp: 5,
            }),
        ],
        Vec::new(),
    );

    let body = serde_json::to_value(provider.build_request(&context, &StreamOptions::default()))
        .expect("serialize openai request");
    let messages = body["messages"].as_array().expect("messages array");
    assert_eq!(
        messages.len(),
        3,
        "Error and Aborted assistant messages must not be replayed; got {messages:?}"
    );
    assert_eq!(messages[0]["role"], "user");
    assert_eq!(messages[0]["content"], "first");
    assert_eq!(messages[1]["role"], "assistant");
    assert_eq!(messages[1]["content"], "good turn");
    let tool_calls = messages[1]["tool_calls"]
        .as_array()
        .expect("valid tool_calls array");
    assert_eq!(
        tool_calls.len(),
        1,
        "non-object tool call arguments must be dropped; got {tool_calls:?}"
    );
    assert_eq!(tool_calls[0]["id"], "call_ok");
    assert_eq!(
        tool_calls[0]["function"]["arguments"],
        r#"{"command":"pwd"}"#
    );
    assert_eq!(messages[2]["role"], "user");
    assert_eq!(messages[2]["content"], "continue");
}
