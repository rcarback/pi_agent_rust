use std::path::PathBuf;

use pi::agent::{
    MAX_TOOL_ITERATIONS_DEFAULT, MAX_TOOL_ITERATIONS_UNLIMITED, clamp_max_tool_iterations,
    resolve_max_tool_iterations, should_warn_at_iteration_threshold,
};
use pi::autocomplete::{
    AutocompleteCatalog, AutocompleteItemKind, AutocompleteProvider, NamedEntry,
};
use pi::config::Config;
use pi::package_manager::PackageManager;
use pi::resources::{LoadSkillsOptions, ResourceCliOptions, ResourceLoader, load_skills};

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
