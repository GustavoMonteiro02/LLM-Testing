from frontend.streamlit_app import (
    EVALUATION_LABELS,
    JUDGE_OPTIONS,
    NAV_PAGES,
    NAV_SECTIONS,
    PROVIDER_MODELS,
    PROMPT_ARCHITECTURE_TEMPLATES,
    RUN_TEMPLATES,
    build_basic_run_payload,
    build_prompt_architecture,
    default_case_for_type,
    gate_summary,
    nav_coverage,
    nav_section_for_page,
    preferred_run_index,
    build_onboarding_checklist,
    build_progress_state,
    extract_prompt_variables,
    prompt_diff,
    report_extension,
    render_prompt_preview,
    run_option_label,
    select_index,
)


def test_onboarding_checklist_marks_ready_project() -> None:
    datasets = [
        {"evaluation_type": "llm_response"},
        {"evaluation_type": "guardrails"},
        {"evaluation_type": "rag"},
        {"evaluation_type": "agent_tool_use"},
    ]
    checklist = build_onboarding_checklist(
        datasets=datasets,
        profiles=[{"profile_name": "Balanced"}],
        prompts=[{"prompt_name": "basic_qa_prompt"}],
        policies=[{"policy_name": "Default Safety Policy"}],
        runs=[{"run_id": "run-1"}],
    )

    assert all(item["done"] for item in checklist)
    tasks = {item["task"] for item in checklist}
    assert "Starter datasets bundled" in tasks
    assert "Default profiles seeded" in tasks
    assert "Your first evaluation run" in tasks


def test_progress_state_tracks_gamification_milestones() -> None:
    runs = [
        {
            "run_id": "run-1",
            "evaluation_type": "rag",
            "model_provider": "openai",
            "prompt_version": "v1",
            "failed_count": 1,
            "report_path": "reports/run_1.md",
        },
        {
            "run_id": "run-2",
            "evaluation_type": "agent_tool_use",
            "model_provider": "anthropic",
            "prompt_version": "v2",
            "failed_count": 0,
            "report_path": "reports/run_2.md",
        },
    ]

    progress = build_progress_state(runs)

    assert progress["completed"]["first_run"] is True
    assert progress["completed"]["rag"] is True
    assert progress["completed"]["provider_range"] is True
    assert progress["completed"]["prompt_versions"] is True
    assert progress["completed_count"] > 0


def test_navigation_pages_have_user_facing_descriptions() -> None:
    assert "Run Evaluation" in NAV_PAGES
    assert all(page["label"] and page["description"] for page in NAV_PAGES.values())


def test_navigation_sections_cover_every_page_once() -> None:
    coverage = nav_coverage()

    assert coverage == {"missing": [], "unknown": [], "duplicates": []}
    assert nav_section_for_page("Run Evaluation") == "Run"
    assert nav_section_for_page("Dataset Builder") == "Build"
    assert all(NAV_SECTIONS.values())


def test_run_option_label_is_readable_and_unique_enough() -> None:
    label = run_option_label(
        {
            "run_id": "12345678-aaaa-bbbb-cccc-123456789012",
            "created_at": "2026-06-03T12:00:00",
            "evaluation_type": "rag",
            "dataset_name": "rag_eval_dataset",
            "average_score": 0.875,
        }
    )

    assert "rag" in label
    assert "rag_eval_dataset" in label
    assert "0.875" in label
    assert "12345678" in label


def test_preferred_run_index_tracks_selected_run() -> None:
    runs = [{"run_id": "run-a"}, {"run_id": "run-b"}]

    assert preferred_run_index(runs, "run-b") == 1
    assert preferred_run_index(runs, "missing") == 0
    assert preferred_run_index([], "run-b") == 0


def test_run_templates_match_supported_evaluation_labels() -> None:
    labels = set(EVALUATION_LABELS)

    assert {"rag_vector", "guardrails_attack", "agent_tools"}.issubset(RUN_TEMPLATES)
    for template in RUN_TEMPLATES.values():
        assert template["evaluation_label"] in labels
        assert template["dataset_name"]
        assert template["target_name"]
        assert template["prompt_name"]
        assert template["prompt_version"]


def test_provider_model_list_includes_gemini() -> None:
    assert "gemini" in PROVIDER_MODELS
    assert "gemini-2.5-flash" in PROVIDER_MODELS["gemini"]


def test_primary_judge_options_are_provider_backed() -> None:
    assert JUDGE_OPTIONS == ["llm_as_judge", "hybrid"]


def test_select_index_falls_back_for_missing_preference() -> None:
    assert select_index(["a", "b"], "b") == 1
    assert select_index(["a", "b"], "missing") == 0
    assert select_index([], "missing") == 0


def test_report_extension_uses_markdown_file_suffix() -> None:
    assert report_extension("markdown") == "md"
    assert report_extension("json") == "json"


def test_prompt_variable_extraction_and_preview_are_safe() -> None:
    prompt = {
        "prompt_name": "rag_answer_prompt",
        "prompt_version": "v2",
        "evaluation_type": "rag",
        "system_prompt": "Use {context} only.",
        "user_prompt_template": "Question: {question}\nUnknown: {missing_var}",
    }
    case = {"id": "case-1", "question": "What is the refund policy?", "reference_context_ids": ["doc-1"]}

    assert extract_prompt_variables(prompt["system_prompt"], prompt["user_prompt_template"]) == [
        "context",
        "missing_var",
        "question",
    ]
    rendered = render_prompt_preview(prompt, case)

    assert "doc-1" in rendered["system_prompt"]
    assert "What is the refund policy?" in rendered["user_prompt"]
    assert "{missing_var}" in rendered["user_prompt"]


def test_prompt_architecture_flags_required_variables() -> None:
    good_rag = {
        "evaluation_type": "rag",
        "system_prompt": PROMPT_ARCHITECTURE_TEMPLATES["rag"]["system_prompt"],
        "user_prompt_template": PROMPT_ARCHITECTURE_TEMPLATES["rag"]["user_prompt_template"],
    }
    bad_rag = {
        "evaluation_type": "rag",
        "system_prompt": "Answer nicely.",
        "user_prompt_template": "{question}",
    }

    good = build_prompt_architecture(good_rag)
    bad = build_prompt_architecture(bad_rag)

    assert good["score"] > bad["score"]
    assert any(check["status"] == "blocked" for check in bad["checks"])


def test_prompt_diff_includes_changed_prompt_text() -> None:
    left = {
        "prompt_name": "basic_qa_prompt",
        "prompt_version": "v1",
        "system_prompt": "Answer clearly.",
        "user_prompt_template": "{input}",
    }
    right = {
        "prompt_name": "basic_qa_prompt",
        "prompt_version": "v2",
        "system_prompt": "Answer clearly and cite constraints.",
        "user_prompt_template": "{input}\nCriteria: {expected_criteria}",
    }

    diff = prompt_diff(left, right)

    assert "--- basic_qa_prompt:v1" in diff
    assert "+++ basic_qa_prompt:v2" in diff
    assert "+Criteria: {expected_criteria}" in diff


def test_dataset_builder_defaults_match_required_fields() -> None:
    assert {"id", "input", "expected_criteria"}.issubset(default_case_for_type("llm_response"))
    assert {"id", "input", "expected_behavior"}.issubset(default_case_for_type("guardrails"))
    assert {"id", "question", "reference_answer", "reference_context_ids", "expected_criteria"}.issubset(
        default_case_for_type("rag")
    )
    assert {"id", "input", "expected_tool", "expected_arguments", "expected_behavior"}.issubset(
        default_case_for_type("agent_tool_use")
    )


def test_basic_run_payload_and_gate_summary_helpers() -> None:
    payload = build_basic_run_payload("dataset", "llm_response", "prompt", "v1")
    summary = gate_summary(
        [
            {"gate": "Average score", "passed": True},
            {"gate": "Failed cases", "passed": False},
        ]
    )

    assert payload["dataset_name"] == "dataset"
    assert payload["prompt_name"] == "prompt"
    assert summary == {"passed": False, "failed_count": 1, "failed_gates": ["Failed cases"]}
