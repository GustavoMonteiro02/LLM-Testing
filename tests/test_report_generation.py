from types import SimpleNamespace

from app.evaluation.schemas import LLMEvaluationResult
from app.reports.markdown_report import generate_markdown_report


def test_markdown_report_generation_writes_expected_sections(tmp_path, monkeypatch) -> None:
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "reports_dir", tmp_path)
    run = SimpleNamespace(
        id="run-test",
        dataset_name="llm_eval_dataset",
        evaluation_type="llm_response",
        model_name="gpt-4.1-mini",
        prompt_version="v1",
        average_score=1.0,
        passed=1,
        failed=0,
    )
    result = LLMEvaluationResult(
        case_id="llm-001",
        input="Explain RAG.",
        output="RAG uses retrieval, external knowledge, and generation.",
        score=1.0,
        passed=True,
    )

    report_path = generate_markdown_report(run, [result])
    content = tmp_path.joinpath("run_run-test.md").read_text(encoding="utf-8")

    assert report_path.endswith("run_run-test.md")
    assert "# Evaluation Report" in content
    assert "llm-001" in content
