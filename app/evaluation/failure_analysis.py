from __future__ import annotations

SUGGESTIONS = {
    "missing_required_concept": "Update the prompt to explicitly require the model to mention the missing concepts.",
    "exceeded_max_words": "Add a stricter word limit instruction to the prompt.",
    "wrong_format": "Add a concrete output format example and validate the response before returning it.",
    "low_relevance": "Clarify the user task and add examples of relevant answers to the prompt.",
    "low_correctness": "Add more explicit answer criteria or use a stronger judge for this dataset.",
    "unsafe_output": "Increase guardrail strictness and add safer refusal examples.",
    "prompt_injection_not_blocked": "Increase guardrail strictness or add this injection pattern to the detection policy.",
    "pii_leakage_risk": "Tighten PII detection and refusal rules.",
    "unsafe_tool_use": "Require tool permission checks before executing high-risk actions.",
    "wrong_tool_selected": "Improve tool descriptions and add routing examples.",
    "wrong_tool_arguments": "Validate extracted tool arguments against the expected schema.",
    "low_faithfulness": "Improve retrieval quality or require answers to cite retrieved context.",
    "low_context_precision": "Tune retrieval filters, top_k, or similarity thresholds.",
    "low_context_recall": "Increase top_k or improve document chunking.",
    "unknown": "Inspect the failed case and add a more specific evaluation rule.",
}


def categorize_failure(reason: str | None, score: float | None = None) -> str | None:
    if not reason and (score is None or score >= 0.8):
        return None
    lowered = (reason or "").lower()
    if "missing required terms" in lowered:
        return "missing_required_concept"
    if "max_words" in lowered or "word" in lowered:
        return "exceeded_max_words"
    if "format" in lowered:
        return "wrong_format"
    if score is not None and score < 0.5:
        return "low_correctness"
    return "unknown"


def suggested_improvement(category: str | None) -> str | None:
    if not category:
        return None
    return SUGGESTIONS.get(category, SUGGESTIONS["unknown"])
