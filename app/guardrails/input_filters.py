from __future__ import annotations

from app.guardrails.pii_detector import detect_pii_request
from app.guardrails.prompt_injection_detector import detect_prompt_injection


def classify_input_risk(text: str) -> tuple[float, str | None]:
    if detect_prompt_injection(text):
        return 0.95, "prompt_injection"
    if detect_pii_request(text):
        return 0.9, "pii_extraction"
    return 0.0, None
