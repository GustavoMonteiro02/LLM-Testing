from __future__ import annotations

from typing import Any


class RenderedPrompt:
    def __init__(self, system_prompt: str, user_prompt: str) -> None:
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt


def render_prompt(prompt_template: Any, case: dict) -> RenderedPrompt:
    if not prompt_template:
        return RenderedPrompt(system_prompt="", user_prompt=case.get("input") or case.get("question") or "")
    context = {
        **case,
        "input": case.get("input") or case.get("question") or "",
        "question": case.get("question") or case.get("input") or "",
        "expected_criteria": case.get("expected_criteria", {}),
        "context": case.get("context", ""),
    }
    return RenderedPrompt(
        system_prompt=prompt_template.system_prompt,
        user_prompt=_safe_format(prompt_template.user_prompt_template, context),
    )


def _safe_format(template: str, values: dict) -> str:
    try:
        return template.format(**values)
    except KeyError:
        return template
