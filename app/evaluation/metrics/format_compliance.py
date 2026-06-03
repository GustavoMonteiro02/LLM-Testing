from __future__ import annotations

def max_words_score(output: str, max_words: int | None) -> tuple[float, bool]:
    if not max_words:
        return 1.0, True
    word_count = len(output.split())
    if word_count <= max_words:
        return 1.0, True
    return max(0.0, max_words / word_count), False


def language_placeholder_score(_output: str, _language: str | None) -> float:
    return 1.0


def format_placeholder_score(_output: str, _criteria: dict) -> float:
    return 1.0
