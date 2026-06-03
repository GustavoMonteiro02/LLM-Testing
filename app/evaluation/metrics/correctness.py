def must_mention_score(output: str, required_terms: list[str]) -> tuple[float, list[str]]:
    if not required_terms:
        return 1.0, []
    lowered = output.lower()
    missing = [term for term in required_terms if term.lower() not in lowered]
    score = (len(required_terms) - len(missing)) / len(required_terms)
    return score, missing
