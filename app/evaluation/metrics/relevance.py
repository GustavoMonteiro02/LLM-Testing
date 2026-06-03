def simple_relevance_score(user_input: str, output: str) -> float:
    input_terms = {term.strip(".,!?").lower() for term in user_input.split() if len(term) > 3}
    output_terms = {term.strip(".,!?").lower() for term in output.split() if len(term) > 3}
    if not input_terms:
        return 1.0
    overlap = input_terms.intersection(output_terms)
    return min(1.0, len(overlap) / max(1, min(5, len(input_terms))))
