from app.evaluation.pricing import cost_breakdown


def test_cost_breakdown_includes_token_cost_components() -> None:
    breakdown = cost_breakdown("gpt-4.1-mini", 1000, 2000)

    assert breakdown["input_cost"] > 0
    assert breakdown["output_cost"] > breakdown["input_cost"]
    assert breakdown["total_tokens"] == 3000
    assert "Estimated demo pricing" in breakdown["pricing_note"]
