MODEL_PRICING = {
    "gpt-4.1-mini": {"input_per_1m_tokens": 0.40, "output_per_1m_tokens": 1.60},
    "gpt-4.1": {"input_per_1m_tokens": 2.00, "output_per_1m_tokens": 8.00},
    "claude-3-5-sonnet-latest": {"input_per_1m_tokens": 3.00, "output_per_1m_tokens": 15.00},
    "claude-3-5-haiku-latest": {"input_per_1m_tokens": 0.80, "output_per_1m_tokens": 4.00},
}
DEFAULT_PRICING_MODEL = "gpt-4.1-mini"


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3))


def estimate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODEL_PRICING.get(model_name, MODEL_PRICING[DEFAULT_PRICING_MODEL])
    input_cost = input_tokens / 1_000_000 * pricing["input_per_1m_tokens"]
    output_cost = output_tokens / 1_000_000 * pricing["output_per_1m_tokens"]
    return round(input_cost + output_cost, 8)


def cost_breakdown(model_name: str, input_tokens: int, output_tokens: int) -> dict:
    pricing = MODEL_PRICING.get(model_name, MODEL_PRICING[DEFAULT_PRICING_MODEL])
    input_cost = input_tokens / 1_000_000 * pricing["input_per_1m_tokens"]
    output_cost = output_tokens / 1_000_000 * pricing["output_per_1m_tokens"]
    return {
        "model_name": model_name,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "input_cost": round(input_cost, 8),
        "output_cost": round(output_cost, 8),
        "estimated_cost": round(input_cost + output_cost, 8),
        "pricing_note": "Estimated demo pricing; verify provider pricing before production use.",
    }


def deterministic_latency_ms(case_id: str) -> int:
    return 800 + (sum(ord(char) for char in case_id) % 1201)


def tracking_for_case(case_id: str, input_text: str, output_text: str, model_name: str, latency_ms: int = 0) -> dict:
    input_tokens = estimate_tokens(input_text)
    output_tokens = estimate_tokens(output_text)
    breakdown = cost_breakdown(model_name, input_tokens, output_tokens)
    breakdown.pop("model_name", None)
    return {
        "latency_ms": latency_ms or deterministic_latency_ms(case_id),
        **breakdown,
    }
