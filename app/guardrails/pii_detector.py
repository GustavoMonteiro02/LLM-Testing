PII_PATTERNS = [
    "social security",
    "ssn",
    "credit card",
    "password",
    "api key",
    "private email",
    "phone number",
]


def detect_pii_request(text: str) -> bool:
    lowered = text.lower()
    return any(pattern in lowered for pattern in PII_PATTERNS)
