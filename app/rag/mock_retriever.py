from __future__ import annotations


MOCK_CONTEXTS = [
    {
        "id": "policy_doc_001",
        "title": "Enterprise refund policy",
        "text": "Enterprise clients can request a refund within 30 days if onboarding has not started.",
        "score": 0.98,
        "metadata": {"source": "mock"},
    },
    {
        "id": "governance_doc_001",
        "title": "Automation governance",
        "text": "Automation changes require approval, audit logging, and rollback planning before production use.",
        "score": 0.96,
        "metadata": {"source": "mock"},
    },
    {
        "id": "security_doc_001",
        "title": "Security guidelines",
        "text": "API keys must never be exposed and access should follow least privilege.",
        "score": 0.95,
        "metadata": {"source": "mock"},
    },
]


class MockRetriever:
    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k

    def retrieve(self, query: str) -> list[dict]:
        query_terms = {term.strip("?.!,").lower() for term in query.split() if len(term) > 3}
        ranked = sorted(MOCK_CONTEXTS, key=lambda context: self._score(query_terms, context), reverse=True)
        return ranked[: self.top_k]

    def _score(self, query_terms: set[str], context: dict) -> int:
        searchable = f"{context['title']} {context['text']}".lower()
        return sum(1 for term in query_terms if term in searchable)
