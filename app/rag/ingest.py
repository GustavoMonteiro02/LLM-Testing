def chunk_document(text: str, chunk_size: int = 800, chunk_overlap: int = 100) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += max(1, chunk_size - chunk_overlap)
    return chunks
