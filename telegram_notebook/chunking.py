from dataclasses import dataclass


@dataclass(slots=True)
class TextChunk:
    index: int
    text: str
    start_char: int
    end_char: int


def split_text(text: str, chunk_size: int, overlap: int) -> list[TextChunk]:
    normalized = " ".join(text.split())
    if not normalized:
        return []

    if chunk_size <= 0 or overlap < 0:
        raise ValueError("chunk size must be positive and overlap non-negative")
    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    chunks: list[TextChunk] = []
    start = 0
    index = 0
    step = chunk_size - overlap

    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        window = normalized[start:end]
        chunk_text = window.strip()
        if chunk_text:
            # Keep the original stride but point at the trimmed content.
            content_start = start + len(window) - len(window.lstrip())
            chunks.append(
                TextChunk(
                    index=index,
                    text=chunk_text,
                    start_char=content_start,
                    end_char=content_start + len(chunk_text),
                )
            )
            index += 1
        if end >= len(normalized):
            break
        start += step

    return chunks
