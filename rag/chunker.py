from dataclasses import dataclass
from rag.parser import DocumentError, ParsedDocument

CHUNK_SIZE = 2000


@dataclass(frozen=True)
class Chunk:
    chunk_index: int
    content: str
    source: dict


def split_chunks(document: ParsedDocument) -> list[Chunk]:
    chunks = []
    line = 1
    start = 0
    while start < len(document.text):
        end = min(start + CHUNK_SIZE, len(document.text))
        text = document.text[start:end]
        # Leave an anchor for a following whitespace-only window when possible.
        if end < len(document.text) and not document.text[end:end + CHUNK_SIZE].strip():
            text = text[:max(0, len(text.rstrip()) - 1)]

        if not text.strip():
            raise DocumentError(422, "连续空白导致分块无法向量化")
        next_line = line + text.count("\n")
        chunks.append(Chunk(len(chunks), text, dict(type="text", char_start=start, char_end=start + len(text),
                                                   line_start=line, line_end=next_line - int(text.endswith("\n")))))
        start += len(text)
        line = next_line
    return chunks
