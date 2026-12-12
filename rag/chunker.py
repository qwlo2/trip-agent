from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from rag.parser import DocumentError

CHUNK_SIZE = 2000


@dataclass(frozen=True)
class Chunk:
    chunk_index: int
    content: str
    source: dict


def split_chunks(texts: Iterable[str]) -> Iterator[Chunk]:
    parts = iter(texts)
    buffer = ""
    chunk_index = 0
    line = 1
    start = 0
    eof = False
    while buffer or not eof:
        while not eof and len(buffer) < 2 * CHUNK_SIZE:
            part = next(parts, None)
            if part is None:
                eof = True
            else:
                buffer += part
        if not buffer:
            return
        text = buffer[:CHUNK_SIZE]
        # 后一个窗口全为空白时，为它留一个非空白字符。
        if buffer[CHUNK_SIZE:2 * CHUNK_SIZE].isspace():
            text = text[:max(0, len(text.rstrip()) - 1)]

        if not text.strip():
            raise DocumentError(422, "连续空白导致分块无法向量化")
        next_line = line + text.count("\n")
        yield Chunk(chunk_index, text, dict(type="text", char_start=start, char_end=start + len(text),
                                            line_start=line, line_end=next_line - int(text.endswith("\n"))))
        buffer = buffer[len(text):]
        chunk_index += 1
        start += len(text)
        line = next_line
