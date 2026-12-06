from dataclasses import dataclass
from pathlib import Path

MAX_BYTES = 1024 * 1024


class DocumentError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ParsedDocument:
    text: str


def parse_document(filename: str, content: bytes) -> ParsedDocument:
    if not filename.strip() or len(filename) > 255 or any(c in filename for c in "/\\\0") or not filename.isprintable():
        raise DocumentError(422, "文件名无效")
    if Path(filename).suffix.lower() not in {".txt", ".md", ".markdown"}:
        raise DocumentError(415, "仅支持 TXT 和 Markdown")
    if len(content) > MAX_BYTES:
        raise DocumentError(413, "文件超过 1 MiB")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DocumentError(422, "文件必须使用 UTF-8") from None
    if not text.strip() or "\0" in text:
        raise DocumentError(422, "文档为空或包含 NUL")
    return ParsedDocument(text)
