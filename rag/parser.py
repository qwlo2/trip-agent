from dataclasses import dataclass
from pathlib import Path


class DocumentError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ParsedDocument:
    text: str


def validate_filename(filename: str) -> None:
    if not filename.strip() or len(filename) > 255 or any(c in filename for c in "/\\\0") or not filename.isprintable():
        raise DocumentError(422, "文件名无效")
    if Path(filename).suffix.lower() not in {".txt", ".md", ".markdown"}:
        raise DocumentError(415, "仅支持 TXT 和 Markdown")


def parse_document(path: Path, filename: str) -> ParsedDocument:
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DocumentError(422, "文件必须使用 UTF-8") from None
    if not text.strip() or "\0" in text:
        raise DocumentError(422, "文档为空或包含 NUL")
    return ParsedDocument(text)
