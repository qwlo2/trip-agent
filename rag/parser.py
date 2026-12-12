from collections.abc import Iterator
from pathlib import Path

READ_SIZE = 8192


class DocumentError(ValueError):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def validate_filename(filename: str) -> None:
    if not filename.strip() or len(filename) > 255 or any(c in filename for c in "/\\\0") or not filename.isprintable():
        raise DocumentError(422, "文件名无效")
    if Path(filename).suffix.lower() not in {".txt", ".md", ".markdown"}:
        raise DocumentError(415, "仅支持 TXT 和 Markdown")


def parse_document(path: Path) -> Iterator[str]:
    has_content = False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            while text := file.read(READ_SIZE):
                if "\0" in text:
                    raise DocumentError(422, "文档为空或包含 NUL")
                has_content = has_content or not text.isspace()
                yield text
    except UnicodeDecodeError:
        raise DocumentError(422, "文件必须使用 UTF-8") from None
    if not has_content:
        raise DocumentError(422, "文档为空或包含 NUL")
