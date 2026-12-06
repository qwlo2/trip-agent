"""接收完整文件后才将临时路径交给索引器。"""
import hashlib
import os
from collections.abc import AsyncIterable, AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from data_paths import get_data_paths
from rag.parser import DocumentError, validate_filename
from runtime.blocking import blocking

MAX_BYTES = 1024 * 1024
UPLOAD_BLOCK_SIZE = 64 * 1024


@dataclass(frozen=True)
class UploadedFile:
    path: Path
    filename: str
    size_bytes: int
    content_hash: str


@dataclass(frozen=True)
class UploadResult:
    document: dict
    created: bool


@asynccontextmanager
async def receive_file(filename: str, stream: AsyncIterable[bytes]) -> AsyncIterator[UploadedFile]:
    validate_filename(filename)
    stack = ExitStack()
    digest = hashlib.sha256()

    def create():
        file = NamedTemporaryFile(dir=get_data_paths().uploads, delete=False)
        stack.callback(Path(file.name).unlink, missing_ok=True)
        return stack.enter_context(file)

    def write(part):
        file.write(part)
        digest.update(part)

    def finish():
        file.flush()
        os.fsync(file.fileno())
        file.close()

    size = 0
    try:
        file = await blocking(create)
        async for part in stream:
            size += len(part)
            if size > MAX_BYTES:
                raise DocumentError(413, "文件超过 1 MiB")
            if part:
                await blocking(write, part)
        if not size:
            raise DocumentError(422, "文件不能为空")
        await blocking(finish)
        yield UploadedFile(Path(file.name), filename, size, digest.hexdigest())
    finally:
        await blocking(stack.close, finish_on_cancel=True)
