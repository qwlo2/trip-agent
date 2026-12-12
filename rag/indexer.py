import struct
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, closing
from tempfile import TemporaryFile

from data_paths import get_data_paths
from database.sqlite import get_connection
from runtime.blocking import blocking
from rag import store
from rag.retriever import check_space, spaces
from rag.chunker import Chunk, split_chunks
from rag.embedding import BATCH_BYTES, MAX_BATCH
from rag.parser import DocumentError, parse_document
from rag.staging import write_batch


def existing_document(sid, content_hash, embedding):
    with closing(get_connection()) as conn:
        store.require_session(conn, sid)
        row = conn.execute(store.DOCUMENT_SELECT +
                           " AND content_hash=?", (sid, content_hash)).fetchone()
        if embedding is not None:
            check_space(spaces(sid), embedding)
        if row is not None:
            return dict(row)
        store.capacity(conn, sid)
        if embedding is None:
            raise DocumentError(503, "Embedding 未配置")


def iter_batches(chunks: Iterable[Chunk]) -> Iterator[list[Chunk]]:
    batch = []
    size = 0
    for chunk in chunks:
        length = len(chunk.content.encode("utf-8"))
        if length > BATCH_BYTES:
            raise DocumentError(422, "Embedding 输入超限")
        if len(batch) == MAX_BATCH or size + length > BATCH_BYTES:
            yield batch
            batch = []
            size = 0
        batch.append(chunk)
        size += length
    if batch:
        yield batch


def encode(vectors, dimension):
    pack = struct.Struct(f"<{dimension}f").pack
    return [pack(*v) for v in vectors]


async def index_document(session_id, uploaded, embedding):
    stack = ExitStack()

    def open_pipeline():
        staging = stack.enter_context(TemporaryFile(mode="w+b", dir=get_data_paths().uploads))
        texts = stack.enter_context(closing(parse_document(uploaded.path)))
        chunks = stack.enter_context(closing(split_chunks(texts)))
        batches = stack.enter_context(closing(iter_batches(chunks)))
        return staging, batches

    try:
        staging, batches = await blocking(open_pipeline)
        chunk_count = 0
        while (batch := await blocking(next, batches, None)) is not None:
            vectors = await embedding.embed_texts([chunk.content for chunk in batch])
            blobs = await blocking(encode, vectors, embedding.dimension)
            await blocking(write_batch, staging, batch, blobs, embedding.dimension)
            chunk_count += len(batch)
            del batch, vectors, blobs
        return await blocking(store.publish_document, session_id, uploaded, staging, embedding, chunk_count,
                              finish_on_cancel=True)
    finally:
        await blocking(stack.close, finish_on_cancel=True)
