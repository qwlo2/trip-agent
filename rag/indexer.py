import struct
from contextlib import closing
from database.sqlite import get_connection
from runtime.blocking import blocking
from rag import store
from rag.retriever import check_space, spaces
from rag.chunker import split_chunks
from rag.parser import DocumentError, parse_document


def existing_document(sid, content_hash, embedding):
    with closing(get_connection()) as conn:
        store.require_session(conn, sid)
        row = conn.execute(store.DOCUMENT_SELECT +
                           " AND content_hash=? ORDER BY created_at, document_id LIMIT 1", (sid, content_hash)).fetchone()
        if embedding is not None:
            check_space(spaces(sid), embedding)
        if row is not None:
            return dict(row)
        store.capacity(conn, sid)
        if embedding is None:
            raise DocumentError(503, "Embedding 未配置")


def prepare(uploaded):
    return split_chunks(parse_document(uploaded.path, uploaded.filename))


def encode(vectors, dimension):
    pack = struct.Struct(f"<{dimension}f").pack
    return [pack(*v) for v in vectors]


async def index_document(session_id, uploaded, embedding):
    chunks = await blocking(prepare, uploaded)
    vectors = await embedding.embed_texts([chunk.content for chunk in chunks])
    blobs = await blocking(encode, vectors, embedding.dimension)
    return await blocking(store.publish_document, session_id, uploaded, chunks, blobs, embedding,
                          finish_on_cancel=True)
