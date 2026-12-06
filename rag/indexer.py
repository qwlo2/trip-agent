import struct
from contextlib import closing
from database.sqlite import get_connection
from runtime.blocking import blocking
from rag import store
from rag.chunker import split_chunks
from rag.parser import DocumentError, parse_document


def prepare(sid, filename, content):
    with closing(get_connection()) as conn:
        store.capacity(conn, sid)
    return split_chunks(parse_document(filename, content))


def encode(vectors, dimension):
    pack = struct.Struct(f"<{dimension}f").pack
    return [pack(*v) for v in vectors]


async def index_document(session_id, filename, content, embedding):
    chunks = await blocking(prepare, session_id, filename, content)
    if embedding is None:
        raise DocumentError(503, "Embedding 未配置")
    vectors = await embedding.embed_texts([chunk.content for chunk in chunks])
    blobs = await blocking(encode, vectors, embedding.dimension)
    return await blocking(store.publish_document, session_id, filename, content, chunks, blobs, embedding,
                          finish_on_cancel=True)
