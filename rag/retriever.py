import heapq
import math
from contextlib import closing
from dataclasses import dataclass
from database.sqlite import get_connection
from runtime.blocking import blocking
from rag.embedding import decode
from rag.parser import DocumentError

MAX_QUERY = 500
MAX_LIMIT = 10
DEFAULT_LIMIT = 5


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    score: float


def spaces(sid):
    with closing(get_connection()) as conn:
        return {tuple(row) for row in conn.execute("""SELECT DISTINCT embedding_model,embedding_dimension,
                embedding_space_id FROM documents WHERE session_id=?""", (sid,))}


def check_space(existing, embedding):
    if existing and existing != {(embedding.model, embedding.dimension, embedding.space_id)}:
        raise DocumentError(422, "索引不兼容，请删除旧文档并重新上传")


def rank(sid, query, limit):
    with closing(get_connection()) as conn:
        rows = conn.execute("""SELECT chunk_id,embedding FROM document_chunks JOIN documents USING(document_id)
                               WHERE session_id=?""", (sid,))
        hits = (SearchHit(key, math.fsum(a * b for a, b in zip(query, decode(blob, len(query)))))
                for key, blob in rows)
        return heapq.nsmallest(limit, hits, key=lambda hit: (-hit.score, hit.chunk_id))


async def retrieve(session_id, query, limit, embedding):
    if (not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY
            or type(limit) is not int or not 1 <= limit <= MAX_LIMIT):
        raise DocumentError(422, "检索参数无效")
    existing = await blocking(spaces, session_id)
    if not existing:
        return []
    if embedding is None:
        raise DocumentError(503, "Embedding 未配置")
    check_space(existing, embedding)
    vector, = await embedding.embed_texts([query])
    return await blocking(rank, session_id, vector, limit)
