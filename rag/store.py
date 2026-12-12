import json
import os
import sqlite3
import time
from contextlib import closing
from uuid import uuid4

from database.sqlite import get_connection
from data_paths import get_data_paths
from rag.parser import DocumentError
from rag.staging import read_records
from session_repository import SessionNotFound

MAX_DOCUMENTS = 20


def require_session(conn, sid):
    if not conn.execute("SELECT 1 FROM sessions WHERE session_id=?", (sid,)).fetchone():
        raise SessionNotFound(sid)


def list_documents(sid):
    with closing(get_connection()) as conn:
        conn.execute("BEGIN")
        require_session(conn, sid)
        return [dict(row) for row in conn.execute(DOCUMENT_SELECT + " ORDER BY created_at, document_id", (sid,))]


DOCUMENT_SELECT = """
    SELECT document_id, filename, size_bytes, created_at,
        (SELECT count(*) FROM document_chunks c WHERE c.document_id=d.document_id) AS chunk_count
    FROM documents d WHERE session_id=?
"""


def capacity(conn, sid):
    count, = conn.execute("SELECT count(*) FROM documents WHERE session_id=?", (sid,)).fetchone()
    if count >= MAX_DOCUMENTS:
        raise DocumentError(422, "会话文档数量已达上限")


def confirmed(sid, did):
    try:
        with closing(get_connection()) as conn:
            return bool(conn.execute("SELECT 1 FROM documents WHERE session_id=? AND document_id=?", (sid, did)).fetchone())
    except sqlite3.Error as exc:
        raise DocumentError(500, "无法确认文档提交结果，已保留文件") from exc


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def iter_rows(staging, did, dimension, chunk_count):
    for index, source, content, blob in read_records(staging, dimension, chunk_count):
        yield str(uuid4()), did, index, source, content, blob


def publish_document(sid, uploaded, staging, embedding, chunk_count):
    if not chunk_count:
        raise DocumentError(422, "文档没有可发布的分块")
    staging.flush()
    staging.seek(0)

    did = str(uuid4())
    paths = get_data_paths()
    path = paths.document_file(sid, did)
    created = int(time.time())
    committing = False
    moved = False
    try:
        path.parent.mkdir(exist_ok=True)
        sync_dir(path.parent.parent)
        os.replace(uploaded.path, path)
        moved = True
        sync_dir(uploaded.path.parent)
        sync_dir(path.parent)
        with closing(get_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            capacity(conn, sid)
            conn.execute("""INSERT INTO documents(document_id,session_id,filename,file_path,size_bytes,
                content_hash,embedding_model,embedding_dimension,embedding_space_id,created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?)""", (
                did, sid, uploaded.filename, path.relative_to(paths.root).as_posix(), uploaded.size_bytes,
                uploaded.content_hash, embedding.model,
                embedding.dimension, embedding.space_id, created))
            conn.executemany("""INSERT INTO document_chunks
                (chunk_id, document_id, chunk_index, source, content, embedding)
                VALUES (?, ?, ?, ?, ?, ?)""",
                iter_rows(staging, did, embedding.dimension, chunk_count))
            committing = True
            conn.commit()
    except Exception:
        if not committing or not confirmed(sid, did):
            if moved:
                path.unlink()
            raise
    return dict(document_id=did, filename=uploaded.filename, size_bytes=uploaded.size_bytes,
                chunk_count=chunk_count, created_at=created)


def delete_document(sid, did):
    committing = False
    try:
        with closing(get_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            require_session(conn, sid)
            row = conn.execute("SELECT document_id,file_path FROM documents WHERE session_id=? AND document_id=?",
                               (sid, did)).fetchone()
            if row is None:
                return False
            path = get_data_paths().resolve_document_file(sid, row["document_id"], row["file_path"])
            conn.execute("DELETE FROM documents WHERE document_id=?", (did,))
            committing = True
            conn.commit()
    except Exception:
        if not committing or confirmed(sid, did):
            raise
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        raise DocumentError(500, "文档索引已删除，原始文件清理失败") from exc
    return True


def read_chunks(sid, ids):
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    with closing(get_connection()) as conn:
        rows = conn.execute(f"""SELECT chunk_id,document_id,filename,source,content
            FROM document_chunks JOIN documents USING(document_id)
            WHERE session_id=? AND chunk_id IN ({placeholders})""", (sid, *ids))
        by_id = {r["chunk_id"]: dict(r, source=json.loads(r["source"])) for r in rows}
    if any(key not in by_id for key in ids):
        raise DocumentError(422, "无法读取指定分块")
    return [by_id[key] for key in dict.fromkeys(ids)]
