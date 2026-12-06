import json
import os
import sqlite3
import tempfile
import time
from pathlib import Path
from contextlib import closing
from uuid import uuid4

from database.sqlite import get_connection
from data_paths import get_data_paths
from rag.parser import DocumentError
from session_repository import SessionNotFound

MAX_DOCUMENTS = 20


def require_session(conn, sid):
    if not conn.execute("SELECT 1 FROM sessions WHERE session_id=?", (sid,)).fetchone():
        raise SessionNotFound(sid)


def list_documents(sid):
    with closing(get_connection()) as conn:
        conn.execute("BEGIN")
        require_session(conn, sid)
        return [dict(row) for row in conn.execute("""
            SELECT document_id, filename, size_bytes, created_at,
                (SELECT count(*) FROM document_chunks c WHERE c.document_id=d.document_id) AS chunk_count
            FROM documents d WHERE session_id=? ORDER BY created_at, document_id
        """, (sid,))]


def capacity(conn, sid):
    require_session(conn, sid)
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


def publish_document(sid, filename, content, chunks, blobs, embedding):
    did = str(uuid4())
    paths = get_data_paths()
    path = paths.document_file(sid, did)
    path.parent.mkdir(exist_ok=True)
    sync_dir(path.parent.parent)
    created = int(time.time())
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    committing = False
    try:
        sync_dir(path.parent)
        with closing(get_connection()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            capacity(conn, sid)
            conn.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?)", (
                did, sid, filename, str(path.relative_to(paths.root)), len(content), embedding.model,
                embedding.dimension, embedding.space_id, created))
            conn.executemany("INSERT INTO document_chunks VALUES (?,?,?,?,?,?)", (
                (str(uuid4()), did, c.chunk_index, json.dumps(c.source), c.content, blob)
                for c, blob in zip(chunks, blobs, strict=True)))
            committing = True
            conn.commit()
    except Exception:
        if not committing or not confirmed(sid, did):
            path.unlink()
            raise
    return dict(document_id=did, filename=filename, size_bytes=len(content), chunk_count=len(chunks), created_at=created)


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
