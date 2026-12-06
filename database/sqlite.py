import sqlite3
import time
from contextlib import closing
from pathlib import Path

from data_paths import get_data_paths

SCHEMA_PATH = Path(__file__).resolve().with_name("schema.sql")


def get_connection() -> sqlite3.Connection:
    """获取数据库连接，由调用方负责关闭。"""
    conn = sqlite3.connect(get_data_paths().database)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_database() -> None:
    """初始化数据目录及数据库表结构。"""
    get_data_paths().ensure_directories()
    schema = SCHEMA_PATH.read_text(encoding="utf-8")
    with closing(get_connection()) as conn:
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
        if columns and "content_hash" not in columns:
            import hashlib
            from rag.upload import UPLOAD_BLOCK_SIZE

            with conn:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT")
                for sid, did, stored in conn.execute("SELECT session_id,document_id,file_path FROM documents"):
                    try:
                        path = get_data_paths().resolve_document_file(sid, did, stored)
                        digest = hashlib.sha256()
                        with path.open("rb") as file:
                            while part := file.read(UPLOAD_BLOCK_SIZE):
                                digest.update(part)
                    except (ValueError, OSError) as exc:
                        raise RuntimeError(f"文档哈希迁移失败，请检查原始文件：{did}") from exc
                    conn.execute("UPDATE documents SET content_hash=? WHERE document_id=?", (digest.hexdigest(), did))
        conn.executescript(schema)


def recover_interrupted_jobs(retry_delay_seconds: int) -> None:
    """在单执行者开始下一轮前结束遗留的领取，保留其重试额度。"""
    now = int(time.time())
    with closing(get_connection()) as conn, conn:
        conn.execute("""
            UPDATE memory_jobs SET status='error', ownership_token=NULL,
                claimed_version=CASE WHEN kind='phase2' THEN claimed_version END,
                retry_at=CASE WHEN kind='stage1' THEN ? END,
                last_error='Interrupted', finished_at=?, updated_at=?
            WHERE status='running'
        """, (now + retry_delay_seconds, now, now))
