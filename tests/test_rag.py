import asyncio
import hashlib
import json
import os
import sqlite3
import struct
import threading
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from data_paths import get_data_paths
from database.sqlite import get_connection, init_database
from rag import store
from rag.chunker import split_chunks
from rag.embedding import EmbeddingClient, decode
from rag.parser import DocumentError, parse_document, validate_filename
from rag.upload import receive_file, UPLOAD_BLOCK_SIZE
from rag.snippet import extract_snippet
from runtime.manager import RuntimeManager, RuntimeState, SessionBusy
from session_repository import SessionNotFound, SessionRepository
from test_compact import completion, response, tool_call
from tool_executor import ToolExecutor


def mock_client():
    async def create(*, model, input, encoding_format):
        assert model == "mock" and encoding_format == "float"
        return SimpleNamespace(data=[
            SimpleNamespace(index=i, embedding=[3, 4] if "lake" in input[i] else [0, 1])
            for i in reversed(range(len(input)))])
    api = AsyncMock()
    api.embeddings.create.side_effect = create
    return EmbeddingClient(api, "mock", 2, "test-v1")


class RagTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp = directory.name
        env = patch.dict(os.environ, DSH_DATA_DIR=tmp)
        env.start()
        self.addCleanup(env.stop)
        get_data_paths.cache_clear()
        self.addCleanup(get_data_paths.cache_clear)
        self.repo = SessionRepository("test", dict(context_window=32000, max_output_tokens=500,
                                                   threshold_ratio=.8, retain_ratio=.02))
        self.sid = self.repo.create("a")
        self.other = self.repo.create("b")
        self.embedding = mock_client()
        self.chat = AsyncMock()
        self.rt = RuntimeManager(self.repo, client_factory=lambda: self.chat, embedding_factory=lambda: self.embedding,
                                 executor_factory=lambda: ToolExecutor(include_amap=False))
        await self.rt.start()
        self.addAsyncCleanup(self.rt.shutdown)

    async def upload(self, sid, filename, data):
        async def stream():
            yield data
        async with receive_file(filename, stream()) as uploaded:
            return (await self.rt.upload_document(sid, uploaded)).document

    def test_parser_chunker_snippet(self):
        def parse(filename, data):
            validate_filename(filename)
            path = get_data_paths().uploads / "input"
            path.write_bytes(data)
            return parse_document(path, filename)

        text = "湖" * 1999 + "\n# Price １２３\n"
        chunks = split_chunks(parse("测试.MARKDOWN", text.encode("utf-8-sig")))
        self.assertEqual("".join(c.content for c in chunks), text)
        self.assertEqual(chunks[0].source["line_end"], 1)
        self.assertEqual(chunks[1].source, dict(type="text",char_start=2000,char_end=len(text),line_start=2,line_end=2))
        padded = "湖" * 2000 + " "
        self.assertEqual([c.content for c in split_chunks(parse("a.txt", padded.encode()))],
                         ["湖" * 1999, "湖 "])
        self.assertIn("１２３", extract_snippet("123", text))
        self.assertNotEqual(extract_snippet("湖", text), extract_snippet("price", text))
        self.assertTrue(extract_snippet("none", text).endswith("１２３\n"))
        for name, content in [("../a.md", b"x"), ("a.pdf", b"x"), ("a.txt", b"\xff"),
                              ("a.md", b""), ("a.txt", b"   "), ("a.txt", b"a\0b")]:
            with self.assertRaises(DocumentError):
                parse(name, content)

    async def test_raw_hash_and_interrupted_stream(self):
        raw = b"\xef\xbb\xbf" + b"line\r\n " * 12000
        for width in (4093, UPLOAD_BLOCK_SIZE):
            async def parts():
                for start in range(0, len(raw), width):
                    yield raw[start:start + width]
            async with receive_file("file.txt", parts()) as uploaded:
                self.assertEqual(uploaded.size_bytes, len(raw))
                self.assertEqual(uploaded.content_hash, hashlib.sha256(raw).hexdigest())
                self.assertEqual(uploaded.path.read_bytes(), raw)
            self.assertFalse(uploaded.path.exists())

        async def interrupted():
            yield b"first"
            raise OSError("disconnected")
        with self.assertRaisesRegex(OSError, "disconnected"):
            async with receive_file("file.txt", interrupted()):
                self.fail("incomplete file delivered")
        self.assertEqual(list(get_data_paths().uploads.iterdir()), [])

    async def test_cancel_while_worker_creates_temp(self):
        entered, release = threading.Event(), threading.Event()
        handles = []
        def create(**kwargs):
            handles.append(NamedTemporaryFile(**kwargs))
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return handles[0]
        with patch("rag.upload.NamedTemporaryFile", create):
            job = asyncio.create_task(self.upload(self.sid, "a.md", b"a"))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 4))
                job.cancel()
                self.assertTrue(Path(handles[0].name).exists())
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(job, 5)
        self.assertTrue(handles[0].closed)
        self.assertFalse(Path(handles[0].name).exists())
        self.embedding.api.embeddings.create.assert_not_awaited()

    async def test_cancel_during_parse_keeps_file_until_worker_finishes(self):
        entered, release = threading.Event(), threading.Event()
        def parse(path, name):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return parse_document(path, name)

        with patch("rag.indexer.parse_document", parse):
            job = asyncio.create_task(self.upload(self.sid, "file.md", b"input"))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 4))
                job.cancel()
                with self.assertRaises(SessionBusy):
                    self.rt.submit(self.sid, "busy")
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(job, 5)
        self.embedding.api.embeddings.create.assert_not_awaited()
        self.assertEqual(list(get_data_paths().uploads.iterdir()), [])
        self.assertEqual(await self.rt.list_documents(self.sid), [])

    async def test_reuse_before_indexing_and_quota(self):
        doc = await self.upload(self.sid, "a.md", b"text")
        with closing(get_connection()) as conn:
            chunks = list(conn.execute("SELECT * FROM document_chunks"))
            with patch("rag.indexer.prepare", side_effect=AssertionError), patch.object(store, "MAX_DOCUMENTS", 1):
                self.assertEqual(await self.upload(self.sid, "alias.md", b"text"), doc)
                self.embedding.space_id = "changed"
                for data in (b"text", b"other"):
                    with self.assertRaisesRegex(DocumentError, "不兼容"):
                        await self.upload(self.sid, "a.md", data)
                self.embedding.space_id = "test-v1"
                with patch.object(self.rt, "_embedding", None):
                    self.assertEqual(await self.upload(self.sid, "a.md", b"text"), doc)
            self.assertEqual(list(conn.execute("SELECT * FROM document_chunks")), chunks)
        self.embedding.api.embeddings.create.assert_awaited_once()
        self.assertEqual(list(get_data_paths().uploads.iterdir()), [])
        self.assertEqual(len(list(get_data_paths().document_dir(self.sid).iterdir())), 1)
        other = await self.upload(self.other, "a.md", b"text")
        changed = await self.upload(self.sid, "a.md", b"updated")
        self.assertEqual(len({row["document_id"] for row in (doc, other, changed)}), 3)
        with self.assertRaises(SessionNotFound):
            await self.upload("missing", "a.md", b"text")
        self.assertEqual(list(get_data_paths().uploads.iterdir()), [])

    async def test_legacy_hash_backfill(self):
        paths = get_data_paths()
        raw = b"a" * (UPLOAD_BLOCK_SIZE + 9)
        first = await self.upload(self.sid, "first.txt", raw)
        second = await self.upload(self.sid, "second.txt", raw + b"b")
        path = paths.document_file(self.sid, second["document_id"])
        with closing(get_connection()) as conn:
            # Restore the old table layout and a pre-deduplication duplicate.
            conn.execute("DROP INDEX idx_documents_hash")
            conn.execute("ALTER TABLE documents DROP COLUMN content_hash")
            conn.execute("UPDATE documents SET size_bytes=?", (len(raw),))
            conn.commit()
            original_chunks = list(conn.execute("SELECT * FROM document_chunks ORDER BY chunk_id"))
            path.unlink()
            with self.assertRaisesRegex(RuntimeError, "迁移失败"):
                init_database()
            self.assertNotIn("content_hash", [r["name"] for r in conn.execute("PRAGMA table_info(documents)")])
            path.write_bytes(raw)
            init_database()
            self.assertEqual([r[0] for r in conn.execute("SELECT content_hash FROM documents")],
                             [hashlib.sha256(raw).hexdigest()] * 2)
            self.assertEqual(list(conn.execute("SELECT * FROM document_chunks ORDER BY chunk_id")), original_chunks)
            self.assertEqual([r["name"] for r in conn.execute("PRAGMA index_info(idx_documents_hash)")],
                             ["session_id", "content_hash"])
            with patch.object(type(paths), "resolve_document_file", side_effect=AssertionError):
                init_database()
        expected = min((first, second), key=lambda row: (row["created_at"], row["document_id"]))
        self.assertEqual((await self.upload(self.sid, "alias.txt", raw))["document_id"], expected["document_id"])

    async def test_batches_and_malformed_responses(self):
        client = self.embedding
        texts = ["湖" * 2000] * 12 + ["lake"] * 40
        vectors = await client.embed_texts(texts)
        batches = [c.kwargs["input"] for c in client.api.embeddings.create.await_args_list]
        self.assertEqual(sum(batches, []), texts)
        self.assertTrue(all(len(b)<=32 and sum(len(t.encode()) for t in b)<=65536 for b in batches))
        self.assertEqual(vectors, [[0,1]]*12 + [[.6,.8]]*40)
        client.api.embeddings.create.side_effect = None
        for data in [[], [(0,[0,0])], [(1,[1,0])], [(0,[1])], [(0,[1,float("nan")])],
                     [(0,[1,float("inf")])], [(0,[1,1]),(0,[1,1])]]:
            client.api.embeddings.create.return_value = SimpleNamespace(data=[
                SimpleNamespace(index=i,embedding=v) for i,v in data])
            with self.assertRaises(DocumentError):
                await client.embed_texts(["x"]*max(1,len(data)))

    async def test_two_stage_cached_agent_scope_and_cleanup(self):
        agent = await self.rt._get_or_open(self.sid)
        call = agent.executor.call_tool_async
        self.assertEqual((await call("search_documents", {"query":"lake"}))["results"], [])
        self.embedding.api.embeddings.create.assert_not_awaited()
        doc = await self.upload(self.sid, "one.md", ("lake"+"a"*1996+"next").encode())
        await self.upload(self.other, "outside.txt", b"lake")
        self.embedding.api.embeddings.create.reset_mock()
        hits = (await call("search_documents", {"query":"lake"}))["results"]
        self.assertEqual([h["filename"] for h in hits], ["one.md"]*2)
        self.assertAlmostEqual(hits[0]["score"], 1)
        self.assertAlmostEqual(hits[1]["score"], .8)
        ids = [h["chunk_id"] for h in hits]
        self.assertNotIn("content", hits[0])
        self.assertEqual(len((await call("read_document_chunks", {"chunk_ids":ids+ids}))["results"]), 2)
        self.embedding.api.embeddings.create.assert_awaited_once()
        self.embedding.space_id = "v2"
        self.assertIn("不兼容", (await call("search_documents", {"query":"x"}))["error"])
        self.embedding.api.embeddings.create.assert_awaited_once()
        other = await self.rt._get_or_open(self.other)
        self.assertIn("error", await other.executor.call_tool_async("read_document_chunks", {"chunk_ids":ids}))
        self.assertIn("error", await call("search_documents", {"session_id":self.other}))
        self.embedding.space_id = "test-v1"
        self.chat.ask_stream.side_effect = [
            response(None,calls=[tool_call("s","search_documents",query="lake")],finish="tool_calls"),
            response(None,calls=[tool_call("r","read_document_chunks",chunk_ids=[ids[0]])],finish="tool_calls"),
            completion("ok")]
        result = await asyncio.wait_for(self.rt.wait(self.rt.submit(self.sid,"file?")), 5)
        self.assertEqual(result["answer"], "ok")
        for messages in (agent.session.context.build(), [json.loads(line).get("message",{}) for line in
                         get_data_paths().event_log(self.sid).read_text().splitlines()]):
            self.assertEqual([m["tool_call_id"] for m in messages if m.get("role")=="tool"], ["s","r"])
        with closing(get_connection()) as conn:
            blob, = conn.execute("SELECT embedding FROM document_chunks WHERE chunk_id=?", (ids[0],)).fetchone()
            self.assertEqual(blob,struct.pack("<2f",.6,.8))
            self.assertEqual(len(decode(blob,2)),2)
        self.assertTrue(await self.rt.delete_document(self.sid, doc["document_id"]))
        self.assertIn("error", await call("read_document_chunks", {"chunk_ids":ids}))
        await self.rt.delete_session(self.other)
        self.assertFalse(get_data_paths().document_dir(self.other).exists())

    async def test_publish_cancel_and_shutdown(self):
        entered, release = threading.Event(), threading.Event()
        publish = store.publish_document
        def held(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return publish(*args)
        with patch.object(store, "publish_document", held):
            task = asyncio.create_task(self.upload(self.sid, "a.md", b"text"))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 4))
                task.cancel()
                with self.assertRaises(SessionBusy):
                    self.rt.submit(self.sid, "busy")
                closing_started = asyncio.Event()
                stop = self.rt._memory.stop
                def signal_stop():
                    stop()
                    closing_started.set()
                with patch.object(self.rt._memory, "stop", signal_stop):
                    shutdown = asyncio.create_task(self.rt.shutdown())
                    await asyncio.wait_for(closing_started.wait(), 4)
                self.assertEqual(self.rt.state, RuntimeState.CLOSING)
                self.embedding.api.close.assert_not_awaited()
            finally:
                release.set()
            self.assertEqual((await asyncio.wait_for(task, 5))["chunk_count"],1)
            await asyncio.wait_for(shutdown, 5)
            self.embedding.api.close.assert_awaited_once()

    async def test_commit_faults_and_uncertain_outcome(self):
        class Fault(sqlite3.Connection):
            def commit(conn):
                if committed:
                    super().commit()
                raise sqlite3.OperationalError("commit fault")
        def connection():
            conn = sqlite3.connect(get_data_paths().database, factory=Fault)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            return conn
        directory = get_data_paths().document_dir(self.sid)
        with patch.object(store, "get_connection", connection):
            committed = False
            with self.assertRaises(sqlite3.Error):
                await self.upload(self.sid,"a.txt",b"a")
            self.assertEqual(list(directory.iterdir()), [])
            committed = True
            doc = await self.upload(self.sid,"b.txt",b"b")
            path = directory / doc["document_id"]
            self.assertEqual(path.read_bytes(), b"b")
            with patch.object(Path, "unlink", side_effect=OSError):
                with self.assertRaisesRegex(DocumentError,"清理失败"):
                    await self.rt.delete_document(self.sid,doc["document_id"])
            self.assertEqual(await self.rt.list_documents(self.sid), [])
            with patch.object(store,"confirmed",side_effect=DocumentError(500,"无法确认")):
                with self.assertRaisesRegex(DocumentError,"无法确认"):
                    await self.upload(self.sid,"c.txt",b"c")
            self.assertEqual(sorted(p.read_bytes() for p in directory.iterdir()), [b"b",b"c"])

    async def test_embedding_cancel_or_failure_never_publishes(self):
        gate = asyncio.Event()
        async def held(**kwargs):
            gate.set()
            await asyncio.Event().wait()
        self.embedding.api.embeddings.create.side_effect = held
        job = asyncio.create_task(self.upload(self.sid,"a.txt",b"a"))
        try:
            await asyncio.wait_for(gate.wait(), 4)
            with self.assertRaises(SessionBusy):
                await self.rt.delete_document(self.sid,"missing")
            self.chat.ask_stream.return_value = completion("other")
            self.assertEqual((await asyncio.wait_for(self.rt.wait(self.rt.submit(self.other,"other")),5))["answer"],"other")
        finally:
            job.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await job
        self.embedding.api.embeddings.create.side_effect = [SimpleNamespace(data=[
            SimpleNamespace(index=i,embedding=[1,0]) for i in range(32)]),SimpleNamespace(data=[])]
        with self.assertRaises(DocumentError):
            await self.upload(self.sid,"a.txt",b"a"*66000)
        self.assertFalse(get_data_paths().document_dir(self.sid).exists())
        self.assertEqual(await self.rt.list_documents(self.sid), [])

    async def test_restart_ties_quota_and_disabled_embedding_reader(self):
        for name in ("first.md", "second.txt"):
            await self.upload(self.sid, name, b"lake"+name.encode())
        with patch.object(store, "MAX_DOCUMENTS", 2):
            self.embedding.api.embeddings.create.reset_mock()
            with self.assertRaisesRegex(DocumentError, "数量"):
                await self.upload(self.sid, "third.txt", b"lake")
            self.embedding.api.embeddings.create.assert_not_awaited()
        await self.rt.shutdown()
        for enabled in (True, False):
            embedding = mock_client() if enabled else None
            runtime = RuntimeManager(self.repo, client_factory=AsyncMock, embedding_factory=lambda: embedding,
                                     executor_factory=lambda: ToolExecutor(include_amap=False))
            await runtime.start()
            try:
                call = (await runtime._get_or_open(self.sid)).executor.call_tool_async
                self.assertEqual(len(await runtime.list_documents(self.sid)), 2)
                result = await call("search_documents", {"query": "lake"})
                if enabled:
                    ids = [hit["chunk_id"] for hit in result["results"]]
                    self.assertEqual(ids, sorted(ids))
                    self.assertEqual(len(ids), 2)
                    with patch("rag.tools.RESULT_BYTES", 100):
                        limited = await call("search_documents", {"query":"lake"})
                        self.assertTrue(limited["truncated"])
                        self.assertIn("error", await call("read_document_chunks", {"chunk_ids":ids}))
                else:
                    self.assertIn("未配置", result["error"])
                    self.assertCountEqual([row["content"] for row in (await call("read_document_chunks", {"chunk_ids":ids}))["results"]], ["lakefirst.md", "lakesecond.txt"])
            finally:
                await runtime.shutdown()

    async def test_file_write_fault_and_delete_cancellation(self):
        with patch("rag.store.os.replace", side_effect=OSError):
            with self.assertRaises(OSError):
                await self.upload(self.sid, "a.txt", b"a")
        self.assertEqual(await self.rt.list_documents(self.sid), [])
        self.assertEqual(list(get_data_paths().document_dir(self.sid).iterdir()), [])
        doc = await self.upload(self.sid, "a.txt", b"a")
        entered, release = threading.Event(), threading.Event()
        delete = store.delete_document
        def held(*args):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            return delete(*args)
        with patch.object(store, "delete_document", held):
            job = asyncio.create_task(self.rt.delete_document(self.sid, doc["document_id"]))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 4))
                job.cancel()
                with self.assertRaises(SessionBusy):
                    await self.upload(self.sid, "new.md", b"b")
            finally:
                release.set()
            self.assertTrue(await asyncio.wait_for(job, 5))
        self.assertEqual(await self.rt.list_documents(self.sid), [])

    async def test_cli_file_path_with_spaces_list_and_delete(self):
        from functools import partial
        import main
        await self.rt.shutdown()
        file = get_data_paths().root / "trip plan.md"
        file.write_text("lake")
        commands = iter(["1", "/upload " + str(file), "/documents", "/delete-document", "y", "/exit"])
        def command(prompt):
            value = next(commands)
            if value == "/delete-document":
                docs = store.list_documents(self.sid) + store.list_documents(self.other)
                return value + " " + docs[0]["document_id"]
            return value
        factory = partial(RuntimeManager, client_factory=AsyncMock, embedding_factory=mock_client,
                          executor_factory=lambda: ToolExecutor(include_amap=False))
        with patch("main.RuntimeManager", factory), patch("builtins.input", command), patch("builtins.print") as output:
            await asyncio.wait_for(main.main(), 5)
        records = [call.args[0] for call in output.call_args_list if call.args and isinstance(call.args[0], dict)]
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0], records[1])
        self.assertEqual(records[0]["filename"], file.name)
        self.assertEqual(store.list_documents(self.sid) + store.list_documents(self.other), [])
