import asyncio
import hashlib
import json
import os
import platform
import sqlite3
import struct
import threading
import time
import tracemalloc
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from data_paths import get_data_paths
from database.sqlite import get_connection
from rag import store
from rag.chunker import CHUNK_SIZE, Chunk, split_chunks
from rag.embedding import BATCH_BYTES, MAX_BATCH, EmbeddingClient, decode
from rag.parser import READ_SIZE, DocumentError, parse_document, validate_filename
from rag.upload import receive_file, UPLOAD_BLOCK_SIZE
from rag.snippet import extract_snippet
from rag.staging import HEADER, MAX_SOURCE_BYTES, read_records, write_batch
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


class StagingTests(unittest.TestCase):
    def test_binary_layout_and_round_trip(self):
        self.assertEqual(HEADER.size, 12)
        chunks = list(split_chunks(["湖🙂\r\n" * 501]))
        chunks[0].source["label"] = "杭州"
        source = json.dumps(chunks[0].source, ensure_ascii=False, separators=(",", ":")).encode()
        content = chunks[0].content.encode()
        for dimension in (2, 13):
            with self.subTest(dimension=dimension), TemporaryFile() as file:
                blobs = [struct.pack("<f", value) * dimension for value in (.5, -.25)]
                write_batch(file, chunks, blobs, dimension)
                file.seek(0)
                self.assertEqual(file.read(12), struct.pack("<III", 0, len(source), len(content)))
                self.assertEqual(file.read(len(source)), source)
                self.assertEqual(file.read(len(content)), content)
                self.assertEqual(file.read(dimension * 4), blobs[0])
                file.seek(0)
                records = read_records(file, dimension, len(chunks))
                for chunk, blob, record in zip(chunks, blobs, records, strict=True):
                    index, stored_source, text, vector = record
                    self.assertEqual((index, json.loads(stored_source), text, vector),
                                     (chunk.chunk_index, chunk.source, chunk.content, blob))

    def test_invalid_records(self):
        header = HEADER.pack(0, 2, 1)
        record = header + b"{}x" + struct.pack("<f", 1)
        for data, count, message in [
            (header[:-1], 1, "不完整"),
            (header + b"{", 1, "不完整"),
            (header + b"{}", 1, "不完整"),
            (record[:-1], 1, "不完整"),
            (record, 2, "不完整"),
            (record * 2, 1, "多余数据"),
            (record * 2, 2, "编号不连续"),
            (HEADER.pack(1, 2, 1), 1, "编号不连续"),
            (HEADER.pack(0, MAX_SOURCE_BYTES + 1, 1), 1, "字段长度"),
            (HEADER.pack(0, 2, CHUNK_SIZE * 4 + 1), 1, "字段长度"),
            (HEADER.pack(0, 0, 1), 1, "字段长度"),
        ]:
            with self.subTest(data=data, count=count), TemporaryFile() as file:
                file.write(data)
                file.seek(0)
                with self.assertRaisesRegex(ValueError, message):
                    for _ in read_records(file, 1, count):
                        pass

    def test_write_rejects_invalid_fields_and_vector_count(self):
        chunk = Chunk(0, "x", {})
        with TemporaryFile() as file:
            for item, blobs in [
                (chunk, []),
                (chunk, [b"abc"]),
                (Chunk(0, "🙂" * (CHUNK_SIZE + 1), {}), [b"1234"]),
                (Chunk(0, "x", {"label": "湖" * MAX_SOURCE_BYTES}), [b"1234"]),
            ]:
                with self.assertRaises(ValueError):
                    write_batch(file, [item], blobs, 1)
            self.assertEqual(file.tell(), 0)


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
            return list(parse_document(path))

        text = "湖" * 1999 + "\n# Price １２３\n"
        chunks = list(split_chunks(parse("测试.MARKDOWN", text.encode("utf-8-sig"))))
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

    def test_chunk_boundaries_and_source(self):
        # 第一个窗口以 CRLF 结束，第二个窗口给末尾空白让出一个字符。
        expected = ["湖🙂" * 999 + "\r\n", "x" * 1999, "y \n"]
        text = "".join(expected)
        for width in (1, 1999, 2000, 2001, 8192):
            with self.subTest(width=width):
                parts = (text[i:i + width] for i in range(0, len(text), width))
                chunks = list(split_chunks(parts))
                self.assertEqual([c.content for c in chunks], expected)
                self.assertEqual([c.chunk_index for c in chunks], [0, 1, 2])
                self.assertEqual([c.source for c in chunks], [
                    dict(type="text", char_start=0, char_end=2000, line_start=1, line_end=1),
                    dict(type="text", char_start=2000, char_end=3999, line_start=2, line_end=2),
                    dict(type="text", char_start=3999, char_end=4002, line_start=2, line_end=2),
                ])
        path = get_data_paths().uploads / "input"
        text = "x" * (READ_SIZE - 4) + "🙂湖" * READ_SIZE + "\r\nlast"
        path.write_bytes(text.encode("utf-8-sig"))
        parts = list(parse_document(path))
        self.assertEqual(len(parts[0]), READ_SIZE)
        self.assertEqual("".join(parts), text)
        chunks = list(split_chunks(parts))
        self.assertEqual("".join(c.content for c in chunks), text)
        self.assertTrue(all(c.content.strip() and len(c.content) <= CHUNK_SIZE for c in chunks))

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
        def parse(path):
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            yield from parse_document(path)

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
            with (patch("rag.indexer.parse_document", side_effect=AssertionError),
                  patch("rag.indexer.TemporaryFile", side_effect=AssertionError),
                  patch.object(store, "MAX_DOCUMENTS", 1)):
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

    async def test_pull_batches_and_publish(self):
        paths = get_data_paths()
        # 第一批受数量限制，后续批次受 UTF-8 字节限制。
        texts = [f"lake{i}".ljust(CHUNK_SIZE, "x") for i in range(32)]
        texts.extend(str(i).ljust(CHUNK_SIZE, "湖") for i in range(21))
        raw = "".join(texts).encode("utf-8-sig")
        consumed = 0
        entered, release = asyncio.Event(), asyncio.Event()
        create = self.embedding.api.embeddings.create
        respond = create.side_effect
        staged = 0
        staging = None

        def observe(path):
            nonlocal consumed
            for part in parse_document(path):
                consumed += len(part)
                yield part

        async def embed(**kwargs):
            if not staged:
                entered.set()
                await asyncio.wait_for(release.wait(), 5)
            return await respond(**kwargs)

        def save(file, batch, blobs, dimension):
            nonlocal staged, staging
            if not staged:
                staging = file
                self.assertEqual(consumed, first_read)
            self.assertIs(file, staging)
            self.assertEqual(batch[0].chunk_index, staged)
            start = file.tell()
            write_batch(file, batch, blobs, dimension)
            staged += len(batch)
            self.assertGreater(file.tell(), start)
            with closing(get_connection()) as conn:
                self.assertEqual(conn.execute("SELECT count(*) FROM document_chunks").fetchone()[0], 0)
            self.assertEqual(store.list_documents(self.sid), [])

        create.side_effect = embed
        with patch("rag.indexer.parse_document", observe), patch("rag.indexer.write_batch", save):
            job = asyncio.create_task(self.upload(self.sid, "lake.md", raw))
            try:
                await asyncio.wait_for(entered.wait(), 5)
                first_read = consumed
                self.assertLess(first_read, len(texts) * CHUNK_SIZE)
                self.assertLessEqual(first_read, (MAX_BATCH + 2) * CHUNK_SIZE + READ_SIZE)
                self.assertEqual(await self.rt.list_documents(self.sid), [])
                self.chat.ask_stream.return_value = completion("ok")
                result = await asyncio.wait_for(self.rt.wait(self.rt.submit(self.other, "other")), 4)
                self.assertEqual(result["answer"], "ok")
            finally:
                release.set()
                doc = await asyncio.wait_for(job, 5)
        self.assertTrue(staging.closed)
        self.assertEqual(staged, len(texts))
        batches = [call.kwargs["input"] for call in create.await_args_list]
        self.assertEqual([len(batch) for batch in batches], [32, 10, 10, 1])
        self.assertTrue(all(sum(len(t.encode()) for t in batch) <= BATCH_BYTES for batch in batches))
        self.assertEqual([t for batch in batches for t in batch], texts)
        self.assertEqual(doc["chunk_count"], len(texts))
        self.assertEqual(paths.document_file(self.sid, doc["document_id"]).read_bytes(), raw)
        self.assertEqual(list(paths.uploads.iterdir()), [])
        with closing(get_connection()) as conn:
            self.assertEqual(conn.execute("SELECT content_hash FROM documents").fetchone()[0],
                             hashlib.sha256(raw).hexdigest())
            rows = conn.execute("SELECT * FROM document_chunks ORDER BY chunk_index")
            for i, (row, text) in enumerate(zip(rows, texts, strict=True)):
                self.assertEqual((row["chunk_index"], row["content"]), (i, text))
                self.assertEqual(json.loads(row["source"]), dict(type="text", char_start=i * CHUNK_SIZE,
                                 char_end=(i + 1) * CHUNK_SIZE, line_start=1, line_end=1))
                vector = (.6, .8) if "lake" in text else (0, 1)
                self.assertEqual(row["embedding"], struct.pack("<2f", *vector))

    async def test_late_invalid_input_discards_staging(self):
        for suffix, message in [(b"\xff", "UTF-8"), (b"\0", "NUL"), (b" " * 5000, "连续空白")]:
            with self.subTest(message=message), patch("rag.indexer.write_batch", wraps=write_batch) as save:
                with self.assertRaisesRegex(DocumentError, message) as error:
                    await self.upload(self.sid, "late.md", b"x" * 90000 + suffix)
                self.assertEqual(error.exception.status, 422)
                save.assert_called_once()
                self.assertTrue(save.call_args.args[0].closed)
                self.assertEqual(list(get_data_paths().uploads.iterdir()), [])
                self.assertEqual(await self.rt.list_documents(self.sid), [])
                with closing(get_connection()) as conn:
                    self.assertIsNone(conn.execute("SELECT 1 FROM document_chunks").fetchone())

    async def test_staging_and_final_import_failure(self):
        original = await self.upload(self.sid, "keep.md", b"keep")
        paths = get_data_paths()

        def fail_write(file, batch, blobs, dimension):
            if batch[0].chunk_index == 0:
                return write_batch(file, batch, blobs, dimension)
            with patch.object(file, "write", side_effect=OSError("write failed")):
                write_batch(file, batch, blobs, dimension)

        def duplicate_index(file, batch, blobs, dimension):
            if batch[0].chunk_index:
                batch[-1] = batch[0]
            write_batch(file, batch, blobs, dimension)

        for writer, error, message in [(fail_write, OSError, "write failed"),
                                       (duplicate_index, ValueError, "编号不连续")]:
            with self.subTest(writer=writer), patch("rag.indexer.write_batch", writer):
                with self.assertRaisesRegex(error, message):
                    await self.upload(self.sid, "staging.md", b"a" * 68000)
                self.assertEqual(list(paths.uploads.iterdir()), [])
                self.assertEqual(await self.rt.list_documents(self.sid), [original])
        with closing(get_connection()) as conn:
            conn.execute("""CREATE TRIGGER fail_import BEFORE INSERT ON document_chunks
                            WHEN NEW.chunk_index = 1 BEGIN SELECT RAISE(ABORT, 'import failed'); END""")
            with self.assertRaisesRegex(sqlite3.IntegrityError, "import failed"):
                await self.upload(self.sid, "import.md", b"b" * 68000)
            self.assertEqual(conn.execute("SELECT count(*) FROM document_chunks").fetchone()[0], 1)
        self.assertEqual(await self.rt.list_documents(self.sid), [original])
        self.assertEqual(list(paths.uploads.iterdir()), [])
        kept = paths.document_file(self.sid, original["document_id"])
        self.assertEqual(list(paths.document_dir(self.sid).iterdir()), [kept])
        self.assertEqual(kept.read_bytes(), b"keep")

    async def test_flush_or_seek_failure_precedes_file_move(self):
        for operation in ("flush", "seek"):
            with self.subTest(operation=operation), TemporaryFile() as file:
                with (patch("rag.indexer.TemporaryFile", return_value=file),
                      patch.object(file, operation, side_effect=OSError(operation))):
                    with self.assertRaisesRegex(OSError, operation):
                        await self.upload(self.sid, "flush.md", b"data")
                self.assertTrue(file.closed)
                self.assertFalse(get_data_paths().document_dir(self.sid).exists())
                self.assertEqual(list(get_data_paths().uploads.iterdir()), [])
                self.assertEqual(await self.rt.list_documents(self.sid), [])

    async def test_cancel_during_file_creation_and_staging(self):
        paths = get_data_paths()
        for target in ("create", "write"):
            entered, release = threading.Event(), threading.Event()
            staging = None

            def hold(file):
                nonlocal staging
                staging = file
                entered.set()
                if not release.wait(5):
                    raise TimeoutError
                self.assertFalse(file.closed)

            def create(**kwargs):
                file = TemporaryFile(**kwargs)
                hold(file)
                return file

            def write(file, batch, blobs, dimension):
                hold(file)
                write_batch(file, batch, blobs, dimension)

            worker = (patch("rag.indexer.TemporaryFile", create) if target == "create"
                      else patch("rag.indexer.write_batch", write))
            with self.subTest(target=target), worker:
                job = asyncio.create_task(self.upload(self.sid, "cancel.md", b"x" * 90000))
                try:
                    self.assertTrue(await asyncio.to_thread(entered.wait, 4))
                    job.cancel()
                    self.assertEqual(await self.rt.list_documents(self.sid), [])
                    job.cancel()
                    self.assertFalse(job.done())
                    self.assertFalse(staging.closed)
                    with self.assertRaises(SessionBusy):
                        self.rt.submit(self.sid, "busy")
                finally:
                    release.set()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(job, 5)
                self.assertTrue(staging.closed)
                self.assertEqual(list(paths.uploads.iterdir()), [])
                self.assertEqual(await self.rt.list_documents(self.sid), [])
        self.embedding.api.embeddings.create.assert_awaited_once()

    async def test_streaming_peak_memory(self):
        # tracemalloc 统计整个进程，先排空后台记忆工作。
        self.rt._memory.stop()
        await asyncio.wait_for(self.rt._memory_task, 5)

        class Embedding:
            model, dimension, space_id = "test", 128, "memory"
            max_batch = 0

            async def embed_texts(self, texts):
                self.max_batch = max(self.max_batch, len(texts))
                return [[1.0] + [0.0] * (self.dimension - 1) for _ in texts]

        async def measure(count):
            size = 0
            embedding = Embedding()

            def save(file, batch, blobs, dimension):
                nonlocal size
                write_batch(file, batch, blobs, dimension)
                size = file.tell()

            async def stream():
                block = b"x" * (MAX_BATCH * CHUNK_SIZE)
                for _ in range(count // MAX_BATCH):
                    yield block

            with patch.object(self.rt, "_embedding", embedding), patch("rag.indexer.write_batch", save):
                async with receive_file("memory.txt", stream()) as uploaded:
                    tracemalloc.start()
                    try:
                        start = time.perf_counter()
                        result = await self.rt.upload_document(self.sid, uploaded)
                        elapsed = time.perf_counter() - start
                        peak = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
            self.assertEqual(result.document["chunk_count"], count)
            self.assertEqual(embedding.max_batch, MAX_BATCH)
            print(f"{count} chunks: staging={size} B, peak={peak} B, "
                  f"max_batch={embedding.max_batch}, elapsed={elapsed:.4f} s")
            return peak, size

        print(f"{platform.python_implementation()} {platform.python_version()} {platform.system()} "
              f"SQLite {sqlite3.sqlite_version}")
        small, small_size = await measure(64)
        large, large_size = await measure(512)
        self.assertGreater(large_size, small_size)
        self.assertLess(large, small * 3)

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
        staging = None

        def held(file, dimension, chunk_count):
            nonlocal staging
            staging = file
            entered.set()
            if not release.wait(5):
                raise TimeoutError
            yield from read_records(file, dimension, chunk_count)

        with patch.object(store, "read_records", held):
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
                self.assertFalse(staging.closed)
            finally:
                release.set()
            self.assertEqual((await asyncio.wait_for(task, 5))["chunk_count"],1)
            self.assertTrue(staging.closed)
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
            unlink = Path.unlink

            def fail_document_cleanup(target, **kwargs):
                if target == path:
                    raise OSError("document cleanup failed")
                unlink(target, **kwargs)

            with patch.object(Path, "unlink", fail_document_cleanup):
                with self.assertRaisesRegex(DocumentError,"清理失败"):
                    await self.rt.delete_document(self.sid,doc["document_id"])
            self.assertEqual(await self.rt.list_documents(self.sid), [])
            with patch.object(store,"confirmed",side_effect=DocumentError(500,"无法确认")):
                with self.assertRaisesRegex(DocumentError,"无法确认"):
                    await self.upload(self.sid,"c.txt",b"c")
            self.assertEqual(sorted(p.read_bytes() for p in directory.iterdir()), [b"b",b"c"])
            self.assertEqual(list(get_data_paths().uploads.iterdir()), [])

    async def test_embedding_cancel_or_failure_never_publishes(self):
        gate = asyncio.Event()
        parsers = []

        def track_parser(path):
            parser = parse_document(path)
            parsers.append(parser)
            return parser

        async def held(**kwargs):
            gate.set()
            await asyncio.Event().wait()
        self.embedding.api.embeddings.create.side_effect = held
        with patch("rag.indexer.parse_document", track_parser):
            job = asyncio.create_task(self.upload(self.sid, "a.txt", b"a" * 90000))
            try:
                await asyncio.wait_for(gate.wait(), 4)
                self.assertIsNotNone(parsers[0].gi_frame)
                with self.assertRaises(SessionBusy):
                    await self.rt.delete_document(self.sid,"missing")
                self.chat.ask_stream.return_value = completion("other")
                self.assertEqual((await asyncio.wait_for(self.rt.wait(self.rt.submit(self.other,"other")),5))["answer"],"other")
            finally:
                job.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(job, 5)
        self.assertIsNone(parsers[0].gi_frame)
        self.embedding.api.embeddings.create.side_effect = [SimpleNamespace(data=[
            SimpleNamespace(index=i,embedding=[1,0]) for i in range(32)]),SimpleNamespace(data=[])]
        with self.assertRaises(DocumentError):
            await self.upload(self.sid,"a.txt",b"a"*66000)
        self.assertFalse(get_data_paths().document_dir(self.sid).exists())
        self.assertEqual(list(get_data_paths().uploads.iterdir()), [])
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
