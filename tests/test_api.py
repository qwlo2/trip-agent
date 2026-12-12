"""HTTP 接口使用临时目录和真实 Runtime，模型与 MCP 离线。"""

import asyncio
import json
import os
import socket
import unittest
from contextlib import AsyncExitStack, asynccontextmanager, closing
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch
from urllib.parse import quote

from fastapi import FastAPI
import httpx
import uvicorn

import server
from data_paths import get_data_paths
from database.sqlite import get_connection
from runtime.manager import RuntimeManager
from session import SessionIntegrityError
from session_repository import LogCleanupError
from test_compact import completion
from tool_executor import ToolExecutor


def frames(text):
    """逐帧读取 SSE，遇到未转义的正文换行时解析会失败。"""
    result = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        result.append((int(fields["id"]), fields["event"], json.loads(fields["data"])))
    return result


@asynccontextmanager
async def loopback(app):
    """监听系统分配的本地端口；startup 完成后才让测试建立真实连接。"""
    ready = asyncio.Event()

    class LocalServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        config = uvicorn.Config(app, lifespan="off", ws="none", log_config=None, access_log=False)
        service = LocalServer(config)
        serving = asyncio.create_task(service.serve(sockets=[sock]))
        try:
            await asyncio.wait_for(ready.wait(), 5)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{sock.getsockname()[1]}", trust_env=False,
                                         timeout=5) as client:
                yield client
        finally:
            service.should_exit = True
            await asyncio.wait_for(serving, 6)


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = AsyncExitStack()
        self.addAsyncCleanup(self.stack.aclose)
        tmp = self.stack.enter_context(TemporaryDirectory())
        self.stack.enter_context(patch.dict(os.environ, DSH_DATA_DIR=tmp))
        get_data_paths.cache_clear()
        self.stack.callback(get_data_paths.cache_clear)
        self.model = AsyncMock()
        self.model.ask_stream.return_value = completion("回答")
        self.app = server.app

        def make(directory):
            return RuntimeManager(directory, max_pending_tasks=2, max_completed_tasks=1,
                                  client_factory=lambda: self.model,
                                  executor_factory=lambda: ToolExecutor(include_amap=False))

        factory = self.stack.enter_context(patch.object(server, "RuntimeManager", side_effect=make))
        await self.stack.enter_async_context(self.app.router.lifespan_context(self.app))
        factory.assert_called_once()
        self.rt = self.app.state.runtime
        self.http = await self.stack.enter_async_context(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://localhost:8000"))
        self.release = asyncio.Event()
        self.stack.callback(self.release.set)

    async def create(self, name="旅行"):
        response = await self.http.post("/sessions", json={"name": name})
        self.assertEqual(response.status_code, 201)
        return response.json()["session_id"]

    async def submit(self, sid):
        response = await self.http.post(f"/sessions/{sid}/tasks", json={"question": "杭州"})
        self.assertEqual((response.status_code, response.json()["status"]), (202, "queued"))
        return response.json()["task_id"]

    async def test_document_http_contract(self):
        from test_rag import mock_client
        from rag.upload import MAX_BYTES
        sid = await self.create()
        url = f"/sessions/{sid}/documents"
        headers = {"Content-Type": "application/octet-stream"}

        async def upload(name, content):
            return await self.http.post(url, params={"filename": name}, content=content, headers=headers)
        self.assertEqual((await upload("test.md", b"text")).status_code, 503)
        self.rt._embedding = mock_client()
        for name, content, status in [("a.pdf", b"text", 415), ("a.md", b"\xff", 422),
                                      ("../private.md", b"a", 422), ("empty.md", b"", 422)]:
            self.assertEqual((await upload(name, content)).status_code, status)
        async def parts():
            yield b"a" * MAX_BYTES
            yield b"b"
        self.assertEqual((await upload("x.md", parts())).status_code, 413)
        self.assertEqual(list(get_data_paths().uploads.iterdir()), [])
        self.assertEqual((await self.http.get("/sessions/missing/documents")).status_code, 404)
        with self.rt._manage(sid):
            self.assertEqual((await upload("a.md", b"text")).status_code, 409)
            self.assertEqual((await self.http.get(url)).json(), [])
            self.assertEqual(list(get_data_paths().uploads.iterdir()), [])
        create = self.rt._embedding.api.embeddings.create
        respond = create.side_effect

        async def check_visibility(**kwargs):
            if create.await_count == 2:
                self.assertEqual((await self.http.get(url)).json(), [])
            return await respond(**kwargs)

        create.side_effect = check_visibility
        raw = b"lake" * 16500
        result = await upload("行程.md", raw)
        self.assertEqual(result.status_code, 201)
        doc = result.json()
        self.assertEqual(doc["chunk_count"], 33)
        duplicate = await upload("别名.txt", raw)
        self.assertEqual((duplicate.status_code, duplicate.json()), (200, doc))
        self.assertEqual(create.await_count, 2)
        self.assertEqual(set(doc), {"filename", "size_bytes", "created_at", "chunk_count", "document_id"})
        self.assertEqual((await self.http.get(url)).json(), [doc])
        self.rt._embedding.api.embeddings.create.side_effect = None
        self.rt._embedding.api.embeddings.create.return_value.data = []
        self.assertEqual((await upload("bad.md", b"text")).status_code, 502)
        self.assertEqual(list(get_data_paths().uploads.iterdir()), [])
        path = url + "/" + doc["document_id"]
        self.assertEqual((await self.http.delete(path)).status_code, 204)
        self.assertEqual((await self.http.delete(path)).status_code, 404)

    async def test_turn_language_validation_default_and_session_history(self):
        sid = await self.create()
        url = f"/sessions/{sid}/tasks"
        log = get_data_paths().event_log(sid)
        original = log.read_bytes()
        self.assertEqual((await self.http.post(url, json={"question": "杭州", "language": "fr"})).status_code, 422)
        for extra, directive, last_line in [
            ({}, "【当前任务语言要求】", "JSON 字段名、工具名称、工具参数结构及协议标识符。"),
            ({"language": "en"}, "[Current Task Language Requirements]", "tool argument structures, or protocol identifiers."),
        ]:
            result = await self.http.post(url, json={"question": "杭州", **extra})
            self.assertEqual(result.status_code, 202)
            task = await asyncio.wait_for(self.rt.wait(result.json()["task_id"]), 5)
            self.assertEqual(task["answer"], "回答")
            self.assertNotIn("language", task)
            messages = self.model.ask_stream.await_args.args[0]
            self.assertEqual([m["role"] for m in messages].count("system"), 1)
            self.assertEqual(messages[0]["content"].count(directive), 1)
            self.assertTrue(messages[0]["content"].endswith(last_line))
            self.assertNotIn("你是一名中文旅游导游", messages[0]["content"])
            self.assertEqual(messages[-1]["content"], "杭州")
            self.assertTrue(log.read_bytes().startswith(original))
            self.assertNotIn(directive, log.read_text())

    async def test_message_history_is_read_only_and_available_during_a_turn(self):
        sid = await self.create()
        url = f"/sessions/{sid}/messages"

        def metadata():
            with closing(get_connection()) as conn:
                return tuple(conn.execute("""
                    SELECT usage, updated_at, last_completed_seq FROM sessions
                    LEFT JOIN stage1_outputs USING (session_id) WHERE session_id=?
                """, (sid,)).fetchone())

        before = metadata()
        with patch.object(self.rt, "_get_or_open", side_effect=AssertionError("不应加载 Agent")):
            result = await self.http.get(url)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json(), {"session_id": sid, "turns": [], "incomplete_turn": None, "next_position": None})
        self.assertEqual(metadata(), before)
        first = await self.submit(sid)
        await asyncio.wait_for(self.rt.wait(first), 5)
        expected = [{"turn": 1, "status": "completed", "user": "杭州", "assistant": "回答"}]
        entered = asyncio.Event()

        async def held(*args, **kwargs):
            entered.set()
            await asyncio.wait_for(self.release.wait(), 5)
            return completion("第二轮")

        self.model.ask_stream.side_effect = held
        second = await self.submit(sid)
        await asyncio.wait_for(entered.wait(), 5)
        before = metadata()
        result = await self.http.get(url)
        self.assertEqual(result.json(), {"session_id": sid, "turns": expected, "incomplete_turn": 2, "next_position": None})
        self.assertEqual(metadata(), before)
        self.release.set()
        self.assertEqual((await asyncio.wait_for(self.rt.wait(second), 5))["answer"], "第二轮")
        self.assertEqual((await self.http.get(url)).json()["turns"][-1]["assistant"], "第二轮")

        latest = (await self.http.get(url, params={"limit": 1})).json()
        self.assertEqual(([t["turn"] for t in latest["turns"]], latest["next_position"]), ([2], 1))
        earlier = (await self.http.get(url, params={"position": latest["next_position"]})).json()
        self.assertEqual((earlier["turns"], earlier["next_position"]), (expected, None))
        for params in ({"limit": 0}, {"limit": 101}, {"position": -1}):
            self.assertEqual((await self.http.get(url, params=params)).status_code, 422)

    async def test_message_history_error_boundaries(self):
        sid = await self.create()
        url = f"/sessions/{sid}/messages"
        self.assertEqual((await self.http.get("/sessions/missing/messages")).status_code, 404)
        self.assertEqual((await self.http.get("/sessions/%20/messages")).status_code, 422)
        path = get_data_paths().event_log(sid)
        system = path.read_bytes()
        for bad in (None, b"", b'{"seq":0}', system + b"private-broken-json\n",
                    system + b'{"seq":1}\n', system + b'{"seq":0}\n'):
            with self.subTest(bad=bad):
                if bad is None:
                    path.unlink()
                else:
                    path.write_bytes(bad)
                result = await self.http.get(url)
                self.assertEqual(result.status_code, 409)
                self.assertEqual(result.json(), {"detail": "会话状态异常，当前无法继续使用"})
        path.write_bytes(system)
        self.assertEqual((await self.http.get(url)).status_code, 200)
        with closing(get_connection()) as conn, conn:
            conn.execute("UPDATE sessions SET event_log_path='../invalid' WHERE session_id=?", (sid,))
        self.assertEqual((await self.http.get(url)).status_code, 409)
        with patch.object(self.rt._directory, "read_messages", side_effect=RuntimeError("private")):
            result = await self.http.get(url)
            self.assertEqual((result.status_code, result.json()), (500, {"detail": "服务处理请求失败"}))
        await self.rt.shutdown()
        self.assertEqual((await self.http.get(url)).status_code, 503)

    async def test_web_static_routes_and_local_access(self):
        page = await self.http.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("text/html", page.headers["content-type"])
        for path, mime in (("/static/style.css", "text/css"), ("/static/app.js", "javascript")):
            self.assertIn(path, page.text)
            asset = await self.http.get(path)
            self.assertEqual(asset.status_code, 200)
            self.assertIn(mime, asset.headers["content-type"])
            self.assertTrue(asset.content)
        for path in ("/", "/static/app.js"):
            self.assertEqual((await self.http.get(path, headers={"Host": "outside.test"})).status_code, 400)
            self.assertEqual((await self.http.get(path, headers={"Origin": "null"})).status_code, 403)
        self.assertEqual((await self.http.get("/docs")).status_code, 200)
        schema = (await self.http.get("/openapi.json")).json()
        self.assertNotIn("/", schema["paths"])
        self.assertEqual((await self.http.get("/health")).json(), {"status": "running"})

    async def test_sessions_and_lifespan(self):
        h = await self.http.get("/health")
        self.assertEqual((h.status_code, h.json()), (200, {"status": "running"}))
        a, b = await self.create(), await self.create("B")
        rows = (await self.http.get("/sessions")).json()
        self.assertEqual(len(rows), 2)
        self.assertEqual(set(rows[0]), {"session_id", "name", "is_archived", "usage", "created_at"})
        before = next(r["usage"] for r in rows if r["session_id"] == a)
        self.assertEqual((await self.http.post(f"/sessions/{a}/open")).json()["session_id"], a)
        first = (await self.http.get("/sessions?limit=1")).json()
        self.assertEqual((len(first), first[0]["usage"], first[0]["session_id"]), (1, before + 1, a))
        self.assertEqual((await self.http.get("/sessions?limit=1&offset=1")).json()[0]["session_id"], b)
        for value, changed in [(True, True), (True, False), (False, True)]:
            self.assertEqual((await self.http.patch(f"/sessions/{a}", json={"archived": value})).json(),
                             {"changed": changed})
            self.assertEqual(len((await self.http.get("/sessions")).json()), 1 if value else 2)
        self.assertEqual((await self.http.patch("/sessions/missing", json={"archived": True})).json(), {"changed": False})
        self.assertEqual((await self.http.post("/sessions/missing/open")).status_code, 404)
        self.assertEqual((await self.http.delete(f"/sessions/{a}")).status_code, 204)
        self.assertEqual((await self.http.delete(f"/sessions/{a}")).status_code, 404)
        await self.stack.aclose()
        self.model.close.assert_awaited_once()

    async def test_rename_session(self):
        # 隔离后台记忆作业自身的写入，以便逐行比较重命名前后的状态。
        self.rt._memory.stop()
        await asyncio.wait_for(self.rt._memory_task, 5)
        sid = await self.create()
        await self.create("杭州")
        url = f"/sessions/{sid}/name"
        task = await self.submit(sid)
        await asyncio.wait_for(self.rt.wait(task), 5)
        await self.http.get(f"/sessions/{sid}/messages")
        path = get_data_paths().event_log(sid)

        def snapshot():
            with closing(get_connection()) as conn:
                row = dict(conn.execute("SELECT * FROM sessions WHERE session_id=?", (sid,)).fetchone())
                row.pop("name")
                memory = [list(map(tuple, conn.execute("SELECT * FROM " + table)))
                          for table in ("stage1_outputs", "memory_jobs")]
            return row, memory, path.read_bytes(), path.with_name("turns.idx").read_bytes()

        before = snapshot()
        with patch.object(self.rt, "_get_or_open", side_effect=AssertionError("不应加载 Agent")):
            for name in ("  杭州 ", "杭州"):
                result = await self.http.patch(url, json={"name": name})
                self.assertEqual((result.status_code, result.json()), (200, {"session_id": sid, "name": "杭州"}))
        rows = (await self.http.get("/sessions")).json()
        self.assertEqual([r["name"] for r in rows], ["杭州", "杭州"])
        self.assertEqual(snapshot(), before)
        for body in ({}, {"name": "  "}, {"name": 1}):
            self.assertEqual((await self.http.patch(url, json=body)).status_code, 422)
        self.assertEqual((await self.http.patch("/sessions/missing/name", json={"name": "X"})).status_code, 404)

        entered = asyncio.Event()
        async def held(*args, **kwargs):
            entered.set()
            await asyncio.wait_for(self.release.wait(), 5)
            return completion("完成")
        self.model.ask_stream.side_effect = held
        task = await self.submit(sid)
        try:
            await asyncio.wait_for(entered.wait(), 5)
            self.assertEqual((await self.http.patch(url, json={"name": "占用"})).status_code, 409)
            self.assertEqual((await self.http.delete(f"/sessions/{sid}")).status_code, 409)
        finally:
            self.release.set()
        self.assertEqual((await asyncio.wait_for(self.rt.wait(task), 5))["status"], "completed")
        await self.rt.shutdown()
        self.assertEqual((await self.http.patch(url, json={"name": "关闭"})).status_code, 503)

    async def test_start_failure(self):
        fresh = FastAPI(lifespan=server.lifespan)
        with patch("runtime.manager.MemoryManager.recover", side_effect=RuntimeError("startup")), self.assertRaisesRegex(
            RuntimeError, "startup"
        ):
            async with fresh.router.lifespan_context(fresh):
                self.fail("启动失败后不应进入服务阶段")
        self.assertFalse(hasattr(fresh.state, "runtime"))
        self.model.close.assert_awaited_once()

    async def test_security_and_safe_errors(self):
        for headers, status in [({"Host": "external.test"}, 400), ({"Host": "127.0.0.1"}, 200),
                                ({"Origin": "http://localhost:8000"}, 200), ({"Origin": "null"}, 403),
                                ({"Origin": "http://external.test"}, 403), ({"Origin": "http://localhost"}, 403)]:
            self.assertEqual((await self.http.get("/health", headers=headers)).status_code, status)
        for blank in ("", " ", "\t", "\n", "\u001c", "\u001d", "\u001e", "\u001f"):
            requests = [("POST", "/sessions", {"json": {"name": blank}}),
                        ("POST", "/sessions/a/tasks", {"json": {"question": blank}})]
            if blank:
                segment = quote(blank, safe="")
                requests.extend([("GET", f"/tasks/{segment}", {}), ("POST", f"/sessions/{segment}/open", {})])
            for method, url, kwargs in requests:
                with self.subTest(blank=repr(blank), url=url):
                    result = await self.http.request(method, url, **kwargs)
                    self.assertEqual((result.status_code, result.json()), (422, {"detail": "请求参数无效"}))

        name, question = "  Hangzhou  ", "  杭州三日游  "
        with patch.object(self.rt, "create_session", wraps=self.rt.create_session) as create:
            sid = await self.create(name)
            create.assert_awaited_once_with(name)
        with patch.object(self.rt, "submit", wraps=self.rt.submit) as submit:
            result = await self.http.post(f"/sessions/{sid}/tasks", json={"question": question})
            self.assertEqual(result.status_code, 202)
            submit.assert_called_once_with(sid, question, language="zh-CN")

        secret = "fictional-secret-detail"
        for method, url, kwargs in [
            ("POST", "/sessions", {"json": {"name": {"key": secret}}}),
            ("PATCH", "/sessions/a", {"json": {"archived": "true"}}),
            ("GET", "/sessions?limit=101", {}), ("GET", "/sessions?offset=-1", {}),
        ]:
            result = await self.http.request(method, url, **kwargs)
            self.assertEqual((result.status_code, result.json()), (422, {"detail": "请求参数无效"}))
        for fault, status, detail in [(KeyError(secret), 500, "服务处理请求失败"),
                                      (ValueError(secret), 500, "服务处理请求失败"),
                                      (SessionIntegrityError(secret), 409, "会话状态异常，当前无法继续使用"),
                                      (LogCleanupError(secret), 500, "会话目录记录已删除，本地日志清理失败")]:
            with patch.object(self.rt, "delete_session", side_effect=fault):
                result = await self.http.delete("/sessions/a")
                self.assertEqual((result.status_code, result.json()), (status, {"detail": detail}))
        await self.rt.shutdown()
        self.assertEqual((await self.http.get("/health")).status_code, 503)
        self.assertEqual((await self.http.post("/sessions", json={"name": "A"})).status_code, 503)

    async def test_terminal_replay_gap_and_cursor(self):
        async def model(*args, on_delta, **kwargs):
            for _ in range(520):
                on_delta("甲\n乙")
            return completion("答案")

        self.model.ask_stream.side_effect = model
        sid = await self.create()
        key = await self.submit(sid)
        await asyncio.wait_for(self.rt.wait(key), 5)
        url = f"/tasks/{key}/events"
        r = await self.http.get(url)
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.headers["content-type"].startswith("text/event-stream"))
        events = frames(r.text)
        gap, start, end = events[0], events[1], events[-1]
        self.assertEqual(gap, (start[0] - 1, "stream/gap", {"missing_from": 1, "missing_to": start[0] - 1}))
        self.assertEqual(start[2]["delta"], "甲\n乙")
        self.assertEqual([e[2]["answer"] for e in events if e[1] == "task/end"], ["答案"])
        self.assertEqual((end[2]["question"], end[2]["turn"]), ("杭州", 1))
        self.assertEqual((await self.http.get(f"/tasks/{key}")).json(), end[2])
        self.assertEqual((await self.http.get("/tasks")).json(), [end[2]])
        replay = await self.http.get(url + "?after=invalid", headers={"Last-Event-ID": str(end[0] - 1)})
        self.assertEqual(frames(replay.text), [end])
        self.assertEqual((await self.http.get(url, params={"after": end[0]})).status_code, 204)
        for cursor in ("", "-1", "1.5", "1_0", str(end[0] + 1)):
            self.assertEqual((await self.http.get(url, params={"after": cursor})).status_code, 422)
        compact = await self.http.post(f"/sessions/{sid}/compact")
        self.assertEqual(compact.status_code, 202)
        compact_id = compact.json()["task_id"]
        await asyncio.wait_for(self.rt.wait(compact_id), 5)
        task = (await self.http.get(f"/tasks/{compact_id}")).json()
        self.assertEqual((task["question"], task["turn"]), (None, None))
        self.assertEqual(task["result"]["status"], "skipped")
        self.assertEqual((await self.http.get("/tasks")).json(), [task])
        for method, path in [("GET", url), ("GET", f"/tasks/{key}"), ("POST", f"/tasks/{key}/cancel")]:
            self.assertEqual((await self.http.request(method, path)).status_code, 404)
        missing = await self.submit("does-not-exist")
        await asyncio.wait_for(self.rt.wait(missing), 5)
        end = frames((await self.http.get(f"/tasks/{missing}/events")).text)[-1][2]
        self.assertEqual((end["question"], end["turn"]), ("杭州", None))
        self.assertEqual((end["status"], end["error"]), ("failed", "会话不存在"))

    async def test_failed_task_sse_uses_safe_snapshot(self):
        self.model.ask_stream.side_effect = RuntimeError("fictional-private-response")
        key = await self.submit(await self.create())
        await asyncio.wait_for(self.rt.wait(key), 5)
        response = await self.http.get(f"/tasks/{key}/events")
        self.assertNotIn("fictional-private-response", response.text)
        _, kind, snapshot = frames(response.text)[-1]
        self.assertEqual((snapshot["question"], snapshot["turn"]), ("杭州", 1))
        self.assertEqual((kind, snapshot["status"], snapshot["error"]),
                         ("task/end", "failed", "任务执行失败，请查看服务端日志"))

    async def test_live_disconnect_capacity_cancel_and_concurrent_sessions(self):
        entered = [asyncio.Event(), asyncio.Event()]
        calls = iter(entered)
        owner_loop = asyncio.get_running_loop()

        async def model(*args, on_delta, **kwargs):
            self.assertIs(asyncio.get_running_loop(), owner_loop)
            on_delta("实时\n正文")
            next(calls).set()
            await asyncio.wait_for(self.release.wait(), 5)
            return completion("B")

        self.model.ask_stream.side_effect = model
        a, b = await self.create(), await self.create("B")
        key = await self.submit(a)
        await asyncio.wait_for(entered[0].wait(), 5)
        url = f"/tasks/{key}/events"
        async with loopback(self.app) as http:
            async with http.stream("GET", url) as live:
                self.assertEqual(live.status_code, 200)
                block = []
                lines = live.aiter_lines()
                async for line in lines:
                    if line:
                        block.append(line)
                        continue
                    seq, kind, data = frames("\n".join(block))[0]
                    block.clear()
                    if kind == "llm/content_delta":
                        self.assertEqual(data["delta"], "实时\n正文")
                        break
                # 当前 seq 尚无后继。真实 TCP 客户端应立即收到响应头。
                async with http.stream("GET", url, headers={"Last-Event-ID": str(seq)}) as idle:
                    self.assertEqual(idle.status_code, 200)
                self.assertEqual((await http.get(f"/tasks/{key}")).json()["status"], "running")
                second = await self.submit(b)
                await asyncio.wait_for(entered[1].wait(), 5)
                for method, path, body in [("DELETE", f"/sessions/{a}", None),
                                           ("PATCH", f"/sessions/{a}", {"archived": True}),
                                           ("POST", f"/sessions/{a}/tasks", {"question": "重复"})]:
                    self.assertEqual((await http.request(method, path, json=body)).status_code, 409)
                self.assertEqual((await http.post("/sessions/c/compact")).status_code, 429)
                cancel = await http.post(f"/tasks/{key}/cancel")
                self.assertEqual(cancel.json(), {"accepted": True, "status": "cancelling"})
                self.assertFalse((await http.post(f"/tasks/{key}/cancel")).json()["accepted"])
                self.assertEqual((await asyncio.wait_for(self.rt.wait(key), 5))["status"], "cancelled")
                tail = frames((await http.get(url, params={"after": seq})).text)
                self.assertEqual([e[1] for e in tail], ["task/cancelling", "task/end"])
                self.assertEqual(tail[-1][2]["status"], "cancelled")
                self.release.set()
                self.assertEqual((await asyncio.wait_for(self.rt.wait(second), 5))["answer"], "B")
                self.assertEqual((await http.get(url)).status_code, 404)
                remaining = frames("\n".join([line async for line in lines]))
                self.assertEqual(remaining, tail)
