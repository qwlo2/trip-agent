"""通过离线模型、真实日志和临时 SQLite 验证记忆使用闭环。"""

import asyncio
import json
import os
import sqlite3
import time
import threading
import unittest
from contextlib import closing
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent import GuideAgent, parse_final_answer
from data_paths import get_data_paths
from database.phase2_store import Phase2Store
from database.sqlite import get_connection, init_database, recover_interrupted_jobs
from database.stage1_store import Stage1Store
from memory.reader import search_memory, truncate_middle_with_token_budget, turn_memory_prompt
from memory.search import MAX_CONTENT, MAX_MATCHES, MAX_OUTPUT_BYTES
from memory.settings_loader import load_config
from memory.memory_maneger import MemoryManager
from session import SessionIntegrityError
from session_repository import SessionRepository
from test_compact import FakeAsyncClient, completion, response, tool_call
from tool_executor import ToolExecutor


def step(*calls):
    return response(None, calls=list(calls), finish="tool_calls")


class MemoryUsageTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, DSH_DATA_DIR=temp.name)
        env.start()
        self.addCleanup(env.stop)
        get_data_paths.cache_clear()
        self.addCleanup(get_data_paths.cache_clear)
        self.client = FakeAsyncClient()
        self.manager = SessionRepository("导游", {
            "context_window": 32000, "max_output_tokens": 500, "threshold_ratio": .85, "retain_ratio": .1,
        })
        self.session = self.manager.load(self.manager.create("当前会话"), self.client)
        self.executor = ToolExecutor(include_amap=False)
        self.agent = GuideAgent(self.client, self.executor, self.session)
        self.path = get_data_paths().memory_summary

    def seed(self, sid="A", summary="杭州游览，偏好公交", slug="hangzhou", enabled=1, allow=1):
        now = int(time.time())
        with closing(get_connection()) as conn, conn:
            conn.execute(
                "INSERT INTO sessions(session_id,event_log_path,name,created_at,memory_enabled) VALUES (?,?,?,?,?)",
                (sid, sid, sid, now, enabled),
            )
            conn.execute(
                """INSERT INTO stage1_outputs(session_id,last_completed_seq,source_max_seq,
                   rollout_summary,rollout_slug,generated_at,allow_global) VALUES (?,10,10,?,?,?,?)""",
                (sid, summary, slug, now, allow),
            )

    def usage(self, sid="A"):
        with closing(get_connection()) as conn:
            return tuple(conn.execute(
                "SELECT usage_count,last_usage FROM stage1_outputs WHERE session_id=?", (sid,),
            ).fetchone())

    async def test_snapshot_retrieval_feedback_and_replay(self):
        self.seed(allow=0)
        self.seed("B", "苏州园林", "suzhou")
        self.seed("C", "只有全局记忆用到此来源", "global")
        self.path.write_text("快照甲" + "中" * 5000 + "session-C.md")
        self.executor.register_tool("refresh", "模拟 Phase 2 更新", {"type": "object"},
                                    lambda: self.path.write_text("快照乙"))
        self.client.normal_responses = [
            step(tool_call("search", "search_memory", queries=["杭州", "公交"]), tool_call("update", "refresh")),
            step(tool_call("read", "read_memory", session_id="A"), tool_call("search2", "search_memory", queries=["SUZHOU"])),
            step(tool_call("read2", "read_memory", session_id="B")),
            completion("乘公交去园林", "A", "A", "B", "C"),
            completion("继续坐公交", "A"),
        ]
        with patch.object(Phase2Store, "record_usage", autospec=True, side_effect=Phase2Store.record_usage) as record:
            self.assertEqual((await self.agent.ask("按我的偏好规划")), "乘公交去园林")
            self.assertEqual(record.call_args.args[1], {"A", "B", "C"})
            record.assert_called_once()
        self.assertEqual(self.usage()[0], 1)
        self.assertIsNotNone(self.usage()[1])
        self.assertEqual(self.usage("C")[0], 1)
        for messages, tools, options in self.client.requests:
            self.assertEqual(options["response_format"], {"type": "json_object"})
            self.assertNotIn("finish_answer", [tool["function"]["name"] for tool in tools])
            self.assertEqual([m["role"] for m in messages].count("system"), 1)
            schema = next(tool["function"]["parameters"] for tool in tools if tool["function"]["name"] == "search_memory")
            self.assertEqual(schema["required"], ["queries"])
            self.assertEqual(schema["properties"]["queries"]["type"], "array")
            self.assertEqual(messages[0], self.client.requests[0][0][0])
            self.assertIn("tokens truncated…", messages[0]["content"])
            self.assertIn("快照甲", messages[0]["content"])
            self.assertNotIn("快照乙", messages[0]["content"])
        messages = self.client.requests[-1][0]
        results = {m["tool_call_id"]: json.loads(m["content"]) for m in messages if m["role"] == "tool"}
        item, = results["search"]["results"]
        self.assertEqual((item["session_id"], item["source_seq"], item["slug"]), ("A", 10, "hangzhou"))
        self.assertEqual(item["matched_queries"], ["杭州", "公交"])
        self.assertEqual(item["matches"][0]["content"], "杭州游览，偏好公交")
        self.assertEqual(results["read"]["summary"], "杭州游览，偏好公交")
        self.assertEqual(results["search2"]["results"][0]["session_id"], "B")
        self.assertEqual(results["read2"]["source_seq"], 10)
        replay = self.manager.load(self.session.session_id, self.client)
        self.assertEqual(replay.context.nodes(), self.session.context.nodes())
        surface = replay.context.build()
        calls = [call["id"] for m in surface for call in m.get("tool_calls", [])]
        self.assertEqual(calls, [m["tool_call_id"] for m in surface if m["role"] == "tool"])
        self.assertEqual(surface[-1], completion("乘公交去园林", "A", "A", "B", "C").choices[0].message.model_dump(
            exclude_none=True,
        ))
        self.assertEqual(sum(m["role"] == "assistant" for m in surface), len(self.client.requests))
        self.assertEqual(surface[0]["content"], "导游")
        self.assertNotIn("快照甲", self.session.history.path.read_text())
        agent = GuideAgent(self.client, ToolExecutor(include_amap=False), replay)
        self.assertEqual(await agent.ask("继续"), "继续坐公交")
        self.assertIn("快照乙", self.client.requests[-1][0][0]["content"])
        self.assertIn(surface[-1], self.client.requests[-1][0])
        self.assertEqual(self.usage()[0], 2)
        self.assertEqual(self.usage("B")[0], 1)

    async def test_missing_and_blank_global_memory(self):
        self.client.normal_responses = [completion("你好"), completion("你好")]
        with patch.object(Phase2Store, "record_usage") as record:
            self.assertEqual((await self.agent.ask("你好")), "你好")
            self.path.write_text(" \n")
            self.assertEqual((await self.agent.ask("你好")), "你好")
            record.assert_not_called()
        self.assertEqual(len(self.client.requests), 2)
        self.assertEqual(self.client.requests[0][0][0], self.client.requests[1][0][0])

    async def test_structured_session_replays_and_continues_without_terminal_tool(self):
        messages_before = [
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "tool_calls": [tool_call("lookup", "search_memory", query="杭州")]},
            {"role": "tool", "tool_call_id": "lookup", "content": '{"results":[]}'},
            {"role": "assistant", "reasoning_content": "已完成", "tool_calls": [
                tool_call("old", "finish_answer", answer="旧答案", used_session_ids=["A"]),
            ]},
            {"role": "tool", "tool_call_id": "old", "content": '{"accepted":true}'},
            {"role": "assistant", "content": "旧答案"},
        ]
        commit = self.session.commit_event
        commit({"type": "turn/start", "turn": 1})
        commit({"type": "message", "turn": 1, "message": messages_before[0]})
        for step, batch in enumerate((messages_before[1:3], messages_before[3:5], messages_before[5:]), start=1):
            commit({"type": "step/start", "turn": 1, "step": step})
            for message in batch:
                commit({"type": "message", "turn": 1, "step": step, "message": message})
            commit({"type": "step/end", "turn": 1, "step": step})
        self.session.commit_event({"type": "turn/end", "turn": 1, "reason": "completed"})
        original = self.session.history.path.read_bytes()
        reopened = self.manager.load(self.session.session_id, self.client)
        agent = GuideAgent(self.client, ToolExecutor(include_amap=False), reopened)
        reply = completion("新答案")
        reply.choices[0].message.reasoning_content = "当前回答依据"
        self.client.normal_responses = [reply]
        with patch.object(Phase2Store, "record_usage") as usage:
            self.assertEqual((await agent.ask("新问题")), "新答案")
            usage.assert_not_called()
        messages, tools, _ = self.client.requests[0]
        self.assertEqual(messages[1:-1], messages_before)
        self.assertNotIn("finish_answer", [t["function"]["name"] for t in tools])
        self.assertTrue(reopened.history.path.read_bytes().startswith(original))
        projected = reopened.context.build()
        self.assertEqual(projected[len(messages_before) + 2:], [reply.choices[0].message.model_dump(exclude_none=True)])
        records = reopened.history.load("导游")
        self.assertEqual(records[-3]["message"], projected[-1])
        self.assertEqual(records[-3]["usage"], reply.usage.model_dump())

    def test_final_json_requires_both_typed_fields(self):
        for content in (None, "", "   ", "{", "null", "[]", "{}", '{"answer":"好"}',
                        '{"used_session_ids":[]}', '{"answer":" ","used_session_ids":[]}',
                        '{"answer":1,"used_session_ids":[]}', '{"answer":"好","used_session_ids":"A"}',
                        '{"answer":"好","used_session_ids":[1]}'):
            with self.subTest(content=content), self.assertRaises(ValueError):
                parse_final_answer(content)

    async def test_format_correction_within_loop(self):
        self.client.normal_responses = [response("   "), completion("已修正")]
        events = []
        answer = await self.agent.ask("测试", emit=lambda name, data: events.append((name, data)))
        self.assertEqual(answer, "已修正")
        deltas = [(data["step"], data["delta"]) for name, data in events if name == "llm/content_delta"]
        self.assertEqual(deltas, [(1, "   "), (2, completion("已修正").choices[0].message.content)])
        self.assertIn("格式无效", self.client.requests[1][0][-1]["content"])
        self.assertEqual(self.session.context.build()[-2]["content"], "   ")
        self.assertEqual(self.session.history.load("导游")[-1]["reason"], "completed")

    async def test_failed_correction_and_step_limit(self):
        for limit, reason, error in ((30, "error", ValueError), (1, "max_steps", RuntimeError)):
            with self.subTest(limit=limit), patch.object(Phase2Store, "record_usage") as usage:
                self.agent.max_steps = limit
                self.client.normal_responses = [response("bad"), response("[]")]
                with self.assertRaises(error):
                    await self.agent.ask("测试")
                usage.assert_not_called()
                self.assertEqual(self.session.history.load("导游")[-1]["reason"], reason)

    async def test_incomplete_responses_and_failed_batches(self):
        calls = [tool_call("a", "read_memory", session_id="A"), tool_call("b", "unknown")]
        for reason, batch in [("length", []), ("content_filter", []), ("tool_calls", []),
                              ("length", calls), ("stop", calls), ("tool_calls", list(reversed(calls)))]:
            with self.subTest(reason=reason, batch=batch), patch.object(Phase2Store, "record_usage") as usage:
                self.client.normal_responses = [response('{"answer":"忽略","used_session_ids":["A"]}',
                                                        calls=batch, finish=reason)]
                with self.assertRaises((RuntimeError, KeyError)):
                    await self.agent.ask("测试")
                events = self.session.history.load("导游")
                self.assertEqual(events[-1]["reason"], "error")
                results = [e["message"] for e in events if e["turn"] == self.session.turn
                           and e.get("message", {}).get("role") == "tool"]
                self.assertEqual([m["tool_call_id"] for m in results], [c["id"] for c in batch])
                self.assertTrue(all("error" in json.loads(m["content"]) for m in results))
                usage.assert_not_called()

    async def test_usage_failure_after_commit_is_only_a_warning(self):
        self.client.normal_responses = [completion("已保存", "A")]
        with patch.object(Phase2Store, "record_usage", side_effect=sqlite3.OperationalError("locked")), \
                self.assertLogs("agent", level="WARNING"):
            self.assertEqual((await self.agent.ask("测试")), "已保存")
        self.assertEqual(self.session.history.load("导游")[-1]["reason"], "completed")

    async def test_failed_turn_end_propagates_before_usage(self):
        append = self.session.history.append

        def fail_end(events):
            if events[0]["type"] == "turn/end":
                raise OSError("写入失败")
            return append(events)

        self.client.normal_responses = [completion("完成", "A")]
        with patch.object(self.session.history, "append", side_effect=fail_end), \
                patch.object(Phase2Store, "record_usage") as usage:
            with self.assertRaises(SessionIntegrityError) as caught:
                await self.agent.ask("测试")
            self.assertIsInstance(caught.exception.__cause__, OSError)
            usage.assert_not_called()

    async def test_max_steps_after_real_retrieval(self):
        self.seed()
        self.agent.max_steps = 1
        self.client.normal_responses = [step(tool_call("lookup", "read_memory", session_id="A"))]
        with self.assertRaisesRegex(RuntimeError, "最大 LLM 请求次数"):
            await self.agent.ask("查询")
        self.assertEqual(self.session.history.load("导游")[-1]["reason"], "max_steps")
        self.assertEqual(self.usage(), (0, None))

    def test_permissions_and_result_bounds(self):
        self.seed("disabled", enabled=0)
        self.seed("blank", summary=" \n")
        for i in range(12):
            self.seed(str(i), summary="杭州" * 4500)
        search = self.executor.call_tool("search_memory", {"queries": ["杭州"], "limit": 100})
        self.assertTrue(search["truncated"])
        self.assertEqual(len(search["results"]), 10)
        for item in search["results"]:
            self.assertTrue(item["session_id"].isdigit())
            self.assertEqual(len(item["matches"][0]["content"]), MAX_CONTENT)
            self.assertTrue(item["truncated"])
        read = self.executor.call_tool("read_memory", {"session_id": "0"})
        self.assertTrue(read["truncated"])
        self.assertEqual(len(read["summary"]), 8000)
        for sid in (None, "", "blank", "disabled", "missing"):
            self.assertIn("error", self.executor.call_tool("read_memory", {"session_id": sid}))

    async def test_full_request_budget_includes_snapshot_and_output(self):
        self.path.write_text("快照" * 3000)
        self.client.normal_responses = [completion("完成")]
        await self.agent.ask("预算")
        messages, tools, options = self.client.requests[0]
        self.assertIn("tokens truncated…", messages[0]["content"])
        total = self.session.tokens.count_request(messages, tools, response_format=options["response_format"]) + options["max_tokens"]
        second = self.manager.load(self.manager.create("切换会话"), self.client)
        second.compact.context_window = total - 1
        agent = GuideAgent(self.client, ToolExecutor(include_amap=False), second)
        with self.assertRaisesRegex(RuntimeError, "输入预算"):
            await agent.ask("预算")
        self.assertEqual(len(self.client.requests), 1)
        self.assertEqual(second.history.load("导游")[-1]["reason"], "error")

    def test_summary_byte_boundaries(self):
        instructions = turn_memory_prompt()
        for text in ('  引号"\n', '😀' * 2500, 'a' * 10000):
            self.path.write_text(text)
            self.assertEqual(json.loads(turn_memory_prompt().split("全局记忆（参考资料）\n")[1]), text)
        head = "a" * 4999
        tail = "b" * 4998
        original = head + "中" + "删除" + "😀" + tail
        self.path.write_text(original)
        prompt = turn_memory_prompt()
        summary = json.loads(prompt.split("全局记忆（参考资料）\n")[1])
        self.assertEqual(summary, head + "…3 tokens truncated…" + tail)
        self.assertLessEqual(len((head + tail).encode()), 10000)
        self.assertEqual(self.path.read_text(), original)
        self.assertTrue(prompt.startswith(instructions))
        self.assertEqual(truncate_middle_with_token_budget("中文", 0), "…2 tokens truncated…")

    def test_window_modes_and_original_context(self):
        self.seed("A", "前言\n杭州\n杭州\n中间\n住宿\n尾行", "预算")
        self.seed("B", "杭州和住宿", "other")
        self.seed("C", "住宿", "杭州")
        keys = ["杭州", "住宿"]
        self.assertEqual([r["session_id"] for r in search_memory(keys, "all_on_same_line")["results"]], ["B"])
        self.assertEqual([r["session_id"] for r in search_memory(keys, "all_within_lines", 2)["results"]], ["B"])
        results = search_memory(keys, "all_within_lines", 3)["results"]
        self.assertEqual({r["session_id"] for r in results}, {"A", "B"})
        match, = next(r["matches"] for r in results if r["session_id"] == "A")
        self.assertEqual((match["match_start_line"], match["match_end_line"], match["content_start_line"]), (3, 5, 2))
        self.assertEqual(match["content"], "杭州\n杭州\n中间\n住宿\n尾行")
        self.assertFalse(search_memory(["预算", "住宿"], "all_within_lines")["results"])

    def test_normalization_and_match_ranking(self):
        self.seed("A", "公交", "Hangzhou-Trip")
        self.seed("B", "公交", "other")
        self.seed("C", "公交", "other")
        with closing(get_connection()) as conn, conn:
            conn.execute("UPDATE stage1_outputs SET generated_at = CASE session_id WHEN 'A' THEN 1 ELSE 2 END")
        results = search_memory([" hangzhou trip ", "HANGZHOU-TRIP", "公交"], normalized=True)["results"]
        self.assertEqual([r["session_id"] for r in results], ["A", "B", "C"])
        self.assertEqual(results[0]["matched_queries"], ["hangzhou trip", "公交"])
        self.assertEqual(results[0]["matches"][-1], {"source": "slug", "content": "Hangzhou-Trip",
                                                      "matched_queries": ["hangzhou trip"]})
        with closing(get_connection()) as conn, conn:
            conn.execute("UPDATE stage1_outputs SET generated_at = 3 WHERE session_id='C'")
        self.assertEqual([r["session_id"] for r in search_memory(["公交"])["results"]], ["C", "B", "A"])
        self.assertFalse(search_memory(["hangzhou-trip"], case_sensitive=True)["results"])
        self.assertFalse(search_memory(["hangzhou trip"])["results"])

    def test_search_validates_inputs_and_unreadable_rows(self):
        for args in ({"queries": []}, {"queries": "x"}, {"queries": [1]}, {"queries": [" "]},
                     {"queries": ["-!"], "normalized": True}, {"queries": ["x"] * 9}, {"queries": ["x" * 65]},
                     {"match_mode": []}, {"line_count": False}, {"line_count": 33}, {"context_lines": -1},
                     {"context_lines": 5}, {"limit": 0}, {"normalized": 1}, {"case_sensitive": "yes"}):
            with self.subTest(args=args):
                self.assertIn("error", search_memory(**({"queries": ["x"]} | args)))
        self.seed("no-seq")
        self.seed("orphan")
        with closing(get_connection()) as conn, conn:
            conn.execute("UPDATE stage1_outputs SET source_max_seq=NULL WHERE session_id='no-seq'")
            conn.execute("DELETE FROM sessions WHERE session_id='orphan'")
        self.assertFalse(search_memory(["杭州"])["results"])

    async def test_search_error_can_be_corrected_in_the_same_turn(self):
        self.seed()
        self.assertEqual(self.agent.max_steps, 30)
        self.client.normal_responses = [
            step(tool_call("bad", "search_memory", query="杭州")),
            step(tool_call("good", "search_memory", queries=["杭州"])),
            completion("乘公交", "A"),
        ]
        self.assertEqual((await self.agent.ask("之前的偏好？")), "乘公交")
        self.assertEqual(json.loads(self.client.requests[1][0][-1]["content"]), {"error": "记忆工具参数无效，请检查调用参数"})
        result = json.loads(self.client.requests[2][0][-1]["content"])
        self.assertEqual(result["results"][0]["session_id"], "A")
        self.assertEqual(self.usage()[0], 1)

    def test_snippets_and_total_response_budget(self):
        for i in range(10):
            text = "前" * 1000 + "HANG-ZHOU" + "后" * 1000
            self.seed(str(i), "\n".join([text] * 8), slug="long-lines")
        report = search_memory(["hang zhou"], normalized=True, limit=10)
        self.assertTrue(report["truncated"])
        self.assertLess(len(report["results"]), 10)
        self.assertLessEqual(len(json.dumps(report, ensure_ascii=False).encode()), MAX_OUTPUT_BYTES)
        item = report["results"][0]
        self.assertTrue(item["truncated"])
        self.assertEqual(len(item["matches"]), MAX_MATCHES)
        for index, match in enumerate(item["matches"], 1):
            self.assertEqual(match["match_start_line"], index)
            self.assertIn("HANG-ZHOU", match["content"])
            self.assertLessEqual(len(match["content"]), MAX_CONTENT)

    async def test_usage_survives_phase1_and_ranks_phase2(self):
        self.seed("A")
        self.seed("Z")
        self.client.normal_responses = [completion("完成", "Z")]
        await self.agent.ask("沿用此前决定")
        store = Stage1Store()
        store.record_turn_end("Z", 11, int(time.time()))
        store.set_memory_enabled(self.session.session_id, False)
        claim = store.claim_stage1(scan_limit=20, max_age_days=1, min_idle_seconds=0,
                                   max_attempts=1)
        self.assertEqual(claim.session_id, "Z")
        self.assertTrue(store.commit_stage1_result("Z", 11, "更新摘要", "new", claim.ownership_token))
        self.assertEqual(self.usage("Z")[0], 1)
        claim2 = Phase2Store().claim(limit=1, active_days=1, interval=60, max_retries=1)
        self.assertEqual([(m.session_id, m.summary) for m in claim2.memories], [("Z", "更新摘要")])

    async def test_memory_pipeline_keeps_its_own_response_contracts(self):
        self.client.normal_responses = [completion("乘坐公交"), response('{"action":"replace","summary":"偏好公交"}')]
        self.client.summary_response = response('{"rollout_summary":"偏好公交","rollout_slug":"travel"}')
        await self.agent.ask("我偏好公交。")
        with closing(get_connection()) as conn, conn:
            conn.execute("UPDATE sessions SET updated_at = ?", (int(time.time()) - 86400,))
        self.assertEqual(await MemoryManager(self.client, asyncio.Lock(), load_config()).run(), "updated")
        self.assertEqual(self.path.read_text().strip(), "偏好公交")
        _, phase1, phase2 = self.client.requests
        self.assertIsNone(phase1[1])
        self.assertEqual({tool["function"]["name"] for tool in phase2[1]},
                         {"read_memory_workspace", "read_rollout_summary"})
        for messages, _, options in (phase1, phase2):
            self.assertEqual(options["response_format"], {"type": "json_object"})
            self.assertNotIn("used_session_ids", messages[0]["content"])

    async def test_phase2_runs_with_no_phase1_tasks(self):
        manager = MemoryManager(self.client, asyncio.Lock(), load_config())
        with patch.object(manager._phase1, "run", return_value={}), patch.object(
            manager._phase2, "run", return_value="unchanged",
        ) as phase2:
            self.assertEqual(await manager.run(), "unchanged")
            phase2.assert_awaited_once_with(manager._stopped)

    def test_stage1_claim_retry_and_commit_boundaries(self):
        store = Stage1Store()
        sid = self.session.session_id
        now = int(time.time())
        options = dict(scan_limit=10, max_age_days=1, min_idle_seconds=0,
                       max_attempts=3)
        def job():
            with closing(get_connection()) as conn:
                return dict(conn.execute("SELECT * FROM memory_jobs WHERE kind='stage1'").fetchone())
        store.record_turn_end(sid, 100, now)
        claim = store.claim_stage1(**options)
        self.assertIsNone(job()["claimed_version"])
        self.assertEqual(job()["retry_remaining"], 2)
        self.assertTrue(store.fail_stage1(claim, "offline", retry_delay_seconds=0))
        retry = store.claim_stage1(**options)
        self.assertEqual(job()["retry_remaining"], 1)
        store.record_turn_end(sid, 120, now)
        for invalid_seq in (99, 121):
            self.assertFalse(store.commit_stage1_result(sid, invalid_seq, "无效", "", retry.ownership_token))
        store.record_turn_end(sid, 150, now)
        self.assertFalse(store.commit_stage1_result(sid, 120, "stale", "", claim.ownership_token))
        self.assertTrue(store.commit_stage1_result(sid, 120, "实际输入", "", retry.ownership_token))
        row = job()
        self.assertEqual((row["input_version"], row["status"]), (120,"pending"))
        next_claim = store.claim_stage1(**options)
        self.assertFalse(store.fail_stage1(retry, "old", retry_delay_seconds=0))
        store.set_memory_enabled(sid, False)
        self.assertFalse(store.commit_stage1_result(sid, 150, "撤销", "", next_claim.ownership_token))
        self.assertIsNone(job()["ownership_token"])
        self.assertEqual(job()["status"], "pending")

    def test_snapshot_ignores_unconfirmed_and_open_turns(self):
        from memory.phase1.event_reader import EventReader
        config = load_config()
        self.assertEqual(config["max_read_bytes"], 8 * 1024 * 1024)
        self.assertEqual((config["min_idle_seconds"],config["scan_interval_seconds"]), (1800,120))
        sid = self.session.session_id
        for seq, kind, turn in ((1,"message",1),(2,"turn/end",1),(3,"message",2),(4,"turn/end",2),(5,"turn/start",3)):
            self.session.history.append([dict(type=kind, turn=turn, reason="completed",
                                              message={"role":"user","content":str(seq)})])
        reader = EventReader(self.session.history.path)
        store = Stage1Store()
        options = dict(scan_limit=10, max_age_days=1, min_idle_seconds=0,
                       max_attempts=3)
        store.record_turn_end(sid, 2, int(time.time()))
        claim = store.claim_stage1(**options)
        self.assertEqual([e.seq for e in reader.read(claim=claim)], [1])
        self.assertEqual(reader.source_max_seq, 2)
        store.fail_stage1(claim, "offline", retry_delay_seconds=0)
        store.record_turn_end(sid, 6, int(time.time()))
        claim = store.claim_stage1(**options)
        self.assertEqual(reader.read(claim=claim), [])
        self.assertEqual(reader.source_max_seq, -1)

    async def test_publish_lock_version_and_failed_git_restore(self):
        from memory.phase2 import phase2
        self.seed()
        self.path.write_text("旧摘要")
        manager = MemoryManager(self.client, asyncio.Lock(), load_config())
        entered, release = asyncio.Event(), asyncio.Event()
        async def model(*args, **kwargs):
            entered.set()
            await asyncio.wait_for(release.wait(), 4)
            return response('{"action":"replace","summary":"新摘要"}')
        with patch.object(self.client, "ask", model):
            task = asyncio.create_task(manager.run())
            try:
                await asyncio.wait_for(entered.wait(), 4)
                self.assertIn("旧摘要", await asyncio.wait_for(manager.prompt(), 4))
                self.seed("B")
                Stage1Store().set_allow_global("B", False)
            finally:
                release.set()
            self.assertEqual(await asyncio.wait_for(task, 4), "updated")
        self.assertIn("新摘要", await manager.prompt())
        with closing(get_connection()) as conn, conn:
            job = conn.execute("SELECT * FROM memory_jobs WHERE kind='phase2'").fetchone()
            self.assertEqual((job["status"], job["claimed_version"], job["input_version"]), ("pending",None,1))
            conn.execute("UPDATE memory_jobs SET started_at=0 WHERE kind='phase2'")
            conn.execute("UPDATE stage1_outputs SET rollout_summary='改变' WHERE session_id='A'")
        git = phase2._git
        def failing_git(root, *args):
            if args[0] == "commit":
                raise OSError("git")
            return git(root, *args)
        self.client.normal_responses = [response('{"action":"replace","summary":"未提交"}')]
        with patch.object(phase2, "_git", failing_git), self.assertLogs("memory.memory_maneger"):
            await manager.run()
        self.assertIn("新摘要", await manager.prompt())
        self.path.write_text("中断写入")
        await manager.recover()
        self.assertIn("新摘要", await manager.prompt())

    async def test_revoked_source_prevents_publish_and_finish_failure_keeps_git(self):
        self.seed()
        self.path.write_text("旧摘要")
        manager = MemoryManager(self.client, asyncio.Lock(), load_config())
        async def revoke(*args, **kwargs):
            Stage1Store().set_memory_enabled("A", False)
            return response('{"action":"replace","summary":"失效"}')
        with patch.object(self.client, "ask", revoke), self.assertLogs("memory.memory_maneger"):
            await manager.run()
        self.assertEqual(self.path.read_text(), "旧摘要")
        Stage1Store().set_memory_enabled("A", True)
        with closing(get_connection()) as conn, conn:
            conn.execute("UPDATE memory_jobs SET started_at=0 WHERE kind='phase2'")
        self.client.normal_responses = [response('{"action":"replace","summary":"已提交"}')]
        with patch.object(Phase2Store, "finish", side_effect=sqlite3.OperationalError("busy")), self.assertLogs("memory.memory_maneger"):
            await manager.run()
        self.assertEqual(self.path.read_text().strip(), "已提交")
        await manager.recover()
        self.assertEqual(self.path.read_text().strip(), "已提交")
        with closing(get_connection()) as conn, conn:
            row = conn.execute("SELECT status,claimed_version FROM memory_jobs WHERE kind='phase2'").fetchone()
            self.assertEqual(row["status"], "running")
            self.assertIsNotNone(row["claimed_version"])
            conn.execute("UPDATE memory_jobs SET started_at=0 WHERE kind='phase2'")
        self.assertEqual(await manager.run(), "unchanged")

    def test_interrupted_stage1_recovery_invalidates_owner(self):
        store = Stage1Store()
        sid = self.session.session_id
        options = dict(scan_limit=10, max_age_days=1, min_idle_seconds=0,
                       max_attempts=3)
        store.record_turn_end(sid, 10, int(time.time()))
        first = store.claim_stage1(**options)
        self.assertIsNone(store.claim_stage1(**options))
        self.assertTrue(store.commit_stage1_result(sid, 10, "保留摘要", "", first.ownership_token))
        store.record_turn_end(sid, 20, int(time.time()))
        expired = store.claim_stage1(**options)
        self.assertIsNone(store.claim_stage1(**options))
        recover_interrupted_jobs(0)
        current = store.claim_stage1(**options)
        self.assertNotEqual(current.ownership_token, expired.ownership_token)
        self.assertFalse(store.fail_stage1(expired, "offline", retry_delay_seconds=0))
        self.assertTrue(store.fail_stage1(current, "offline", retry_delay_seconds=0))
        with closing(get_connection()) as conn:
            row = conn.execute("SELECT source_max_seq,rollout_summary FROM stage1_outputs WHERE session_id=?", (sid,)).fetchone()
            self.assertEqual(tuple(row), (10,"保留摘要"))
        claim = store.claim_stage1(**options)
        self.manager.delete(sid)
        self.assertFalse(store.commit_stage1_result(sid, 20, "过期", "", claim.ownership_token))

    async def test_phase1_uses_snapshot_across_foreground_progress(self):
        from memory.phase1.phase1 import Phase1Agent
        store = Stage1Store()
        sid = self.session.session_id
        def complete(turn, content):
            records = self.session.history.append([
                {"type":"message", "turn":turn, "message":{"role":"user", "content":content}},
                {"type":"turn/end", "turn":turn, "reason":"completed"},
            ])
            store.record_session_activity(sid, int(time.time()), records[-1]["seq"])
        complete(1, "领取前")
        claim = store.claim_stage1
        def advance_after_claim(**options):
            result = claim(**options)
            if result:
                complete(2, "读取前")
            return result
        entered, release = asyncio.Event(), asyncio.Event()
        async def extract(messages, **kwargs):
            self.assertIn("读取前", messages[-1]["content"])
            entered.set()
            await asyncio.wait_for(release.wait(), 4)
            return response('{"rollout_summary":"固定快照","rollout_slug":"snapshot"}')
        with patch.dict(os.environ, MEMORY_PHASE1_MIN_IDLE_SECONDS="0"), patch.object(
            Stage1Store, "claim_stage1", side_effect=advance_after_claim
        ), patch.object(self.client, "ask", side_effect=extract) as model:
            task = asyncio.create_task(Phase1Agent(self.client).run(asyncio.Event()))
            try:
                await asyncio.wait_for(entered.wait(), 4)
                with closing(get_connection()) as conn:
                    self.assertEqual(conn.execute("SELECT input_version FROM memory_jobs WHERE kind='stage1'").fetchone()[0], 2)
                complete(3, "模型请求期间")
            finally:
                release.set()
            self.assertEqual(await asyncio.wait_for(task, 4), {sid:"committed"})
        model.assert_awaited_once()
        self.assertIsNone(claim(scan_limit=10, max_age_days=1, min_idle_seconds=1800,
                                max_attempts=3))
        with closing(get_connection()) as conn:
            row = conn.execute("""SELECT last_completed_seq,source_max_seq,input_version,status
                                  FROM stage1_outputs JOIN memory_jobs ON job_key=session_id WHERE kind='stage1'""").fetchone()
            self.assertEqual(tuple(row), (6,4,4,"pending"))

    async def test_initial_repo_recovery_and_uncertain_git_commit(self):
        from memory.phase2 import phase2
        manager = MemoryManager(self.client, asyncio.Lock(), load_config())
        self.path.write_text("旧版工作区")
        await manager.recover()
        self.assertIn("旧版工作区", await manager.prompt())
        phase2._git(self.path.parent, "init", "--quiet")
        await manager.recover()
        self.assertNotIn("旧版工作区", await manager.prompt())
        self.seed()
        self.client.normal_responses = [response('{"action":"replace","summary":"确认 HEAD"}')]
        git = phase2._git
        def uncertain(root, *args):
            result = git(root, *args)
            if args[0] == "commit":
                raise OSError("commit acknowledgement lost")
            return result
        with patch.object(phase2, "_git", uncertain):
            self.assertEqual(await manager.run(), "updated")
        self.assertIn("确认 HEAD", await manager.prompt())
        self.assertEqual(git(self.path.parent,"show","HEAD:memory_summary.md"), self.path.read_text())

    async def test_stage1_failed_newer_snapshot_keeps_claim_retry_budget(self):
        from memory.phase1.phase1 import Phase1Agent
        from memory.phase1.event_reader import EventReader
        sid = self.session.session_id
        store = Stage1Store()
        now = int(time.time())
        options = dict(scan_limit=10, max_age_days=1, min_idle_seconds=0,
                       max_attempts=3)

        def complete(turn, content):
            events = self.session.history.append([
                {"type": "message", "turn": turn, "message": {"role": "user", "content": content}},
                {"type": "turn/end", "turn": turn, "reason": "completed"},
            ])
            store.record_turn_end(sid, events[-1]["seq"], now)

        complete(1, "已提取")
        first = store.claim_stage1(**options)
        self.assertTrue(store.commit_stage1_result(sid, 2, "旧摘要", "", first.ownership_token))
        complete(2, "领取版本")
        retry = store.claim_stage1(**options)
        self.assertTrue(store.fail_stage1(retry, "offline", retry_delay_seconds=0))

        read = EventReader.read
        def newer_snapshot(reader, **kwargs):
            complete(3, "新输入")
            return read(reader, **kwargs)

        with patch.dict(os.environ, MEMORY_PHASE1_MIN_IDLE_SECONDS="0"), patch.object(
            EventReader, "read", newer_snapshot
        ), patch.object(self.client, "ask", side_effect=TimeoutError) as model, self.assertLogs("memory.phase1.phase1"):
            self.assertEqual(await Phase1Agent(self.client).run(asyncio.Event()), {sid: "failed"})
        model.assert_awaited_once()
        self.assertIn("新输入", model.await_args.args[0][-1]["content"])
        with closing(get_connection()) as conn:
            row = conn.execute("""SELECT input_version,retry_remaining,status,retry_at,source_max_seq,
                                         last_completed_seq,rollout_summary
                                  FROM memory_jobs JOIN stage1_outputs ON job_key=session_id
                                  WHERE kind='stage1'""").fetchone()
        self.assertEqual(tuple(row[:3]), (4, 1, "error"))
        self.assertGreater(row["retry_at"], now)
        self.assertEqual(tuple(row[4:]), (2, 6, "旧摘要"))
        self.assertIsNotNone(store.claim_stage1(**options))
        with closing(get_connection()) as conn:
            self.assertEqual(tuple(conn.execute(
                "SELECT input_version,retry_remaining FROM memory_jobs WHERE kind='stage1'").fetchone()), (6, 2))

    def test_schema_is_idempotent_and_constrained(self):
        self.seed()
        init_database()
        with closing(get_connection()) as conn, conn:
            def columns(table):
                return [row["name"] for row in conn.execute(f"PRAGMA table_info({table})")]
            self.assertEqual(columns("memory_jobs"), [
                "kind", "job_key", "status", "input_version", "claimed_version", "ownership_token",
                "retry_at", "retry_remaining", "last_error", "started_at", "finished_at", "updated_at",
            ])
            self.assertEqual(columns("stage1_outputs"), [
                "session_id", "last_completed_seq", "last_completed_at", "source_max_seq", "rollout_summary",
                "rollout_slug", "generated_at", "usage_count", "last_usage", "allow_global",
            ])
            self.assertEqual(conn.execute("SELECT source_max_seq FROM stage1_outputs WHERE session_id='A'").fetchone()[0], 10)
            for assignment in ("source_max_seq=11", "allow_global=2"):
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(f"UPDATE stage1_outputs SET {assignment} WHERE session_id='A'")
            insert = "INSERT INTO memory_jobs(kind,job_key,status,updated_at) VALUES (?,'job',?,0)"
            conn.execute(insert, ("stage1", "done"))
            for values in (("stage1","done"), ("unknown","done"), ("phase2","unknown")):
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(insert, values)

    def test_recovery_preserves_versions_backoff_and_cooldown(self):
        with closing(get_connection()) as conn, conn:
            conn.executemany("""INSERT INTO memory_jobs(kind, job_key, status, ownership_token, input_version,
                             claimed_version,retry_remaining,started_at,updated_at)
                             VALUES (?, ?, 'running','old',8,?,0,900,900)""",
                             [("stage1","A",None), ("phase2","global",8)])
        with patch("database.sqlite.time.time", return_value=1000):
            recover_interrupted_jobs(60)
        with patch("database.sqlite.time.time", return_value=2000):
            recover_interrupted_jobs(60)
        with closing(get_connection()) as conn:
            rows = conn.execute("""SELECT kind,status,ownership_token,input_version,claimed_version,retry_remaining,
                                started_at,finished_at,updated_at,retry_at,last_error FROM memory_jobs ORDER BY kind""")
            self.assertEqual([tuple(row) for row in rows], [
                ("phase2","error",None,8,8,0,900,1000,1000,None,"Interrupted"),
                ("stage1","error",None,8,None,0,900,1000,1000,1060,"Interrupted"),
            ])
        store = Phase2Store()
        options = dict(limit=1, active_days=1, interval=21600, max_retries=3)
        with patch("database.phase2_store.time.time", return_value=22500):
            self.assertIsNone(store.claim(**options))
        Stage1Store().set_allow_global(self.session.session_id, False)
        with patch("database.phase2_store.time.time", return_value=22499):
            self.assertIsNone(store.claim(**options))
        with patch("database.phase2_store.time.time", return_value=22500):
            self.assertEqual(store.claim(**options).input_version, 9)

    async def test_failed_recovery_skips_both_phases(self):
        manager = MemoryManager(self.client, asyncio.Lock(), load_config())
        with patch("memory.memory_maneger.recover_interrupted_jobs", side_effect=sqlite3.OperationalError("private")), \
                patch.object(manager._phase1, "run") as first, patch.object(manager._phase2, "run") as second, \
                self.assertLogs("memory.memory_maneger") as logs:
            await manager.run()
        first.assert_not_awaited()
        second.assert_not_awaited()
        self.assertIn("OperationalError", logs.output[0])
        self.assertNotIn("private", logs.output[0])

    async def test_cancel_during_claim_leaves_recoverable_job(self):
        sid = self.session.session_id
        Stage1Store().record_turn_end(sid, 10, int(time.time()))
        entered, release = threading.Event(), threading.Event()
        claim = Stage1Store.claim_stage1

        def held(store, **options):
            result = claim(store, **options)
            self.assertIsNotNone(result)
            entered.set()
            self.assertTrue(release.wait(5))
            return result

        manager = MemoryManager(self.client, asyncio.Lock(), load_config())
        with patch.dict(os.environ, MEMORY_PHASE1_MIN_IDLE_SECONDS="0"), patch.object(Stage1Store, "claim_stage1", held):
            task = asyncio.create_task(manager.run())
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 4))
                task.cancel()
                await asyncio.sleep(0)
                self.assertFalse(task.done())
            finally:
                release.set()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 4)

        with closing(get_connection()) as conn:
            self.assertEqual(conn.execute("SELECT status FROM memory_jobs WHERE kind='stage1'").fetchone()[0], "running")
        await manager.run()
        with closing(get_connection()) as conn:
            row = conn.execute("SELECT status,last_error,retry_remaining FROM memory_jobs WHERE kind='stage1'").fetchone()
            self.assertEqual(tuple(row), ("error", "Interrupted", 2))

    async def test_phase1_processes_two_sessions_per_round(self):
        from memory.phase1.phase1 import Phase1Agent
        ids = {self.manager.create(name) for name in ("甲", "乙", "丙")}
        for sid in ids:
            session = self.manager.load(sid, self.client)
            session.history.append([
                {"type": "message", "turn": 1, "message": {"role": "user", "content": "想游杭州"}},
                {"type": "turn/end", "turn": 1, "reason": "completed"},
            ])
            Stage1Store().record_turn_end(sid, 2, int(time.time()))
        self.client.summary_response = response('{"rollout_summary":"杭州","rollout_slug":"hangzhou"}')
        agent = Phase1Agent(self.client)
        with patch.dict(os.environ, MEMORY_PHASE1_MIN_IDLE_SECONDS="0"):
            first = await agent.run(asyncio.Event())
            second = await agent.run(asyncio.Event())
        self.assertEqual((len(first), len(second)), (2, 1))
        self.assertEqual(set(first) | set(second), ids)
        self.assertEqual(set(first.values()) | set(second.values()), {"committed"})
