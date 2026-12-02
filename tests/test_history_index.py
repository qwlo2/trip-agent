"""历史索引的字节定位、增量验证和分页。"""

import json
import os
import struct
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_paths import get_data_paths
from history import SessionIntegrityError, decode_event, project_turns
from session_repository import SessionNotFound, SessionRepository
from test_history import CALL, RESULT, event, message


class HistoryIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, DSH_DATA_DIR=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        get_data_paths.cache_clear()
        self.addCleanup(get_data_paths.cache_clear)
        self.repo = SessionRepository("系统🚀", {})
        self.sid = self.repo.create("杭州")
        self.path = self.repo.paths.event_log(self.sid)
        self.index = self.path.with_name("turns.idx")
        self.events = [json.loads(self.path.read_bytes())]

    def append(self, *events):
        with self.path.open("ab") as writer:
            for item in events:
                record = dict(item, seq=len(self.events))
                self.events.append(record)
                writer.write((json.dumps(record, ensure_ascii=False) + "\n").encode())

    def page(self, **params):
        return self.repo.read_messages(self.sid, **params)

    def test_offsets_paging_and_tail(self):
        self.assertFalse(self.index.exists())
        final = message("assistant", '{"answer":"杭州🚀","used_session_ids":[]}', step=3)
        self.append(event("turn/start"), message("user", " "), message("user", "🚀问题"),
                    event("step/start", step=1), CALL, RESULT, event("step/end", step=1),
                    event("step/start", step=2), message("assistant", "格式错误", step=2),
                    event("step/end", step=2), event("step/start", step=3), final,
                    event("step/end", step=3), event("turn/end", reason="completed"))
        def move_cursors(source, index, snapshot_end):
            self.assertEqual(snapshot_end, self.path.stat().st_size)
            source.seek(snapshot_end)
            index.seek(0)

        with patch("history_index.validate_index", side_effect=move_cursors) as validate:
            self.assertEqual(self.page()["turns"], project_turns(self.events))
            validate.assert_called_once()
        raw = self.path.read_bytes()
        offsets = {json.loads(line)["seq"]: pos for pos, line in self.lines(raw)}
        self.assertEqual(self.index.read_bytes(), struct.pack("<QQ", offsets[3], offsets[12]))

        self.append(event("compaction/summary", turn=1), event("turn/start", 2),
                    event("turn/end", 2, reason="cancelled"))
        for n, reason in enumerate(("cancelled", "error", "max_steps"), 3):
            self.append(event("turn/start", n), message("user", "问题", n),
                        event("turn/end", n, reason=reason))
        self.append(event("turn/start", 6), message("user", "开放", 6))
        expected = project_turns(self.events)
        with patch("history_index.os.fsync", wraps=os.fsync) as sync:
            latest = self.page(limit=2)
            self.assertEqual((latest["turns"], latest["next_position"]), (expected[2:], 2))
            sync.assert_called_once()
        self.assertEqual(self.index.stat().st_size, 4 * 16)
        for pos, rows in ((2, expected[:2]), (0, []), (100, expected)):
            page = self.page(limit=20, position=pos)
            self.assertEqual((page["turns"], page["incomplete_turn"], page["next_position"]), (rows, 6, None))
        end = json.dumps(dict(event("turn/end", 6, reason="error"), seq=len(self.events))).encode()
        with self.path.open("ab") as writer:
            writer.write(end)
        with patch("history_index.os.fsync") as sync:
            self.assertEqual(self.page(limit=2), latest)
            sync.assert_not_called()
        self.assertTrue(self.path.read_bytes().endswith(end))
        with self.path.open("ab") as writer:
            writer.write(b"\n")
        self.assertIsNone(self.page()["incomplete_turn"])
        self.assertEqual(self.index.stat().st_size, 5 * 16)

    @staticmethod
    def lines(raw):
        pos = 0
        for line in raw.splitlines(keepends=True):
            yield pos, line
            pos += len(line)

    def test_fixed_snapshot_and_no_prefix_scan(self):
        def add_turn(n):
            self.append(event("turn/start", n), message("user", "问题", n), event("turn/end", n, reason="error"))
        add_turn(1)
        with patch("history_index.validate_index", side_effect=lambda *args: add_turn(2)):
            self.assertEqual(len(self.page()["turns"]), 1)
        with patch("history_index.decode_event", wraps=decode_event) as decode:
            self.assertEqual(self.page(limit=1)["turns"][0]["turn"], 2)
            visited = [json.loads(call.args[0])["seq"] for call in decode.call_args_list]
            self.assertEqual(visited, [3, 4, 5, 6, 5, 6])

    def test_invalid_tail_not_appended(self):
        self.append(event("turn/start"), message("user", "第一"), event("turn/end", reason="error"))
        self.page()
        prefix = self.index.read_bytes()
        raw = self.path.read_bytes()
        for tail in ([event("turn/start")], [event("turn/start", 2), event("step/start", 2, step=2)],
                     [event("turn/start", 2), message("user", "问题", 2), event("step/start", 2, step=1),
                      message("assistant", "无效", 2, step=1), event("step/end", 2, step=1),
                      event("turn/end", 2, reason="completed")], [{"seq": 999}]):
            with self.subTest(tail=tail):
                data = b"".join((json.dumps({"seq": i, **item}) + "\n").encode()
                                for i, item in enumerate(tail, len(self.events)))
                self.path.write_bytes(raw + data)
                with self.assertRaises(SessionIntegrityError):
                    self.page()
                self.assertEqual(self.index.read_bytes(), prefix)

    def test_concurrent_queries_and_delete(self):
        self.append(event("turn/start"), message("user", "问题"), event("turn/end", reason="error"))
        barrier = threading.Barrier(4)
        def query():
            barrier.wait(timeout=5)
            return self.page()
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(query) for _ in range(4)]
            for job in jobs:
                self.assertEqual(job.result(timeout=5)["turns"], project_turns(self.events))
        self.assertEqual(self.index.stat().st_size, 16)
        self.assertTrue(self.repo.delete(self.sid))
        with self.assertRaises(SessionNotFound):
            self.page()
        self.assertFalse(self.path.exists())
        self.assertFalse(self.index.exists())

    def test_delete_waits_for_history_reader(self):
        entered, release, deleting = threading.Event(), threading.Event(), threading.Event()

        def hold(*args):
            entered.set()
            self.assertTrue(release.wait(5))

        def delete():
            deleting.set()
            return self.repo.delete(self.sid)

        with ThreadPoolExecutor(2) as pool, patch("history_index.validate_index", side_effect=hold):
            reader = pool.submit(self.page)
            try:
                self.assertTrue(entered.wait(5))
                deletion = pool.submit(delete)
                self.assertTrue(deleting.wait(5))
                self.assertFalse(deletion.done())
            finally:
                release.set()
            self.assertEqual(reader.result(timeout=5)["turns"], [])
            self.assertTrue(deletion.result(timeout=5))
        with self.assertRaises(SessionNotFound):
            self.page()
        self.assertFalse(self.index.exists())
