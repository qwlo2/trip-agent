"""只读日志快照、尾部校验和公开历史投影。"""

import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from history import SessionIntegrityError, decode_history, project_turns, read_history, validate_history


def event(kind, turn=1, **fields):
    return {"type": kind, "turn": turn, **fields}


def message(role, content, turn=1, **fields):
    return event("message", turn, message={"role": role, "content": content}, **fields)


SYSTEM = message("system", "内部提示词", turn=0)
USER = message("user", "  杭州  ")
CALL = event("message", step=1, message={"role": "assistant", "reasoning_content": "内部推理",
             "tool_calls": [{"id": "a", "function": {"name": "lookup", "arguments": "内部参数"}}]})
RESULT = event("message", step=1, message={"role": "tool", "tool_call_id": "a", "content": "内部结果"})
END = event("turn/end", reason="completed")


class HistoryTests(unittest.TestCase):
    def test_fixed_range_and_partial_tail_leave_file_untouched(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            system = dict(SYSTEM, seq=0)
            first = (json.dumps(system) + "\n").encode()
            second = json.dumps(dict(event("turn/start"), seq=1)).encode()
            path.write_bytes(first)
            fstat = os.fstat

            def append_after_stat(fd):
                size = fstat(fd)
                with path.open("ab") as writer:
                    writer.write(second + b"\n")
                return size

            with patch("history.os.fstat", side_effect=append_after_stat):
                self.assertEqual(read_history(path), [system])
            self.assertEqual(len(read_history(path)), 2)
            path.write_bytes(first + second)
            self.assertEqual(read_history(path), [system])
            self.assertEqual(path.read_bytes(), first + second)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_decode_integrity(self):
        self.assertEqual(decode_history(b""), [])
        for data in (b"!\n", b"null\n", b"{}\n", b'{"seq":false}\n', b'{"seq":1}\n',
                     b'{"seq":0}\n{"seq":0}\n', b'{"seq":0}\n{"seq":2}\n'):
            with self.subTest(data=data), self.assertRaises(SessionIntegrityError):
                decode_history(data)

    def test_only_a_legal_open_tail_is_optional(self):
        open_turn = [SYSTEM, event("turn/start"), USER, event("step/start", step=1), CALL]
        for end in (2, 4, 5):
            with self.assertRaises(ValueError):
                validate_history(open_turn[:end])
            self.assertEqual(validate_history(open_turn[:end], allow_incomplete=True), 1)
            self.assertEqual(project_turns(open_turn[:end]), [])
        for events in ([], [SYSTEM, USER], open_turn + [event("step/end", step=1)],
                       open_turn + [event("turn/start", turn=2)],
                       open_turn[:3] + [event("step/start", step=2)],
                       open_turn + [event("message", step=1, message={"role": "tool", "tool_call_id": "other"})]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                validate_history(events, allow_incomplete=True)

    def test_projection_shows_only_final_step_and_closed_turns(self):
        final = message("assistant", '{"answer":" 西湖 ","used_session_ids":["秘密"]}', step=3)
        events = [SYSTEM, event("turn/start"), USER, event("step/start", step=1), CALL, RESULT,
                  event("step/end", step=1), event("step/start", step=2), message("assistant", "无效", step=2),
                  event("step/end", step=2), event("step/start", step=3), final, event("step/end", step=3), END]
        final["message"]["reasoning_content"] = "内部"
        final["usage"] = {"total_tokens": 9}
        expected = [{"turn": 1, "status": "completed", "user": "  杭州  ", "assistant": " 西湖 "}]
        self.assertEqual(project_turns(events), expected)
        events.append(event("compaction/summary", data={"summary": "摘要"}))
        for turn, reason in enumerate(("cancelled", "error", "max_steps"), 2):
            events.extend([event("turn/start", turn), message("user", "问题", turn),
                           event("step/start", turn, step=1), message("assistant", "中间结果", turn, step=1),
                           event("step/end", turn, step=1), event("turn/end", turn, reason=reason)])
            expected.append({"turn": turn, "status": reason, "user": "问题", "assistant": None})
        events.extend([event("turn/start", 5), event("turn/end", 5, reason="cancelled"), event("turn/start", 6)])
        self.assertEqual(validate_history(events, allow_incomplete=True), 6)
        self.assertEqual(project_turns(events), expected)

    def test_corrupt_final_answer_never_falls_back(self):
        events = [SYSTEM, event("turn/start"), USER, event("step/start", step=1),
                  message("assistant", '{"answer":"早期回答","used_session_ids":[]}', step=1),
                  event("step/end", step=1), event("step/start", step=2), message("assistant", "纯文本", step=2),
                  event("step/end", step=2), END]
        self.assertIsNone(validate_history(events))
        with self.assertRaises(SessionIntegrityError):
            project_turns(events)
