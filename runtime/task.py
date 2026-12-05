"""Runtime 内部业务任务记录。"""

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Any

from runtime.events import TaskEventBuffer


class TaskKind(str, Enum):
    TURN = "turn"
    COMPACT = "compact"


class TaskStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TaskRecord:
    task_id: str
    session_id: str
    kind: TaskKind
    question: str | None
    completion: asyncio.Future
    events: TaskEventBuffer
    status: TaskStatus = TaskStatus.QUEUED
    task: asyncio.Task | None = None
    answer: str | None = None
    result: Any = None
    error: str | None = None
    turn: int | None = None
    language: str = "zh-CN"
    #增加turn时为了防止在turn/end提交后，如果页面在sqlite提交uasge时，
    #task仍处于runing，此时会同时返回完整的question-and-answer以及qustion，
    #前端无法分辨此时的question是否为用户提出的重复问题
    def snapshot(self) -> dict:
        """返回task的result,结果只包含字符串和不可变 CompactResult。"""
        return {"task_id": self.task_id, "session_id": self.session_id, "kind": self.kind.value,
                "question": self.question, "turn": self.turn,
                "status": self.status.value, "answer": self.answer, "result": self.result, "error": self.error}
