"""按 JSONL 字节偏移惰性索引已闭合的可见问答。"""

import os
import struct
from pathlib import Path
from typing import BinaryIO

from history import (SessionIntegrityError, decode_event, project_message_pair, turn_message_positions,
                     validate_events, validate_history)


TURN_INDEX = struct.Struct("<QQ")
HISTORY_PAGE_SIZE = 20


def validate_index(index: BinaryIO) -> None:
    """截断索引末尾不完整的定长记录。"""
    size = os.fstat(index.fileno()).st_size
    remainder = size % TURN_INDEX.size
    if remainder:
        index.truncate(size - remainder)
        index.flush()
        os.fsync(index.fileno())


def _read_event(source: BinaryIO, snapshot_end: int, expected_seq: int | None = None) -> dict | None:
    """只解码快照边界内以换行结束的事件。"""
    line = source.readline(snapshot_end - source.tell())
    if line.endswith(b"\n"):
        return decode_event(line, expected_seq)
    return None


def _indexed_event(source: BinaryIO, offset: int, snapshot_end: int) -> dict:
    """定位并读取索引所指的完整日志行。"""
    source.seek(offset)
    event = _read_event(source, snapshot_end)
    if event is None:
        raise EOFError("无法读取完整的日志事件")
    return event


def _scan_tail(source: BinaryIO, index: BinaryIO, snapshot_end: int, count: int) -> tuple[list[bytes], int | None]:
    """从最后一条记录所在轮次之后扫描，整段校验通过才交付待追加记录。"""
    previous_turn = expected_seq = 0
    if count:
        index.seek((count - 1) * TURN_INDEX.size)
        _, result_offset = TURN_INDEX.unpack(index.read(TURN_INDEX.size))
        end_event = _indexed_event(source, result_offset, snapshot_end)
        while end_event["type"] != "turn/end":
            end_event = _indexed_event(source, source.tell(), snapshot_end)
        previous_turn = end_event["turn"]
        expected_seq = end_event["seq"] + 1
    else:
        source.seek(0)

    events, offsets = [], []
    while source.tell() < snapshot_end:
        offset = source.tell()
        event = _read_event(source, snapshot_end, expected_seq)
        if event is None:
            break
        offsets.append(offset)
        events.append(event)
        expected_seq += 1
    if count:
        incomplete = validate_events(events, previous_turn=previous_turn, allow_incomplete=True)
    else:
        incomplete = validate_history(events, allow_incomplete=True)

    records = []
    for user, result in turn_message_positions(events):
        project_message_pair(events[user], events[result])  # 完整回答格式也必须在写入索引前验证。
        records.append(TURN_INDEX.pack(offsets[user], offsets[result]))
    return records, incomplete


def read_indexed_messages(path: Path, *, limit: int, position: int | None = None) -> dict:
    """验证并索引新增日志尾部，再按记录位置读取目标页。由目录服务协调并发。"""
    if not 1 <= limit <= 100 or (position is not None and position < 0):
        raise ValueError("limit 必须为 1 至 100，position 不能为负数")
    with path.open("rb") as source:
        snapshot_end = os.fstat(source.fileno()).st_size
        with path.with_name("turns.idx").open("a+b") as index:
            validate_index(index)
            count = os.fstat(index.fileno()).st_size // TURN_INDEX.size
            try:
                records, incomplete = _scan_tail(source, index, snapshot_end, count)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise SessionIntegrityError("会话历史结构无效") from exc
            if records:
                index.write(b"".join(records))
                index.flush()
                os.fsync(index.fileno())
                count += len(records)

            end = count if position is None else min(position, count)
            start = max(0, end - limit)
            index.seek(start * TURN_INDEX.size)
            page = index.read((end - start) * TURN_INDEX.size)
            turns = [project_message_pair(_indexed_event(source, user, snapshot_end),
                                          _indexed_event(source, result, snapshot_end))
                     for user, result in TURN_INDEX.iter_unpack(page)]
            return {"turns": turns, "incomplete_turn": incomplete, "next_position": start or None}
