"""单次索引构建使用的顺序二进制记录。"""
import json
import struct

from rag.chunker import CHUNK_SIZE

HEADER = struct.Struct("<III")
MAX_SOURCE_BYTES = 1024


def _check_lengths(source_len, content_len):
    if not 0 < source_len <= MAX_SOURCE_BYTES or not 0 < content_len <= CHUNK_SIZE * 4:
        raise ValueError("暂存索引字段长度无效")


def write_batch(file, batch, blobs, dimension):
    for chunk, blob in zip(batch, blobs, strict=True):
        if len(blob) != dimension * 4:
            raise ValueError("暂存向量长度无效")
        source = json.dumps(chunk.source, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        content = chunk.content.encode("utf-8")
        _check_lengths(len(source), len(content))
        file.write(HEADER.pack(chunk.chunk_index, len(source), len(content)))
        file.write(source)
        file.write(content)
        file.write(blob)


def _read_exact(file, size):
    data = file.read(size)
    if len(data) != size:
        raise ValueError("暂存索引记录不完整")
    return data


def read_records(file, dimension, chunk_count):
    embedding_size = dimension * 4
    for expected_index in range(chunk_count):
        index, source_len, content_len = HEADER.unpack(_read_exact(file, HEADER.size))
        if index != expected_index:
            raise ValueError("暂存分块编号不连续")
        _check_lengths(source_len, content_len)
        source = _read_exact(file, source_len).decode("utf-8")
        content = _read_exact(file, content_len).decode("utf-8")
        blob = _read_exact(file, embedding_size)
        yield index, source, content, blob

    if file.read(1):
        raise ValueError("暂存索引存在多余数据")
