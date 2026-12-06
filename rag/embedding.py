import math
import struct
from urllib.parse import urlsplit
from runtime.blocking import blocking
from openai import APIError, AsyncOpenAI
from data_paths import PROJECT_ROOT
from settings_loader import load_settings
from rag.parser import DocumentError

MAX_BATCH = 32
BATCH_BYTES = 64 * 1024


def normalize(vector, dimension):
    if not isinstance(vector, list) or len(vector) != dimension or not all(type(x) in (float, int) and math.isfinite(x) for x in vector):
        raise DocumentError(502, "Embedding 向量无效")
    scale = max(map(abs, vector))
    if not scale:
        raise DocumentError(502, "Embedding 返回零向量")
    scaled = [x / scale for x in vector]
    norm = math.sqrt(math.fsum(x * x for x in scaled))
    return [x / norm for x in scaled]


def decode(blob, dimension):
    if len(blob) != 4 * dimension:
        raise DocumentError(500, "索引向量长度无效")
    return struct.unpack(f"<{dimension}f", blob)


class EmbeddingClient:
    def __init__(self, api, model, dimension, space_id):
        self.api = api
        self.model = model
        self.dimension = dimension
        self.space_id = space_id

    @classmethod
    def configured(cls):
        keys = ["EMBEDDING_" + k for k in ("BASE_URL", "API_KEY", "MODEL", "DIMENSION", "SPACE_ID")]
        config = load_settings(PROJECT_ROOT / ".env", {k: str for k in [*keys, "EMBEDDING_TIMEOUT"]},
                               defaults_path=PROJECT_ROOT / ".env.example", allow_empty=keys)
        if not any(config[k] for k in keys):
            return None
        for key in keys:
            if not config[key]:
                raise ValueError(f"缺少配置 {key}")
        try:
            dimension = int(config["EMBEDDING_DIMENSION"])
            if dimension <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("EMBEDDING_DIMENSION 无效") from None
        try:
            timeout = float(config["EMBEDDING_TIMEOUT"])
            if not math.isfinite(timeout) or timeout <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("EMBEDDING_TIMEOUT 无效") from None
        try:
            url = urlsplit(config["EMBEDDING_BASE_URL"])
            if url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment:
                raise ValueError
            if url.port == 0:
                raise ValueError
        except ValueError:
            raise ValueError("EMBEDDING_BASE_URL 无效") from None
        api = AsyncOpenAI(api_key=config["EMBEDDING_API_KEY"], base_url=config["EMBEDDING_BASE_URL"],
                          timeout=timeout, max_retries=0)
        return cls(api, config["EMBEDDING_MODEL"], dimension, config["EMBEDDING_SPACE_ID"])

    async def embed_texts(self, texts):
        vectors = []
        start = 0
        while start < len(texts):
            size = 0
            end = start
            while end < min(start + MAX_BATCH, len(texts)):
                size += len(texts[end].encode())
                if size > BATCH_BYTES:
                    break
                end += 1
            if start == end:
                raise DocumentError(422, "Embedding 输入超限")
            try:
                reply = await self.api.embeddings.create(model=self.model, input=texts[start:end], encoding_format="float")
            except APIError as exc:
                raise DocumentError(502, "Embedding 服务请求失败") from exc
            vectors.extend(await blocking(self._ordered_vectors, getattr(reply, "data", None), end - start))
            start = end
        return vectors

    def _ordered_vectors(self, data, count):
        if not isinstance(data, list) or len(data) != count:
            raise DocumentError(502, "Embedding 数量不匹配")
        vectors = [None] * count
        for item in data:
            index = getattr(item, "index", None)
            if type(index) is not int or not 0 <= index < count or vectors[index] is not None:
                raise DocumentError(502, "Embedding 索引无效")
            vectors[index] = normalize(getattr(item, "embedding", None), self.dimension)
        return vectors

    async def close(self):
        await self.api.close()
