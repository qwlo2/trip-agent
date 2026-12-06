"""本地单用户 REST 和 SSE 入口，每个服务进程共享一个 Runtime。"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, Header, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AfterValidator, BaseModel, StrictBool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from rag.parser import DocumentError
from rag.upload import receive_file
from agent import SYSTEM_PROMPT
from history_index import HISTORY_PAGE_SIZE
from runtime.blocking import blocking, wait_finished
from runtime.events import InvalidEventCursor
from runtime.manager import (RuntimeManager, RuntimeNotAccepting, RuntimeState, SessionBusy,
                             TaskCapacityExceeded, TaskNotFound)
from session import SessionIntegrityError
from session_repository import LogCleanupError, SESSION_PAGE_SIZE, SessionNotFound, SessionRepository
from settings_loader import load_compact_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = await blocking(load_compact_settings)
    directory = await blocking(SessionRepository, SYSTEM_PROMPT, settings)
    runtime = RuntimeManager(directory)
    await runtime.start()
    app.state.runtime = runtime
    try:
        yield
    finally:
        await wait_finished(asyncio.create_task(runtime.shutdown()))


WEB_DIR = Path(__file__).resolve().parent / "web"
app = FastAPI(title="trip-agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(WEB_DIR / "index.html")


def non_blank(value: str) -> str:
    """拒绝空白字符串，保留有效输入的原文。"""
    if not value.strip():
        raise ValueError("参数不能为空")
    return value


NonBlank = Annotated[str, AfterValidator(non_blank)]


class CreateSessionRequest(BaseModel):
    name: NonBlank


class SubmitTaskRequest(BaseModel):
    question: NonBlank
    language: Literal["zh-CN", "en"] = "zh-CN"


class ArchiveSessionRequest(BaseModel):
    archived: StrictBool


def fixed_error(status: int, detail: str):
    async def handle(request, exc):
        return JSONResponse({"detail": detail}, status_code=status)
    return handle


for exc_type, status, detail in (
    (RequestValidationError, 422, "请求参数无效"),
    (InvalidEventCursor, 422, "事件游标无效"),
    (TaskNotFound, 404, "任务不存在"),
    (SessionNotFound, 404, "会话不存在"),
    (SessionBusy, 409, "当前会话已有执行任务"),
    (SessionIntegrityError, 409, "会话状态异常，当前无法继续使用"),
    (TaskCapacityExceeded, 429, "任务接收容量已满"),
    (RuntimeNotAccepting, 503, "服务暂不接受新操作"),
    (LogCleanupError, 500, "会话目录记录已删除，本地日志清理失败"),
):
    app.add_exception_handler(exc_type, fixed_error(status, detail))


@app.middleware("http")
async def local_request(request: Request, call_next):
    origins = request.headers.getlist("origin")
    if origins:
        scheme = request.url.scheme
        host, _, port = request.headers["host"].lower().partition(":")
        authority = f"{scheme}://{host}"
        default_port = "443" if scheme == "https" else "80"
        allowed = {f"{authority}:{port or default_port}"}
        if not port or port == default_port:
            allowed.add(authority)
        if len(origins) != 1 or origins[0].lower() not in allowed:
            return JSONResponse({"detail": "请求来源不受信任"}, status_code=403)
    try:
        return await call_next(request)
    except Exception as exc:
        logger = logging.getLogger(__name__)
        logger.error("HTTP 请求处理失败 exception=%s", type(exc).__name__)
        logger.debug("HTTP 请求异常详情", exc_info=exc)
        return JSONResponse({"detail": "服务处理请求失败"}, status_code=500)


# 后添加的中间件先执行，同源比较只使用已通过校验的 Host。
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost","192.168.137.128"], www_redirect=False)


@app.get("/health")
async def health(request: Request):
    if request.app.state.runtime.state != RuntimeState.RUNNING:
        raise RuntimeNotAccepting()
    return {"status": "running"}


@app.post("/sessions", status_code=201)
async def create_session(request: Request, body: CreateSessionRequest):
    return {"session_id": await request.app.state.runtime.create_session(body.name)}


@app.get("/sessions")
async def list_sessions(request: Request, limit: Annotated[int, Query(ge=1, le=100)] = SESSION_PAGE_SIZE,
                        offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0):
    rows = await request.app.state.runtime.list_sessions(limit=limit, offset=offset)
    return [{key: row[key] for key in ("session_id", "name", "is_archived", "usage", "created_at")} for row in rows]


@app.get("/sessions/{session_id}/messages")
async def read_messages(request: Request, session_id: NonBlank,
                        limit: Annotated[int, Query(ge=1, le=100)] = HISTORY_PAGE_SIZE,
                        position: Annotated[int | None, Query(ge=0)] = None):
    return await request.app.state.runtime.read_messages(session_id, limit=limit, position=position)


@app.post("/sessions/{session_id}/open")
async def open_session(request: Request, session_id: NonBlank):
    return {"session_id": await request.app.state.runtime.select_session(session_id)}


@app.patch("/sessions/{session_id}/name")
async def rename_session(request: Request, session_id: NonBlank, body: CreateSessionRequest):
    name = await request.app.state.runtime.rename_session(session_id, body.name)
    return {"session_id": session_id, "name": name}


@app.patch("/sessions/{session_id}")
async def archive_session(request: Request, session_id: NonBlank, body: ArchiveSessionRequest):
    return {"changed": await request.app.state.runtime.archive_session(session_id, body.archived)}


@app.delete("/sessions/{session_id}", status_code=204)
async def delete_session(request: Request, session_id: NonBlank):
    if not await request.app.state.runtime.delete_session(session_id):
        raise SessionNotFound(session_id)
    return Response(status_code=204)


@app.post("/sessions/{session_id}/tasks", status_code=202)
async def submit_task(request: Request, session_id: NonBlank, body: SubmitTaskRequest):
    return {"task_id": request.app.state.runtime.submit(session_id, body.question, language=body.language), "status": "queued"}


@app.post("/sessions/{session_id}/compact", status_code=202)
async def submit_compact(request: Request, session_id: NonBlank):
    return {"task_id": request.app.state.runtime.submit_compact(session_id), "status": "queued"}


@app.get("/tasks")
async def list_tasks(request: Request):
    return request.app.state.runtime.list_tasks()


@app.get("/tasks/{task_id}")
async def get_task(request: Request, task_id: NonBlank):
    return request.app.state.runtime.get_task(task_id)


@app.post("/tasks/{task_id}/cancel")
async def cancel_task(request: Request, task_id: NonBlank):
    runtime = request.app.state.runtime
    accepted = runtime.cancel(task_id)
    return {"accepted": accepted, "status": runtime.get_task(task_id)["status"]}


@app.get("/tasks/{task_id}/events", response_class=StreamingResponse,
         responses={200: {"content": {"text/event-stream": {}}}, 204: {"description": "终态已读完"}})
async def task_events(request: Request, task_id: NonBlank, after: str = "0",
                      last_event_id: Annotated[str | None, Header()] = None):
    runtime = request.app.state.runtime
    cursor = after if last_event_id is None else last_event_id
    if not cursor.isascii() or not cursor.isdecimal():
        raise InvalidEventCursor()
    try:
        position = int(cursor)
    except ValueError:
        raise InvalidEventCursor() from None
    events = runtime.events(task_id, after=position)

    first = None
    if position and runtime.get_task(task_id)["status"] in {"completed", "failed", "cancelled"}:
        first = await anext(events, None)
        if first is None:
            return Response(status_code=204)

    def frame(event):
        data = json.dumps(event.data, ensure_ascii=False, separators=(",", ":"))
        return f"id: {event.seq}\nevent: {event.type}\ndata: {data}\n\n"

    async def encode():
        if first is not None:
            yield frame(first)
        async for event in events:
            yield frame(event)

    return StreamingResponse(encode(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

@app.exception_handler(DocumentError)
async def document_error(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=exc.status)


@app.post("/sessions/{session_id}/documents", status_code=201, responses={200: {"description": "复用已有文档"}})
async def upload_document(request: Request, session_id: NonBlank, filename: NonBlank):
    if request.headers.get("content-type", "").partition(";")[0].lower() != "application/octet-stream":
        raise DocumentError(415, "请上传 application/octet-stream 原始文件")
    async with receive_file(filename, request.stream()) as uploaded:
        result = await request.app.state.runtime.upload_document(session_id, uploaded)
    return JSONResponse(result.document, status_code=201 if result.created else 200)


@app.get("/sessions/{session_id}/documents")
async def list_documents(request: Request, session_id: NonBlank):
    return await request.app.state.runtime.list_documents(session_id)


@app.delete("/sessions/{session_id}/documents/{document_id}", status_code=204)
async def delete_document(request: Request, session_id: NonBlank, document_id: NonBlank):
    if not await request.app.state.runtime.delete_document(session_id, document_id):
        raise DocumentError(404, "文档不存在")
    return Response(status_code=204)
