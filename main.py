"""命令行导游问答入口。"""

import asyncio
import sqlite3
from functools import partial
from pathlib import Path
from contextlib import ExitStack, aclosing
from rag.upload import receive_file, UPLOAD_BLOCK_SIZE

from agent import SYSTEM_PROMPT
from runtime.manager import RuntimeManager
from runtime.blocking import blocking, wait_finished
from session_repository import SESSION_PAGE_SIZE, SessionRepository
from settings_loader import load_compact_settings


async def local_file_stream(path):
    stack = ExitStack()
    try:
        file = await blocking(lambda: stack.enter_context(path.open("rb")))
        while part := await blocking(file.read, UPLOAD_BLOCK_SIZE):
            yield part
    finally:
        await blocking(stack.close)


async def create_session(create) -> str | None:
    name = (await asyncio.to_thread(input, "会话名称（回车使用默认名称）：")).strip()
    if name.lower() in {"exit", "quit", "/exit"}:
        return None
    return await create(name or "新会话")


async def select_session(list_sessions, select, create) -> str | None:
    """分页选择会话；启动目录和运行中 Runtime 共用输入流程。"""
    offset = 0
    while True:
        sessions = await list_sessions(offset=offset)
        if not sessions and offset:
            print("没有更多会话。")
            offset -= SESSION_PAGE_SIZE
            continue

        choices = {}
        print(f"会话列表 · 第 {offset // SESSION_PAGE_SIZE + 1} 页")
        for number, item in enumerate(sessions, start=1):
            choices[str(number)] = item["session_id"]
            print(f"  {number}. {item['name']}（打开 {item['usage']} 次）")
        prompt = ["0 新建", "exit 退出"]
        if offset:
            prompt.append("p 上一页")
        if len(sessions) == SESSION_PAGE_SIZE:
            prompt.append("n 下一页")
        choice = (await asyncio.to_thread(input, f"请选择会话（{'，'.join(prompt)}）：")).strip().lower()
        if choice in choices:
            return await select(choices[choice])
        if choice == "0":
            return await create_session(create)
        if choice in {"exit", "quit", "/exit"}:
            return None
        if choice == "p" and offset:
            offset -= SESSION_PAGE_SIZE
        elif choice == "n" and len(sessions) == SESSION_PAGE_SIZE:
            offset += SESSION_PAGE_SIZE
        else:
            print("请输入列表中的会话编号或命令。")


async def watch(runtime: RuntimeManager, task_id: str) -> None:
    """按 Step 展示临时正文，终态单独展示已提交的结果。"""
    async for event in runtime.events(task_id):
        data = event.data
        if event.type == "llm/content_delta":
            print(data["delta"], end="", flush=True)
        elif event.type == "stream/gap":
            print(f"\n[事件 {data['missing_from']}–{data['missing_to']} 已淘汰，临时输出有缺失]")
        elif event.type == "task/end":
            print(f"\n任务结束 {data['status']}")
            print(data["error"] or data["answer"] or data["result"] or "")
        elif event.type.startswith("task/"):
            print(f"\n任务 {data['status']}")
        elif event.type.startswith("tool/"):
            print(f"\n{event.type} {data['name']} {data.get('status', '')}")
        else:
            print(f"\nTurn {data['turn']} · Step {data['step']} · {event.type} {data.get('finish_reason', '')}")


async def main() -> None:
    """CLI 只持有当前 Session ID，提交任务后可继续选择其他会话。"""
    settings = load_compact_settings()
    directory = await blocking(SessionRepository, SYSTEM_PROMPT, settings)
    runtime = RuntimeManager(directory)
    try:
        session_id = await select_session(partial(blocking, directory.list_sessions),
                                          partial(blocking, directory.record_open), partial(blocking, directory.create))
        if session_id is None:
            return
        await runtime.start()
        print("导游已就绪。/upload <路径>、/documents、/delete-document <ID> 管理文件。/sessions 或 /switch 切换，/clear 新建，/compact 压缩，"
              "/tasks 列表，/status、/watch、/wait、/result、/cancel 后接任务 ID，/exit 退出。")
        while True:
            question = (await asyncio.to_thread(input, "你：")).strip()
            if not question:
                continue
            command, _, argument = question.partition(" ")
            try:
                if question.lower() in {"/exit", "exit", "quit"}:
                    break
                if command in {"/sessions", "/switch"}:
                    if command == "/switch" and argument.strip():
                        selected = await runtime.select_session(argument.strip())
                    else:
                        selected = await select_session(runtime.list_sessions, runtime.select_session, runtime.create_session)
                    if selected is None:
                        break
                    session_id = selected
                elif command == "/clear":
                    session_id = await create_session(runtime.create_session)
                    if session_id is None:
                        break
                elif command == "/upload":
                    path = Path(argument.strip()).expanduser()
                    async with aclosing(local_file_stream(path)) as stream, receive_file(path.name, stream) as uploaded:
                        result = await runtime.upload_document(session_id, uploaded)
                    if not result.created:
                        print("文件已存在，已复用现有文档")
                    print(result.document)
                elif command == "/documents":
                    for info in await runtime.list_documents(session_id):
                        print(info)
                elif command == "/delete-document":
                    confirm = await asyncio.to_thread(input, "删除文件与索引，历史与长期记忆仍保留。确认？[y/N] ")
                    if confirm.lower() == "y":
                        print("已删除" if await runtime.delete_document(session_id, argument.strip()) else "文档不存在")
                elif command == "/compact":
                    print(runtime.submit_compact(session_id))
                elif command == "/watch":
                    await watch(runtime, argument.strip())
                elif command == "/cancel":
                    accepted = runtime.cancel(argument.strip())
                    print("已接受取消请求" if accepted else "任务已结束或正在取消")
                elif command == "/tasks":
                    for item in runtime.list_tasks():
                        print(item["task_id"], item["session_id"], item["kind"], item["status"])
                elif command in {"/status", "/result", "/wait"}:
                    key = argument.strip()
                    item = await runtime.wait(key) if command == "/wait" else runtime.get_task(key)
                    if command == "/status":
                        print(item["status"])
                    else:
                        print(item["error"] or item["answer"] or item["result"] or item["status"])
                else:
                    print(runtime.submit(session_id, question))
            except (ValueError, KeyError, RuntimeError, OSError, sqlite3.Error) as exc:
                print(str(exc))
    except EOFError:
        pass
    finally:
        await wait_finished(asyncio.create_task(runtime.shutdown()))


if __name__ == "__main__":
    asyncio.run(main())
