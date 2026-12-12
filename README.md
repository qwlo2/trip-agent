# Trip Agent

Python 3.10+。中文导游问答 Agent，支持高德工具、多轮对话和可重放的上下文压缩。

## 配置

在项目 `.env` 中填写 `DEEPSEEK_API_KEY`。需要高德地图工具时，再填写 `AMAP_API_KEY`。
高德 Key 需选择 Web 服务类型，并具有对应搜索及路线服务的权限。
`.env.example` 为可提交的配置模板。系统环境变量优先于 `.env`；
`DEEPSEEK_TIMEOUT` 和 `AMAP_TIMEOUT` 单位均为秒。

压缩配置由 `.env` 指定，缺省值取自 `.env.example`，模板采用 DSH 默认配置：
`W=1000000`、`O=B=256000`、`r=0.8`、`k=0.16`。

| 配置项 | 含义 |
| --- | --- |
| `DEEPSEEK_CONTEXT_WINDOW` | 使用的上下文窗口预算 W，不超过模型支持的容量 |
| `DEEPSEEK_MAX_OUTPUT_TOKENS` | 单次请求的输出上限，同时用作 O 和 B，不超过模型支持的容量 |
| `COMPACT_THRESHOLD_RATIO` | 触发比例 r，介于 0 和 1 之间 |
| `COMPACT_RETAIN_RATIO` | 近期保留比例 k，介于 0 和 r 之间 |

模型容量须按实际模型配置填写；空值、无效容量、非正 T 或不满足 `0<K<T` 都会明确报错。
策略配置采用 DSH 的 `thresholdRatio`、`retainRatio` 形式，
预算按本项目要求计算为 `T=floor(min(W*r,W-O-B))`、`K=floor((W-O)*k)`，`O=B=maxOutputTokens`。
参考 [DSH 压缩配置实现](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/compaction/compaction-basic/src/config.ts)。

创建项目虚拟环境并安装依赖（Ubuntu / Bash）：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

VS Code 的默认 Python 解释器已配置为 `.venv/bin/python`。若仍提示无法解析
`openai.types.chat`，通过 `Python: Select Interpreter` 选择该解释器。
终端中可用 `source .venv/bin/activate` 激活环境后再运行 Python。

默认模型为 `deepseek-flash`，可通过 `DEEPSEEK_MODEL` 修改。
接口格式参考 [DeepSeek 文档](https://api-docs.deepseek.com/)，
工具定义参考 [Tool Calls 文档](https://api-docs.deepseek.com/guides/tool_calls/)。

## 使用

填写 `.env` 并安装依赖后，启动命令行问答：

```bash
.venv/bin/python main.py
```

启动时每页展示最多 25 个未归档会话，按打开次数降序排列。网页侧边栏的「···」可重命名会话或确认删除会话及聊天记录。会话被占用时，需等任务结束后再操作。
输入编号打开会话，输入 `0` 新建，使用 `n` 和 `p` 翻页。
使用 `/cancel <task_id>` 请求取消前台问答或独立压缩，使用 `/wait <task_id>` 等待最终结果。
清理期间状态为 `cancelling`，Session 保持独占。正常取消后为 `cancelled`，已提交的历史会保留。
若已进入最终回答或独立摘要的持久化提交，成功后仍返回 `completed`；提交或清理出错则返回 `failed`。

输入问题或 `/compact` 后立即得到任务 ID。用 `/tasks` 查看列表、`/status <id>` 查看状态、
`/wait <id>` 等待结果或 `/result <id>` 查看回答及错误。
`/sessions`、`/switch` 可在任务运行时切换会话，`/clear` 创建新会话并保留旧历史。
`/exit`、`exit`、`quit` 或 EOF 会等待所有已接受的任务结束。

用 `/watch <task_id>` 在当前终端订阅任务。每个 Step 单独显示模型生成的原始 JSON 片段和工具执行状态，
任务结束时显示最终回答或错误。订阅期间 CLI 等待该任务结束再读取命令。
程序可用 `async for event in runtime.events(task_id, after=seq)` 从上次读取的位置继续。
每个任务在内存中保留最近 512 个事件，普通事件 payload 合计最多 256 KiB。慢订阅者通过
`stream/gap` 得知遗漏范围，完整结果可从 `task/end` 或 `wait()` 获取。进程退出后这些事件随之释放。

每个会话同时接受一个 Turn 或手动压缩。默认并发执行 4 个任务，最多接收 32 个排队和运行中的任务，
保留最近 128 条终态记录。Turn 内按顺序执行工具，最多请求模型 30 步。

### 本地 Web 聊天与 HTTP 服务

安装依赖后，在项目根目录启动服务，打开 `http://127.0.0.1:8000/` 即可聊天。
侧边栏底部的设置可即时切换简体中文、English，以及浅色、深色或跟随系统的主题。偏好保存在当前浏览器。发送问题时选定的语言将用于本轮所有模型请求，用户仍可在问题中指定回答语言。
页面与 REST、SSE 同源，由 FastAPI 直接提供，无需 npm 或独立前端服务。
Swagger UI 位于 `http://127.0.0.1:8000/docs`。

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8000 --workers 1
```

**一个数据目录同一时间只运行一个 Runtime。** 使用 HTTP 服务前，先退出指向同一
`DSH_DATA_DIR` 的 CLI 或其他 Uvicorn 实例。使用独立 CLI 时仍运行 `.venv/bin/python main.py`。
`--workers 1` 仅限制当前实例，项目没有跨进程锁。请勿启用 reload、多 Worker 或公网监听。
服务只接受 `127.0.0.1` 和 `localhost` Host。有 Origin 头的请求必须与当前服务同源；
本地脚本可以省略 Origin。服务没有登录，Task ID 仅标识任务，不能用作身份凭证。

| 方法 | 路径 | 行为 |
|---|---|---|
| GET | `/health` | Runtime 正在接收操作时返回 200，否则 503；此检查不访问上游服务 |
| POST | `/sessions` | 传入 `name`，返回 201 和会话 ID |
| GET | `/sessions?limit=25&offset=0` | 分页查询未归档会话，limit 最大 100 |
| GET | `/sessions/{id}/messages` | 分页读取已结束的聊天轮次 |
| POST | `/sessions/{id}/open` | 记录打开次数 |
| PATCH | `/sessions/{id}` | 传入布尔值 `archived`，返回 `changed`；未变化或不存在均为 false |
| PATCH | `/sessions/{id}/name` | 更新会话名称，接受 `{"name":"杭州三日游"}`，返回 `session_id` 和保存的 `name` |
| DELETE | `/sessions/{id}` | 删除成功返回 204 |
| POST | `/sessions/{id}/tasks` | 传入 `question` 和可选的 `language`（`zh-CN` 或 `en`，默认 `zh-CN`），返回 202 和任务 ID |
| POST | `/sessions/{id}/compact` | 提交独立压缩，返回 202 |
| GET | `/tasks` | 查询仍保留的任务快照 |
| GET | `/tasks/{id}` | 查询状态、回答、压缩结果或错误 |
| POST | `/tasks/{id}/cancel` | 返回是否接受取消及当前状态 |
| GET | `/tasks/{id}/events` | SSE 实时订阅及有限重放 |

```bash
base=http://127.0.0.1:8000
curl -sS "$base/sessions" -H 'Content-Type: application/json' -d '{"name":"杭州旅行"}'
# 将 SID、TID 分别设为上一步响应中的 session_id、task_id
curl -sS "$base/sessions/$SID/tasks" -H 'Content-Type: application/json' -d '{"question":"规划杭州三日游"}'
curl -N "$base/tasks/$TID/events"
curl -N -H 'Last-Event-ID: 10' "$base/tasks/$TID/events"
curl -X POST "$base/tasks/$TID/cancel"
```

查询示例：`curl -sS "$base/sessions/$SID/messages?limit=20"`。默认返回最新 20 条问答，`limit` 范围为 1–100，页内按日志顺序排列。
将返回的 `next_position` 作为下一次请求的 `position` 即可读取更早一页。它是索引记录的排他上界，null 表示已到首页。

```json
{"session_id":"abc","turns":[{"turn":1,"status":"completed","user":"杭州有哪些景点？","assistant":"推荐西湖。"}],"incomplete_turn":null,"next_position":null}
```

`completed` 展示最终回答；`error`、`cancelled`、`max_steps` 保留原始问题，`assistant` 为 null。
`incomplete_turn` 是日志末尾尚未闭合的 Turn 编号，闭合时为 null。该接口用于恢复聊天记录；
异常退出后开放轮次也可能没有活动 Task。查询不会恢复任务、加载 Agent、重放 Surface 或增加打开次数。

首次查询按打开文件时的大小扫描 JSONL，在同目录的 `turns.idx` 中记录每条可展示问答的两个字节偏移。
后续只验证最后一个已索引轮次之后的完整日志行，按本页偏移读取消息。`incomplete_turn` 始终反映本次快照的尾部。
每次查询先按 16 字节记录边界截断索引的残缺末尾，再从保留的完整记录接续扫描。写入失败会终止本次查询，下次按磁盘上可见的内容补齐。
该检查仅覆盖记录长度，完整记录中的偏移错误不在恢复范围内。网页首次打开或刷新会话时显示最新 20 条问答；点击聊天记录顶部的“加载更早的消息”可继续向前翻页。生成期间也可翻页，任务结束后会合并连续的已加载历史。
因此 Compact 后仍可查看原始问答。并发写入时，完整行可见、文件 fsync、SQLite 水位提交和任务终态发布
可能发生在不同时刻；响应只反映这次读取的日志范围，不提供跨资源的原子快照。

202 表示任务已登记。会话在执行阶段加载，因此不存在的会话也可能先返回 202，随后任务以
`failed` 结束。重复取消返回 `accepted=false`；最终状态请读取任务快照或 `task/end`。

SSE 的 `id` 是任务内的 seq，`event` 为事件类型，`data` 是一份 JSON。
`llm/content_delta` 是当前 Step 的临时正文，最终回答以 `task/end` 为准。重连时优先使用
`Last-Event-ID`，其次使用 `?after=N`，默认从 0 开始。缓存缺口用 `stream/gap` 标明缺失范围。
非法游标返回 422，已读完终态返回 204。浏览器应在收到 `task/end` 后关闭 EventSource。
任务从 Registry 回收后，新查询或订阅返回 404，已建立的订阅仍可读完。

断开 SSE 只结束当前订阅。长时间没有新事件属于正常情况。服务退出时，Uvicorn 先处理现有连接，
随后 lifespan 等待 Runtime 排空前台任务、管理操作和后台记忆工作，再关闭共享客户端。
如果业务任务或底层 worker 长期未结束，正常关闭会继续等待。

网页在首次发送问题时创建会话；切换会话会断开当前订阅，后台任务继续运行。
生成期间，网页从当前模型请求的 SSE 分片中增量提取顶层 `answer`，按纯文本展示临时预览。
问答任务成功后，完整回答和正式历史使用同一 Markdown 配置渲染；复制按钮返回原始 Markdown。
原始 HTML 按文本显示，图片不会自动加载。链接仅支持显式的 HTTP、HTTPS 绝对地址。
当前不支持实时 Markdown 排版、公式和代码高亮。
浏览器从本地加载 markdown-it 14.3.3 的 UMD 构建，无需 CDN 或前端构建。该库采用 MIT 许可证，
随包组件的声明见 [许可证文件](web/vendor/markdown-it.LICENSE)。[官方 npm 发行包](https://registry.npmjs.org/markdown-it/-/markdown-it-14.3.3.tgz)
工具调用或格式纠正可能清除上一 Step 的预览。重新订阅时从头重放；若遇到事件缺口，则等到下一次
`llm/start` 才恢复提取。任务完成时先用快照中的完整回答校正预览，最终展示以持久化历史为准。
浏览器仅保存最后选中的会话 ID，刷新后从同一服务进程恢复活动任务；服务重启后只能恢复持久化历史。

### 页面刷新后恢复活动问答

1. 调用 `GET /tasks`，从全部仍登记的任务中筛选当前 `session_id`、`kind="turn"` 且状态为
   `queued`、`running` 或 `cancelling` 的任务。用 `task_id` 标识临时消息，`question` 保留提交时的原文。
2. 读取 `GET /sessions/{session_id}/messages`，再用 `GET /tasks/{task_id}` 确认最新状态和预定轮次。
   仍活动且 `turn=null` 时可显示问题和状态，轮次留空。若已分配轮次，在历史的 `turns` 中查找同一轮：
   尚无记录时暂显该问答；已有记录时使用历史问题和回答，只更新任务状态。例如 Usage 反馈期间，回答可能已经写入日志。
3. 为仍活动的任务订阅 SSE。收到 `task/end` 或复查发现任务已结束时，重新读取历史作为正式聊天记录。
   任务查询或订阅返回 404 时也刷新历史；任务记录可能已被回收，仅凭 404 无法判断问答是否失败。

`turn` 在 Agent 加载成功、即将进入问答时分配。排队、加载中，以及分配前取消或加载失败时均为 null；
独立 Compact 的 `question` 和 `turn` 始终为 null。分配后的编号保留到任务回收。若写入
`turn/start` 前失败，后续任务可能复用预定编号，因此不能用旧终态任务的编号匹配后来的历史。
上述查询分开执行，其他客户端在此期间提交的任务可能要在下次刷新时才能看到。

任务和 SSE 缓冲仅驻留在当前进程。重启后从 JSONL 读取已结束的历史；单独的 `incomplete_turn`
不能证明仍有活动任务，也不会触发重启问答或补写结束事件。

### 数据目录

`DSH_DATA_DIR` 默认为 `./data`，可在 `.env` 中设置，也可用同名系统环境变量覆盖。
相对路径以项目根目录为基准，绝对路径可直接使用。进程首次调用
`data_paths.get_data_paths()` 时加载配置。

| 相对于数据根目录的路径 | 用途 |
| --- | --- |
| `state.db` | SQLite 的 `sessions`、`stage1_outputs`、`memory_jobs` |
| `sessions/<session_id>/events.jsonl` | 各会话的事件日志 |
| `memories/rollout_summaries/` | Phase 1 局部记忆 |
| `memories/memory_summary.md` | 全局记忆 |
| `memories/phase2_workspace_diff.md` | Phase 2 工作区差异 |

`DataPaths.ensure_directories()` 创建公共目录。数据库由 `init_database()` 初始化，
会话目录由 `SessionRepository.create()` 创建。Phase 1 可用
`EventReader.for_session(session_id, log_path=...)` 读取会话日志；
Phase 1 和 Phase 2 的记忆文件位置由 `DataPaths` 提供。

### 会话管理

`SessionRepository.list_sessions()` 返回的目录字段为 `session_id`、`event_log_path`、`name`、
`is_archived`、`usage` 和 `created_at`。新记录的 `event_log_path` 相对于数据根目录，
`created_at` 为 Unix 秒级时间戳。

```python
from agent import SYSTEM_PROMPT
import asyncio
from main import load_compact_settings
from runtime.manager import RuntimeManager
from session_repository import SessionRepository

async def run_trip():
    directory = await asyncio.to_thread(SessionRepository, SYSTEM_PROMPT, load_compact_settings())
    session_id = await asyncio.to_thread(directory.create, "杭州旅游")
    runtime = RuntimeManager(directory)
    try:
        await runtime.start()
        task_id = runtime.submit(session_id, "杭州有哪些适合亲子游的景点？")
        result = await runtime.wait(task_id)
        print(result["error"] or result["answer"])
    finally:
        await runtime.shutdown()

asyncio.run(run_trip())
```

`SessionRepository` 管理目录。用户选择会话时增加使用次数，Runtime 首次执行任务时独占加载并验证日志。
同一数据目录及 SQLite 数据库只允许一个 Runtime 执行 Memory Pipeline。每轮开始时，后台任务将遗留的 running 记录标为中断，并保留版本及剩余重试额度。
后台记忆任务立即扫描，串行执行 Phase 1、Phase 2，每轮结束后默认等待 120 秒。Phase 1 默认选择空闲至少 1800 秒的会话。
运行期间通过 Runtime 的创建、选择、分页、归档和删除接口访问目录。删除先提交 SQLite，再清理日志。
命令行从 `sessions` 表列出已登记的会话。
独立问答入口的 `HistoryStore()` 默认读取 `sessions/default/events.jsonl`，启动时不会自动登记该会话。

会话日志路径必须位于 `sessions/<session_id>/` 内。新会话在 SQLite 中记录相对路径。
若数据库中保存了绝对路径，移动数据目录前应备份 SQLite 并将其改为相对路径，
再复制整个数据根目录并更新 `DSH_DATA_DIR`。
如果旧安装还留有 `memory.db`，应停用写入后，使用 SQLite 备份将旧库复制到新的
`state.db` 位置。若两个库都已有记录，先核对并合并数据，保留两份原文件。
路径初始化不会移动或覆盖数据。

### 事件日志

历史每行一个事件：

- `seq`：整个文件内从 0 递增，消息和边界事件均占用一个编号，重启后接续。
- `seq=0`：固定为 LLM 的系统身份提示词，使用 `turn=0`；此提示也用于后续请求。
- `turn`：每次用户提问开启一轮，从 1 递增。
- `step`：一次 LLM 请求及其产生的工具调用为一步，每轮从 1 递增。
- `type`：消息、turn/step 边界事件，以及包含 Replace 操作的 `compaction/summary`。

一轮不需要工具的问答记录示例：

```jsonl
{"type":"message","turn":0,"message":{"role":"system","content":"你是一名中文旅游导游……"},"seq":0}
{"type":"turn/start","turn":1,"seq":1}
{"type":"message","turn":1,"message":{"role":"user","content":"你好"},"seq":2}
{"type":"step/start","turn":1,"step":1,"seq":3}
{"type":"message","turn":1,"step":1,"message":{"role":"assistant","content":"你好，有什么旅游问题？"},"seq":4}
{"type":"step/end","turn":1,"step":1,"seq":5}
{"type":"turn/end","turn":1,"reason":"completed","seq":6}
```

`turn/end.reason` 为 `TurnEndReason`：`completed`、`error`、`max_steps` 或 `cancelled`。
对于已登记的会话，`completed` 的 `turn/end` 成功写入日志后，才用其 `seq` 更新
`stage1_outputs.last_completed_seq`。其他结束原因保留在日志中。
重新打开会话会从日志补录遗漏的正常结束记录，补录时间以日志文件的修改时间估算。
发生异常时记录当前 `step/end` 和 `turn/end`，异常继续向调用方传播。
所有事件立即追加并执行 flush、fsync，不等待整轮问答完成。
重启时依次重放消息 Append 和摘要 Replace，仅将当前有效消息提供给 LLM。
`HistoryStore.load(system_prompt)` 初始化日志和编号，`append()` 追加事件，
`clear()` 清空日志。独立 Session 清空后会重新写入 seq=0 的系统消息并重置 turn。

`Session(history, context, system_prompt, compact)` 持有
`HistoryStore`、`ContextBuilder`、`Tokens` 和 `Compact`，加载消息上下文并恢复 token 缓存，
维护最近的 turn 编号，提供：

- `commit_event(event)` 在一次同步提交中持久化事件并更新 SQLite 活动记录。消息事件随后更新 Surface 和 Token 缓存。
- `get_tools()`：通过当前 `tools_provider` 统一获取工具 Schema。
- `count_context_tokens(messages=None)`：统计当前或候选上下文及工具 Schema 的成本。
- `measure_context_tokens(messages=None)`：统计实际上下文并更新 token 缓存。
- `compact_if_needed()`：向所属 Compact 传入当前会话，自动检查并压缩。
- `compact_now(source="manual")`：工具和命令行入口，转发给所属 Compact。
- `clear()`：重置独立会话的状态；已登记的会话通过创建新会话开始新的日志。

`ContextBuilder` 使用 `SurfaceNode(seq, message)` 维护当前有效消息，支持
`append(message, seq)`、`build()`、`nodes()`、`locate_range()`、`replace()` 和 `clear()`。
公开获取的消息为独立副本，不能绕过 Replace 修改工具配对。
消息在 Surface 中沿用日志分配的 seq。
普通 Append 不改变 `replace_generation`；Replace 和清空操作使结构版本递增。
turn、step 等日志事件不进入模型请求。

History 仅保存事件数据，LLM 响应的完整 `usage` 保存在事件顶层，
用于查看请求输入、输出和总用量。运行时的消息 Token 统计由 `tokens.py`
负责，Memory 候选项的 `token_count` 在脱敏、截断和格式化后计算。
统计实际请求累计用量时应累加每次响应的 `usage.total_tokens`。

`session.tokens.total_tokens` 缓存当前上下文用量，按以下规则实时更新：

- 追加系统、用户或 tool result 消息时，累加四字节算法估算的消息 token 数。
- 收到 LLM 响应时，使用 `usage.total_tokens` 覆盖缓存，校准已有上下文和本次输出。
  tool-call 已包含在服务端输出用量中，不再重复累加；没有 usage 时估算完整模型消息。
- 每个工具结果追加后立即更新，不等待下一次模型响应。
- 重启时按历史消息和 usage 重建缓存；清空会话时先清零，再计入系统提示词。

每次准备 LLM 请求时，`Session.measure_context_tokens()` 会重新统计
当前实际请求，包含系统提示词、有效消息、摘要、工具 Schema 及其他注入内容。
被 Replace 的旧消息不再计入。可通过 `Tokens(counter=...)` 注入 Tokenizer 计数接口，
默认仍为四字节估算；Provider usage 用于响应后的校准，不累加为当前上下文长度。
`Session` 使用所属 Compact 的 T 初始化 `tokens.compression_limit`。

## Compact 接口及执行流程

`Compact(client, context_window=..., max_output_tokens=..., threshold_ratio=..., retain_ratio=...)`
使用共享 AsyncTripClient，每个 Session 持有独立的 Compact。Compact 不保存 Session，执行时临时接收 session 参数。
配置放在 `.env`，由根目录 `settings_loader.py` 统一读取并转换类型，
使用 `.env.example` 提供缺省值；`main.py` 的 `load_compact_settings()`
负责业务约束校验并组装构造参数。Memory 使用同一加载器读取
`memory/.config`，默认值来自 `memory/.config.example`。
同名系统环境变量优先，未设置或留空的参数使用模板默认值：

- 初始化时直接计算并保存 `threshold`（T）、`retain_tokens`（K）。
- `compact_if_needed(session)`：通过 Session 计量实际请求，达到 T 后启动压缩。
- `compact_now(session, source="manual")`：自动、手动共用的压缩核心，由 Session 转发调用。
- `ensure_balance_cache(session)`：按需统计工具调用与结果的数量平衡，缓存每个切分位置。
- `select_compactable_range(session)`：反向累加至 K，再向前移动至最近安全边界。
- `summarize()`、`commit_compaction()`：独立生成摘要，单条提交并原位替换。

结果为 `CompactResult(status, reason, before_tokens, after_tokens, summary_seq)`：
`compacted` 表示提交成功，`skipped` 表示低于阈值或无安全范围。
Compact 不捕获异常、不主动抛错，也不转换 `failed` 状态；底层异常直接传播。
配置校验统一在启动入口完成。

Agent 通过 `session.compact_if_needed()` 检查自动压缩，达到阈值时调用所属 Compact 的核心函数。
用户主动要求压缩时，LLM 调用已注册的 `compact_context`，其 Handler 为
`session.compact_now()`，转发给同一个 Compact 核心函数。工具执行时立即压缩已闭合的历史前缀，
当前未闭合工具调用所在的整组尾部保留，待执行完成后再追加结果。
工具正常返回实际 `compacted` 或 `skipped` 状态，不设置调度标记。
Session 通过 `get_tools()` 统一获取工具 Schema，自动、手动和替换后的计量均由 Session 完成，
Compact 系列函数不再接收 `tools` 参数。Agent 发送请求时也使用 `session.get_tools()`。
摘要生成调用不提供业务工具，也不递归调用 Agent。
Compact 直接使用摘要正文，记录替换前后的 Token 成本，不额外校验截断或压缩收益。
持久化事件和 Replace 范围的检查由现有 Session、ContextBuilder 负责。

`BalanceCache` 保存 generation、切分位置平衡数组、seq 到位置的映射和未完成调用数，
仅按调用与结果数量判断边界，不校验调用 ID。首次或 generation 改变时重建，Append 时仅扫描新增节点，
无变化时复用。工具执行日志不重复计入模型可见调用。

## 摘要提交与重启恢复

压缩保持原始 History 追加写入。成功时只新增一条 `compaction/summary`，
包含摘要自身的新 seq、模型可见消息、原节点 `shadowedSeqs`、边界 `shadowedRange`、
来源、UTC 时间、模型与 Token 元数据，以及同条记录中的 `surfaceOp.replace`。
摘要在当前范围的位置 Replace，seq0 和近期消息保留；来源 seq 不要求数值连续。

例如 `[0,1,2,3,4]` 压缩 `1,2` 后为 `[0,5,3,4]`；再次压缩 `5,3` 后为 `[0,6,4]`。
原始节点及旧摘要均可通过 `HistoryStore.get(seq)` 查询，来源链不会丢失。

重启时 `Session._replay()` 按日志顺序逐条处理 Append 和 Replace，验证目标存在、
范围连续且顺序正确、来源事件可查询、seq0 未受影响、Replace 未重复应用。
摘要只作为同条提交中的一个有效节点插入一次，BalanceCache 无需持久化。

摘要生成失败或生成期间退出不会改变原消息；完整提交后、内存 Replace 前退出，
重启会完成相同投影。记录以换行作为提交边界，末尾未完整写入的一行会先备份为
`<日志文件名>.incomplete.<时间戳>.bak` 再移除，不视为有效事件。
完整行损坏、seq 乱序或 Replace 来源异常会报错，不静默忽略。
提交持久化失败，或日志已提交但内存投影失败时，当前实例停止后续写入，
要求重启按实际日志重建，避免使用过期 seq 或旧投影继续记录。

当前不提供中断任务的续跑功能。如果中断留下不完整的工具调用消息，
可用 `/clear` 创建会话并开始新问答。上述恢复针对历史投影及压缩提交，不续跑业务工具。
历史存储只支持当前事件格式，不提供旧消息记录的导入或转换。
当前为单会话，模型只接收压缩后的有效上下文，History 保留全部原始记录。

组件划分：

- `client.py`：基础 LLM 客户端 `AsyncTripClient`，负责询问与响应解析。
- `tool_executor.py`：`ToolExecutor`，负责工具注册和调用。
- `history.py`：`HistoryStore` 和 `TurnEndReason`，负责事件编号、追加、读取与清空。
- `tokens.py`：`Tokens`，统计单条消息、缓存上下文总量并提供压缩阈值判断。
- `context_builder.py`：`ContextBuilder`，存储消息并提供给模型。
- `compact.py`：`Compact`、`BalanceCache`、`CompactRange` 和 `CompactResult`，负责安全摘要压缩。
- `session.py`：`Session`，持有历史、上下文和 Compact，封装追加、压缩及会话初始化、清空。
- `agent.py`：`GuideAgent`，负责导游提示、工具调用循环及 turn、step 的执行边界。
- `main.py`：命令行入口及环境配置的集中读取、校验。
- `tests/test_compact.py`：离线验收测试，覆盖阈值、配对、缓存、提交及重放。

运行离线测试，不发送真实 API 请求：

```bash
.venv/bin/python -B -m unittest discover -s tests -v
```

## 单独调用 Client 与工具

```python
import json

import asyncio
from client import AsyncTripClient
from tool_executor import ToolExecutor

async def query():
    executor = ToolExecutor()
    await executor.initialize()
    tools = executor.get_all_tools()
    client = AsyncTripClient()
    try:
        messages = [{"role": "user", "content": "帮我查一下杭州的博物馆和西湖附近的酒店。"}]
        response = await client.ask(messages, tools=tools)
        messages.append(response.choices[0].message.model_dump(exclude_none=True))
        result = client.parse_response(response)
        print(result.content)

        # 一次响应可以包含多个工具调用，全部执行并回传后再询问模型。
        if result.tool_calls:
            for call in result.tool_calls:
                data = await executor.call_tool_async(call.name, call.arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(data, ensure_ascii=False),
                })
            next_response = await client.ask(messages, tools=tools)
            messages.append(next_response.choices[0].message.model_dump(exclude_none=True))
            next_result = client.parse_response(next_response)
            print(next_result.content)
    finally:
        await client.close()

asyncio.run(query())
```

此底层接口示例只演示一次工具调用批次；完整循环由 `GuideAgent` 实现。
例如先搜索地点取得坐标，再通过周边搜索或路线查询补充信息。

## 工具执行器

`ToolExecutor` 统一管理工具定义和实际 Python 函数：

- `register_tool(name, description, parameters, handler)`：注册描述、JSON Schema
  和同步实现；`handler` 参数名需与 Schema 字段一致，结果应可序列化为 JSON。
  同名注册抛出 `ValueError`。
- `get_all_tools()`：获取所有 OpenAI 兼容的工具描述，不包含 Python 函数。
- `call_tool(name, arguments)`：按名称执行工具并返回结果，未知名称抛出 `KeyError`，
  工具异常直接向调用方传播。JSON Schema 用于模型侧描述，不进行本地 Schema 校验。

配置 `AMAP_API_KEY` 后，执行器在异步 initialize() 中通过 Streamable HTTP 连接
[高德官方 MCP](https://lbs.amap.com/api/mcp-server/gettingstarted)。
只注册服务端返回的地点搜索、周边搜索、地点详情以及步行、驾车、公交路线工具，
参数定义以 MCP 返回的 Schema 为准。坐标应从高德搜索结果取得。
MCP 查询失败时，工具返回错误结果给模型；工具发现失败时，当前执行器仍可使用本地工具，
新建执行器时可重新发现。

从旧版本升级时，先运行 `.venv/bin/python -m pip install -r requirements.txt`。

新增其他工具时，只需使用 `executor.register_tool()` 注册，无需修改 Client。
未填写高德 Key 时，不会向模型提供高德工具；普通问答和其他工具仍可使用。

## LLM 响应

`AsyncTripClient.ask(messages, tools=None)` 接收外部工具列表，省略时为普通对话。

`ask()` 发送一次请求，直接返回 SDK 原始 `ChatCompletion` 响应，不自动解析。
前台 `GuideAgent.ask()` 使用 `ask_stream(..., on_delta=callback)`；压缩与后台记忆继续使用 `ask()`。
此前用分片响应验证 OpenAI Python SDK 2.54.0 时，高层聚合器能拼接正文和 `reasoning_content`，
但会重复拼接工具 ID 和函数名，也可能用后续块的 `None` 覆盖已有 Usage。因此使用 SDK 原生
`AsyncStream` 解码 SSE 并管理响应资源，由 `ask_stream()` 按调用索引聚合完整消息。
同步回调只接收新增正文。Client 在完整响应中保留推理内容和按序聚合的工具参数。
Session 历史仅提交完整消息，临时 Delta 只进入任务事件缓冲。
Agent 将 `response.choices[0].message.model_dump(exclude_none=True)`
通过 `Session.commit_event()` 提交到日志和当前上下文，然后根据以下字段处理回答或工具调用。

- `role`：消息角色，LLM 返回的消息通常为 `assistant`。
- `content`：回复文本，工具调用时可能为空。
- `tool_calls`：工具调用列表，包含 `id`、`name` 和解析为字典的 `arguments`。
- `tool_call_id`：工具结果对应的调用标识，非工具消息默认为 `None`。
- `metadata`：包含 `reasoning_content`（推理内容）、`finish_reason`（结束原因）
  和 `usage`（token 使用信息）。

历史和后续请求直接使用 SDK 原始消息字典，保留原始工具参数与推理内容。
`Message` 用于解析后判断是否执行工具及读取回复正文。

AsyncTripClient 不执行工具、不维护对话历史、不自动重试。Agent 记录原始消息后，
执行工具并追加带对应 `tool_call_id` 的
`role="tool"` 消息，随后再次调用 `ask_stream()`。`metadata["finish_reason"]` 为
`length` 表示输出被截断，
Agent 应检查结束原因；无效的工具参数 JSON 会直接抛出解析异常。
网络和 API 错误保留 SDK 原始异常，由调用方处理。
前台任务失败时，查询、等待和终止事件共用 `TaskRecord.error` 的固定提示。Runtime 的 ERROR 日志记录任务 ID 和异常类型。DEBUG 日志包含原始异常和调用栈，仅供受信任的内部调试环境使用。

FastAPI 的 HTTP 层将参数错误、任务或会话不存在、会话占用、Runtime 拒绝操作、会话管理失败及未知服务端异常映射为安全响应。不得向 HTTP 客户端返回任意异常的原文或 traceback。

如已有 SDK `ChatCompletion` 对象，可直接调用 `AsyncTripClient.parse_response(response)`。

### 会话文档检索

配置项目根目录的 EMBEDDING_BASE_URL、EMBEDDING_API_KEY、EMBEDDING_MODEL、EMBEDDING_DIMENSION 和 EMBEDDING_SPACE_ID，超时由 EMBEDDING_TIMEOUT 控制（默认 30 秒）。未启用时仍可聊天。使用支持完整 2000 字符输入、32 条及 64 KiB 批量请求的兼容服务；超限请求失败时不会发布索引。

在输入框左侧选择 UTF-8 TXT 或 Markdown（每次一个、最多 1 MiB，每会话最多 20 个）。CLI 使用 `/upload <路径>`、`/documents`、`/delete-document <ID>`。HTTP 使用 POST /sessions/{id}/documents?filename=…（application/octet-stream）、GET 同一集合以及 DELETE /sessions/{id}/documents/{document_id}。

HTTP 和 CLI 分块接收原始字节，将其写入数据根目录下的 `uploads/` 临时文件，并同步计算 SHA-256。接收完整后，按当前会话和哈希查重。重复上传返回 HTTP 200，沿用原文件名、文档 ID 和分块，即使配额已满也可复用。不同会话分别索引。新文档完成索引发布后返回 HTTP 201。两种成功响应的文档字段相同。

索引器只在完整接收并查重后启动。Parser 每次解码最多 8192 个字符，保留原始换行。Chunker 以 2000 字符为窗口，前瞻一个窗口来处理连续空白。索引器每批取最多 32 个分块，原文合计最多 64 KiB UTF-8 字节。每批完成 Embedding 并顺序追加到本次索引共用的二进制 `TemporaryFile` 后，才继续拉取下一批。等待向量服务期间不持有正式库写事务。

每条暂存记录依次包含 12 字节记录头、UTF-8 来源 JSON、UTF-8 分块原文和原始小端 float32 向量。记录头保存分块编号、来源字节数和原文字节数。全部批次成功后，索引器刷新缓冲并回到文件开头，再将原件原子移动到正式目录。SQLite 的 `executemany()` 顺序消费逐条读取的生成器，在同一个写事务中发布文档和全部分块。发布耗时随索引规模增长。Python 侧按批构建、按条导入，进程实际内存还受 SDK、SQLite 页缓存和并发任务影响。

上传模块负责原始临时路径。索引器在同步工作结束后关闭生成器和临时索引文件，期间持续持有会话独占权和并发许可。临时索引不执行 `fsync`，不支持崩溃后恢复。其磁盘文件形态和异常退出时的清理行为取决于操作系统和文件系统。进程崩溃可能留下上传临时文件或孤立的正式文件，需人工核对处理。

原始文件位于 sessions/{id}/documents/{UUID}。SQLite 将完整分块与归一化小端 float32 向量一起发布。文件和数据库分别提交。模型通过 search_documents 检索当前会话：精确扫描兼容向量，按余弦相似度选择 Top-K 并从原文抽取片段。需要核实细节时通过 read_document_chunks 按 ID 读取原文。精确扫描成本随分块数和维度线性增长。变更向量空间后需更新 SPACE_ID，删除并重新上传旧索引。本版支持纯文本，不提供在线迁移。

远程 Embedding 服务接收文件原文和查询；聊天模型可接收命中片段及完整分块。文件删除不会擦除已经进入聊天历史或长期记忆的内容。会话限制适用于直接检索，长期记忆仍可能跨会话使用。
