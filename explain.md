
一、架构
base-client：ask   prase
tool-execute：register-tool  call-tool tool-message
agent:
 base-client(不采用继承而是组合，核心是ask和promote，promote来知道sys身份即不同agent)
 tool-execute(通过回答来调用工具，并且需要提供可选工具给llm，并根据需要调用tool)
 converssation-history(历史记录，每次都追加新信息)->memory

session:（session为基本单位，object为几个session共同单位）
tokens
history
compact：
context-build
memmory


架构调整：
    
    从单线程的cil逐步转变为通过fastapi的web服务
    
    任务调度：
    架构采用单线程+协程调度（后续加入工作线程池），类似于单event-loop
    通过asyncio封装的event-loop，listen-fd和io事件在同一次epoll就绪事件中
    由semaphore控制并发数量（不同于条件变量会自动释放锁，这里不会自动增加值，由于是单线程不用加锁）
    也就是相当于有2个任务队列，epoll的就绪队列，循环处理task的时候，会不断获取semaphore，
    当不足时加入semaphore的等待队列，而获取的task会并发处理，当挂起时会直接放入epoll的等待队列
     因此epoll会不断接受新fd并加入semaphore的等待队列，同时获取value的task会在epoll中进行处理，当完成就释放value

    LLM的流式输出：（展示思维链的同时将正文分批次传出）
                非流式：
                   http报文完整一次性传输
                流式：
                   body部分时server生成与传输同进行，将其分为几个部分，采用SSE格式
                
                SSE：(event:自定义事件类型)
                 id: 1
                 event: llm_delta
                 data: {"content":"杭州"}

                 id: 2
                 event: llm_delta
                 data: {"content":"三日游"}

        接下来会根据决策将整个链路整理一遍，再梳理是否冗余：
            流式接口：
                将API换为流式传输，此时会生成与传输同进行，将其分为几个部分，采用SSE格式；对于分块的聚会工作，有2种方案，一种是由SDK（封装的库）进行内部聚合，此时采用的是openai的SDK，由于deepseek返回的LLM响应带有reasoning-conntext，库的工具调用聚合出错从，采用第二种方案自己封装聚合函数。
            流式输出：（deque+event）
                为每个taskeRcord增加事件缓冲区，缓冲区封装了deque+event，将task新增信息放入deque，然后通过event通知消费者将新增信息消费（消费者可以是多个，若不同页面打开同一个session）
            ui展示：
                采用保留json+原始delta，在web层提取answer

            对象：推理和正文共用 TaskEventBuffer，通过不同事件类型区分。缓冲区操作在同一 Event Loop 中执行，同步 publish 不发生协程切换，因此无需为两种 Delta 增加独立缓冲区或互斥锁。

    接入FastAPI：
          （这里将服务器进行了拆分，分为三个部分，网络服务层，Web 应用层，实际业务
               Uvicorn：监听fd，接受连接，解析报文
               FastAPI：路由匹配、参数校验、业务接口
               asyncio：实际业务处理 ）

               三个处于同一loop，Uvicoen在完成解析后，会创建任务，由FastApi完成路由匹配，然后根据路由，调用业务函数


    任务流转如下：
        listenfd接受fd，然后通过RuntimeManager获取session
        （它维持有session-id->GuideAgent ，每个GuideAgent的ageng可以改变，有独立的tool，后续可以做成多agent，同时也封装了task，多个task可以对应同一个session，但是独占写session）
        随后获取semaphore，也就是要么进行并发，完成后返回，否则进入epoll的等待队列；要么进入semaphore的等待队列，循环往复

    ui界面聊天记录：

        建立索引文件（16 字节定长索引），记录user/assistint的起始位置（json每条记录最后都有r/n，因此不用记录结束位置），对于cancled/exception等记录tuen-end位置；
        读取时，前端只需要返回position和limit，就可以直接读取
        写入采用惰性写入，在每次查询时进行补充写入，只需要根据索引文件的最后一条记录跳转到event-log文件，向后扫描即可
        校验索引文件，只校验是否是写入了完整的16B，错误就截断

        整个链路如下：
            发生读取时，传入position和limit，由于采取惰性写入会在读取前才写入，此时校验文件进行截断，随后同一进行写入再读取
    
    ui界面设计：
        暂时不增加登录等设置，只增设置主题和语言（采用i18n，固定字段进行切换，而聊天名称等属于用户数据不自动翻译）
    
    RAG模块：
        采用agentic-RAG，以tool的形式对LLM提供
        上传与查重
            上传模块逐块写入 uploads/ 并计算 SHA-256，单文件上限为 1 MiB。
            接收完毕后 Runtime 取得 Session Owner 并按本会话的哈希查重，重复文件直接复用。
            新文档从创建临时索引文件到清理完毕一直持有同一份 Semaphore 许可。

        流式索引构建
            Parser 按 UTF-8 增量解码，跳过开头的 BOM，每次最多读取 8192 个字符。
            Chunker 保留原始换行，按 LF 统计行号。当前窗口和前瞻窗口各 2000 个字符。
            后一窗口全为空白时，尽量把当前窗口末尾的非空白字符留给下一块。
            Indexer 通过 blocking() 拉取一批原文，最多 32 块且 UTF-8 总长度不超过 64 KiB。
            采用临时文件格式为12字节 Header + UTF-8 Source + UTF-8 Content + 原始 float32 BLOB
             （但是在100mb及以上时在解码阶段很慢，暂时没有测试）
        正式发布与清理
            全部批次成功后执行 flush 和 seek(0)，再原子移动原件并同步目录。正式写事务从此后开始。
            executemany 顺序消费生成器，逐条校验编号、长度及记录总数，导入时生成 chunk_id。
            文档和所有分块在一次事务中提交。中途失败会回滚，提交结果无法确认时保留原件。
            ExitStack 等待同步工作结束后关闭生成器和暂存文件。临时索引不执行 fsync，不支持崩溃恢复。
            TemporaryFile 的磁盘形态和异常退出清理取决于操作系统与文件系统，崩溃可能留下上传原件或孤立的正式文件。

        检索
            search_documents 在当前会话内检索原文向量，为 Top-K 分块动态提取摘要。
            LLM 按需调用 read_document_chunks 读取原文，沿用普通工具结果的处理流程。
            

    项目围绕五条主线：
        上下文构建，记忆提取，信息检索，任务取消，故障恢复

        上下文构建：
                  通过重放event-log以及替换摘要，获取完整上下文，之后将新对话加入
                  随后将全局记忆注入，当超过限制时，只截取开头和结尾 ，并不强制要求检索记忆
                  采用Agentic检索，将记忆检索作为工具提供给LLM，LLM决定是否检索
                  只在最终回答让LLM返回调用记忆id并更新usage
        记忆提取：（参考codex的memory-pipiline）
                  采用后台异步调用，因为是web服务，考虑异步不会重启
                  因此暂定每120s进行一次phase1，空闲时间改为30min
                 phase1：
                    筛选触发条件：
                        活动时间必须在10天内，，只提取使用次数最多的2个session，额度在25%
                 由sqlite存储

                 phase2：
                    从局部记忆中进行筛选
                        条件：
                         phare2:提取256条局部，必须在30天内活跃，每次全局的提取间隔6小时，数据库只能重试3次
                    随后分别创建256个md文件存放局部记忆，提供git得到增删改，将其和旧全局记忆给LLM来决定是否更新

                工程调整：
                   1、由于是异步执行，phase1可能存在领取任务的claim-seq小于实际的seq，增加selected-seq；还是从尾部开始扫描，但是记录成功的seq，删除claim-seq，如果失败，通过input-seq复用claim-seq失败处理
                    2、phase2在新旧记忆交接时，session读取哪个记忆，以及git失败后的处理，对记忆更改加锁
                       在git失败后恢复旧记忆
                    3、全局记忆最终一致性，对于删除的session/不计入全局记忆的sesssion，在下一轮提取中解决

        信息检索：
            采用Agentic检索，将检索作为工具提供给LLM，LLM决定是否检索
            RAG 和 memory 都采用两阶段检索。文档按向量相似度召回，记忆按关键词检索，LLM 根据摘要决定是否读取原文。

        任务取消/恢复：

        故障恢复：
        
        
        
        

1.1、session
Chat Completions API,会话对于llm是不存在的，它只是单纯根据上下文进行推理，session是在agent中

API 类型	会话状态管理
Chat Completions	通常由调用方传入完整消息历史
Responses API	支持通过 previous_response_id 延续响应上下文
Conversations API	支持服务端管理持久化对话状态

实现会话管理，在sqlite中建立sessions表，字段如下：
session-id，event-log-path，name，
is-archives，usage，created_at

然后通过session-manager管理sessions函数如下
open：
切换session，每一次切换都增加使用次数；

get-sessions：
呈现现有的session，但是会限制显示的数量，由使用次数来来筛选，
同时会将这些session进行缓存，采用dic的形式，{session-id，event-long地址}；

archived/delete：
归档则在表中表明为1，不再显示，删除则直接删除event-log，session表和store1-outputs
全局记忆不必删除，在下一次筛选时自动淘汰

archived：
更改is-archived

create：
创建session，并sessions，store1-outputs的表项

1.2 history
  
采用事件日志，将用户输入，llm输出，每个工具调用作为一次seq，
给LLM的message数据结构如下：
rule：user
context：

rule：assistant
context：
call-tools：

rule：tool
tool_call_id：
context：

写入event_log要额外加入seq，turn，step，seq是promote不变，
对于LLM的回答还要增加元数据（也就是回答自带了元数据字段）等
其中turn代表一次问答，并且要记录tuen-start/end
如下:
{"seq":0,"type":"message","turn":0,"message":{"role":"system","content":"你是导游。"}}
{"seq":1,"type":"turn/start","turn":1}
{"seq":2,"type":"message","turn":1,"message":{"role":"user","content":"你好"}}
{"seq":3,"type":"step/start","turn":1,"step":1}
{"seq":4,"type":"message","turn":1,"step":1,"message":{"role":"assistant","content":"你好！"},"usage":{"prompt_tokens":20,"completion_tokens":4,"total_tokens":24}}
{"seq":5,"type":"step/end","turn":1,"step":1}
{"seq":6,"type":"turn/end","turn":1,"reason":"completed"}

加载session是会从头到尾提取所有seq中的message并组织，遇到摘要就进行替换

在加载时会预计通过turn-start/end的对应进行判断是否中断了，
如果是，进行恢复则可以通过turn-end来进行恢复，也就是进行一轮问答

1.3上下文窗口，compress
   
   当history超过comoress要进行压缩，因此要将摘要也追加到history，考虑重启后如何恢复上下文。
   
   history的变化
   由于要将记录量化做到区分不同记录，增加seq和turn，每一次完整的对话称为turn
   1、可以将摘要单独保存，每次都读取文件然后，然后就可以获取摘要之后哪些seq并没有comress，再进行随机读取
   2、则是将compress也作为history记录，然后顺序读取整个history，每到comress就替换相应的seq
   但是1存储多个不同文件持久化一致的问题，维护困难，暂时采用2

compact：

   comress在history中同样采用追加，但在message中采用replace，将压缩的seq进行替换，
   compress时为了保证tool call和tool resultt联系应该要一起compress

采用正向扫描构建缓存+反向定位
正向：
构建缓存：interface BalanceCache {
    generation: number;缓存是否有效

    cutBalanced: readonly boolean[];n个surface有n+1个node

    indexBySeq: Map<SessionSeq, number>;反向定位通过seq获取在surface的位置从而判断是否安全

    inProgressToolCalls: number;tool-result不一定全部返回，此时将pendig记住配合eventDelta()增量更新位置
}

反向：
通过不断估计token，达到限制k之后，通过seq得到node的位置，再由cutBalanced判断是否安全
这里构建2个函数，判断node前后是否安全，也就是分别查看【node】和【node+1】就可以是实现前后的概念

摘要：
压缩后的摘要也追加到history，参与seq计算，并且要附带说明这是哪些seq压缩而成；
在message中采用replace，将摘要和被压缩的seq替换，保证信息顺序不变；重启时，
message通过读取文件组织seq而来，当遇到压缩的seq，也效仿之前的进行替换，也就是顺序读取，
并不断替换，最终得到完整的mwssage；最后在tool中注册压缩工具，当用户要求压缩时，
llm通过tool-call进行

token估算：
采用UTF8，4字节估算，
T=min（WR，W-o-b）取下
k=（w-o）r取下
W：当前模型的 Context Window。
r：压缩触发比例，沿用 DSH 的策略。
O：输出预留，设置为当前模型支持的最大输出 Token。
B：安全预留，同样设置为当前模型支持的最大输出 Token。



1.4、记忆模块

    设定为局部记忆和全局记忆，局部即是session的提炼，开始、过程和结果，全局记忆是用户画像，即
用户偏好，项目经历，以及各种约束

存储结构：
    event-log
    局部记忆-sqlite(通过数据库管理元数据，记录使用次数等，也方便提权来压缩全局)
    （增加变量标记是否参与全局提取）
    全局记忆-md
    store_database（提供数据库的初始化和连接，以及对外接口）

触发条件：
    参考codex的方案，采取parse1.2的方式
    项目删去必须开启新对话的要求，当重新启动后，从sqlite中筛选符合条件的局部记忆
    条件：
    phare1：活动时间必须在10天内，必须空闲n小时，只提取使用次数最多的2个session，额度在25%
    phare2:提取256条局部，必须在30天内活跃，每次全局的提取间隔6小时，数据库只能重试3次

phase1：
      会从event-log中筛选seq，从文件末尾反向扫描，筛选按事件类型先分优先级，
      事件优先级如下（从高到底）：
         User Message、Assistant Message  ，tool-call/tool-result
         （原始 Event 中如果一个 Assistant Message 同时包含文本和多个 Tool Calls，
         可以将它拆成多个 MemoryItem，但共享同一个来源 seq ）
      读取大小限制如下：
         max_rollout_bytes	8 MiB	本次从 Session 中保留的有效历史总预算
         max_record_bytes	1 MiB	单条原始 Event 的大小上限
         tool_output_tokens	2,000	单条 Tool Result 的近似截断目标
         max_row_bytes	10,000	单条序列化记录的大小上限
      也就是读取8MB的数据并区分优先级，将其转化为统一MemoryItem，在读取时只记录原始数据，
      再根据优先级选择数据，再进行格式化并估计token，采用4字节近似法（格式化的格式参照正常输入到LLM的message格式，
      但是role变为 User Message、Assistant Message  ，tool-call/tool-result）
      同优先级按seq选择（这里工具调用和结果仍按 call_id 成组选取，
      所以较新的结果可能带入较旧的调用），最后将所有seq按顺序排列，总大小要在上下文限制内
      对上下文也有限制;
       B=w乘以input_budget_ratio`取下
        input_budget_ratio=0.7
      llm生成的结构将sqlite中的旧文件覆盖，即update

      sqlite的2张表存储在schema.sql下：
      stage1-outputs存储局部记忆，筛选时通过last-completed-seq来充当10d的限制
      通过在追加seq的循坏中记录last-completed-seq，当一轮turn结束时进行追加sqlite
      因此只有在turn中途奔溃时会不完整，此时的turn对于记忆没有帮助
      （或许可以通过记忆恢复来解决）
      每个turn之间相隔时差可能会很大，但是未完成的turn没有意义，因此代替phase1的活跃事件限制来筛选session

      完善了session-maneger和追加last_completed_seq，接下来完善phase1.py

       memory_jobs 记录两个阶段的领取凭证、版本及重试额度。每个数据目录由一个 Runtime 串行执行记忆任务，每轮开始时将遗留的 running 记录标记为 Interrupted。
 
  phase2：
   llm提取记忆时，会返回被引用得session，在增加stage1_outputs得usage
   通过usage提取256条局部，必须在30天内活跃，每次全局的提取间隔6小时，数据库只能重试3次
  采用这个框架，通过git得出增删改，然后将哪些文件增删改，以及原本的memory通过llm
  进行整合，由llm根据文件增删改的变化，判断是否要更改记忆，随后通过tool来进行改变

├── rollout_summaries/
│   ├── session_001.md
│   ├── session_002.md
│   ├── ...
│   └── session_256.md
├── memory_summary.md
├── phase2_workspace_diff.md
└── .git/

接下来加入，在llm提取记忆时返回引用得seeeion-id，并在sqlite中更新
llm如何提取记忆


Agent 运行中
    │
    ├── Session A：持续追加 Event Log
    ├── Session B：持续追加 Event Log
    └── Compaction：按 Token 阈值执行
    │
    ▼
Agent 进程结束
    │
    ▼
Agent 重新启动
    │
    ├── 恢复 Session / History / Surface
    │
    └── 启动 Memory Pipeline
           │
           ▼
       查询待提取历史
           │
           ▼
       Phase 1：Local Extraction
           │
           ▼
       提交 Local Memory
           │
           ▼
       Phase 2：Global Consolidation
           │
           ▼
       更新 Global Memory

1.5记忆检索（参考codex）
   
   不采取强制RAG，而是采用agentic检索，在构建上下文时只会将由sesssion中的message和全局记忆
进行注入，由LLM根据内容来决定是否检索记忆（这里需要由peompt来给LLM提示）
   检索记忆采用tool，由记忆模块进行注册serach和read-tool（由于是tool-call会进入message
和event-log），serach会进行关键词检索返回局部摘要，由LLM决定是否read全文；
    any	匹配任意关键词
    all_on_same_line	同一行包含全部关键词
    all_within_lines	相邻多行包含全部关键词

LLM只在回答最终答案时，会根据具体使用了记忆，返回具体的session-id，在一轮
turn中多次调用统一记忆，只再增加一次uasge，会进行去重在对sqlite中的usage进行更新
（全局记忆生成也有token约束，不能无限大，在注入全局记忆时也采用限制，不过会保留开头和结尾，
  并且只计算摘要的token数，检索函数参考codex）

1.6路由模块
   通过在env中配置data目录，让其读取整个然后通过函数返回对应的其他data目录
当在不同目录启动程序时，不会出现错误


二、响应解析和报文
 llm返回后追加记录和工作记忆再解析，一次对话存储，user-question，llm-response，tool-message，answer
 llm的返回主流是Chat Completions 风格，这里的id和tool-call-id都是llm生成对于不同的tool
 因为一次可能调用几个相同的tool
 {
    "id": "chatcmpl-123",
    "object": "chat.completion",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": "call_001",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"北京\"}"
                        }
                    }
                ]
            }
        }
    ]
}

tool-call和message设计为：
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:（前三个与llm返回的一致，id区分不同session    metadata记录时间戳等，）
    role: str
    content: Any = None

    tool_calls: list[ToolCall] = field(
        default_factory=list
    )
    
    tool_call_id: str | None = None

    metadata: dict[str, Any] = field(
        default_factory=dict
    )

