# AgentBox

AgentBox 让本地大模型通过编写和执行 Python 分析 CSV 与 Excel 文件。模型在同一个 IPython 会话中查看表结构、运行代码、根据报错修正，再提交答案。适用于本机受控数据，避免向公网开放或执行陌生人提供的代码。

[运行示例](docs/run.md) · [实现与隔离边界](docs/architecture.md) · [七组消融实验](docs/experiments.md) · [故障恢复与压测](docs/system-tests.md)

## 一个可核对的例子

给定 [sales.csv](examples/sales.csv)，提问「哪个地区的销售额合计最高？比第二名高多少？」

1. 文件预览给出列名、数据类型和前几行。模型可以先按 `region` 分组，计算 `amount` 总和。
2. 若生成的代码引用了不存在的列，下一轮能看到异常类型、栈信息和变量变化。常驻内核保留先前创建的变量，重复动作和总步数都有上限。
3. 本例的验算结果为 East 合计 52，West 合计 43，差额 9。运行示例时可用这三个数检查答案。

## 模型实验

本机 Qwen2.5-Coder 7B 在 DABench 公开开发集的 207 道内部留出题上完成 7 组同题实验。整题匹配要求全部子项匹配公开标签，失败计入分母。

|设置|整题匹配|平均 token / 题|平均秒 / 题|
|---|---:|---:|---:|
|结构化 CodeAct|136/207（65.7%）|4,522|20.78|
|单次代码生成|128/207（61.8%）|1,132|12.33|
|隐藏错误详情|122/207（58.9%）|3,542|21.28|
|同一动作最多 10 次|136/207（65.7%）|6,270|32.81|

多轮交互比单次生成净多匹配 8 道题，消耗约 4 倍 token。将重复动作上限从 10 次收紧到 2 次，两组总得分相同，平均 token 减少 27.9%，有两道题的匹配结果发生互换。每组只跑了一次，按表重抽样的主比较区间包含零。见[完整实验与限制](docs/experiments.md)。

在仓库根目录运行以下命令即可复算得分和 token，无需模型、数据集或 Docker。

```bash
python examples/summarize.py
```

## 组件和执行路径

```mermaid
flowchart LR
    Client[SDK] --> API[FastAPI / SSE]
    MCP[MCP stdio] --> API
    API --> Queue[Redis Streams]
    Queue --> W[Worker]
    W <--> M[Local LLM]
    W --> R[Runtime]
    API --> R
    R --> Box[Docker sandbox]
    Box --> K[IPython kernel]
```

|环节|关键实现|
|---|---|
|理解与执行|[CodeAct](src/agentbox/agent/codeact.py) 管理每步动作、修复预算和终止条件，[上下文策略](src/agentbox/agent/context.py) 控制模型看到的执行反馈。|
|有状态沙箱|[Runtime](src/agentbox/runtime) 分配独立会话容器，限制网络、CPU、内存、进程及临时工作区。内核重启后通过代次识别状态变化。|
|异步任务|[Worker](src/agentbox/queue/worker.py) 通过租约和检查点处理接管。未确认的执行在新会话重放已提交步骤。SSE 支持按事件 ID 续读。|
|应用集成|提供 [Python SDK](src/agentbox/sdk)、[FastAPI](src/agentbox/api) 和 [MCP 工具](src/agentbox/mcp_server)，支持会话管理、上传、执行和下载。|

## 本机系统验收

- **故障恢复**。三轮实测中，9 个中断任务均完成接管，每个任务仅提交一次终态。72 次重复请求产生 9 个任务，旧 Worker 的 27 次过期写入均被拒绝。
- **预热与容量**。冷启动和预热池命中的建会话 P50 分别为 1,764.9 ms 和 21.7 ms，每组 6 次。双 Worker、容量 4 的突发测试共提交 45 个任务，33 个完成，12 个触发 HTTP 429。
- **MCP**。官方 Python 客户端经 stdio 发现 5 个工具，验证跨调用变量保留、文件往返和关闭后拒绝访问。

系统验收使用固定模型动作和真实 Python 执行，未测生产推理吞吐或正式鉴权。Redis 采用至少一次投递，未提交代码可能重复执行。Runtime 拥有 Docker 管理权限，分析容器与宿主共享内核。详见[设计取舍](docs/design_decisions.md)和[验收环境](docs/system-tests.md)。
