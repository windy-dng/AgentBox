# AgentBox

AgentBox 让本地大模型通过编写和执行 Python 分析 CSV 与 Excel 文件。模型在同一个 IPython 会话中查看表结构、运行代码、根据报错修正，再提交答案。适用于本机受控数据，避免向公网开放或执行陌生人提供的代码。

[列名匹配与重试检查](docs/flow-guards.md) · [验收记录](docs/progress.md) · [两次纠错实测](docs/repair-notes.md) · [逐轮回放](docs/sales-replay-v131.md) · [运行示例](docs/run.md) · [答案核对与纠正](docs/answer-checks.md) · [实现与隔离边界](docs/architecture.md) · [七组消融实验](docs/experiments.md) · [故障恢复与压测](docs/local_acceptance.md)

## 一个可核对的例子

给定 [sales.csv](examples/sales.csv)，提问「哪个地区的销售额合计最高？比第二名高多少？」

1. 文件预览给出列名、数据类型和前几行。模型可以先按 `region` 分组，计算 `amount` 总和。
2. 若生成的代码引用了不存在的列，下一轮能看到异常类型、栈信息和变量变化。常驻内核保留先前创建的变量，重复动作和总步数都有上限。
3. 原表中 East 合计 52，West 合计 43，差额 9。若 Python 打印 9 而模型写成 10，Agent 会要求纠正。若两者都写成 10，指定分组复算后，程序还会用原始 CSV 重新求和。

已有项目 Python 环境时，下面的命令只检查原始数据。加上 `--run-local` 才会调用本机 Qwen 并创建临时沙箱。详见[运行条件](docs/run.md)。

```powershell
python scripts/analyze_qwen.py --directory examples --files sales.csv --question "按 region 汇总 amount，给出第一名地区、前两名总额与差额" --check-group-sums region amount
```

|结果标记|实际核对范围|
|---|---|
|`group_sum_matched`|最终字段与执行输出一致，且与原始 CSV 的独立分组复算一致。|
|`execution_matched`|最终字段与最近一次分析代码的完整输出一致。统计方法仍需核对。|
|`format_checked_only`|只有格式依据。可用 `--require-evidence` 禁止按此等级交付。|
|`unverified`|开放式回答未作字段核对，或任务失败。先检查 `status`。|

## v1.4 如何避免重复换算

当 CSV 或 Excel 里的列名带有首尾空白，模型可以用 `column_keys` 找到唯一的原始标签。重名时会报告歧义。若一段代码先把金额乘以 100 再报错，内核里可能已是换算后的金额。模型再次提出相同换算时，CodeAct 会先检查语法，发现冲突会发出 `retry_blocked` 事件并要求修正。这两项功能默认开启。

在加了尾部空格的销售表上，本地 Qwen 最后一轮复测的正常分析和故障恢复都通过原表复算。恢复场景的前两步由脚本指定，模型只负责后续处理。前两版各有一次恢复失败。[四版记录与适用范围](docs/flow-guards.md)列出了具体结果。检查只覆盖部分代码形式，无法回滚内核或保证统计方法正确。

## v1.3.1 故障复测

在销售表中人为注入一次计算错误，让代码和回答都给出差额 10。第一次实验中，模型重算后仍未通过独立复算，系统拒绝交付。修改后，纠正提示会指出未通过的字段并说明差额公式。相同样例中，模型重新执行，再次作答时通过复算。两次均未把参考数值传给模型。

用 Python 标准库即可回看[初版失败](docs/sales-replay.md)、[复测通过](docs/sales-replay-v131.md)和[50 道调试题的同题对照](docs/evidence-study.md)。以下命令无需 Docker、模型或网络。

```bash
python examples/replay_sales.py
python examples/replay_sales.py --retest
python examples/compare_evidence.py
```

运行 `python scripts/sales_diagnostics.py` 可查看正常回答、抄错数字、算错数字三种演示的执行计划。故障场景混合了指定动作和真实推理，与基准评测分开统计。另有可选的 `--column-hints` 用于排查列名两端的空白。详见[实测与局限](docs/repair-notes.md)。

在真实失败题上，看到提示并不保证恢复。[第 590 号题的独立复测](docs/column-case.md)中，两组均因重复动作停止。两组请求的 9 个列名里，原样匹配能找到 7 个，只清理表头后能找到 6 个。离线检查时同时清理表头和查询键、拒绝重名，可定位全部 9 个键。该检查没有改变模型答案或基准成绩。运行 `python examples/recheck_columns.py --show` 可离线查看表格。

后续将[唯一取列函数](examples/column_keys.py)加载到新会话，9 个请求列的实际数据和顺序均通过了按位置复核。另一会话中，模型四轮后给出匹配标签的答案。但失败重试重复换算了时间列，训练集的 76 个不同时间点变为 1 个。原表目标值恰好是常量，两种做法得到相同预测。详见[逐轮回放](docs/column-keys.md)和[固定条件对照](docs/column-keys-guide.md)。这组历史记录来自 v1.3.1 的独立示例。运行 `python examples/verify_column_keys.py --show` 即可离线复盘。

## v1.3 回答核对实验

以下按提交 `39d85c9` 的测量版本统计。后续 v1.3.1 和 v1.4 的针对性复测单独记录，未计入下表。

|50 道调试题各跑一次|整题匹配公开标签|交付且字段与执行一致|只通过格式校验|失败|平均 token / 题|
|---|---:|---:|---:|---:|---:|
|默认核对|36/50|41|4|5|4,338.6|
|强制核对|34/50|41|0|9|4,927.8|

强制核对消除了仅验格式的交付，同时有更多任务未能交付。强制组已通过执行核对的 41 题里，仍有 7 题未匹配标签。尤其要检查选择的行列、指标定义与统计方法。两组提示词也有差异，各只运行一次。项目保留默认核对，调用方可为必须提供依据的任务选择强制模式。

## v1.2 模型实验

本机 Qwen2.5-Coder 7B 在 DABench 公开开发集的 207 道内部留出题上完成 7 组同题实验。下表只适用于历史版本 v1.2。整题匹配要求全部子项匹配公开标签，失败计入分母。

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
|异步任务|[Worker](src/agentbox/queue/worker.py) 通过租约和检查点处理接管。若上次执行未确认，在新会话中重放已提交步骤，核对状态与可见输出摘要。SSE 支持按事件 ID 续读。|
|应用集成|提供 [Python SDK](src/agentbox/sdk)、[FastAPI](src/agentbox/api) 和 [MCP 工具](src/agentbox/mcp_server)，支持会话管理、上传、执行和下载。|

## 本机系统验收

- **故障恢复**。三轮实测中，9 个中断任务均完成接管，每个任务仅提交一次终态。72 次重复请求产生 9 个任务，旧 Worker 的 27 次过期写入均被拒绝。
- **容量**。双 Worker、容量 4 的短时突发测试共提交 45 个任务，33 个完成，12 个触发 HTTP 429。并发 1、2、4 三档全部成功，拒绝均出现在并发 8。
- **MCP**。官方 Python 客户端经 stdio 发现 5 个工具，验证跨调用变量保留、文件往返和关闭后拒绝访问。

系统验收使用固定模型动作和真实 Python 执行，未测生产推理吞吐或正式鉴权。Redis 采用至少一次投递，未提交代码可能重复执行。Runtime 拥有 Docker 管理权限，分析容器与宿主共享内核。详见[本轮复测](docs/local_acceptance.md)、[历史预热与延迟](docs/system-tests.md)、[设计取舍](docs/design_decisions.md)和[本次更新记录](docs/progress.md)。
