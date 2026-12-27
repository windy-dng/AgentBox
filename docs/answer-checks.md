# 从销售表看 AgentBox 如何核对答案

[原始 CSV](../examples/sales.csv) 只有四行。East 两笔为 20 和 32，West 两笔为 18 和 25。按地区求和得到 52 和 43，相差 9。用这个小样本，可以明确定位错误发生在运算还是回答阶段。

|Python 打印的差额|模型提交的差额|原表复算|程序处理|
|---:|---:|---:|---|
|9|9|9|如开启独立复算，返回 `group_sum_matched`。|
|9|10|9|触发 `evidence_mismatch`。模型可以按已有输出重新回答，不必再次执行相同代码。|
|10|10|9|字段照录无误。只有开启分组复算才能发现 `group_sum_mismatch`，需要重新计算。|
|未打印完整字段|9|未知|默认可标记 `format_checked_only`。开启强制核对时，需要重新打印全部字段。|

表格说明程序会走到哪一条分支。[初版失败](sales-replay.md)与[新版回放](sales-replay-v131.md)分别记录三个场景各走了几轮、哪一步触发了纠正。输出一致不能证明计算方法、筛选范围或问题理解正确。详见[两次诊断的结果](repair-notes.md)。

## 运行演示

前两条命令用 Python 标准库核对已保存的回放。第三条在项目环境中检查示例文件，最后一条使用本机已有的 Qwen、Ollama 和 Docker 重新推理。运行条件见[本机说明](run.md)。

```powershell
python examples/replay_sales.py
python examples/replay_sales.py --retest
python scripts/sales_diagnostics.py
python scripts/sales_diagnostics.py --run-local
```

[演示程序](../scripts/sales_diagnostics.py)只接受仓库原样的四行表。每个场景单独创建沙箱。程序把每轮动作来源、状态、检查点计数和终态记录到 `results/evidence/sales-*.json`。

- `normal` 的动作全部来自真实本机模型。
- `copy_error` 的前两个动作由脚本提供。第一轮在真实沙箱计算，第二轮故意把 9 写成 10。后续由本机模型处理。
- `calculation_error` 的前两个动作也由脚本提供。代码故意把差额多加 1，第二轮原样回答 10。后续模型必须重新提交能输出完整正确字段的代码。

`injected` 和 `model_calls` 分开统计。注入回复没有真实 token 用量，不能把预算计数 `charged` 当成模型消耗。诊断只度量这三个样例，不计入 DABench。模型可能纠正失败，遇到失败时脚本保留记录并以非零状态退出。

## 为自己的任务选择核对等级

### 保留自由回答

未设置 `format` 时，返回自然语言和 `unverified`。先检查 `status`，失败任务也使用这个标记。用户仍需核对原始数据和统计方法。

### 核对指定字段

传入包含 `@字段[要求]` 的格式。常规模式会比较可用的完整执行输出，缺少可比输出时允许降为 `format_checked_only`。若交付要求每个字段都有执行依据，设置 `require_evidence=true`。同一套逻辑适用于 CSV、XLSX 及两种模型动作协议。

1. 仅采纳最近一次模型分析代码的原始标准输出。文件预览、异常、超时、重启、被截断的输出、超过 64 KiB 的标准输出，以及未解决的规则检查问题都不能提供有效依据。
2. 一次执行必须打印全套字段，不能拼接不同轮次的值。字段不得重复或缺失，标准输出中不能混入解释性日志。若后续执行失败，早先的依据失效。
3. 两端按字段名解析，忽略字段顺序和字段值首尾空白，值按原始字符串比较。保留大小写、前导零和精度，`9`、`9.0`、`09` 会被区分。要求特定精度时在 Python 中先完成格式化。DABench 的官方数值容差仅用于离线评分。
4. 对字段映射生成规范化 JSON 摘要。保存到轨迹的是摘要，提供给模型的执行反馈可以截短。摘要用于比对，无法证明该段代码确实按题意计算。
5. 缺少强制依据或字段不一致时，允许一次额外纠正，仍受总轮数、预算、重复动作限制。若发生过不一致，不能通过打印无关内容退回普通格式检查。纠正再次失败时，返回失败和具体错误，不交付冲突的答案。

### 独立复算前两名

在任务里增加 `group_sum_check`，指定分组列和整数值列。程序自动要求执行依据。若未提供 `format`，自动生成四个字段，分别是与分组列同名的第一名名称、`first`、`second` 和 `gap`。规则要求**使用全部记录按分组列原值精确分组，求和并降序排列**，不做日期过滤、去重、归一化或币种转换。

下面的请求体可通过 `POST /v1/tasks` 提交。需提前在相同租户下上传文件。

```json
{
  "kind": "agent_run",
  "payload": {
    "question": "按 region 汇总全部 amount，给出第一名地区、前两名总额和差额。",
    "files": ["sales.csv"],
    "group_sum_check": {"group_by": "region", "value": "amount"}
  }
}
```

[独立复算器](../src/agentbox/agent/group_sums.py)从原始上传字节按行读取数据，用 Python 标准库 `csv` 与整数求和。它不调用模型，不读取模型修改后的文件或变量。参考结果不会放进模型消息。客户端只指定列名，不能传入可执行表达式或期待值。

|输入约定|不能支持时的处理|
|---|---|
|单份 UTF-8 CSV，可带 BOM，英文逗号分隔，最多 4 MiB、512 列、20 万条数据、1 万组|超过字节数、行数或组数时返回 `GROUP_CHECK_LIMIT`。表头异常等返回 `INVALID_GROUP_INPUT`。|
|列名唯一，分组列名不能是 `first`、`second`、`gap`，也不能与求和列相同|配置不合要求时在参数层拒绝。|
|组名非空、长度不超过 256，无两端空白、换行或方括号。数值列为最多 18 位的十进制整数，可带正负号|不猜测空值、百分数、小数或千分位的含义。|
|至少两个分组且第一名唯一|并列第一时返回 `INVALID_GROUP_INPUT`。并列第二只使用第二名总额。|

v1.4 默认在取列时忽略表头两端空白，指定的每个列名都必须唯一匹配。`column_matching=false` 可恢复精确匹配。组名按原始值处理，未做空白归并。

该规则只验证指定的整数分组任务。若问题带有“只看二月”等其他条件，请勿开启此规则。XLSX 可用强制字段核对，但不支持上述独立复算。

## 按执行顺序读源码

下表对应 v1.4 的 [codeact.py](../src/agentbox/agent/codeact.py)。若要复查下面销售表示例的历史轨迹，请使用 v1.3.1 快照 `bd2f946`。

|位置|输入和状态变化|
|---|---|
|[49–73 行](../src/agentbox/agent/codeact.py#L49)|`State` 分别保存已执行代码、重放摘要、核对机会、待检查的列、别名和待处理的拦截状态。|
|[166–199 行](../src/agentbox/agent/codeact.py#L166)|检查开关和原始文件。分组复算的参考摘要只留在编排程序中。|
|[378–418 行](../src/agentbox/agent/codeact.py#L378)|预览时安装取列函数，组装模型消息并保存检查点。预览不能当作最终答案的依据。|
|[424–439 行](../src/agentbox/agent/codeact.py#L424)|模型返回后更新用量、轮数和轨迹，解析代码或答案。|
|[537–564 行](../src/agentbox/agent/codeact.py#L537)|检查整段代码重复次数和同列重复换算。拦截时保留状态并反馈，不执行这段代码。|
|[268–319 行](../src/agentbox/agent/codeact.py#L268)|仅为实际执行的代码记录重放摘要。分析输出先提取字段依据，再生成展示给模型的反馈。可选的 `column_hints` 在此诊断部分取列错误。|
|[564–587 行](../src/agentbox/agent/codeact.py#L564)|按执行状态更新风险记录和别名，把反馈写入消息，保存检查点。|
|[470–535 行](../src/agentbox/agent/codeact.py#L470)|限制拦截后直接作答，依次核对格式、执行输出和配置的原表计算。需要修正时提示字段角色，不给出参考答案。|
|[212–263 行](../src/agentbox/agent/codeact.py#L212)|`finish` 返回核对标记、依据轮次、纠正和拦截次数。|

### 怎么读每一轮的 State

用[回放文件](sales-diagnostics-v131.json)的 `copy_error` 记录对照。第 0 步是预览。初始化之后 `messages` 含系统要求和用户问题两条消息，`steps=0`。执行过预览，所以 `codes`、`code_statuses`、`replay_digests` 已各有 1 条。预览没有模型动作，也没有用于回答的字段摘要。

1. 首个脚本动作返回 Python 代码。CodeAct 解析后把原回复记入 `messages`，代码在容器执行，反馈再作为一条用户消息追加。此时 `steps=1`，消息从 2 条变成 4 条。第一轮的 `trace` 记下完整字段的摘要。模型看到的是可截短的执行反馈。实际的 `df` 和 `totals` 变量一直留在该会话的 IPython 内核中，`var_summaries` 只保存摘要。
2. 第二个脚本动作提交差额 10。字段名称齐全，所以格式检查通过。与刚才输出的 9 不一致，`trace` 的本轮状态设为 `evidence_mismatch`。程序将错误回答和纠正提示都加入 `messages`，条数从 4 变成 6。`evidence_correction_used` 改为真，`correction_used` 仍为假。本轮没有执行新的代码，`codes` 仍有 2 段。
3. 下次正式请求把这 6 条消息发给 Qwen。若模型直接照录正确结果，程序用第一轮的摘要核对，再与原始 CSV 复算结果核对。若模型选择重新计算，就要使用最近一次执行的新摘要。最终 `State.final` 会注明采用哪一轮。两次脚本动作也计入步数，不能把 `steps` 直接当成本次演示的真实模型请求数。

每次调用只传 `messages` 和可选工具定义。模型不直接读取 `State`、Redis、原表参考值或预期答案。收到回复后，Python 先更新 `usage`、`usage_complete`、`charged`、`steps` 和 `trace`，再选择执行或交付。调用前的 `messages_before` 和调用后的 `checkpoints` 可以相互印证。回放仅存计数和状态，未收录原始消息或模型代码。

### 恢复、事件与监控

- [Worker](../src/agentbox/queue/worker.py) 重放时比较每步的状态、标准输出、表达式返回值、截断标记、异常类型和信息。摘要不同会触发 `REPLAY_DIVERGED`。重放不比对耗时、内核编号、图片二进制或整个内存。随机数、时间等非确定输出可能导致保守拒绝。
- `evidence_correction` 事件包含 `step` 和 `reason`。SSE 的 `answer` 和最终 `done` 均携带核对结果及来源步骤。通过 `Last-Event-ID` 从最后一次收到的事件继续读，仍可用任务查询接口核对终态。
- Worker 在 Redis 确认提交终态后记录 `agentbox_answer_checks_total{outcome,retried}`。重试标记只反映依据纠正。指标标签不含问题、列名、文件名或任务 ID。进程在 Redis 提交后、指标更新前退出时，计数可能少记，审计应使用任务终态。
