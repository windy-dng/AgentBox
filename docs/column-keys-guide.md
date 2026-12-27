# 从一次取列失败追到重复换算

[四轮实测回放](column-keys.md) · [最初失败记录](column-case.md) · [取列函数](../examples/column_keys.py) · [对照计数](column-keys-control.json)

## 同一个整数，两种计算过程

新会话中的 Qwen 用 `column_keys` 取列，第三轮完成线性回归，第四轮提交的整数与执行输出和公开标签都一致。复查发现第二轮执行到一半报错时，整列日期已经换算为秒。第三轮再次换算，把不同时间点压缩为同一个值。保留状态的内核不会自动撤销失败前的修改。

在另一个断网会话中运行[固定的对照代码](../examples/retry_scale.py)，不执行历史模型代码。两组均从原表出发，使用与第三轮相同的六个特征、目标、随机种子和预测输入，仅改变训练时间列的换算次数。

|检查项|换算一次|重复换算|
|---|---:|---:|
|全表不同时间点|96|1|
|训练样本数|76|76|
|训练集中不同时间点|76|1|
|全表目标列不同取值数|1|1|

重复换算组复现了原模型提交的整数。两组浮点预测值之差为 0。独立读取原始 CSV 后确认，96 行目标值完全相同，包含截距的普通最小二乘模型在本例中能拟合常量。这个样例适合验证取列和检查失败后的变量状态，对模型能否学到预测规律没有区分力。

保留了模型将其他输入填为零的假设，未验证这一假设是否合理。划出的 20 行没有用于报告泛化表现。该题是事后挑选的失败案例，新增结果不计入历史 50 题或 207 题。

## v1.3.1 示例的调用方式

新任务直接使用 [v1.4 主流程](flow-guards.md)，无需调用 `prepare`。以下代码用于解释当时的实验。

在项目根目录启动已有 Python 环境。示例中的 `box` 是新建、已上传文件的同一个隔离会话，`agent` 是已有 CodeAct 实例。

```python
from examples.column_keys import prepare
from examples.retry_audit import repeated_updates

job = await prepare(box, payload)
result = await agent.run(box, job)
review = repeated_updates(result["trace"])
if review:
    print("请先核对失败轮次已修改的变量", review)
```

- `prepare` 仅加载固定函数并补充使用说明，不改传入的任务。用 `df[column_keys(df, "amount")]` 取一列，或用 `df[column_keys(df, ["region", "amount"])]` 取多列。函数返回原始标签，保留请求顺序。只忽略两端空白，拒绝重名、缺列、空请求、重复选择和非字符串表头。它看到的是 pandas 解析后的列，文件读取时已被自动改名的重复列仍需另查原始表头。
- 示例仅适用于新建内核中的直接调用。安装步骤位于 CodeAct 检查点之外，当时的服务队列、恢复重放和默认命令没有自动启用它。`--column-hints` 仍然只提供文本提示。模型是否采用工具取决于生成的代码。
- `repeated_updates` 离线比较同一代内核中相邻的两步。若前一步出错或超时，后一步又对相同的字符串列执行相同的顶层数值运算，就给出轮次、行号和运算类型。它不执行代码，也不证明某一行在异常前被执行。别名、条件分支、函数内部修改和跨多步修改可能漏掉。结果只供复核。
- 处理时间列时，将解析后的值写到新列，重试从原始列重算。训练前检查单位、不同值数量和目标分布，预测输入复用同一套转换。发现目标为常量，应告知用户无法据此判断预测能力。

## 复核记录

任意副本都能离线回看前两次失败和后续四轮。以下两条命令只需 Python 标准库。

```powershell
python examples/recheck_columns.py --show
python examples/verify_column_keys.py --show
```

桌面工程保留了原始文件和三组私有记录。下面的命令检查原表、轨迹、计算数值和公开摘要，不调用模型。公开源码包只含脱敏汇总。

```powershell
python examples/recheck_columns.py --audit-local case-590-20261227T052051.625200Z
python examples/verify_column_keys.py --audit-local keys-20261227T090440.160122Z
python examples/retry_scale.py --audit-local scale-20261227T091245.861850Z
```

旧版取列实验仅在 v1.3.1 的源码快照 `bd2f946` 下重新推理。在满足[本机实验条件](run.md)的桌面工程运行 `python examples/verify_column_keys.py --run-local case-590-20261227T052051.625200Z`。该命令先验旧记录，再开两个新会话，第二个使用本机模型。列名请求必须是两条源轨迹中相同的字面量。新结果独立保存，可能与本文不同。运行 `python examples/retry_scale.py --run-local` 可单独复测本文固定的时间换算对照，使用一个新容器，不调用模型。
