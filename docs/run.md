# 运行 AgentBox

优先使用独占的本地 Linux Docker 引擎和受控样本。以下示例从仓库根目录执行。运行前先核对依赖和镜像，安装和构建步骤会访问外部软件源。模型与 Docker 的实验均需显式指定 `--run-local`。

## Python 环境

使用 Python 3.11 或更高版本。下面以 PowerShell、已激活的独立虚拟环境为例。

```powershell
python -m pip install -e ".[dev,mcp]"
python -m pytest -q -m "not docker and not redis and not security and not llm and not mcp and not external"
python examples/summarize.py
python examples/compare_evidence.py
python examples/replay_sales.py
python examples/replay_sales.py --retest
```

离线测试不需要模型和 Docker。若 Windows 临时路径过长，可在测试命令末尾添加 `--basetemp .tmp/pytest-new`，使用未占用的短目录，先确保父目录存在。pytest 会清空指定目录，请勿指向已有数据。项目可选的历史诊断脚本 `audit_holdout.py` 另用 SciPy 和 scikit-learn。历史归档与复核脚本依赖原始轨迹，仓库仅提供去除题文和模型输出的[得分摘要](scores.json)。

## 单次分析

准备 Docker Linux 引擎、`agentbox-sandbox:latest` 以及 PATH 中可用的 Ollama。脚本使用已有的本地 Ollama 身份和 `qwen2.5-coder:7b` 模型，检查默认模型目录后启动专用回环服务。缺少镜像时可查阅 [Dockerfile](../sandbox_image/Dockerfile)，确认允许下载再单独执行 `python scripts/build_image.py --allow-downloads`。

```powershell
docker image ls
python scripts/analyze_qwen.py --directory examples --files sales.csv --question "哪个地区的销售额合计最高？比第二名高多少？"
python scripts/analyze_qwen.py --directory examples --files sales.csv --question "哪个地区的销售额合计最高？比第二名高多少？" --run-local
```

第一条分析命令只检查输入。第二条在容器内运行模型生成的代码，可能产生多轮推理。仅处理授权文件。Excel 默认读取首个工作表。分析结果应对照原始数据核验。

### 指定核对条件

第一条在沙箱执行和最终答案之间比对完整字段。第二条还会从原始文件独立计算各组总额。第三条运行包含两种故障注入的演示。三条命令均可去掉 `--run-local` 做离线预检。

```powershell
python scripts/analyze_qwen.py --directory examples --files sales.csv --question "按地区汇总，第一名比第二名多多少？" --format "@gap[差额，整数]" --require-evidence --run-local
python scripts/analyze_qwen.py --directory examples --files sales.csv --question "按 region 汇总 amount，给出第一名地区、前两名总额与差额" --check-group-sums region amount --run-local
python scripts/sales_diagnostics.py --run-local
```

需要自行设置字段时，保留 `@字段[要求]`，每个字段名仅出现一次。详情见[输入限制、错误码与重试](answer-checks.md)。

### 默认的取列与重试检查

提交 CSV 或 XLSX 任务时，预览步骤会加载 `column_keys`，用于匹配仅首尾空白有差异的列名。执行出错后，CodeAct 会在下一次执行前检查是否重复修改同一列。可在分析命令中分别使用 `--no-column-matching` 和 `--no-retry-guard`，或在任务的 `payload` 中指定 `"column_matching": false` 和 `"retry_guard": false`。见[示例、事件和恢复说明](flow-guards.md)。

运行 `python scripts/guard_smoke.py` 查看本机试验计划。已满足运行条件时，添加 `--run-local`，在两个独立会话中测试正常分析和故障恢复。原始轨迹留在本机，不要提交到公开仓库。

### 可选的列名错误提示

给分析命令加上 `--column-hints`，或在任务的 `payload` 中传入布尔值 `"column_hints": true`。只在结构化上下文、错误反馈开启且变量摘要可用时，针对特定标量 `KeyError` 提供建议。列名提示不会改写输入文件。默认关闭。

```powershell
python scripts/analyze_qwen.py --directory examples --files sales.csv --question "各地区销售额合计是多少？" --column-hints --run-local
python scripts/column_diagnostics.py --run-local
```

第二条在内存副本上加入尾空格，再用同一个错误动作分别测试关闭和开启提示。读[实测对照与适用边界](repair-notes.md)。省略 `--run-local` 只查看计划。

## DABench 开发集

数据来自 [InfiAgent DA-Agent](https://github.com/InfiAgent/InfiAgent/tree/main/examples/DA-Agent)，未随仓库分发。第一条命令会从上游下载公开数据。数据版本可能变化，实验前记录清单。种子 20261213 按题号划分调试集与留出集。

```powershell
python scripts/download_dabench.py --url https://raw.githubusercontent.com/InfiAgent/InfiAgent/main/examples/DA-Agent/data
python scripts/run_dabench.py --stage pilot --run-local
python scripts/run_dabench.py --stage tune --run-local
python scripts/run_dabench.py --stage holdout --run-local
python scripts/check_batch.py
```

先检查小样本，再运行 50 题调试集和 207 题留出集。七组参数见 [local_ablation.yml](local_ablation.yml)。中断后使用相同阶段和参数，追加 `--resume 批次目录名`。请勿在源码、输入或评分配置变更后续写旧批次。每题输入、模型动作和执行轨迹可能包含敏感数据，保留在本机。

### 比较是否强制要求执行依据

```powershell
python scripts/run_dabench.py --stage evidence
python scripts/run_dabench.py --stage evidence --run-local
python examples/compare_evidence.py --batch 20261226T063558.071819Z
```

把最后一行的示例批次名替换为本机执行日志里的批次名。该阶段固定使用全部 50 道调试题，每题各跑默认和强制核对两种设置。强制模式要求标准输出含完整字段，额外提供一段提示。每组使用独立会话，不启用分组求和规则。导出脚本先核对轨迹、输入、参考标签和同题配置，再把匿名计数和 Markdown 表格写到该批次目录。旧版留出成绩不会被此流程覆盖。无原始记录时，省略 `--batch` 即可离线复算[已发布的同题实验](evidence-study.md)。

该批次使用 v1.3 代码（提交 `39d85c9`）。当前 v1.4 可以离线核查既有结果。使用现有代码重新推理时应新建批次，不能把不同源码的轨迹混合续跑。旧版未完成的 Worker 检查点会触发 `CHECKPOINT_INCOMPATIBLE`。

## 故障恢复、轻量压测与 MCP

需要本地已有 `redis:7-alpine`、`agentbox-sandbox:latest` 及 Docker 访问权限。仅在独占测试环境运行，使用回环临时端口和独立测试租户。下列脚本创建短期专用容器和进程，故障注入会终止本轮测试进程。每轮均检查清理状态。

```powershell
python scripts/verify_local.py --run-local
python scripts/accept_local.py recovery --run-local
python scripts/accept_local.py light --run-local
python scripts/accept_local.py mcp --run-local
python -m bench.report
```

查看 `results/bench/` 下同一版源码的结果。首次运行前可去掉 `--run-local` 预览计划。MCP 验收需要官方 Python SDK，测试租户仅用于联调。完整服务配置见 [.env.example](../.env.example) 和 [Compose](../docker-compose.yml)。应用密钥由操作者在本地提供，勿提交到仓库。未验收公网部署、持续饱和负载和敌对代码隔离。
