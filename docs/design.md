# 设计与使用参考

README 是项目首页；这里是完整的设计说明和命令参考，按一笔交易经过系统的顺序组织。评估方法与结论见 [evaluation.md](evaluation.md)。

## 目录

1. [模块地图](#1-模块地图)
2. [配置](#2-配置)
3. [数据集与防泄漏](#3-数据集与防泄漏)
4. [网关与快速路由](#4-网关与快速路由)
5. [灰区调查：单 Agent 与多 Agent](#5-灰区调查单-agent-与多-agent)
6. [融合、复核与决策](#6-融合复核与决策)
7. [可观测性：Langfuse、日志与审计](#7-可观测性langfuse日志与审计)
8. [审核工作台与 Docker](#8-审核工作台与-docker)
9. [命令速查](#9-命令速查)
10. [API 一览与错误语义](#10-api-一览与错误语义)
11. [早期阶段的接口（/v1、/v2）](#11-早期阶段的接口v1v2)
12. [测试](#12-测试)

## 1. 模块地图

| 模块 | 职责 |
|---|---|
| `data_builder.py` | 从 Sparkov CSV 构建 SQLite：抽样、去个人信息、合成设备层与欺诈模式、history / replay 切分 |
| `repositories.py` | 只读仓储（SQLite / JSON 夹具），按时间点查询历史交易 |
| `features.py` | 5 个按时间点计算的下钻特征：交易频率、试卡、地理与不可能旅行、设备关联、商户近期欺诈率 |
| `scorecard.py` | 15 个风险因子的评分卡，用 history 数据校准权重与路由阈值 |
| `router.py` | 毫秒级三分流：快速放行 / 快速拦截 / 灰区调查 |
| `gateway.py` | 网关：API Key、规范化、`transaction_id` 幂等 |
| `investigation.py` | 调查器：单 Agent（默认）与多 Agent（主管 + 4 个领域专家），证据账本与引用校验 |
| `fusion.py` | 确定性评分融合（`fusion-v3`）与四档决策 |
| `critic.py` | 独立复核：规则核对 + LLM 复核员，实质性检验 |
| `decision.py` | 决策工作流（LangGraph + checkpoint + interrupt），决策记录 / 反馈 / outbox |
| `evaluation.py` | 四至五种方案的成对离线评估 |
| `feedback.py` | 真实标签回填与按决策来源统计 |
| `tracing.py` | Langfuse 追踪（可选，带脱敏） |
| `workbench.py` | Streamlit 审核工作台 |
| `api.py` / `cli.py` | FastAPI 与 Typer 入口 |
| `case_search.py` | RAG 扩展口（只定义接口，不实现） |
| `agent.py` / `phase2_*.py` / `service.py` | 早期阶段：单 Agent 打分（/v1）与显式工作流（/v2） |

## 2. 配置

日常配置写在项目根目录的 `config.json`（已在 `.gitignore` 中，模板见 `config.example.json`），键名与 `config.py` 中 `Settings` 的字段同名。优先级：**环境变量 > `config.json` > `.env`**。环境变量只用于 Docker Compose 等部署场景，覆盖少数与主机相关的值。

```json
{
  "data_backend": "sqlite",
  "fraud_db_path": "data/fraud.db",
  "agent_mode": "live",
  "llm_provider": "deepseek",
  "deepseek_api_key": "your-key",
  "deepseek_base_url": "https://api.deepseek.com",
  "deepseek_model": "deepseek-flash",
  "deepseek_thinking": "disabled"
}
```

| 配置 | 默认值 | 说明 |
|---|---|---|
| `agent_mode` | `mock` | `mock`（确定性规则代替 LLM，免费）或 `live` |
| `llm_provider` | `openai` | `openai` 或 `deepseek`；不会自动切换供应商，也不会回退到 Mock |
| `deepseek_base_url` | 官方地址 | 使用第三方转发的 Key 时，改为服务商提供的 OpenAI 兼容地址 |
| `deepseek_thinking` | `disabled` | 思考模式下多轮工具调用需要回传 `reasoning_content`，LangChain 的 Chat Completions 客户端不会回传，因此默认关闭；开启后 `deepseek_reasoning_effort` 才生效 |
| `data_backend` | `json` | `json` 只有少量演示夹具，用于离线测试；真实规模数据用 `sqlite` |
| `investigator` | `single_agent` | 决策工作流使用的调查器，可改为 `multi_agent` |
| `critic_scope` | `decisive` | Critic 只复核关键发现；`all` 复核全部发现 |
| `critic_llm_enabled` | `true` | live 模式下是否启用 LLM 复核员 |
| `decision_allow_below` / `decision_otp_below` / `decision_decline_at` | 40 / 70 / 85 | 四档决策阈值 |
| `decision_min_confidence` | 0.75 | 自动拒绝要求的最低证据覆盖率 |
| `expert_max_tool_calls` / `investigation_max_rounds` | 3 / 2 | 每个专家的工具预算、多 Agent 最多轮数 |
| `expert_timeout_seconds` / `investigation_timeout_seconds` | 45 / 120 | 超时预算 |
| `gateway_api_keys` | `[]` | 非空时 `/v3` 需要 `X-API-Key` |
| `langfuse_public_key` / `langfuse_secret_key` / `langfuse_base_url` | 空 | 同时配置两个 key 才开启追踪 |
| `checkpoint_db_path` | `data/checkpoints/phase2.db` | checkpoint、决策记录、反馈、outbox、网关幂等记录 |

DeepSeek 的模型名、Base URL 和工具调用规范以[官方文档](https://api-docs.deepseek.com/)为准。

## 3. 数据集与防泄漏

真实规模的数据来自 [Sparkov 模拟信用卡交易数据集](https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions)（CC0，原始来源为 Kaggle `kartik2112/fraud-detection`）。这个镜像版被 Excel 截断过：共 1,048,575 行，卡号有精度损失。

```bash
mkdir -p data/raw/sparkov && cd data/raw/sparkov
curl -L -o sparkov.zip https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions/resolve/main/credit_card_fraud_transactions.zip
unzip sparkov.zip && cd -
uv run fraud-detection data build --source data/raw/sparkov/credit_card_fraud_transactions.csv
uv run fraud-detection data stats
```

国内网络可把下载地址中的 `huggingface.co` 换成 `hf-mirror.com`。`data build` 结束后会自动校准评分卡。

构建规则：

- 按种子抽样 300 名用户，以 `2019-10-01` 为界切分：`history` 用于建画像、算统计，`replay` 当作待调查的"新交易"。默认构建得到约 31.5 万笔交易，其中 replay 段约 12 万笔、欺诈 762 笔。
- 删除姓名、街道、职业等个人字段；用户以"姓名 + 生日 + 邮编"的哈希标识（这个镜像的卡号有撞号）。
- Sparkov 没有设备和 IP 国家，构建器用固定种子叠加一层合成数据：用户自有设备、欺诈团伙共享设备池、一次性新设备、境外 IP。Sparkov 的欺诈片段被标注为 `stolen_card`（卡被盗刷）或 `account_takeover`（账户被盗），部分盗号前会注入 `card_testing_probe`（小额试卡）。
- 同时注入看似可疑但合法的误报陷阱：`legit_new_device`（换新手机）、`legit_shared_device`（家庭共用设备）、`legit_travel`（出境旅行）。
- **防泄漏**：画像只用 history 中已确认合法的交易计算，防止欺诈交易污染基线；设备关联用户、商户欺诈率只用 history 计算；所有工具都只查询被调查交易发生之前的数据；欺诈标签按 7 天延迟才算"已确认"。
- 内置 7 个 `replay_*` 演示场景，覆盖每种欺诈模式和误报陷阱：`uv run fraud-detection scenarios`。

## 4. 网关与快速路由

**下钻特征**（`features.py`）：全部只看交易时间点之前的数据。这 5 项同时封装为 LangChain 工具供调查器调用。

| 特征 | 内容 |
|---|---|
| 交易频率 | 前 1 小时 / 24 小时 / 30 天的笔数、金额，以及相对日常的爆发倍数 |
| 试卡 | 前 60 分钟内的小额线上交易 |
| 地理 | 该国家是否出现过；与上一笔交易之间按国家中心距离除以时间间隔，超过 900 km/h 判为不可能旅行 |
| 设备关联 | 是否本人常用、被多少其他账户使用、关联多少其他账户的已确认欺诈 |
| 商户近期 | 近 30 天已确认的欺诈率，以及相对全网的倍数 |

**评分卡**（`scorecard.py`）：15 个"是 / 否"风险因子，每个因子的权重为 `clip(round(10 × ln(lift)), 0, 40)`，lift 是 history 中该因子出现时的欺诈率相对基准欺诈率的倍数；总分是命中因子的权重之和，上限 100。高风险商户类别也由数据挑选。

**硬规则**：设备关联其他账户的已确认欺诈、设备情报标记为受损、60 分钟内 ≥ 3 笔小额线上交易，命中任一条即直接拦截。

**阈值选择**：

1. 放行阈值先满足"快速放行的流量里漏掉的欺诈 ≤ 5%"；
2. 如果送去调查的流量超过 10% 的预算，就上调放行阈值，并记录实际漏放率；
3. 仅凭评分达不到 90% 的拦截精度，所以不做基于分数的自动拦截，只由硬规则拦截。

**replay 评估**（校准时没见过这段数据）：

| 通道 | 流量占比 | 欺诈占比 |
|---|---|---|
| 快速放行 | 91.1% | 漏掉 8.8% 的欺诈 |
| 硬规则拦截 | 0.3% | 拦下 45.6% 的欺诈，正常交易误拦为 0 |
| 灰区调查 | 8.6% | 包含 45.6% 的欺诈（灰区内欺诈率约 3.4%） |

**路由延迟**：本机批量评估 p50 1.5ms / p95 2.2ms；单进程预热后约 1.2ms；Docker（macOS 绑定挂载 SQLite）中约 6~14ms；首次调用冷启动会到几十至上百毫秒。

**网关**（`POST /v3/transactions`）：

- 以 `transaction_id` 做幂等：相同内容重试，返回已保存的结果并标记 `idempotent_replay: true`；相同 ID 不同内容返回 409。比较前先规范化金额与时间，`"120"` 与 `"120.00"` 视为相同。
- 网关不调用 LLM。灰区交易先同步登记决策记录，再在后台启动调查，因此客户端可以立刻开始轮询。

## 5. 灰区调查：单 Agent 与多 Agent

两种调查器共享同一套机制：

- **工具绑定到被调查的交易**：工具没有参数，模型只能选择"查哪一项"，不能换成别的用户或时间，因此看不到未来数据。
- **证据账本**：每个工具结果带一个 `evidence_ref`（如 `device#2`）；路由因子可以用 `route:<factor_id>` 引用。每条结论都必须引用本次真实产生的 ref，否则被丢弃并计数。
- **有界的工具循环**：调查器自己实现工具调用循环，用完工具预算后只绑定 `SubmitFindings` 并强制调用。没有使用 LangChain 的 `ToolCallLimitMiddleware`，因为它在不指定工具名时，会把结构化输出那次调用也计入上限，导致结论提交被拦下。
- **逐条解析**：一条格式错误的发现只丢弃这一条，不会作废整份结论。
- **只陈述事实**：调查器只输出事实性发现（风险 / 反向证据 / 数据缺失），不打分，也不做决定。
- **降级**：运行时失败或超时会把报告标记为 `degraded`，不会让请求失败；缺少 API Key 等配置错误则直接报错。

**单 Agent**（默认）：一个调查员拿全部工具，预算 12 次（等于多 Agent 的上限），发现按首个引用归入对应领域。

**多 Agent**（`investigator: multi_agent`，或 `investigate-v3` 命令）：

```text
plan（主管选领域）──Send×N──> run_expert（4 个专家并行取证）──> assess_coverage
                                                             ├─ 未覆盖且轮数未满 → 带反馈补查
                                                             └─ 覆盖完成 / 达到 2 轮 / 时间预算耗尽 → 结束
```

- 4 个专家：消费行为与金额、地理位置、设备与关联账户、商户。路由因子所属的领域必须调查；主管（LLM）可以再派其他专家去找反向证据。
- **信息隔离**：每位专家只能看到本领域的字段视图。例如地理专家只能看到常用国家，以及历史交易的国家和时间。没有信息隔离时，同一事实会被多位专家重复陈述，在融合时被重复计分（见评估报告）。
- 专家失败或超时后，下一轮带着失败反馈重试；主管失败时退回确定性的派发规则。

RAG 不在本项目实现：证据以结构化数据为主，按时间点查询的工具比向量检索更准确。`case_search.py` 预留了 `CaseSearchPort` 接口，以后需要接入投诉、客服记录等非结构化数据时，可以作为调查器的一个证据工具。

## 6. 融合、复核与决策

```text
investigate → fuse → critique → decide ─┬─ ALLOW / DECLINE ───────────────────────┐
                                        ├─ STEP_UP_OTP → otp_challenge（interrupt）┤→ finalize
                                        └─ HUMAN_REVIEW → human_review（interrupt）┘
```

**评分融合**（`fusion.py`，`fusion-v3`）：

- 只计新证据：引用了路由因子的发现视为复述，路由分里已经算过；
- 每个领域只取最强的一条风险证据、最强的一条反向证据（HIGH 15 / MEDIUM 8 / LOW 4 / INFO 2），风险封顶 25、反向封顶 15；
- 反向证据只能抵消本领域的风险（包括路由在该领域计过的分）。"设备正常"不能证明"金额异常没问题"；
- 总调整幅度 ±30，加到路由分上；调查降级时保留路由分并转人工。

**四档决策**：

| 融合分 | 决策 |
|---|---|
| < 40 | 放行 |
| 40–69 | 要求 OTP 验证 |
| ≥ 85，且证据覆盖率 ≥ 75% | 拒绝 |
| 其余高分 | 转人工复核 |

**Critic**（`critic.py`）：

- **只复核关键发现**：逐条去掉一条发现后重新融合，分数会变的才算关键。没有关键发现时，跳过 LLM 复核。
- **两层复核**：规则核对结论中的数字是否出现在所引用的证据里，区分"引用错位"与"无依据"，容忍"约 / 近"之后的近似值和 2% 的取整误差；live 模式下，再由独立的 LLM 复核员把问题归类为无依据 / 矛盾 / 夸大。
- **只有事实性问题会触发升级**（无依据、矛盾）；"夸大"和"引用错位"只记录。
- **实质性检验**：去掉被质疑的发现后重新融合，只有决策档位会改变时，才升级为人工复核。Critic 不打分，只能升级（单向棘轮）；复核本身失败时按质疑处理。

**中断与恢复**：

- OTP 和人工复核使用 LangGraph `interrupt`，checkpoint 存在 SQLite（`thread_id = v3:<transaction_id>`），进程重启后仍可恢复；
- 通过原子 claim 防止同一笔交易被重复提交；FAILED 的运行从断点续跑；
- 服务启动时，会把中断在"调查中 / 恢复中"的任务从 checkpoint 接着跑完；
- 状态里只存 JSON 值，checkpoint 不需要反序列化自定义类型。

**闭环**：

- 每笔决策完成时，在同一个 SQLite 事务里写入决策记录、`feedback` 行和 `events` outbox 事件；
- `feedback backfill` 用数据集的真实标签模拟持卡人事后拒付确认；
- `feedback stats` 按决策来源（路由 / 调查 / OTP / 人工）统计放行与拒绝的对错。

## 7. 可观测性：Langfuse、日志与审计

- **Langfuse**：在 `config.json` 中配置 `langfuse_public_key`、`langfuse_secret_key`、`langfuse_base_url` 即可开启。每笔决策是一条名为 `fraud-decision` 的 trace，`session_id` 为交易 ID、`user_id` 为用户，内容包括图节点、每次工具调用、LLM 调用的 token 用量，以及中断点。回调只挂在最外层，节点内部的调用通过上下文自动归入同一条 trace。
- **脱敏**：上报 Langfuse 的内容和日志使用同一套脱敏，覆盖 API Key、Authorization、Bearer token 和卡号。卡号识别要求通过 Luhn 校验，并排除"字母-"开头的标识符，避免把 `scorecard-20261213135249` 这类版本号误判为卡号。
- **日志**：同时输出到控制台和 `logs/fraud-detection.log`，按大小轮转。
- **审计**：早期 `/v1`、`/v2` 的调查结果和状态迁移写入 `data/audit/*.jsonl`。项目不记录模型的隐藏推理、完整系统提示或 API Key。

## 8. 审核工作台与 Docker

工作台（`workbench.py`）只通过 HTTP 调用 API，地址由 `FRAUD_API_URL` 指定，默认 `http://127.0.0.1:8000`。

```bash
uv run uvicorn fraud_detection.api:app --port 8000
uv run streamlit run src/fraud_detection/workbench.py      # http://localhost:8501
```

Docker Compose（需要先在本机构建好 `data/fraud.db`）：

```bash
docker compose up -d --build                                                        # API :8000 + 工作台 :8501
docker compose -f docker-compose.yml -f docker-compose.tracing.yml up -d --build    # 再加 Langfuse :3000
docker compose -f docker-compose.yml -f docker-compose.tracing.yml down             # 停止（数据保留在卷中）
```

- API 和工作台共用一个镜像。`config.json`、`data/fraud.db` 和评估结果以只读方式挂载；checkpoint、审计和日志放在命名卷里，避免 SQLite WAL 经过宿主机的文件共享。
- `docker-compose.tracing.yml` 精简自 Langfuse 官方 v4 配置（web、worker、ClickHouse、MinIO、Redis、Postgres），只对外暴露 3000 端口，启动时自动创建组织、项目、key 和登录账号 `admin@example.com` / `fraud-demo-123`。**这些都是公开的本地演示凭据，不要用于任何共享环境。**
- Langfuse v4 停用了旧的 `/api/public/traces` 查询接口；用 API 查询时请使用 `/api/public/v2/observations`。

## 9. 命令速查

| 命令 | 用途 |
|---|---|
| `data build --source <csv>` / `data stats` / `data calibrate` | 构建数据集、查看统计、重新校准评分卡 |
| `scenarios` | 列出演示场景 |
| `route --scenario <name>` | 只运行毫秒级路由 |
| `investigate-v3 --scenario <name> [--mode live] [--json]` | 多 Agent 调查，实时打印过程 |
| `decide --scenario <name> [--mode live] [--json]` | 完整决策（使用配置中的调查器） |
| `reviews` | 待 OTP / 待人工复核队列 |
| `resume <id> --otp pass\|fail` | 提交 OTP 结果 |
| `resume <id> --review approve\|reject --reviewer <id> --reason <理由>` | 提交人工复核 |
| `feedback backfill` / `feedback stats` | 回填真实标签、按决策来源统计 |
| `eval route` | 在 replay 段上评估路由 |
| `eval agents --run-name <name> --per-class N` | 多方案真实评估（可中断续跑） |
| `eval report --run-name <name> [--fusion v1\|v2\|v3]` | 不调用 LLM，离线重算指标 |

所有命令都以 `uv run fraud-detection` 开头。

## 10. API 一览与错误语义

| 方法与路径 | 用途 |
|---|---|
| `POST /v3/transactions` | 网关：认证、幂等、路由；灰区交易在后台调查 |
| `GET /v3/investigations/{id}` | 决策状态与完整结果 |
| `POST /v3/investigations/{id}/otp` | `{"passed": true}` |
| `POST /v3/investigations/{id}/review` | `{"action": "APPROVE", "reviewer_id": "...", "reason": "..."}` |
| `GET /v3/reviews` / `GET /v3/decisions` | 待处理队列 / 最近决策 |
| `GET /v3/scenarios` / `GET /v3/evaluations[/{run}]` | 演示场景 / 评估结果 |
| `GET /healthz` | 健康检查，返回当前模式与模型 |

交互式文档：`http://127.0.0.1:8000/docs`。

| 状态码 | 含义 |
|---|---|
| 401 | 配置了 `gateway_api_keys`，但缺少或错误的 `X-API-Key` |
| 404 | 交易没有决策记录 |
| 409 | 幂等冲突（相同 ID 不同内容），或当前状态不允许该操作（例如重复提交 OTP） |
| 422 | 输入不符合模型约束：金额 > 0 且最多两位小数；币种为 3 位大写代码；国家为 2 位大写代码；时间必须带时区 |
| 502 | 上游 LLM 调用失败（早期接口） |
| 503 | live 模式缺少所选供应商的 Key，或者没有 SQLite 数据源 |

后台调查任务运行在进程内，只支持单个 Uvicorn worker；多实例部署需要改用外部任务队列和 Postgres checkpointer。

## 11. 早期阶段的接口（/v1、/v2）

这两组接口保留下来作为演进记录，不再是主流程。

- **`/v1`（Phase 1，单 Agent 打分）**：LangChain `create_agent` 调用 4 个只读工具，由 LLM 给出 0–100 风险分，再按 30 / 70 映射为放行 / 复核 / 拦截。`POST /v1/investigations/stream` 用 SSE 推送 `tool_start`、`tool_end`、`response`、`done` 事件。
- **`/v2`（Phase 2，显式工作流）**：`StateGraph` 四路并行取数，规则打分，LLM 只生成解释，并通过 `factor_id` 引用校验；中等风险使用 `interrupt` 转人工。

```bash
uv run fraud-detection investigate --scenario replay_normal         # /v1 的单 Agent 打分逻辑
curl -s -X POST localhost:8000/v2/investigations -H 'Content-Type: application/json' -d @transaction.json
curl -s -X POST localhost:8000/v2/investigations/<thread_id>/resume \
  -H 'Content-Type: application/json' \
  -d '{"action": "APPROVE", "reviewer_id": "reviewer-01", "reason": "已完成电话核验"}'
```

它们暴露出的问题，正是后续演进的起点：`/v1` 让 LLM 直接打分，结果不可复现、无法解释；`/v2` 的 LLM 只负责写解释，没有真正发挥调查作用。

## 12. 测试

```bash
uv run pytest -m "not live"     # 离线测试，不产生 API 费用
uv run pytest -m live           # 真实调用测试（需要 Key 和已构建的数据库）
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests
```

离线测试覆盖：数据构建与防泄漏、特征与评分卡校准、网关幂等、引用校验与工具预算（使用脚本化的假模型）、降级重试、融合规则、Critic 分类与实质性检验、中断恢复与重复提交、outbox 原子写入、评估模拟与离线重算、追踪脱敏（使用 OpenTelemetry 内存导出器）、工作台接口。
