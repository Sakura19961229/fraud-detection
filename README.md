# 信用卡欺诈调查 PoC

这是一个使用 Python、LangChain/LangGraph 和 OpenAI 构建的信用卡欺诈调查概念验证项目。它已实现本地数据工具层（Phase 0）、单一调查 Agent（Phase 1）和显式、可恢复的 LangGraph 风控工作流（Phase 2）。

> 重要：本项目仅用于概念验证、教学和人工复核建议，不构成真实金融决策，不应直接用于批准或拒绝真实交易。

## 已实现能力

- 4 个只读 LangChain Tools：用户画像、近期交易、设备风险、商户风险。
- 基于 LangChain `create_agent`、运行于 LangGraph runtime 的单 Agent 调查流程。
- 默认确定性 Mock Agent，开箱即用且不产生 API 费用。
- Live 模式可通过配置选择 OpenAI `gpt-5.5` 或 DeepSeek `deepseek-flash`。
- 固定风险策略：0–29 ALLOW、30–69 REVIEW、70–100 BLOCK，均只是建议。
- Typer CLI、FastAPI 同步单笔接口和 SSE 实时调查接口。
- 控制台与轮转文件日志、敏感内容遮蔽、独立 JSONL 调查审计。
- 6 个内置场景以及 pytest、ruff、mypy 质量门禁。
- 独立 `/v2` StateGraph：四路并行取数、确定性评分、受约束的 LLM 解释、证据校验和决策路由。
- MEDIUM 风险通过 LangGraph `interrupt` 进入人工复核，使用 SQLite checkpoint 跨进程恢复。
- Phase 2 状态查询、待审分页、恢复/重试 JSON API，以及对应的脱敏 SSE API。

## 架构

```text
CLI / FastAPI
     |
InvestigationService -----> JSONL Audit
     |
Mock Investigator / LangChain create_agent (LangGraph runtime)
     |
4 LangChain Tools
     |
JsonFraudRepository
     |
Versioned JSON fixtures
```

```text
FastAPI /v2
     |
Explicit StateGraph + Async SQLite Checkpointer
     |
4 parallel Tool nodes -> RiskFactor rules -> deterministic score
     |                                      |
LLM narrative -> evidence validation -> LOW/HIGH finalize
                                      -> MEDIUM interrupt -> human resume
     |
workflow_runs / review_decisions + JSONL audits
```

Agent 负责收集和解释证据并给出 0–100 风险分。风险等级和建议动作由应用层固定映射，模型不能改变阈值。

Phase 2 中规则节点是风险分的唯一来源，LLM 只能生成摘要并引用既有 `factor_id`，不能新增证据或修改分数。LOW/HIGH 自动完成；MEDIUM 必须由人工决定。

## 环境准备

项目要求 Python 3.12，并由 uv 管理运行时和依赖：

```powershell
uv sync
Copy-Item .env.example .env
```

默认 `.env.example` 使用 Mock 模式。常用配置如下：

| 配置 | 默认值 | 说明 |
|---|---|---|
| `AGENT_MODE` | `mock` | `mock` 或 `live` |
| `OPENAI_API_KEY` | 空 | OpenAI Live 模式要求 |
| `OPENAI_MODEL` | `gpt-5.5` | OpenAI 模型 |
| `OPENAI_REASONING_EFFORT` | `medium` | 模型推理强度 |
| `OPENAI_TIMEOUT_SECONDS` | `60` | 单次模型调用超时 |
| `LOG_LEVEL` | `INFO` | 日志级别 |
| `LOG_FILE` | `logs/fraud-detection.log` | 轮转日志路径 |
| `AUDIT_FILE` | `data/audit/investigations.jsonl` | 成功调查审计路径 |
| `DATA_DIR` | `data/fixtures` | 本地模拟数据目录 |
| `CHECKPOINT_DB_PATH` | `data/checkpoints/phase2.db` | LangGraph checkpoint 与应用索引 SQLite |
| `WORKFLOW_AUDIT_FILE` | `data/audit/workflow-events.jsonl` | Phase 2 状态迁移审计 |
| `WORKFLOW_PAGE_SIZE` | `20` | 默认待审分页大小 |
| `WORKFLOW_MAX_RETRIES` | `3` | FAILED 工作流最大重试次数 |

真实 `.env`、日志和审计数据已加入 `.gitignore`。不要把 API Key 写入代码、测试或文档。

OpenAI Live 模式：

```dotenv
AGENT_MODE=live
LLM_PROVIDER=openai
OPENAI_API_KEY=your-key
OPENAI_MODEL=gpt-5.5
```

DeepSeek Live 模式写在项目根目录的 `config.json`（已加入 `.gitignore`，可从 `config.example.json` 复制）：

```json
{
  "agent_mode": "live",
  "llm_provider": "deepseek",
  "deepseek_api_key": "your-key",
  "deepseek_base_url": "https://api.deepseek.com",
  "deepseek_model": "deepseek-flash",
  "deepseek_thinking": "disabled",
  "deepseek_reasoning_effort": "high"
}
```

- 使用第三方转发的 Key 时，把 `deepseek_base_url` 改成服务商提供的 OpenAI 兼容地址。
- 优先级：环境变量 > `config.json` > `.env`。日常配置都写在 `config.json`（键名与 `Settings` 字段同名）；环境变量只用于 Docker Compose 等部署场景覆盖少数与主机相关的值。
- `deepseek_thinking` 默认 `disabled`：DeepSeek 思考模式下多轮 Tool Calling 需要回传 `reasoning_content`，LangChain 的 Chat Completions 客户端不会回传，开启后 Phase 1 工具调用可能失败。开启时 `deepseek_reasoning_effort` 才生效（可填 `minimal`/`low`/`medium`/`high`/`xhigh`/`max`/`ultra`，服务端分别映射到 low/high/max 三档）。

供应商不会自动降级或切换：所选供应商缺少 Key 时返回 503，调用失败时返回 502。OpenAI 使用 Responses API；DeepSeek 使用 OpenAI-compatible Chat Completions。Phase 1 与 Phase 2 共用同一供应商配置。

DeepSeek 的 Base URL、模型能力和 Tool Calls 以其[官方模型文档](https://api-docs.deepseek.com/quick_start/pricing/)与[官方 Tool Calls 文档](https://api-docs.deepseek.com/guides/tool_calls/)为准。

## 数据集

默认的 `json` 数据源只有 `data/fixtures` 中的少量演示记录，用于离线测试。真实规模的数据来自 [Sparkov 模拟信用卡交易数据集](https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions)（CC0，原始来源为 Kaggle `kartik2112/fraud-detection`），构建为本地 SQLite：

```bash
mkdir -p data/raw/sparkov
# 下载 credit_card_fraud_transactions.zip 到 data/raw/sparkov/ 并解压
uv run fraud-detection data build --source data/raw/sparkov/credit_card_fraud_transactions.csv
uv run fraud-detection data stats
```

然后在 `config.json` 中设置 `"data_backend": "sqlite"`（`fraud_db_path` 默认 `data/fraud.db`）。

构建规则：

- 默认按种子抽样 300 名用户；以 `2019-10-01` 为界切分 `history`（建画像、算统计）与 `replay`（待调查的“新交易”）。
- 删除姓名、街道、职业等个人字段；用户以姓名+生日+邮编的哈希标识（该镜像的卡号经过 Excel 精度截断，不能作主键）。
- Sparkov 没有设备和 IP 国家，构建器用固定种子叠加合成层：用户自有设备、欺诈团伙共享设备池、境外 IP；把 Sparkov 欺诈片段标注为 `stolen_card` / `account_takeover`，并在部分盗号前注入 `card_testing_probe` 小额试卡交易。
- 同时注入看似可疑但合法的误报陷阱：`legit_new_device`、`legit_shared_device`、`legit_travel`。
- 用户画像只用 history 中已确认合法的交易计算（防止欺诈交易污染基线）；设备关联用户、商户欺诈率也只用 history 计算；`get_recent_transactions` 通过 `before` 参数只返回被调查交易之前的记录，回放时不会看到“未来数据”。
- 内置 7 个 `replay_*` 场景，覆盖每种欺诈模式和误报陷阱，可用 `uv run fraud-detection scenarios` 查看。

## 快速路由（网关 + 评分卡）

`data build` 结束后会自动用 history 校准评分卡；也可以单独运行 `uv run fraud-detection data calibrate` 追加一个新版本。

- **下钻特征**（`features.py`，全部只看交易时间点之前的数据）：交易频率、试卡迹象、国家与不可能旅行、设备关联账户、商户近 30 天欺诈率。欺诈标签按 7 天延迟才算"已确认"。这 5 项同时封装为 LangChain 工具，供后续 Agent 调用。
- **评分卡**（`scorecard.py`）：15 个是/否风险因子，权重 = `clip(round(10 × ln(lift)), 0, 40)`，lift 来自 history 中该因子出现时欺诈率相对基准的倍数；分数 = 命中因子权重之和（上限 100）。
- **硬规则**：设备关联其他账户的已确认欺诈、设备情报标记受损、60 分钟内 ≥3 笔小额线上交易（试卡），命中即拦截。
- **路由阈值**：先按"快速放行通道漏掉的欺诈 ≤ 5%"选放行阈值；若送去调查的流量超过 10% 的预算，则提高阈值并记录实际漏放率。评分本身达不到 90% 拦截精度时不做基于分数的自动拦截。

```bash
uv run fraud-detection route --scenario replay_account_takeover   # 单笔路由
uv run fraud-detection eval route --output data/eval/route-replay.json   # 在 replay 上评估
```

网关接口 `POST /v3/transactions`（需要 sqlite 数据源）：

- `config.json` 中 `gateway_api_keys` 非空时必须携带 `X-API-Key`，否则 401；为空时不鉴权（仅限本地开发）。
- 以 `transaction_id` 幂等：相同内容重试返回已保存结果并标记 `idempotent_replay: true`；相同 ID 不同内容返回 409。金额与时间先规范化再比较，`"120"` 与 `"120.00"` 视为相同。
- 返回 `ALLOW` / `BLOCK` / `PENDING_INVESTIGATION` 以及评分、命中因子和校准版本；网关不调用 LLM。

## 多 Agent 调查（灰区交易）

路由判为 `INVESTIGATE` 的交易交给有界的多 Agent 调查（`investigation.py`，LangGraph `Send` 并行）：

```text
plan（主管选领域）──Send×N──> run_expert（专家并行取证）──> assess_coverage
                                                         ├─ 未覆盖且轮数未满 → 带反馈补查（Send）
                                                         └─ 覆盖完成 / 达到 2 轮 / 时间预算耗尽 → 结束
```

- 4 个专家：消费行为与金额、地理位置、设备与关联账户、商户。路由命中因子所属的领域必须被调查，主管（LLM）可以额外派出其他专家寻找反向证据。
- 工具绑定到被调查的交易：没有参数，模型只能选"查哪一项"，不能改用户或时间，因此看不到未来数据。
- 每个工具结果带 `evidence_ref`（如 `device#2`），路由因子可用 `route:<factor_id>` 引用；结论必须引用本次真实产生的 ref，否则被丢弃并计数。
- 每个专家最多 3 次工具调用，之后强制提交 `SubmitFindings`。没有使用 `ToolCallLimitMiddleware`：它会把结构化输出那次工具调用也计入上限。
- 专家只陈述事实发现（风险 / 反向证据 / 数据缺失），不打分、不决策。
- 运行时失败或超时不会让请求失败：该专家记为 `FAILED`/`TIMEOUT`，下一轮带反馈重试，报告标记 `degraded`；主管失败时退回确定性规划。缺少 API Key 等配置错误仍然直接报错。

```bash
uv run fraud-detection investigate-v3 --scenario replay_account_takeover --mode mock
uv run fraud-detection investigate-v3 --scenario replay_account_takeover --mode live --json
```

RAG 不在本项目实现：证据以结构化数据为主，时间点工具比向量检索更准确。`case_search.py` 预留了 `CaseSearchPort` 接口，需要接入投诉、客服记录等非结构化数据时，可以作为专家的一个证据工具。

## 融合、复核与决策（灰区交易的完整闭环）

```text
investigate（默认单 Agent）→ fuse → critique → decide ─┬─ ALLOW / DECLINE ──────────────────────┐
                                        ├─ STEP_UP_OTP → otp_challenge（interrupt）┤→ finalize
                                        └─ HUMAN_REVIEW → human_review（interrupt）┘
```

- **评分融合**（`fusion.py`，确定性公式 `fusion-v3`）：只计专家的新证据，引用路由因子的发现视为复述；每个领域只取最强的一条风险证据和最强的一条反向证据（HIGH 15 / MEDIUM 8 / LOW 4 / INFO 2）；反向证据只能抵消本领域的风险（含路由在该领域计的分）；总调整幅度 ±30，加到路由分上；调查降级时保留路由分并转人工。v1、v2 的问题与修正过程见 [评估报告](docs/evaluation.md)。
- **四档决策**：融合分 < 40 放行；40–69 要求 OTP 验证；≥ 85 且证据覆盖率 ≥ 75% 拒绝；其余高分转人工。阈值都在 `config.json` 中配置。
- **Critic**（`critic.py`）：只复核**关键发现**（去掉后会改变融合分的发现；`critic_scope` 可改为 `all`），没有关键发现时跳过 LLM。规则逐条核对结论中的数字是否出现在所引用的证据里（容忍“约 / 近”后的近似值和 2% 的取整误差）；live 模式再由独立的 LLM 复核员给问题归类（无依据 / 矛盾 / 夸大）。只有事实性问题（无依据、矛盾）会触发升级，“夸大”和“引用错位”只记录。Critic 不打分，只能把决策升级为人工复核，而且只有当去掉被质疑的发现后档位会改变时才升级；复核失败按质疑处理。
- **中断与恢复**：OTP 和人工复核使用 LangGraph `interrupt`，checkpoint 存在 SQLite（`thread_id = v3:<transaction_id>`）。重启进程后仍可恢复；状态通过原子 claim 防止重复提交；FAILED 的运行从断点续跑。
- **闭环**：每笔决策完成时，在同一个 SQLite 事务里写入决策记录、`feedback` 行和 `events` outbox 事件。`feedback backfill` 用数据集真实标签模拟事后拒付确认；`feedback stats` 按决策来源（路由 / 调查 / OTP / 人工）统计放行与拒绝的对错。

```bash
uv run fraud-detection decide --scenario replay_stolen_card --mode live
uv run fraud-detection reviews
uv run fraud-detection resume <transaction_id> --otp fail
uv run fraud-detection resume <transaction_id> --review reject --reviewer analyst-01 --reason "电话核实非本人"
uv run fraud-detection feedback backfill && uv run fraud-detection feedback stats
```

API：`POST /v3/transactions` 对灰区交易同步登记决策记录，然后在后台运行调查；客户端轮询 `GET /v3/investigations/{transaction_id}`，再通过 `POST .../otp`（`{"passed": true}`）或 `POST .../review`（`{"action": "APPROVE", "reviewer_id": "...", "reason": "..."}`）推进；`GET /v3/reviews` 返回待处理队列。后台任务运行在进程内，限单个 Uvicorn worker。

## 评估（D5）

同一批灰区交易（路由判为 `INVESTIGATE`、欺诈与正常各半的分层抽样）分别交给四种方案。四种方案共用路由分、融合公式和档位阈值，差别只在调查方式：

| 方案 | 调查方式 |
|---|---|
| `rules_only` | 不调用 LLM，路由分直接映射四档 |
| `single_agent` | 一个 Agent 拿全部工具，工具预算与多 Agent 上限相同（12 次） |
| `multi_agent` | 主管规划 + 4 个领域专家并行（D3），不经过 Critic |
| `multi_agent_critic` | 复用 `multi_agent` 的同一份调查报告，再经过 D4 Critic，构成成对比较 |

- OTP 与人工复核的结果按参数模拟：正常用户 95% 通过 OTP，欺诈者 5% 通过；复核员 95% 判对。所有方案对同一笔交易使用相同的随机数。
- 期望成本 = 漏放欺诈（按真实交易金额）+ 误拒正常交易 + OTP + 人工复核 + LLM token，并从 50/50 的样本按灰区真实欺诈率重新加权。拦截率、误拒率按类别计算，并给出 Wilson 95% 置信区间。
- 阈值扫描：在已有评估记录上网格搜索使期望成本最低的四档阈值，不再调用 LLM。注意这是样本内结果，正式采用前需要另取一批样本验证。

```bash
uv run fraud-detection eval agents --run-name d5-live --per-class 60 --concurrency 8   # 可中断续跑
uv run fraud-detection eval report --run-name d5-live --false-decline 25 --review 4      # 只重算指标
```

结果保存在 `data/eval/<run-name>/`：`sample.json`、逐笔的 `records.jsonl`、`summary.json` 和 `summary.md`。

最终结果（200 笔灰区交易，deepseek-flash，同一批样本，`d5-critic`）：

| 方案 | 欺诈拦截率 | 正常误拒率 | 人工复核率 | 期望成本/笔 | tokens/笔 | p50 延迟 |
|---|---|---|---|---|---|---|
| 纯规则 | 90.0% | 3.0% | 13.1% | $2.73 | 0 | 0 |
| 单 Agent | 96.0% | 2.0% | 10.6% | $1.52 | 7.7k | 7.5s |
| **单 Agent + Critic（默认）** | **96.0%** | **2.0%** | 12.0% | **$1.81** | 8.9k | 8.8s |
| 多 Agent | 94.0% | 8.0% | 15.3% | $3.17 | 9.8k | 7.6s |
| 多 Agent + Critic | 95.0% | 8.0% | 19.4% | $3.23 | 11.2k | 9.1s |

两次独立运行都得到相同的显著结论（成对 bootstrap）：单 Agent 比纯规则每笔省约 $1.1~1.2；多 Agent 比单 Agent 每笔多花约 $1.6~1.8。因此决策工作流默认使用单 Agent（`config.json` 中 `investigator` 可切换）。评估过程中发现并修正了：跨领域的反向证据抵消、多 Agent 共享上下文导致的重复计分、结构化输出的脆弱解析、Critic 误报过多。完整的方法、迭代过程与局限见 [docs/evaluation.md](docs/evaluation.md)。

### Langfuse 追踪

在 `config.json` 中配置 `langfuse_public_key`、`langfuse_secret_key`、`langfuse_base_url`（自托管或 Langfuse Cloud）即可开启；未配置时不追踪。每笔交易对应一条 trace（`session_id` 为交易 ID），包含图节点、专家的 LLM 调用和工具调用。上报内容会先经过与日志相同的脱敏（卡号、Key）。

## 审核工作台与 Docker（D6）

![审核工作台：待 OTP 验证的灰区交易](docs/images/workbench-otp.png)

Streamlit 审核工作台（`src/fraud_detection/workbench.py`）只通过 HTTP 调用 `/v3` API，包含四个页面：

- **提交交易**：选择内置场景或编辑交易 JSON，提交后自动轮询后台调查结果；可选"使用新的交易 ID"，以便重复演示同一场景。
- **待处理队列**：等待 OTP 或人工复核的交易，可直接模拟 OTP 结果或提交复核结论。
- **最近决策**：每笔决策的路由因子、各领域调查发现（可查看每条证据的原文）、融合分解、Critic 复核与原始 JSON。
- **评估结果**：读取 `data/eval/*/summary.json`，展示各方案的成本对比与指标表。

本地运行：

```bash
uv run uvicorn fraud_detection.api:app --port 8000
uv run streamlit run src/fraud_detection/workbench.py        # http://localhost:8501
```

Docker Compose（先在本机构建好 `data/fraud.db`）：

```bash
docker compose up -d --build                                                   # API :8000 + 工作台 :8501
docker compose -f docker-compose.yml -f docker-compose.tracing.yml up -d --build   # 再加 Langfuse :3000
docker compose -f docker-compose.yml -f docker-compose.tracing.yml down        # 停止
```

- 同一个镜像同时运行 API 和工作台。`config.json` 以只读方式挂载；`data/fraud.db` 和评估结果只读挂载；checkpoint、审计与日志放在命名卷中，避免 SQLite WAL 经过宿主机文件共享。
- 容器内需要改写的少数值（Langfuse 地址、数据库路径）通过 Compose 环境变量覆盖：环境变量优先级高于 `config.json`。
- `docker-compose.tracing.yml` 精简自 Langfuse 官方 v4 配置（web、worker、ClickHouse、MinIO、Redis、Postgres），只对外暴露 3000 端口，启动时自动创建组织、项目、演示 key 与登录账号（`admin@example.com` / `fraud-demo-123`）。**这些都是公开的本地演示凭据，不要用于任何共享环境。**

![Langfuse 中一笔交易的完整调用树](docs/images/langfuse-trace.png)

每笔决策在 Langfuse 中是一条名为 `fraud-decision` 的 trace（`session_id` = 交易 ID、`user_id` = 用户），包含图节点、每次工具调用、LLM 调用的 token 用量，以及 OTP / 人工复核的中断点。上报内容会先脱敏：卡号识别使用 Luhn 校验，避免把版本号这类长数字误判为卡号。

## CLI 使用

列出内置场景：

```powershell
uv run fraud-detection scenarios
```

调查一个场景：

```powershell
uv run fraud-detection investigate --scenario combined_high_risk
```

调查自定义 JSON：

```powershell
uv run fraud-detection investigate --input-file .\transaction.json
```

临时使用 Live 模式：

```powershell
uv run fraud-detection investigate --scenario normal_daily --mode live
```

自定义交易格式：

```json
{
  "transaction_id": "tx_001",
  "user_id": "user_normal",
  "amount": "120.00",
  "currency": "USD",
  "merchant_id": "merchant_safe",
  "device_id": "device_known",
  "country": "US",
  "occurred_at": "2026-08-05T08:00:00Z",
  "merchant_category": "grocery"
}
```

金额必须大于零并最多保留两位小数；币种使用三位大写代码；国家使用两位大写代码；时间必须包含时区。

## FastAPI 使用

启动本地服务：

```powershell
uv run uvicorn fraud_detection.api:app --reload
```

健康检查：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/healthz
```

同步调查接口为 `POST /v1/investigations`，请求体使用上面的交易结构。交互式文档位于 `http://127.0.0.1:8000/docs`。

主要响应字段包括调查 ID、交易 ID、风险分、风险等级、建议动作、中文摘要、证据链、实际调用的工具、模式、模型、耗时和免责声明。

### SSE 流式调查

`POST /v1/investigations/stream` 使用相同请求体，响应类型为 `text/event-stream`。事件顺序为：

```text
investigation_start
tool_start
tool_end
...（每次工具调用重复）
response
done
```

`response` 的 `data` 是完整 `InvestigationResult`。流式实现不依赖 OpenAI 的 token 事件，而是通过 LangGraph `astream_events(version="v2")` 获取工具生命周期，并在根 Agent 完成时返回完整结构化响应。工具输入输出在发送前会递归转换为 JSON 并进行敏感字段遮蔽。

SSE 开始后的上游错误通过 `error` 事件返回，随后发送状态为 `failed` 的 `done`；由于 HTTP 响应头已经发送，此类错误不会再改变 HTTP 状态码。Live 模式缺少 API Key 会在 SSE 开始前返回 HTTP 503。

### Phase 2 API

Phase 2 使用以下独立接口，不改变 `/v1` 行为：

| 方法与路径 | 用途 |
|---|---|
| `POST /v2/investigations` | 启动工作流；LOW/HIGH 返回 200，MEDIUM 返回 202 |
| `GET /v2/investigations/{thread_id}` | 查询脱敏业务状态与最终结果 |
| `GET /v2/reviews?limit=20&cursor=...` | 稳定游标分页查询待审任务 |
| `POST /v2/investigations/{thread_id}/resume` | 提交人工审核并恢复 |
| `POST /v2/investigations/{thread_id}/retry` | 仅重试 FAILED 工作流 |

启动示例：

```powershell
$body = Get-Content .\transaction.json -Raw
$pending = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v2/investigations -ContentType application/json -Body $body
```

人工批准示例：

```powershell
$review = @{ action = "APPROVE"; reviewer_id = "reviewer-01"; reason = "已完成电话核验" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v2/investigations/$($pending.thread_id)/resume" -ContentType application/json -Body $review
```

人工请求支持 `APPROVE`、`REJECT` 和 `OVERRIDE_SCORE`。覆盖分数时必须同时给出 `adjusted_score`（0–100）及 `final_action`（`ALLOW` 或 `BLOCK`）。系统保留原始分、调整分、人工动作、审核人和理由；人工动作允许与调整后的等级不一致。

三个操作都有 SSE 版本：`POST /v2/investigations/stream`、`POST /v2/investigations/{thread_id}/resume/stream` 和 `POST /v2/investigations/{thread_id}/retry/stream`。对外只发布 `workflow_start`、`node_start/node_end`、`tool_start/tool_end`、`score_completed`、`review_required`、`review_resumed`、`response`、`error` 和 `done`，不会发送模型 token、隐藏推理、原始 checkpoint 或完整内部状态。

Phase 2 SQLite 仅适用于本地模拟数据、单进程和单 Uvicorn worker。不得写入真实持卡人数据；多实例生产环境应迁移到 LangGraph 官方 PostgreSQL checkpointer，并补充认证、加密和数据保留策略。

错误语义：

- 422：交易输入不符合模型约束。
- 503：Live 模式缺少所选供应商的必要配置，例如 `openai_api_key` 或 `deepseek_api_key`。
- 502：OpenAI 调用超时或失败；系统不会伪造成功结果。

## 日志与审计

- 普通日志同时写到控制台和 `LOG_FILE`，按 `LOG_MAX_BYTES` 轮转并保留 `LOG_BACKUP_COUNT` 个备份。
- 日志包含 investigation ID 和 transaction ID，并遮蔽 API Key、Authorization、Bearer token 和疑似卡号。
- 每次成功调查向 `AUDIT_FILE` 追加一行完整 JSON。审计文件与普通日志用途分离。
- Phase 2 的全部状态迁移追加到 `WORKFLOW_AUDIT_FILE`；失败不会写最终调查审计，真正完成后只写一次最终结果。
- 项目不会记录模型隐藏推理、完整系统提示或 API Key。

## 测试和质量门禁

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```

如果进程环境中存在相应 API Key，pytest 可额外运行 OpenAI 或 DeepSeek Live smoke test；否则自动跳过。DeepSeek Live 测试分别覆盖 Phase 1 Tool Calling，以及 Phase 2 结构化 narrative、`factor_id` 校验、MEDIUM interrupt 和人工 resume。默认离线测试不会产生 API 费用。

## 常见问题

**系统没有 Python 命令怎么办？** 运行 `uv sync`，uv 会根据 `.python-version` 获取并管理 Python 3.12。

**为什么 Live 模式不自动回退到 Mock？** 为避免用户误把模拟判断当作真实模型结果，Live 配置错误会明确失败。

**未知用户、设备或商户会怎样？** 工具返回明确的缺失数据证据；调查不会伪造记录。

**为什么 LLM 不直接决定 ALLOW/BLOCK？** PoC 通过固定阈值保持决策策略可预测和可测试。未来生产系统应由规则与机器学习模型承担最终决策。

项目路线和每次迭代状态参见 [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md)。
