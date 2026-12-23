# 信用卡欺诈调查项目规划与进度

## 项目目标

把本项目打造成可用、有亮点的 Agent 求职作品（目标岗位：Agent 开发工程师、AI 应用工程师），计划一周内完成（2026-12-13 起）。

核心定位：**LLM 负责调查与解释，分数与决策由确定性逻辑给出，全程可审计、可评估、可人工介入。** 所有 ALLOW/OTP/BLOCK/REVIEW 均为调查建议，不构成真实金融决策。

## 设计原则

- 分数只来自规则（及后续可选 ML）公式，LLM 不打分、不拍板；LLM 自报的置信度不参与计算，置信度用证据覆盖率表示。
- Agent 输出的每条发现都必须引用真实的工具调用结果，引用校验失败即视为失败。
- 所有统计与查询都按交易发生时间点进行，评估时不能看到未来数据。
- 配置错误不静默降级（部署问题直接报错）；运行时 LLM 超时/失败则降级为纯规则结论并转人工（可用性问题）。
- 控制复杂度：能用确定性工具算的不交给 LLM；不引入生产级中间件。

## 目标架构

```text
交易 → 网关（API Key / Pydantic 归一化 / transaction_id 幂等）
     → 路由（硬规则，后续可加 ML 概率）── 低风险 → 秒级放行
                                     └─ 黑名单 / 高危 → 秒级拦截
     ↓ 灰区（先返回 PENDING，进入准实时调查段）
  Orchestrator（最多 2 轮：派发 → 汇总 → 证据覆盖率够不够？）
     ├─ 行为/金额 Agent ─┐  每个子 Agent 最多 3 次工具调用，
     ├─ 地理 Agent       │  LLM 只选择下钻工具并输出带引用的结构化发现
     ├─ 设备与关联 Agent │
     └─ 商户 Agent      ─┘
     ↓
  评分融合（公式）→ Critic（只审证据链，单向棘轮：只能升级为转人工，不改分）
     ↓
  决策：放行 / 加验 OTP（interrupt）/ 拒绝 / 转人工（interrupt）
     ↓
  feedback 表 → 离线评估与阈值建议（闭环）
  ┄ 加分项：outbox events → 后台 worker → 长期记忆（画像刷新、欺诈模式库）
  全程：SSE 事件 + Langfuse 追踪 + JSONL 审计 + 超时降级
```

同步段（网关 + 路由）应在毫秒级完成；多 Agent 调查是秒级到分钟级的准实时段，不放进刷卡授权链路。

## 一周计划

| 天 | 内容 | 状态 |
|---|---|---|
| D1 | 真实规模数据层：Sparkov + 合成设备层、欺诈模式与误报陷阱注入、SQLite 仓储、按时间点查询；预留反馈/事件/画像版本接口 | 已完成 |
| D2 | 确定性下钻工具（不可能旅行、交易频率、设备共用/关联账户、商户近期拒付、试卡模式）；基于 history 重新校准规则；路由层；网关幂等 | 已完成 |
| D3 | 4 个子 Agent + 有界 Orchestrator（LangGraph 子图 + `Send` 并行）、引用校验、超时降级 | 已完成 |
| D4 | 评分融合、Critic、OTP/转人工 interrupt、feedback 写入（最小闭环） | 已完成 |
| D5 | 评估：replay 分层抽样，对比纯规则 / 单 Agent / 多 Agent+Critic 的召回、误报、复核率、引用准确率、延迟、成本；接入 Langfuse | 已完成 |
| D6 | Streamlit 审核工作台（调查时间线 + 人工审批）、Docker Compose | 已完成 |
| D7 | README（架构图、评估表、Demo GIF）、简历要点与面试问答 | 已完成 |

D1–D5 必须完成；D6、D7 视进度取舍。

### 加分项（规划内任务完成后再做）

| 优先级 | 内容 |
|---|---|
| 1 | outbox + 后台 worker + 用户画像刷新（实体记忆）：只用已确认或过观察期的交易更新，防画像投毒 |
| 2 | 欺诈模式库（模式记忆）：从 `confirmed_label` 的新案例中由 LLM 提炼结构化模式卡片，`candidate` → 回测 → 人工批准 → `active`，带版本可回滚 |
| 3 | ML 欺诈概率（LightGBM），仅用于路由层 |

### 明确不做

- RAG：数据以结构化为主，工具查询比向量检索更准；只预留 `CaseSearchPort` 接口口子（`case_search.py`）。非结构化数据（投诉、客服记录）多时再接入。
- 消息队列、Postgres、认证体系等生产化中间件：用 SQLite outbox 等轻量方案说明设计，生产替换方案写入文档。

## 已完成内容

- Phase 0：严格领域模型、仓储接口、4 个只读 LangChain Tools。
- Phase 1：Mock/Live 单 Agent 调查（`create_agent`），30/70 固定策略，Typer CLI、FastAPI 同步与 SSE 接口，日志脱敏与 JSONL 审计。
- Phase 2：显式 `StateGraph`，四路并行取数、`phase2-v1` 确定性评分、LLM 仅生成解释并通过 `factor_id` 引用校验；MEDIUM 风险 `interrupt` 人工复核，`AsyncSqliteSaver` 跨进程恢复与 FAILED 重试；`/v2` JSON 与 SSE API。
- 模型供应商：OpenAI `gpt-5.5` 与 DeepSeek `deepseek-flash` 可切换，统一模型工厂、不静默降级；配置集中在 `config.json`。
- D1 数据层：Sparkov 构建器、`data build/stats` 命令、`SqliteFraudRepository`、时间点查询、7 个 replay 场景、反馈/outbox 表预留。
- D2 快速路由：5 个按时间点计算的下钻特征与对应 LangChain 工具、15 因子数据校准评分卡、3 条硬规则、带调查预算的阈值选择、`route` / `eval route` / `data calibrate` 命令、`POST /v3/transactions` 网关（API Key、规范化、幂等）。
- D3 多 Agent 调查：LLM 主管规划 + 4 个领域专家并行（`Send`），工具绑定交易时间点，`evidence_ref` 引用校验，每专家 ≤3 次工具调用，≤2 轮覆盖率收敛，专家失败/超时降级重试，`investigate-v3` 命令。
- D4 决策闭环：确定性评分融合（只计新证据）、四档决策、规则 + LLM 双层 Critic 与实质性检验、OTP / 人工复核 interrupt + checkpoint、决策记录 / 反馈 / outbox 同事务写入、标签回填与按来源统计、`decide` / `resume` / `reviews` / `feedback` 命令与 `/v3` 决策 API。
- D5 评估：四方案成对评估框架（分层抽样、共同随机数模拟 OTP / 人工、按真实欺诈率加权的期望成本、Wilson 区间、可续跑、离线重算融合）、单 Agent 基线、fusion-v2 / v3、专家信息隔离、逐条解析、阈值扫描、Langfuse 追踪（含脱敏）、启动时恢复中断任务、`investigator` 可配置；结论见 `docs/evaluation.md`。
- D6 工作台与部署：Streamlit 审核工作台（提交、队列、决策详情、评估图表）、`/v3/scenarios|decisions|evaluations` 只读接口、Dockerfile 与 Compose（API + 工作台）、Langfuse v4 自托管叠加配置、trace 命名、Luhn 卡号脱敏。
- D7 文档与包装：README 重写为项目首页（亮点、演示 GIF、Mermaid 架构图、一笔交易的旅程、评估表、macOS 快速开始、设计取舍、局限）；细节整理到 `docs/design.md`；面试材料 `docs/interview.md`。

## 当前技术决策与限制

- `data_backend` 默认 `json`（离线测试用演示夹具）；真实数据需先构建 SQLite 并在 `config.json` 设置 `"data_backend": "sqlite"`。
- Sparkov 是模拟数据且全部为美国境内交易；设备、境外 IP、试卡与误报陷阱是固定种子的合成层，评估结论需注明数据来源。
- 用户画像与设备/商户统计是切分点上的静态快照；replay 期间不更新（后续由异步记忆模块刷新）。
- `/v1` Live Agent 的风险分仍来自 LLM；`/v2` 分数完全来自规则。新架构落地后 `/v1` 仅作为单 Agent 基线保留。
- SQLite checkpoint 限单进程、单 worker，checkpoint 未加密；日志与审计不具备生产级访问控制。
- DeepSeek 思考模式默认关闭（LangChain 不回传 `reasoning_content`，多轮工具调用不兼容）。

## 下一步工作

一周计划（D1–D7）已全部完成。可选的后续方向，按价值排序：

1. 加分项 1：outbox + 后台 worker + 用户画像刷新（实体记忆，只用已确认或过观察期的交易，防画像投毒）。
2. 在新样本上验证阈值扫描结果（默认配置在样本内可从 $1.81 降到 $1.26），再决定是否采用。
3. 用评估记录学习融合权重（替代人为设定），并做交叉验证；多次重复评估以量化 LLM 波动。
4. 加分项 2：欺诈模式库（LLM 提炼 → 回测 → 人工批准 → 上线，带版本可回滚）；加分项 3：路由层 ML 模型。
5. 工作台的调查过程目前只显示"调查中"，可为 `/v3` 增加 SSE 事件流以展示实时时间线。
6. 偶发失败：`test_phase2.py::test_medium_interrupt_query_list_and_approve` 约 300 次运行中出现 2 次（创建后立刻查询返回 404），断言已附带响应体以便下次诊断。

## 迭代记录

### 2026-08-05 — Phase 0 + Phase 1 初始交付

- 从空目录建立项目骨架、配置、数据夹具和完整文档。
- 完成 Phase 0 数据/工具层与 Phase 1 单 Agent、CLI/API、日志审计。
- 建立离线验收、可选 Live smoke test 和持续更新本文件的规则。
- 锁定 68 个依赖包；pytest 22 项、ruff 检查/格式和 mypy 严格类型检查全部通过。
- 当前环境存在有效 API Key，已成功完成一次真实 `gpt-5.5` 工具调用 smoke test。

### 2026-08-06 — Agent SSE 流式事件

- Live Agent 新增 `astream_events(version="v2")`，映射工具开始、工具结束和根 Agent 完整响应，不依赖不可用的 `on_chat_model_stream`。
- 新增 `POST /v1/investigations/stream`，输出稳定的 SSE 业务事件协议，并保留原同步接口。
- 工具事件输出经过 JSON 转换和递归脱敏；成功流只写一次最终审计，流内异常以 `error` 和 `done` 事件收尾。
- 增加 Mock SSE、配置前置失败和流内上游失败测试。
- 已用真实 `gpt-5.5` 验证 Live SSE，可取得全部工具开始/结束事件和最终完整响应，且没有依赖 `on_chat_model_stream`。

### 2026-08-06 — Phase 2 显式 LangGraph 工作流

- 新增 `FraudState` 和显式 StateGraph，四个只读 Tool 节点并行启动，并在全部结束后依次执行风险因子、评分、解释、校验、路由、人工复核和完成节点。
- 将 Phase 1 Mock 规则迁移为 `phase2-v1` 确定性规则集；增加用户基准币种，跨币种只产生零分 MISSING 因子，不模拟汇率。
- Live 模式继续使用 `gpt-5.5` 结构化输出；LLM 仅生成 narrative 并引用已存在的 `factor_id`，不能生成分数或决定。
- MEDIUM 风险使用 LangGraph `interrupt()` 暂停；引入 `AsyncSqliteSaver`、`workflow_runs` 和 `review_decisions`，支持批准、拒绝、覆盖分数、应用重启恢复和 FAILED 同线程重试。
- 新增完整 `/v2` JSON 与 SSE API、稳定待审游标分页、工作流状态迁移 JSONL 和成功结果单次审计；保留所有 `/v1` 接口。
- 新增 Phase 2 自动化测试，覆盖自动决定、中断/恢复、重复恢复冲突、人工动作与等级不一致、重启恢复、失败重试、跨币种、证据引用校验、SSE 契约与四路汇聚顺序。
- 全量 38 项 pytest 回归测试通过；ruff check、ruff format check 和 mypy 质量门槛通过。
- 已使用真实 `gpt-5.5` 验证 Phase 2 结构化解释、MEDIUM interrupt 和人工恢复完整链路。

### 2026-08-31 — OpenAI / DeepSeek 可配置切换

- 新增 `LLM_PROVIDER=openai|deepseek` 及 DeepSeek Key、模型、Base URL、超时和重试配置。
- 抽取统一 ChatModel 工厂；OpenAI 保持 Responses API 与 reasoning effort，DeepSeek 使用 OpenAI-compatible Chat Completions。
- Phase 1 DeepSeek 结构化结果使用 ToolStrategy，Phase 2 使用 function calling；两者均保持原有工具、评分和审计边界。
- 所选供应商缺少 Key 时明确返回 503，不回退到另一供应商或 Mock；健康检查返回当前所选模型。
- 增加供应商参数、Key 校验、DeepSeek API 错误路径测试及可选真实 Tool Calling smoke test，并同步更新配置样例与 README。
- 40 项不产生 API 费用的离线回归测试通过；3 项 OpenAI Live smoke test 独立保留，当前环境 Key 无效时不计入离线门槛。
- DeepSeek Live smoke test 的启用条件复用项目 Settings，支持从 `.env` 或系统环境变量安全读取 Key，不输出密钥内容。
- 已真实调用 `deepseek-v4-pro` 完成 Phase 1 Tool Calling 与结构化调查 smoke test；当前 Key 无权访问 `deepseek-v4-flash`，需在 `.env` 中选择获授权模型。
- 已真实调用 `deepseek-v4-pro` 完成 Phase 2 验证：确定性评分后成功生成结构化 narrative，全部 evidence 引用均通过 `factor_id` 校验，MEDIUM 工作流成功 interrupt 并以同一 `thread_id` 经人工 APPROVE 恢复为 COMPLETED。

### 2026-12-13 — DeepSeek 配置改为 config.json

- 按 DeepSeek 官方最新文档，默认模型改为 `deepseek-flash`（当前由 DeepSeek-V4.1-Flash 提供服务），Base URL 可配置以支持第三方转发 Key。
- 新增项目根目录 `config.json` 配置源（优先级：显式参数 > config.json > 环境变量 > .env），提供 `config.example.json`，真实 `config.json` 已加入 `.gitignore`。
- 显式传递 `extra_body={"thinking": {"type": ...}}`，默认关闭思考模式：思考模式下多轮 Tool Calling 需回传 `reasoning_content`，LangChain Chat Completions 客户端不支持；开启时传递 `reasoning_effort`。
- 离线测试通过 autouse fixture 隔离本地 `config.json`；42 项离线测试、ruff、mypy 通过。
- `deepseek_reasoning_effort` 按官方文档接受 minimal/low/medium/high/xhigh/max/ultra，由服务端映射。
- 已通过第三方转发 Base URL 真实调用 `deepseek-flash`，Phase 1 Tool Calling 与 Phase 2 interrupt/resume 两项 Live smoke 通过。

### 2026-12-13 — D1 真实规模数据层

- 下载 Sparkov 数据（HF 镜像，CC0）：1,048,575 行、965 名用户、6,006 笔欺诈、2019-01 至 2020-03；该镜像经 Excel 截断且卡号有精度损失（21 个撞号），改用姓名+生日+邮编哈希识别用户。
- 新增 `data_builder.py` 与 `fraud-detection data build/stats`：抽样 300 名用户，以 2019-10-01 切分 history/replay，删除个人字段，叠加固定种子的设备/境外 IP 合成层，标注 `stolen_card`、`account_takeover`，注入 `card_testing_probe` 与三类合法误报陷阱。
- 默认构建结果：315,436 笔交易（history 193,986 / replay 121,450），欺诈 1,939 笔，其中 replay 762 笔；403 台设备、693 个商户、7 个 `replay_*` 场景；数据库约 122MB，构建约 18 秒。
- 防泄漏：画像只用 history 中已确认合法交易；设备关联用户和商户欺诈率只用 history；`get_recent_transactions` 新增 `before` 参数，Phase 1/2 调查一律按交易时间点查询。
- 新增 `SqliteFraudRepository`（只读、每次调用独立连接）与 `build_repository` 工厂，`data_backend=json|sqlite` 可切换；JSON 夹具保留用于离线测试。
- 预留闭环与异步记忆接口：画像表含 `profile_version/as_of/updated_at`；工作流库新增 `feedback`（区分 `review_decision` 与 `confirmed_label`）和 outbox `events` 表，暂无写入方。
- 新增 8 项数据层测试（个人字段删除、构建确定性、切分与标签、画像/设备/商户统计不越过切分点、按时间点查询、SQLite 后端完整调查、缺库提示）；50 项离线测试、ruff、mypy 通过。
- 已知问题：一次离线全量测试出现过偶发失败，此后 55 次重跑未复现，原因待查（D2 再重跑 20 次仍未复现）。
- 已知限制：现有 `phase2-v1` 规则阈值按演示夹具设计，Sparkov 商户欺诈率普遍低于 8%，商户规则在真实数据上基本不触发，D2 重新校准。

### 2026-12-13 — D2 下钻工具、评分卡校准、路由与网关

- 新增 `features.py`：交易频率、试卡、国家/不可能旅行（国家中心点距离 ÷ 时间间隔 > 900 km/h）、设备关联、商户近期欺诈率，全部按 `at` 时间点查询，欺诈标签延迟 7 天才算确认；批量任务可复用连接，全网欺诈率按天缓存。
- 新增 5 个下钻 LangChain 工具（`build_drilldown_tools`），供 D3 子 Agent 使用。
- 新增 `scorecard.py`：15 个风险因子，用 history 分层样本（全部欺诈 + 全部误报陷阱 + 2 万笔加权抽样的普通交易）计算 lift 并换算权重，高风险商户类别也由数据选出（grocery_pos、misc_net、shopping_net）。
- 校准时修复两个问题：设备欺诈关联原先把受害者自己的手机算进去，导致 17% 的正常流量被硬规则拦截，改为只统计其他账户；合成层盗号 100% 来自团伙设备池、过于容易，改为 40% 使用一次性新设备。
- 阈值策略：放行阈值先满足漏放 ≤ 5%，若调查流量超过 10% 预算则上调；评分本身达不到 90% 拦截精度，因此只由硬规则自动拦截。校准结果带版本号存入 `scorecard_calibrations` 表，含阈值-漏放-调查量曲线。
- replay（校准未见过的 2019-10 之后数据）评估：91.1% 流量快速放行，其中漏掉 8.8% 欺诈；0.3% 流量被硬规则拦截，拦下 45.6% 欺诈，正常交易误拦 0；8.6% 流量进入调查，含 45.6% 欺诈（灰区欺诈率约 3.4%）。路由延迟 p50 1.5ms、p95 2.2ms。
- 新增 `route`、`eval route`、`data calibrate` 命令；`data build` 结束后自动校准。
- 新增 `gateway.py` 与 `POST /v3/transactions`：可选 API Key、金额与时间规范化后哈希、`transaction_id` 幂等（重放标记 `idempotent_replay`，内容不同返回 409，并发写入用 `INSERT OR IGNORE`）。已用 uvicorn + curl 实测首次请求、重试、篡改三种情况。
- 新增 10 项 D2 测试；60 项离线测试、ruff、mypy 通过，连续 20 次重跑无失败。

### 2026-12-15 — D3 多 Agent 调查

- 新增 `investigation.py`：LangGraph 图 `plan → Send×N run_expert → assess_coverage`，未覆盖领域带反馈补查，最多 2 轮，整体时间预算 120 秒（截止时间用墙钟时间，便于 D4 接入 checkpoint）。
- 4 个领域专家，各自只拿到本领域工具；工具通过闭包绑定被调查交易，无参数，模型只能选择查哪一项。
- 证据账本：每次工具调用生成 `evidence_ref`，路由因子以 `route:<factor_id>` 作为可引用证据；引用不存在或为空的发现被丢弃并计入 `rejected_findings`。
- 专家用手写有界循环（每专家 ≤3 次工具调用，超限后只绑定 `SubmitFindings` 并 `tool_choice=required`）；查阅源码确认 `ToolCallLimitMiddleware` 在不指定工具名时会统计结构化输出那次调用，因此未采用。
- 降级：专家异常 → `FAILED`，超时 → `TIMEOUT`，下一轮带失败反馈重试；主管失败退回确定性规划；报告记录 `degraded_reasons`。配置错误（缺 Key）仍直接抛出。
- 报告包含规划、每轮专家报告与证据、覆盖率、收敛原因、LLM/工具调用次数、token 用量（`get_usage_metadata_callback`）、耗时。
- 新增 `investigate-v3` 命令（实时打印规划、专家发现、收敛）和 `case_search.py`（RAG 扩展口，不实现）。
- 新增 8 项离线测试（引用校验、工具绑定时间点、用脚本化假模型测试工具预算与强制提交、Mock 全流程覆盖、失败/超时重试降级、主管回退与轮数上限、缺 Key 报错）和 1 项 DeepSeek 真实调用测试；68 项离线测试、ruff、mypy 通过。
- DeepSeek `deepseek-flash` 实测：盗号场景 1 轮完成，7 次 LLM 调用、约 9.8k tokens、约 10 秒，行为专家发现了路由规则没有覆盖的证据（近 10 笔交易都用另一台手机）；误报陷阱场景能找到反向证据。8 笔灰区交易抽样：0 降级、0 引用被丢弃、覆盖率均为 100%，平均约 9k tokens、14 秒。
- 已知问题：引用校验只检查 ref 是否存在；实测有结论引用了错误的工具结果（地理专家把不可能旅行的计算归到用户画像 ref 上），留给 D4 Critic。

### 2026-12-16 — D4 融合、复核与决策闭环

- 新增 `fusion.py`：`fusion-v1` 确定性融合，领域封顶（风险 25 / 反向 15）与总幅度 ±30；引用路由因子的发现视为复述不计分；调查降级时保留路由分并转人工。四档决策：放行 / OTP / 拒绝（还要求覆盖率 ≥ 75%）/ 人工，阈值可配置。
- 新增 `critic.py`：规则核对结论中的数字是否在被引用证据中（结论侧严格提取，证据侧宽松提取；窗口、分位数等系统常量与倍数、百分比等派生量不核对）；live 模式加独立 LLM 复核员，问题需归类，且不能引用不存在的发现。实质性检验：去掉被质疑的发现重新融合，档位改变才升级人工；复核失败按质疑处理。
- 新增 `decision.py`：LangGraph `investigate → fuse → critique → decide → otp_challenge / human_review → finalize`，`AsyncSqliteSaver` checkpoint；`accept`（同步登记）与 `execute`（运行图）拆分，避免客户端轮询时出现 404 的竞态；原子 claim 防止重复恢复；FAILED 从断点续跑；状态中只存 JSON 值，避免 checkpoint 反序列化自定义类型的告警。
- 完成时决策记录、`feedback`、`events` outbox 同事务写入；`feedback` 表做加列迁移（兼容 D1 已创建的旧表），DDL 从 `WorkflowStore` 移到 `DecisionStore`。
- 新增 `feedback.py`（真实标签回填与按来源统计）、`decide` / `resume` / `reviews` / `feedback backfill|stats` 命令、`/v3/investigations/*` 与 `/v3/reviews` API；网关对灰区交易在后台启动调查。
- DeepSeek 实测中发现并修复：LLM 复核员误报多（未把交易本身作为已知事实、把认为成立的结论也列出来），导致 4 笔全部转人工；专家复述路由因子时引用工具证据造成重复计分，把两个误报陷阱从 29 / 33 分推到 41 / 51 分；规则核对中时间戳数字提取不一致。修复后两个误报陷阱被正确放行，账户被盗场景 79 分转人工复核。
- 真实服务 + curl 验证：网关立即返回待调查 → 后台调查约 12 秒 → 融合 71-16=55 → 待 OTP → 提交 OTP 失败 → 拒绝；重复提交返回 409；反馈与 outbox 事件已写入。
- 新增 16 项离线测试（融合计分、档位映射、规则核对分类、LLM 复核员不能凭空引用、实质性检验、自动放行写入反馈与 outbox、OTP 跨实例恢复与重复提交、人工复核与幂等、FAILED 续跑、标签回填统计、API 后台调查全链路）与 1 项 DeepSeek 真实调用测试；84 项离线测试、ruff、mypy 通过，连续 15 次重跑无失败。

### 2026-12-21 — D5 评估与 Langfuse 追踪

- 新增 `evaluation.py` 与 `eval agents` / `eval report` 命令：从 replay 灰区分层抽样（欺诈 / 正常各半，正常中约 1/3 为误报陷阱），同一批交易跑纯规则、单 Agent、多 Agent、多 Agent + Critic；OTP 与人工复核用共同随机数模拟；按真实交易金额计算期望成本，并按灰区真实欺诈率（约 3.4%）重新加权；Wilson 置信区间；逐笔 JSONL 可续跑；保存完整报告，可离线按不同融合版本重算；样本内阈值扫描。
- 新增 `SingleAgentInvestigator`：与多 Agent 使用相同的工具、证据账本、引用校验和总工具预算，用于隔离"拆分为专家"这一变量。
- 共 4 轮 DeepSeek 真实评估（120 + 3 × 200 笔，0 失败），由评估驱动做了三次修正：fusion-v2（反向证据只能抵消本领域风险，修复一笔 $1,075 的盗刷被放行）；专家按领域隔离信息 + fusion-v3（每个领域一票，修复同一事实被多位专家重复计分）；逐条解析专家提交（降级率从 6.5% 降到 0）。
- 最终结果（d5-final，200 笔）：单 Agent 拦截率 96%、误拒率 3%、每笔 $1.61，比纯规则（$2.73）显著节省 $1.12，95% CI [−2.42, −0.06]；多 Agent 每笔 $3.43，比单 Agent 显著多 $1.82，CI [+0.70, +3.17]；Critic 对成本没有显著影响，但人工复核率从 12% 增加到 22%。如实记录：同配置两次运行之间，多 Agent 的误拒率在 6% 和 10% 之间波动，与单项改动的效果大小相当。
- 新增 `tracing.py`：Langfuse 5.x，key 从 `config.json` 读取；在最外层挂 `CallbackHandler`，每笔交易一条 trace（`session_id` = 交易 ID）；上报内容经过与日志相同的脱敏；用 OpenTelemetry 内存导出器离线验证了 span 生成与卡号脱敏。
- 新增 `DecisionService.recover_stuck` 并在 API 启动时调用：停在 `INVESTIGATING` / `RESUMING` 的记录从 checkpoint 续跑，没有 checkpoint 的标为 FAILED。
- 新增 `investigator` 配置（`multi_agent` / `single_agent`）；新增 `build_llm_critic`，供决策服务与评估共用。
- 新增 `docs/evaluation.md`（方法、结果、迭代过程、结论与局限）。
- 新增 14 项离线测试（成本模拟、Wilson 区间、加权汇总、阈值扫描、分层抽样与续跑、单 Agent 归因、Langfuse 关闭与脱敏、恢复中断任务、信息隔离视图、离线重算、逐条解析、调查器切换）；98 项离线测试、ruff、mypy 通过。

### 2026-12-23 — 默认单 Agent 与 Critic 收紧

- 按用户决定，决策工作流默认 `investigator: single_agent`，多 Agent 保留为可选项与对照组。
- Critic 收紧：只复核关键发现（逐条去掉后重新融合，分数变化才算关键；`critic_scope: decisive|all`），无关键发现时跳过 LLM；"引用错位"与 LLM "夸大"类问题只记录不升级；规则核对容忍近似值（"约 / 近 / 超过"后的数字、20 以上 2% 取整误差）；复核员提示词要求只报告事实错误。
- 评估新增 `single_agent_critic` 方案；离线重算可按 Critic 范围过滤已存问题；汇总跳过记录中没有的方案。
- 真实评估 d5-critic（同一批 200 笔，0 失败）：Critic 提出问题的交易比例从 98.5% 降到 39.5% / 45.5%，实质性问题比例从 18.5% 降到 8.5% / 5.5%，额外 tokens 约减少 70%；默认配置拦截率 96%、误拒率 2%、每笔 $1.81。"单 Agent 显著优于纯规则"和"多 Agent 显著比单 Agent 贵"在第二次独立运行中再次成立。
- `docs/evaluation.md` 增加第 5 节（默认配置与 Critic 收紧）并更新结论；README 更新评估表与 Critic 说明。
- 新增 2 项测试（关键发现与限定范围复核、近似值与升级策略）；100 项离线测试、ruff、mypy 通过。

### 2026-12-23 — D6 审核工作台、Docker 与 Langfuse 自托管

- 新增 `workbench.py`（Streamlit，只调用 HTTP API）：提交交易并轮询后台调查、待处理队列（OTP 与人工复核操作）、最近决策详情（路由因子、各领域发现与证据原文、融合分解、Critic 复核、原始 JSON）、评估结果（单系列条形图，配色经 dataviz 校验脚本验证，附数据表）。
- API 新增 `/v3/scenarios`、`/v3/decisions`、`/v3/evaluations`、`/v3/evaluations/{run}` 只读接口（防路径穿越）；`ui` 依赖组纳入默认安装组。
- 新增 `Dockerfile`（单镜像运行 API 与工作台）、`.dockerignore`、`docker-compose.yml`（只读挂载 config.json 与数据库，checkpoint / 审计 / 日志用命名卷）、`docker-compose.tracing.yml`（Langfuse v4 精简自托管，内部数据库不映射主机端口，无界面初始化演示 key）。
- 配置优先级调整为：环境变量 > config.json > .env，使 Compose 能覆盖容器相关的值；用户本机未设置这些环境变量，行为不变。
- 用 chrome-devtools 实际操作验证：本地与 Docker 中提交灰区交易 → 后台调查 → 人工复核拒绝 / OTP 失败拒绝；评估页图表与表格；Langfuse 中每笔决策一条 trace（22 个观测点：图节点、9 次工具调用、4 次 LLM 调用、OTP 中断）。
- 修复两个由真实运行发现的问题：卡号脱敏把校准版本号 `scorecard-20261213135249` 误判为卡号（改为 Luhn 校验并排除"字母-"开头的标识符）；单 Agent 的总结在每个领域重复显示、规划文字仍写"基线"。
- trace 名称由默认的 `LangGraph` 改为 `fraud-decision`。
- 新增 3 项测试（环境变量覆盖 config.json、Luhn 脱敏、工作台只读接口）；103 项离线测试、ruff、mypy 通过。

### 2026-12-23 — D7 文档与求职材料

- README 重写为项目首页：一句话定位、演示 GIF（用工作台真实操作截图合成）、5 条亮点、Mermaid 架构图、一笔交易的完整旅程（与 GIF 中那次真实运行一一对应）、评估表与修正过的 4 个问题、macOS / Linux 快速开始（数据下载、构建、配置、Docker）、设计取舍、项目结构、局限。
- 原 README 中各阶段的细节整理为 `docs/design.md`（模块地图、配置表、数据与防泄漏、路由、调查器、融合与决策、可观测性、工作台与 Docker、命令速查、API 与错误语义、早期接口、测试），PowerShell 命令全部改为 bash，并修正了在 sqlite 数据源下无法运行的旧示例。
- 新增 `docs/interview.md`：30 秒 / 2 分钟介绍、简历要点、15 个高频追问的回答要点、薄弱点的如实回答方式、5 分钟演示脚本。
- 核实路由延迟：本机预热后约 1.2ms（批量 p50 1.5ms），Docker on macOS 约 6~14ms，首次调用冷启动更慢；文档按实测数字表述。
