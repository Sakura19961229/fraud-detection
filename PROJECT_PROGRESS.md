# 信用卡欺诈调查项目规划与进度

## 项目背景

系统接收一笔新信用卡交易，利用用户历史交易、商业数据和其他可用证据判断是否存在欺诈风险。长期目标不是让 LLM 直接猜测欺诈，而是形成“数据查询、证据链、受控工作流、确定性评分、人工反馈”的可审计风控调查系统。

当前项目是本地 PoC。所有 ALLOW、REVIEW、BLOCK 均为调查建议，不构成真实金融决策。

## 总体规划

| 阶段 | 目标 | 主要交付物 | 状态 |
|---|---|---|---|
| Phase 0 | 建立 Agent 可查询的数据基础 | 领域模型、本地夹具、仓储接口、4 个 Tools | 已完成 |
| Phase 1 | 跑通单 Agent 工具调查 | Mock/Live Investigator、结构化结果、CLI、API、日志审计 | 已完成 |
| Phase 2 | 引入显式受控工作流 | StateGraph、调查/评分/决策节点、人工复核节点 | 已完成 |
| Phase 3 | 拆分领域专家 | 行为、设备、地理、商户 Agent 与证据聚合 | 未开始 |
| Phase 4 | 利用非结构化数据 | 案例/投诉文档、检索、RAG Tool、引用来源 | 未开始 |
| Phase 5 | 引入风险模型 | 特征层、ML 欺诈概率、规则/ML/LLM 融合 | 未开始 |
| Phase 6 | 生产化闭环 | 消息流、真实存储、认证、监控、反馈与评估 | 未开始 |

## 各阶段验收目标

### Phase 0：基础数据准备

- 交易、用户、历史交易、设备、商户和证据均有严格类型约束。
- 金额使用十进制定点，交易时间必须带时区。
- 本地 JSON 数据通过可替换仓储接口访问。
- 4 个只读 LangChain Tools 能返回数据或明确的缺失状态。
- 6 个内置场景覆盖低、中、高风险。

### Phase 1：单 Agent + Tool Calling

- Mock 模式无需 API Key 即可完整运行且结果稳定。
- Live 模式使用 `gpt-5.5`、OpenAI Responses API、LangChain `create_agent` 和 LangGraph runtime。
- Agent 输出结构化风险分、中文摘要和带来源的证据。
- 应用层使用 30/70 阈值计算风险等级和建议动作。
- CLI、FastAPI、控制台/文件日志与 JSONL 审计可用。
- 自动化测试覆盖场景、边界、接口、失败路径、日志和审计。

### Phase 2：显式 LangGraph 工作流

- 四路 Tool 节点并行收集用户画像、历史交易、设备和商户上下文，全部完成后再生成风险因子。
- `phase2-v1` 规则节点独立计算 0–100 分；LLM 只解释并引用现有 `factor_id`，校验失败即标记 FAILED。
- LOW/HIGH 自动完成；MEDIUM 使用 LangGraph `interrupt`、SQLite checkpoint 和同一 `thread_id` 暂停及恢复。
- 支持人工批准、拒绝和覆盖分数，完整保存原始决定与人工决定。
- 提供启动、状态查询、待审分页、恢复、失败重试的 JSON 与脱敏 SSE 接口。
- 工作流状态迁移和最终调查分别审计，应用重启后可恢复本地暂停任务。

### Phase 3：Multi-Agent

- 按行为、设备、地理、商户领域拆分专家。
- Orchestrator 只做任务分派，Evidence Aggregator 负责去重和冲突处理。
- 使用评估集验证 Multi-Agent 相对单 Agent 的收益、延迟和成本。

### Phase 4：RAG

- 接入投诉、客服记录、商户材料和历史欺诈案例。
- 每条非结构化证据必须保留文档来源与定位信息。
- 防止检索内容覆盖系统规则或注入工具指令。

### Phase 5：ML 风险模型

- 从金额偏移、设备、地理、商户和历史行为构建稳定特征。
- ML 模型输出欺诈概率；LLM 负责调查和解释，不负责最终定价或授权。
- 建立离线指标、阈值评估、误报分析和模型版本追踪。

### Phase 6：生产化

- 对接消息流、数据库、缓存和真实风控情报服务。
- 增加认证、幂等、限流、超时预算、监控、告警和灾备降级。
- 接入人工裁决和真实欺诈标签，形成持续评估闭环。

## 已完成内容

- 初始化 Python 3.12 + uv 的 `src` 布局项目与依赖配置。
- 实现严格领域模型、JSON 仓储、4 个 LangChain Tools 和 6 个演示场景。
- 实现确定性 Mock Investigator 与 `gpt-5.5` Live Investigator。
- 实现固定 30/70 策略、结构化证据、完整结果元数据与 PoC 免责声明。
- 实现 Typer CLI、FastAPI 健康检查和同步单笔调查接口。
- 实现 SSE 单笔调查接口，支持调查开始、工具开始/结束、完整响应、错误和完成事件。
- 实现统一文本日志、文件轮转、敏感信息遮蔽和 JSONL 审计。
- 增加 pytest、ruff、mypy 配置以及功能、接口、日志、审计和 Live smoke 测试。
- 编写中文 README、环境配置样例与仓库持续维护规则。
- 实现显式 `StateGraph`、四路并行上下文收集、不可变风险因子和 `phase2-v1` 确定性评分。
- 实现 Mock/Live 结构化 narrative、`factor_id` 引用校验、30/70 决策路由和 MEDIUM 人工中断。
- 实现 `AsyncSqliteSaver` checkpoint、工作流索引/审核表、应用重启恢复及 FAILED 同线程重试。
- 实现 `/v2` JSON/SSE 启动、查询、待审分页、恢复和重试接口，以及状态迁移/最终结果双审计。
- Live LLM 增加统一供应商配置，可在 OpenAI `gpt-5.5` 与 DeepSeek 模型之间切换，Phase 1/2 共用模型工厂且不静默降级。

## 当前技术决策与限制

- Mock 为默认模式，Live 不会静默降级。
- 业务数据只来自版本化本地 JSON，不包含真实数据库、RAG、IP 情报或外部商业 API；SQLite 仅保存 Phase 2 checkpoint、索引和模拟审核数据。
- FastAPI 仅支持无认证的同步单笔请求，不支持批量、队列或后台任务。
- Mock 规则用于可重复演示，不是经过真实欺诈数据训练或校准的风险模型。
- `/v1` Live Agent 的风险分仍来自 LLM；`/v2` 的风险分完全来自版本化规则，LLM 只能解释既有风险因子。
- 日志和本地审计尚不具备生产环境的访问控制、加密、集中存储和保留策略。
- Phase 2 SQLite 限单进程、单 Uvicorn worker，checkpoint 未加密且只能保存本地模拟数据；生产多实例应迁移 PostgreSQL checkpointer。

## 下一步工作

1. 为 Phase 2 建立更大的带人工标签离线评估集，评估规则阈值、误报率和复核吞吐量。
2. 为 SSE 增加客户端断开监控、心跳、反向代理超时和慢消费者策略。
3. 设计 Phase 3 专家节点边界与证据聚合协议，并比较单工作流和 Multi-Agent 的成本/延迟。
4. 生产化前将 checkpoint 迁移到 PostgreSQL，并加入认证、加密、并发控制和数据保留/清理策略。
5. 为真实数据源定义端口适配器、认证方式、延迟预算和脱敏策略。
6. 配置有效 DeepSeek Key 时执行可选真实 API smoke test，持续验证工具调用及结构化输出兼容性。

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
