最容易理解的顺序不是从 API 一路追到底，而是：

> 先理解“数据长什么样” → 再理解“Graph 怎么决策” → 再理解“暂停/恢复如何运行” → 最后看 API 和数据库细节。

## 推荐阅读顺序

### 1. 先用测试建立整体行为认知

先读 [test_phase2.py (line 41)](D:/python-ai/fraud-detection/tests/test_phase2.py:41)，不要一开始钻进实现细节。

建议按这些测试阅读：

1. `test_low_and_high_complete_automatically`
   - 理解 LOW/HIGH 自动完成。
2. `test_medium_interrupt_query_list_and_approve`
   - 理解 MEDIUM 暂停、查询和恢复。
3. `test_override_score_can_disagree_with_action`
   - 理解人工决定可以覆盖规则结果。
4. `test_pending_can_resume_after_application_restart`
   - 理解 SQLite checkpoint 的价值。
5. `test_failed_workflow_retries_same_thread`
   - 理解 FAILED 和 retry。
6. `test_sse_exposes_curated_workflow_events`
   - 理解对外事件模型。

读完先形成这张心智图：

```
提交交易
   ↓
并行查询 4 类数据
   ↓
生成风险因子
   ↓
规则计算风险分
   ↓
LLM 解释风险因子
   ↓
校验证据引用
   ↓
LOW  → ALLOW → 完成
HIGH → BLOCK → 完成
MEDIUM → interrupt → 等待人工
                         ↓ resume
                  应用人工决定 → 完成
```

------

### 2. 阅读 Phase 2 的业务模型

接着读 [phase2_models.py (line 31)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_models.py:31)。

重点按这个顺序：

- `RiskFactor`
- `NarrativeEvidence`
- `InvestigationNarrative`
- `WorkflowStatus`
- `ReviewAction`
- `ReviewRequest`
- `ReviewDecision`
- `WorkflowResult`
- `WorkflowStreamEvent`

最重要的三个概念：

#### `RiskFactor`

规则计算产生的不可变事实，例如：

```
factor_id = device_compromised
score_delta = 45
source_tools = ["check_device"]
```

它是 Phase 2 的证据与评分基础。

#### `InvestigationNarrative`

LLM 只能输出：

- 中文摘要
- 对已有 `factor_id` 的引用

LLM 不能输出或修改风险分。

#### `WorkflowResult`

这是 API 返回、数据库索引和业务查询共同使用的最终视图。

------

### 3. 阅读 Graph 的状态定义和整体拓扑

打开 [phase2_graph.py (line 56)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_graph.py:56)，先不要逐行看节点实现。

先看：

- `FraudState`
- `COLLECTION_NODES`
- `WORKFLOW_NODES`
- `build_phase2_graph()` 最后约 30 行

尤其是 [Graph 边的定义 (line 521)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_graph.py:521)：

```
for node in COLLECTION_NODES:
    builder.add_edge(START, node)

builder.add_edge(list(COLLECTION_NODES), "derive_risk_factors")
builder.add_edge("derive_risk_factors", "calculate_score")
builder.add_edge("calculate_score", "generate_explanation")
builder.add_edge("generate_explanation", "validate_evidence")
```

这段最能说明 Graph 的结构：

```
                 collect_user_profile
                /
START ────────── collect_recent_transactions
                \
                 collect_device
                \
                 collect_merchant
                         ↓
              derive_risk_factors
```

`builder.add_edge(list(COLLECTION_NODES), ...)` 表示四个节点都完成后才允许进入风险因子节点。

------

### 4. 阅读确定性规则

然后读 [derive_factors() (line 177)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_graph.py:177)。

这是 Phase 2 最核心、也最值得仔细阅读的函数。

建议逐类看：

1. 基础分
2. 用户画像缺失
3. 金额倍数
4. 跨币种处理
5. 国家异常
6. 历史交易缺失
7. 设备缺失、受损、新设备、高风险设备
8. 商户欺诈率
9. 最终分数截断

理解这里后，你就会清楚：

> Phase 2 的风险分不是 LLM“思考”出来的，而是这些规则的 `score_delta` 相加得到的。

接着看 Graph 内的 `calculate_score` 节点，它主要做：

```
score = min(100, max(0, sum(factor.score_delta ...)))
```

然后调用现有的 30/70 风险等级映射。

------

### 5. 阅读 LLM 被限制在哪里

继续在 [phase2_graph.py (line 80)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_graph.py:80) 看：

1. `NarrativeGenerator`
2. `MockNarrativeGenerator`
3. `LiveNarrativeGenerator`
4. `build_narrative_generator`
5. `validate_narrative`

重点是 [validate_narrative() (line 384)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_graph.py:384)。

它会检查 LLM 引用的每个 `factor_id` 是否确实存在：

```
LLM 引用不存在的 factor_id
             ↓
validate_evidence 失败
             ↓
工作流变成 FAILED
```

因此职责边界是：

| 内容               | 来源                    |
| ------------------ | ----------------------- |
| 风险事实           | Tool 和规则节点         |
| 分数增量           | 确定性规则              |
| 最终风险分         | `calculate_score`       |
| 中文摘要           | LLM                     |
| 证据描述           | LLM，但必须引用已有因子 |
| ALLOW/REVIEW/BLOCK | 应用规则或人工审核      |

------

### 6. 阅读中断、路由和恢复节点

仍在 `build_phase2_graph()` 内，重点找这些内部节点：

- `route_decision`
- `human_review`
- `apply_review`
- `finalize`

核心逻辑：

```
score < 30
  → finalize

score >= 70
  → finalize

30 <= score < 70
  → human_review
  → interrupt(...)
```

`human_review` 执行 `interrupt()` 后，Graph 不会在那里循环等待。

它会：

1. 保存 checkpoint；
2. 结束当前 Graph 调用；
3. 由 Service 返回 `PENDING_REVIEW`；
4. 后续收到 `Command(resume=...)` 时继续执行；
5. 进入 `apply_review`。

这是理解 Phase 2 人工复核的关键。

------

### 7. 阅读 Service 编排层

接下来读 [phase2_service.py (line 52)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_service.py:52)。

推荐顺序：

1. `initialize()`
2. `stream_start()`
3. `stream_resume()`
4. `stream_retry()`
5. `_execute()`
6. `_transition()`
7. `_result_from_state()`

#### `initialize()`

负责：

- 初始化应用表；
- 打开 `AsyncSqliteSaver`；
- 编译带 checkpointer 的 Graph。

#### `stream_start()`

负责：

- 生成 `thread_id`
- 创建 `workflow_runs`
- 初始化 `FraudState`
- 调用 `_execute`

#### `stream_resume()`

重点看：

```
Command(resume=request.model_dump(...))
```

这就是恢复 `interrupt()` 的输入。

#### `_execute()`

这是整个运行时中心，负责：

- 调用 `graph.astream_events()`
- 将原始事件映射为业务 SSE
- 记录状态迁移
- 检查 Graph 是否存在 interrupt
- 构造 `PENDING_REVIEW` 或 `COMPLETED`
- 捕获异常并保存 `FAILED`

这部分最长，建议分三遍读：

1. 正常事件映射；
2. interrupt 和成功完成；
3. 异常与 FAILED。

------

### 8. 阅读 SQLite 应用索引

再读 [workflow_store.py (line 26)](D:/python-ai/fraud-detection/src/fraud_detection/workflow_store.py:26)。

注意这里有两套数据，容易混淆：

```
同一个 SQLite 文件
├── LangGraph checkpoint 表
│   └── 保存 Graph 内部执行状态
│
├── workflow_runs
│   └── 保存可查询的业务状态
│
└── review_decisions
    └── 保存人工审核记录
```

`WorkflowStore` 不是自己实现 LangGraph checkpoint，而是负责业务索引。

重点关注：

- `setup`
- `create_run`
- `update_run`
- `claim`
- `record_review`
- `get_result`
- `list_pending`

其中 `claim` 最关键，它使用条件更新实现状态占用：

```
PENDING_REVIEW → REVIEWING
FAILED         → RETRYING
```

如果状态已经被其他请求修改，更新失败并返回 409，从而防止重复恢复。

------

### 9. 最后阅读 API

最后读 [api.py (line 149)](D:/python-ai/fraud-detection/src/fraud_detection/api.py:149)。

JSON API 顺序：

1. `POST /v2/investigations`
2. `GET /v2/investigations/{thread_id}`
3. `GET /v2/reviews`
4. `POST .../resume`
5. `POST .../retry`

SSE API 顺序：

1. `phase2_sse`
2. `phase2_streaming_response`
3. `/stream`
4. `/resume/stream`
5. `/retry/stream`

API 层本身业务很少，主要负责：

- 请求校验；
- HTTP 状态码；
- 异常映射；
- SSE 编码。

因此把它放在最后读，会比一开始从路由不断向下跳转容易很多。

## 最短阅读路线

如果时间只有 30 分钟，按这个顺序：

1. [test_phase2.py (line 41)](D:/python-ai/fraud-detection/tests/test_phase2.py:41)
2. [phase2_models.py (line 31)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_models.py:31)
3. [Graph 拓扑 (line 521)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_graph.py:521)
4. [derive_factors (line 177)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_graph.py:177)
5. [validate_narrative (line 384)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_graph.py:384)
6. [Phase2Service (line 52)](D:/python-ai/fraud-detection/src/fraud_detection/phase2_service.py:52)
7. [WorkflowStore (line 26)](D:/python-ai/fraud-detection/src/fraud_detection/workflow_store.py:26)
8. [V2 API (line 149)](D:/python-ai/fraud-detection/src/fraud_detection/api.py:149)

一句话概括各层职责：

```
models：定义业务语言
graph：定义决策过程
service：负责运行、暂停、恢复和事件
store：负责业务状态持久化与并发保护
api：负责 HTTP/SSE 协议
tests：定义系统应该如何表现
```