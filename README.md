# 信用卡欺诈调查 Agent

用 LangGraph 构建的信用卡欺诈**调查**系统：毫秒级规则路由处理绝大多数交易，只有说不清的灰区交易才交给 LLM Agent 取证；Agent 只陈述带证据引用的事实，**分数由确定性公式计算，最终决定由规则、OTP 或人工做出**。全流程可追踪、可中断恢复、可离线评估。

> 仅用于学习与演示：数据为公开的模拟数据集加合成层，所有结论都是调查建议，不构成真实金融决策。

![演示：提交一笔"账户被盗"交易 → 后台调查 → 证据、融合分解与复核](docs/images/demo.gif)

## 亮点

- **"LLM 不拍板"的分层架构**：91% 的流量由毫秒级评分卡直接放行，0.3% 被硬规则拦截，只有约 8.6% 的灰区交易进入 Agent 调查。评分卡的权重与阈值都用历史数据校准，并在校准时没见过的回放数据上验证。
- **可验证的证据链**：Agent 的工具在调查开始时就绑定了交易和时间点，看不到未来数据；每条结论都必须引用真实的工具结果编号，否则被丢弃；独立的 Critic 逐条核对数字与证据，只有在"去掉可疑结论会改变决策"时才升级为人工复核。
- **评估驱动的设计**：在同一批 200 笔灰区交易上做成对对照实验。单 Agent 比纯规则每笔期望成本显著节省约 $1.1~1.2，**多 Agent 反而显著更贵**，这个结论在两次独立运行中都成立。评估过程中定位并修正了 4 个设计缺陷，完整记录在 [评估报告](docs/evaluation.md) 中。
- **生产化细节**：网关幂等、OTP 与人工复核用 LangGraph `interrupt` + SQLite checkpoint 实现（重启后可恢复，状态通过原子 claim 防止重复提交）、运行时失败自动降级并从断点续跑、决策记录 / 反馈 / outbox 同事务写入、Langfuse 追踪与脱敏、Docker Compose 一键启动。
- **工程质量**：103 项离线测试（LLM 交互用脚本化的假模型测试），另有 DeepSeek 真实调用测试；mypy strict、ruff 全部通过。

## 架构

```mermaid
flowchart LR
    T[交易] --> G[网关<br/>鉴权 · 规范化 · 幂等]
    G --> R{评分卡路由<br/>~1ms}
    R -- "91% 低风险" --> A[放行]
    R -- "硬规则 0.3%" --> B[拦截]
    R -- "灰区 8.6%" --> I

    subgraph W[决策工作流 · LangGraph + checkpoint]
        I[调查 Agent<br/>绑定时间点的工具 · 证据引用] --> F[确定性融合<br/>fusion-v3]
        F --> C[Critic<br/>规则 + LLM · 只能升级]
        C --> D{四档决策}
        D -- "< 40" --> A2[放行]
        D -- "40–69" --> O[OTP 验证<br/>interrupt]
        D -- "≥ 85 且证据充分" --> B2[拒绝]
        D -- 其余 --> H[人工复核<br/>interrupt]
    end

    W --> FB[(决策记录 · feedback · outbox<br/>同一事务)]
    FB --> E[标签回填 · 离线评估]
    W -.-> L[Langfuse 追踪]
```

## 一笔交易的旅程

用户 `u_6e622c35b3` 平时每笔消费约 69 美元，95% 的消费不超过 158 美元。凌晨 0:51，这个账户在一台从没见过的设备上刷了 270 美元：

1. **路由（1ms 级）**：命中"金额超过 95 分位 +25"、"深夜 +13"、"高风险商户类别 +10"、"设备首次被该用户使用 +33"，共 81 分。没有命中硬规则，判为灰区，网关立即返回 `PENDING_INVESTIGATION`。
2. **调查（约 10 秒）**：Agent 自主选择了 9 次工具调用。它确认了设备是第一次被该用户使用，也找到了反向证据：前 60 分钟没有小额试卡、交易频率正常、这台设备没有关联其他账户。每条结论都附带证据编号，例如 `device#2`、`route:device_new_for_user`。
3. **融合**：只计新证据，且反向证据只能抵消本领域的风险，得到融合分 81。
4. **Critic**：发现其中一条结论"上一笔交易在美国、无不可能旅行"引用的地理证据是空的；去掉它后融合分变为 85，会跨过自动拒绝的阈值，因此升级为**人工复核**。
5. **人工复核**：分析员在工作台查看完整的证据链后拒绝交易。决策记录、反馈和 outbox 事件在同一事务中写入；之后真实标签回填，用于统计这一类决策的准确率。

## 评估结果

200 笔灰区交易，欺诈与正常各半，模型为 `deepseek-flash`。成本已按灰区真实欺诈率（3.4%）重新加权：

| 方案 | 欺诈拦截率 | 正常误拒率 | 人工复核率 | 期望成本/笔 | tokens/笔 | p50 延迟 |
|---|---|---|---|---|---|---|
| 纯规则 | 90.0% | 3.0% | 13.1% | $2.73 | 0 | 0 |
| 单 Agent | 96.0% | 2.0% | 10.6% | $1.52 | 7.7k | 7.5s |
| **单 Agent + Critic（默认）** | **96.0%** | **2.0%** | 12.0% | **$1.81** | 8.9k | 8.8s |
| 多 Agent | 94.0% | 8.0% | 15.3% | $3.17 | 9.8k | 7.6s |
| 多 Agent + Critic | 95.0% | 8.0% | 19.4% | $3.23 | 11.2k | 9.1s |

评估中发现并修正的问题：

1. **跨领域的反向证据抵消**：一笔 1075 美元的盗刷，因为"设备正常""国家正常"被拉低分数后放行。修正为反向证据只能抵消本领域的风险。
2. **多 Agent 共享上下文导致重复计分**：同一事实被三位专家各说一遍，融合时被算了三次。修正为按领域隔离信息，并且每个领域只计一票。
3. **结构化输出的脆弱解析**：一条格式错误导致整份结论作废，6.5% 的调查因此降级。修正为逐条解析后，降级率降到 0。
4. **Critic 误报过多**：起初 98.5% 的交易被它挑出问题。修正为只复核关键发现、只因事实性错误升级。

完整的方法（分层抽样、共同随机数、Wilson 区间、成对 bootstrap）、迭代过程与局限见 [docs/evaluation.md](docs/evaluation.md)。

## 快速开始（macOS / Linux）

需要 [uv](https://docs.astral.sh/uv/)；它会自动准备 Python 3.12。

```bash
uv sync

# 1. 构建数据集（下载约 110MB，构建与校准约 1 分钟）
mkdir -p data/raw/sparkov
curl -L -o data/raw/sparkov/sparkov.zip \
  https://huggingface.co/datasets/santosh3110/credit_card_fraud_transactions/resolve/main/credit_card_fraud_transactions.zip
unzip -o data/raw/sparkov/sparkov.zip -d data/raw/sparkov
uv run fraud-detection data build --source data/raw/sparkov/credit_card_fraud_transactions.csv

# 2. 配置：复制模板，填写 deepseek_api_key；没有 Key 时把 agent_mode 改为 "mock"
cp config.example.json config.json

# 3. 试一笔完整决策
uv run fraud-detection decide --scenario replay_account_takeover

# 4. 启动 API 与审核工作台
uv run uvicorn fraud_detection.api:app --port 8000
uv run streamlit run src/fraud_detection/workbench.py      # 另开终端，访问 http://localhost:8501
```

国内网络可以把下载地址里的 `huggingface.co` 换成 `hf-mirror.com`。

也可以用 Docker（同样需要先完成第 1、2 步）：

```bash
docker compose up -d --build                                                        # API :8000 + 工作台 :8501
docker compose -f docker-compose.yml -f docker-compose.tracing.yml up -d --build    # 再加自托管 Langfuse :3000
```

![Langfuse 中一笔决策的完整调用树](docs/images/langfuse-trace.png)

## 设计取舍

| 问题 | 选择 | 理由 |
|---|---|---|
| LLM 要不要打分？ | 不打分，只陈述带引用的事实 | LLM 打分不可复现、无法解释；分数交给确定性公式，评估和审计才有依据 |
| 单 Agent 还是多 Agent？ | 默认单 Agent，多 Agent 作为可选项 | 对照实验显示，多 Agent 在本数据上误拒更多、成本更高；它的优势（证据更细）没有转化为决策收益 |
| 为什么不用 `ToolCallLimitMiddleware`？ | 自己写有界工具循环 | 查阅源码后确认，它会把结构化输出那次调用也计入上限，导致结论提交被拦下 |
| Critic 可以改分吗？ | 不能，只能升级为人工复核 | 判官和打分者分离；只有质疑会改变档位时才升级，避免小问题把流量都推给人工 |
| 要不要做 RAG？ | 不做，只预留 `CaseSearchPort` 接口 | 证据以结构化数据为主，按时间点查询的工具比向量检索更准；非结构化数据多时再接入 |
| 怎么防止看到未来数据？ | 所有工具绑定交易时间点；画像只用历史段的合法交易；标签延迟 7 天确认 | 回放评估如果能看到未来数据，结论就没有意义 |

更多细节（配置项、数据构建、特征与评分卡、调查器、融合公式、中断恢复、API 与错误语义）见 [docs/design.md](docs/design.md)。

## 项目结构

```text
src/fraud_detection/
├── data_builder.py   features.py   scorecard.py   router.py   gateway.py      # 数据与毫秒级路由
├── investigation.py  fusion.py     critic.py      decision.py                 # 调查、融合、复核、决策工作流
├── evaluation.py     feedback.py   tracing.py                                 # 评估、反馈闭环、追踪
├── api.py            cli.py        workbench.py                               # FastAPI、Typer、Streamlit
└── agent.py  phase2_*.py  service.py                                          # 早期阶段（/v1、/v2）
docs/   evaluation.md   design.md   interview.md   images/
```

## 局限

- 数据是模拟的：Sparkov 加上固定种子的合成设备层，部分信号比真实世界更干净；OTP 与人工复核在评估中是模拟的。
- 每类样本 100 笔，置信区间仍然较宽；LLM 在不同运行之间有明显波动。阈值扫描是样本内结果，未经新样本验证。
- 融合权重是人为设定的，没有从数据中学习；没有 ML 模型。
- 单进程、单 worker：后台调查运行在进程内，checkpoint 存在 SQLite。多实例部署需要外部任务队列和 Postgres checkpointer。

项目的演进过程与迭代记录见 [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md)。
