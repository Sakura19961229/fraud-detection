# 信用卡欺诈调查 PoC

这是一个使用 Python、LangChain/LangGraph 和 OpenAI 构建的信用卡欺诈调查概念验证项目。它实现了本地数据工具层（Phase 0）和单一调查 Agent（Phase 1），能够针对一笔新交易收集用户、历史交易、设备和商户证据，并输出结构化风险建议。

> 重要：本项目仅用于概念验证、教学和人工复核建议，不构成真实金融决策，不应直接用于批准或拒绝真实交易。

## 已实现能力

- 4 个只读 LangChain Tools：用户画像、近期交易、设备风险、商户风险。
- 基于 LangChain `create_agent`、运行于 LangGraph runtime 的单 Agent 调查流程。
- 默认确定性 Mock Agent，开箱即用且不产生 API 费用。
- Live 模式通过 OpenAI Responses API 调用 `gpt-5.5`。
- 固定风险策略：0–29 ALLOW、30–69 REVIEW、70–100 BLOCK，均只是建议。
- Typer CLI、FastAPI 同步单笔接口和 SSE 实时调查接口。
- 控制台与轮转文件日志、敏感内容遮蔽、独立 JSONL 调查审计。
- 6 个内置场景以及 pytest、ruff、mypy 质量门禁。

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

Agent 负责收集和解释证据并给出 0–100 风险分。风险等级和建议动作由应用层固定映射，模型不能改变阈值。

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
| `OPENAI_API_KEY` | 空 | 只在 live 模式要求 |
| `OPENAI_MODEL` | `gpt-5.5` | Live 模式模型 |
| `OPENAI_REASONING_EFFORT` | `medium` | 模型推理强度 |
| `OPENAI_TIMEOUT_SECONDS` | `60` | 单次模型调用超时 |
| `LOG_LEVEL` | `INFO` | 日志级别 |
| `LOG_FILE` | `logs/fraud-detection.log` | 轮转日志路径 |
| `AUDIT_FILE` | `data/audit/investigations.jsonl` | 成功调查审计路径 |
| `DATA_DIR` | `data/fixtures` | 本地模拟数据目录 |

真实 `.env`、日志和审计数据已加入 `.gitignore`。不要把 API Key 写入代码、测试或文档。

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

错误语义：

- 422：交易输入不符合模型约束。
- 503：Live 模式缺少必要配置，例如 `OPENAI_API_KEY`。
- 502：OpenAI 调用超时或失败；系统不会伪造成功结果。

## 日志与审计

- 普通日志同时写到控制台和 `LOG_FILE`，按 `LOG_MAX_BYTES` 轮转并保留 `LOG_BACKUP_COUNT` 个备份。
- 日志包含 investigation ID 和 transaction ID，并遮蔽 API Key、Authorization、Bearer token 和疑似卡号。
- 每次成功调查向 `AUDIT_FILE` 追加一行完整 JSON。审计文件与普通日志用途分离。
- 项目不会记录模型隐藏推理、完整系统提示或 API Key。

## 测试和质量门禁

```powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
```

如果进程环境中存在 `OPENAI_API_KEY`，pytest 会额外运行一笔 `gpt-5.5` Live smoke test；否则该测试自动跳过。

## 常见问题

**系统没有 Python 命令怎么办？** 运行 `uv sync`，uv 会根据 `.python-version` 获取并管理 Python 3.12。

**为什么 Live 模式不自动回退到 Mock？** 为避免用户误把模拟判断当作真实模型结果，Live 配置错误会明确失败。

**未知用户、设备或商户会怎样？** 工具返回明确的缺失数据证据；调查不会伪造记录。

**为什么 LLM 不直接决定 ALLOW/BLOCK？** PoC 通过固定阈值保持决策策略可预测和可测试。未来生产系统应由规则与机器学习模型承担最终决策。

项目路线和每次迭代状态参见 [PROJECT_PROGRESS.md](PROJECT_PROGRESS.md)。
