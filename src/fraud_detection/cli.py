"""Typer command-line interface."""

import asyncio
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from pydantic import ValidationError

from fraud_detection.agent import ConfigurationError, UpstreamAgentError
from fraud_detection.config import Settings
from fraud_detection.critic import build_llm_critic
from fraud_detection.data_builder import DEFAULT_CUTOFF, BuildOptions, build_database
from fraud_detection.decision import (
    DecisionConflictError,
    DecisionResult,
    DecisionService,
    DecisionStatus,
    OtpInput,
    ReviewInput,
)
from fraud_detection.evaluation import (
    CostModel,
    EvalRecord,
    EvalSample,
    Evaluator,
    draw_sample,
    load_records,
    refuse,
    render_markdown,
    summarize,
)
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.feedback import backfill_labels, feedback_stats
from fraud_detection.fusion import FusionVersion
from fraud_detection.investigation import DOMAIN_LABELS, ExpertReport, MultiAgentInvestigator
from fraud_detection.logging_config import setup_logging
from fraud_detection.models import Transaction
from fraud_detection.repositories import (
    FraudRepository,
    SqliteFraudRepository,
    build_repository,
)
from fraud_detection.router import Router, evaluate_routing
from fraud_detection.scorecard import calibrate, load_calibration, save_calibration
from fraud_detection.service import InvestigationService
from fraud_detection.tracing import Tracing

app = typer.Typer(no_args_is_help=True, help="信用卡欺诈调查 PoC")
data_app = typer.Typer(no_args_is_help=True, help="构建与查看本地 SQLite 数据集")
app.add_typer(data_app, name="data")
eval_app = typer.Typer(no_args_is_help=True, help="离线评估")
app.add_typer(eval_app, name="eval")
feedback_app = typer.Typer(no_args_is_help=True, help="反馈闭环：标签回填与统计")
app.add_typer(feedback_app, name="feedback")


def _components(
    mode: Literal["mock", "live"] | None = None,
) -> tuple[Settings, FraudRepository]:
    settings = Settings()
    if mode is not None:
        settings = Settings(**{**settings.model_dump(), "agent_mode": mode})
    setup_logging(settings)
    return settings, build_repository(settings)


@app.command("scenarios")
def list_scenarios() -> None:
    """列出当前数据源的内置演示场景。"""
    _, repository = _components()
    for scenario in repository.list_scenarios():
        typer.echo(f"{scenario.name}: {scenario.description}")


@app.command()
def investigate(
    scenario: Annotated[str | None, typer.Option(help="内置场景名称")] = None,
    input_file: Annotated[Path | None, typer.Option(help="交易 JSON 文件")] = None,
    mode: Annotated[Literal["mock", "live"] | None, typer.Option(help="临时选择模式")] = None,
) -> None:
    """调查一笔 JSON 交易或内置场景。"""
    try:
        settings, repository = _components(mode)
        if bool(scenario) == bool(input_file):
            raise typer.BadParameter("必须且只能指定 --scenario 或 --input-file")
        if scenario:
            selected = repository.get_scenario(scenario)
            if selected is None:
                raise typer.BadParameter(f"未知场景：{scenario}")
            transaction = selected.transaction
        else:
            assert input_file is not None
            with input_file.open(encoding="utf-8") as handle:
                transaction = Transaction.model_validate(json.load(handle))

        result = InvestigationService(settings, repository).investigate(transaction)
        typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
    except (ConfigurationError, UpstreamAgentError, OSError, ValidationError) as exc:
        typer.echo(f"错误：{exc}", err=True)
        raise typer.Exit(code=1) from exc


@data_app.command("build")
def build_data(
    source: Annotated[Path, typer.Option(help="Sparkov 格式的交易 CSV")],
    db: Annotated[Path | None, typer.Option(help="输出 SQLite 路径，默认取 fraud_db_path")] = None,
    users: Annotated[int, typer.Option(help="抽样用户数，0 表示全部")] = 300,
    seed: Annotated[int, typer.Option(help="合成层随机种子")] = 42,
    cutoff: Annotated[
        datetime | None,
        typer.Option(help="历史/回放切分时间（UTC），默认 2019-10-01", formats=["%Y-%m-%d"]),
    ] = None,
) -> None:
    """从 Sparkov CSV 构建本地 SQLite 数据集（覆盖已有文件）。"""
    target = db or Settings().fraud_db_path
    report = build_database(
        BuildOptions(
            source=source,
            db_path=target,
            users=users or None,
            seed=seed,
            cutoff=cutoff.replace(tzinfo=UTC) if cutoff else DEFAULT_CUTOFF,
        )
    )
    typer.echo(f"已生成 {target}")
    typer.echo(json.dumps(report.__dict__, ensure_ascii=False, indent=2))
    _run_calibration(target)


def _run_calibration(db_path: Path) -> None:
    calibration = calibrate(db_path, SqliteFraudRepository(db_path))
    save_calibration(db_path, calibration)
    typer.echo(f"评分卡校准完成：{calibration.version}")
    summary = calibration.model_dump(mode="json", exclude={"threshold_curve", "lifts"})
    typer.echo(json.dumps(summary, ensure_ascii=False, indent=2))


@data_app.command("calibrate")
def calibrate_data(
    db: Annotated[Path | None, typer.Option(help="SQLite 路径，默认取 fraud_db_path")] = None,
) -> None:
    """用 history 切分重新校准评分卡权重与路由阈值（追加新版本）。"""
    _run_calibration(db or Settings().fraud_db_path)


def _sqlite_router(settings: Settings) -> tuple[Router, SqliteFraudRepository]:
    repository = SqliteFraudRepository(settings.fraud_db_path)
    calibration = load_calibration(settings.fraud_db_path)
    return Router(repository, SqliteFeatureStore(settings.fraud_db_path), calibration), repository


@app.command("route")
def route_transaction(
    scenario: Annotated[str | None, typer.Option(help="内置场景名称")] = None,
    input_file: Annotated[Path | None, typer.Option(help="交易 JSON 文件")] = None,
) -> None:
    """只运行毫秒级路由：给出评分、命中因子和分流结果（不调用 LLM）。"""
    if bool(scenario) == bool(input_file):
        raise typer.BadParameter("必须且只能指定 --scenario 或 --input-file")
    router, repository = _sqlite_router(Settings())
    if scenario:
        selected = repository.get_scenario(scenario)
        if selected is None:
            raise typer.BadParameter(f"未知场景：{scenario}")
        transaction = selected.transaction
    else:
        assert input_file is not None
        with input_file.open(encoding="utf-8") as handle:
            transaction = Transaction.model_validate(json.load(handle))
    decision = router.route(transaction)
    typer.echo(json.dumps(decision.model_dump(mode="json"), ensure_ascii=False, indent=2))


def _print_progress(node: str, delta: dict[str, Any]) -> None:
    if node == "plan":
        plan = delta["plan"]
        typer.echo(f"[计划] 派出 {', '.join(delta['dispatch'])}：{plan['rationale']}")
    elif node == "run_expert":
        for item in delta["reports"]:
            report = ExpertReport.model_validate(item)
            typer.echo(
                f"[专家·{DOMAIN_LABELS[report.domain]}·第{report.round}轮] {report.status} "
                f"工具 {report.tool_calls} 次，有效发现 {len(report.findings)} 条，"
                f"引用无效被丢弃 {len(report.rejected_findings)} 条，{report.duration_ms}ms"
            )
            for finding in report.findings:
                refs = ", ".join(finding.evidence_refs)
                typer.echo(
                    f"    - [{finding.direction}/{finding.severity}] {finding.claim} ({refs})"
                )
    elif node == "assess_coverage":
        if "converged_reason" in delta:
            typer.echo(f"[收敛] {delta['converged_reason']}")
        else:
            typer.echo(f"[第 {delta['round']} 轮] 补查 {', '.join(delta['dispatch'])}")


@app.command("investigate-v3")
def investigate_v3(
    scenario: Annotated[str | None, typer.Option(help="内置场景名称")] = None,
    input_file: Annotated[Path | None, typer.Option(help="交易 JSON 文件")] = None,
    mode: Annotated[Literal["mock", "live"] | None, typer.Option(help="临时选择模式")] = None,
    show_json: Annotated[bool, typer.Option("--json", help="输出完整报告 JSON")] = False,
) -> None:
    """多 Agent 调查：路由 → 主管派发专家并行取证 → 覆盖率校验（最多 2 轮）。"""
    settings = Settings()
    if mode is not None:
        settings = Settings(**{**settings.model_dump(), "agent_mode": mode})
    setup_logging(settings)
    if bool(scenario) == bool(input_file):
        raise typer.BadParameter("必须且只能指定 --scenario 或 --input-file")
    router, repository = _sqlite_router(settings)
    if scenario:
        selected = repository.get_scenario(scenario)
        if selected is None:
            raise typer.BadParameter(f"未知场景：{scenario}")
        transaction = selected.transaction
    else:
        assert input_file is not None
        with input_file.open(encoding="utf-8") as handle:
            transaction = Transaction.model_validate(json.load(handle))
    try:
        investigator = MultiAgentInvestigator(
            settings, repository, SqliteFeatureStore(settings.fraud_db_path), router
        )
    except ConfigurationError as exc:
        typer.echo(f"错误：{exc}", err=True)
        raise typer.Exit(code=1) from exc
    route = router.route(transaction)
    typer.echo(f"[路由] {route.lane} 评分 {route.score}：{route.reason}")
    tracing = Tracing(settings)
    trace = tracing.config(
        session_id=transaction.transaction_id, tags=["investigate-v3"], user_id=transaction.user_id
    )
    report = asyncio.run(
        investigator.investigate(transaction, route, on_progress=_print_progress, run_config=trace)
    )
    tracing.flush()
    typer.echo(
        f"[结果] 覆盖率 {report.coverage:.0%}（{len(report.covered_domains)}/"
        f"{len(report.required_domains)}），{report.rounds} 轮，降级={report.degraded} "
        f"{report.degraded_reasons}，LLM 调用 {report.llm_calls} 次，工具 {report.tool_calls} 次，"
        f"tokens {report.token_usage['total_tokens']}，耗时 {report.duration_ms}ms，"
        f"模型 {report.model}"
    )
    if show_json:
        typer.echo(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))


def _decision_service(settings: Settings) -> DecisionService:
    router, repository = _sqlite_router(settings)
    try:
        return DecisionService(
            settings, repository, SqliteFeatureStore(settings.fraud_db_path), router
        )
    except ConfigurationError as exc:
        typer.echo(f"错误：{exc}", err=True)
        raise typer.Exit(code=1) from exc


def _print_decision(result: DecisionResult, show_json: bool) -> None:
    typer.echo(f"[路由] {result.lane} 评分 {result.route.score}")
    if result.investigation is not None:
        report = result.investigation
        typer.echo(
            f"[调查] 领域 {', '.join(report.covered_domains)}，覆盖率 {report.coverage:.0%}，"
            f"有效发现 {report.valid_findings} 条，降级={report.degraded}"
        )
    if result.fusion is not None:
        fusion = result.fusion
        parts = ", ".join(f"{c.domain}{c.net:+d}" for c in fusion.contributions)
        typer.echo(
            f"[融合] {fusion.route_score} {fusion.evidence_adjustment:+d}（{parts}）"
            f" = {fusion.final_score}"
        )
    if result.critic is not None:
        critic = result.critic
        typer.echo(
            f"[复核] {'通过' if critic.passed else '质疑'}，检查 {critic.checked_findings} 条，"
            f"问题 {len(critic.issues)} 个，LLM 复核={critic.llm_reviewed}"
        )
        for issue in critic.issues:
            typer.echo(f"    - [{issue.kind}] {issue.domain}#{issue.finding_index}: {issue.detail}")
    for reason in result.tier_reasons:
        typer.echo(f"[建议] {result.recommended_tier or result.lane}：{reason}")
    typer.echo(
        f"[状态] {result.status} 结论={result.outcome} 来源={result.decision_source}"
        + (f" 错误={result.error}" if result.error else "")
    )
    if result.status == DecisionStatus.PENDING_OTP:
        typer.echo(
            f"  → 提交 OTP 结果：fraud-detection resume {result.transaction_id} --otp pass|fail"
        )
    elif result.status == DecisionStatus.PENDING_REVIEW:
        typer.echo(
            f"  → 人工复核：fraud-detection resume {result.transaction_id} "
            "--review approve|reject --reviewer <id> --reason <理由>"
        )
    if show_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))


@app.command("decide")
def decide(
    scenario: Annotated[str | None, typer.Option(help="内置场景名称")] = None,
    input_file: Annotated[Path | None, typer.Option(help="交易 JSON 文件")] = None,
    mode: Annotated[Literal["mock", "live"] | None, typer.Option(help="临时选择模式")] = None,
    show_json: Annotated[bool, typer.Option("--json", help="输出完整结果 JSON")] = False,
) -> None:
    """完整决策：路由 → 多 Agent 调查 → 融合 → 复核 → 放行 / OTP / 拒绝 / 转人工。"""
    settings = Settings()
    if mode is not None:
        settings = Settings(**{**settings.model_dump(), "agent_mode": mode})
    setup_logging(settings)
    if bool(scenario) == bool(input_file):
        raise typer.BadParameter("必须且只能指定 --scenario 或 --input-file")
    service = _decision_service(settings)
    repository = SqliteFraudRepository(settings.fraud_db_path)
    if scenario:
        selected = repository.get_scenario(scenario)
        if selected is None:
            raise typer.BadParameter(f"未知场景：{scenario}")
        transaction = selected.transaction
    else:
        assert input_file is not None
        with input_file.open(encoding="utf-8") as handle:
            transaction = Transaction.model_validate(json.load(handle))

    async def run() -> DecisionResult:
        try:
            return await service.decide(transaction)
        finally:
            await service.close()

    _print_decision(asyncio.run(run()), show_json)


@app.command("resume")
def resume(
    transaction_id: Annotated[str, typer.Argument(help="待处理交易 ID")],
    otp: Annotated[Literal["pass", "fail"] | None, typer.Option(help="OTP 验证结果")] = None,
    review: Annotated[
        Literal["approve", "reject"] | None, typer.Option(help="人工复核结论")
    ] = None,
    reviewer: Annotated[str | None, typer.Option(help="复核人 ID")] = None,
    reason: Annotated[str | None, typer.Option(help="复核理由")] = None,
    show_json: Annotated[bool, typer.Option("--json", help="输出完整结果 JSON")] = False,
) -> None:
    """为暂停中的交易提交 OTP 结果或人工复核结论，从 checkpoint 恢复工作流。"""
    if (otp is None) == (review is None):
        raise typer.BadParameter("必须且只能指定 --otp 或 --review")
    if review is not None and not (reviewer and reason):
        raise typer.BadParameter("人工复核需要 --reviewer 和 --reason")
    settings = Settings()
    setup_logging(settings)
    service = _decision_service(settings)

    async def run() -> DecisionResult:
        try:
            if otp is not None:
                return await service.submit_otp(transaction_id, OtpInput(passed=otp == "pass"))
            assert review is not None and reviewer and reason
            answer = ReviewInput(
                action="APPROVE" if review == "approve" else "REJECT",
                reviewer_id=reviewer,
                reason=reason,
            )
            return await service.submit_review(transaction_id, answer)
        finally:
            await service.close()

    try:
        _print_decision(asyncio.run(run()), show_json)
    except (DecisionConflictError, LookupError) as exc:
        typer.echo(f"错误：{exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("reviews")
def list_reviews(
    limit: Annotated[int, typer.Option(help="最多显示条数")] = 20,
) -> None:
    """列出等待 OTP 或人工复核的交易。"""
    settings = Settings()
    service = _decision_service(settings)

    async def run() -> list[Any]:
        try:
            return await service.list_pending(limit)
        finally:
            await service.close()

    items = asyncio.run(run())
    if not items:
        typer.echo("没有待处理的交易")
    for item in items:
        typer.echo(
            f"{item.transaction_id} {item.status} 融合分={item.final_score} "
            f"{'；'.join(item.tier_reasons)}"
        )


@feedback_app.command("backfill")
def feedback_backfill() -> None:
    """用数据集真实标签回填反馈表的 confirmed_label（模拟事后拒付确认）。"""
    settings = Settings()
    count = backfill_labels(settings.checkpoint_db_path, settings.fraud_db_path)
    typer.echo(f"已回填 {count} 条标签")


@feedback_app.command("stats")
def feedback_summary() -> None:
    """按决策来源统计：放行/拒绝 × 欺诈/正常。"""
    stats = feedback_stats(Settings().checkpoint_db_path)
    typer.echo(json.dumps(stats, ensure_ascii=False, indent=2))


def _write_report(
    run_dir: Path, settings: Settings, cost: CostModel, fusion: str | None = None
) -> dict[str, Any]:
    sample = EvalSample.model_validate_json((run_dir / "sample.json").read_text(encoding="utf-8"))
    records = load_records(run_dir / "records.jsonl")
    if fusion is not None:
        versions: dict[str, FusionVersion] = {
            "v1": "fusion-v1",
            "v2": "fusion-v2",
            "v3": "fusion-v3",
        }
        version = versions[fusion]
        records = [refuse(record, version, settings) for record in records]
    summary = summarize(records, sample, cost, settings)
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    return summary


@eval_app.command("agents")
def eval_agents(
    run_name: Annotated[str, typer.Option(help="评估运行名，结果保存在 data/eval/<run-name>/")],
    per_class: Annotated[int, typer.Option(help="欺诈与正常各抽多少笔灰区交易")] = 60,
    concurrency: Annotated[int, typer.Option(help="并发评估的交易数")] = 6,
    seed: Annotated[int, typer.Option(help="抽样种子")] = 11,
    mode: Annotated[Literal["mock", "live"] | None, typer.Option(help="临时选择模式")] = None,
) -> None:
    """对比纯规则 / 单 Agent / 多 Agent / 多 Agent + Critic（可中断续跑，不重复花费）。"""
    settings = Settings()
    if mode is not None:
        settings = Settings(**{**settings.model_dump(), "agent_mode": mode})
    setup_logging(settings)
    router, repository = _sqlite_router(settings)
    run_dir = Path("data/eval") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    sample_path = run_dir / "sample.json"
    if sample_path.is_file():
        sample = EvalSample.model_validate_json(sample_path.read_text(encoding="utf-8"))
        typer.echo(f"复用已有样本：{len(sample.items)} 笔")
    else:
        typer.echo("抽样中（对 replay 做路由以找出灰区交易）…")
        sample = draw_sample(settings.fraud_db_path, router, per_class=per_class, seed=seed)
        sample_path.write_text(sample.model_dump_json(indent=2), encoding="utf-8")
        typer.echo(
            f"样本 {len(sample.items)} 笔；灰区真实欺诈率 {sample.gray_prevalence:.2%}，"
            f"灰区占流量 {sample.gray_traffic_share:.2%}"
        )
    try:
        evaluator = Evaluator(
            settings,
            repository,
            SqliteFeatureStore(settings.fraud_db_path),
            router,
            llm_critic=build_llm_critic(settings),
        )
    except ConfigurationError as exc:
        typer.echo(f"错误：{exc}", err=True)
        raise typer.Exit(code=1) from exc

    def progress(record: EvalRecord, done: int, total: int) -> None:
        tiers = " ".join(f"{name}={v.tier.value}" for name, v in record.variants.items())
        label = "欺诈" if record.is_fraud else "正常"
        status = f"错误 {record.error}" if record.error else tiers
        typer.echo(f"[{done}/{total}] {record.transaction_id} {label} {status}")

    asyncio.run(
        evaluator.run(
            sample, run_dir / "records.jsonl", concurrency=concurrency, on_record=progress
        )
    )
    _write_report(run_dir, settings, CostModel())
    typer.echo((run_dir / "summary.md").read_text(encoding="utf-8"))


@eval_app.command("report")
def eval_report(
    run_name: Annotated[str, typer.Option(help="评估运行名")],
    false_decline: Annotated[float, typer.Option(help="误拒一笔正常交易的成本")] = 25.0,
    otp: Annotated[float, typer.Option(help="一次 OTP 的成本")] = 0.30,
    review: Annotated[float, typer.Option(help="一次人工复核的成本")] = 4.0,
    fusion: Annotated[
        Literal["v1", "v2", "v3"] | None,
        typer.Option(help="用已存的调查报告按指定融合版本离线重算（不调用 LLM）"),
    ] = None,
) -> None:
    """不调用 LLM，只根据已有记录重新计算指标（可调整成本参数或融合版本）。"""
    run_dir = Path("data/eval") / run_name
    cost = CostModel(false_decline=false_decline, otp=otp, review=review)
    _write_report(run_dir, Settings(), cost, fusion)
    typer.echo((run_dir / "summary.md").read_text(encoding="utf-8"))


@eval_app.command("route")
def eval_route(
    legit_sample: Annotated[int, typer.Option(help="普通正常交易抽样数")] = 20000,
    output: Annotated[Path | None, typer.Option(help="把结果另存为 JSON")] = None,
) -> None:
    """在 replay 切分上评估路由：各通道流量占比、欺诈拦截与漏放、各模式去向、延迟。"""
    settings = Settings()
    router, _ = _sqlite_router(settings)
    result = evaluate_routing(settings.fraud_db_path, router, legit_sample=legit_sample)
    text = json.dumps(result.as_dict(), ensure_ascii=False, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
    typer.echo(text)


@data_app.command("stats")
def data_stats(
    db: Annotated[Path | None, typer.Option(help="SQLite 路径，默认取 fraud_db_path")] = None,
) -> None:
    """查看数据集元信息与各切分、欺诈模式的数量。"""
    target = db or Settings().fraud_db_path
    if not target.is_file():
        typer.echo(f"错误：{target} 不存在，请先运行 data build", err=True)
        raise typer.Exit(code=1)
    connection = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True)
    try:
        meta = dict(connection.execute("SELECT key, value FROM dataset_meta").fetchall())
        splits = connection.execute(
            "SELECT split, COUNT(*), SUM(is_fraud) FROM transactions GROUP BY split"
        ).fetchall()
        patterns = connection.execute(
            "SELECT split, fraud_pattern, COUNT(*) FROM transactions "
            "WHERE fraud_pattern IS NOT NULL GROUP BY split, fraud_pattern"
        ).fetchall()
    finally:
        connection.close()
    typer.echo(json.dumps(meta, ensure_ascii=False, indent=2))
    for split, total, frauds in splits:
        typer.echo(f"{split}: {total} 笔交易，其中欺诈 {frauds} 笔")
    for split, pattern, count in patterns:
        typer.echo(f"  {split} / {pattern}: {count}")


if __name__ == "__main__":
    app()
