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
from fraud_detection.data_builder import DEFAULT_CUTOFF, BuildOptions, build_database
from fraud_detection.features import SqliteFeatureStore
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

app = typer.Typer(no_args_is_help=True, help="信用卡欺诈调查 PoC")
data_app = typer.Typer(no_args_is_help=True, help="构建与查看本地 SQLite 数据集")
app.add_typer(data_app, name="data")
eval_app = typer.Typer(no_args_is_help=True, help="离线评估")
app.add_typer(eval_app, name="eval")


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
    report = asyncio.run(investigator.investigate(transaction, route, on_progress=_print_progress))
    typer.echo(
        f"[结果] 覆盖率 {report.coverage:.0%}（{len(report.covered_domains)}/"
        f"{len(report.required_domains)}），{report.rounds} 轮，降级={report.degraded} "
        f"{report.degraded_reasons}，LLM 调用 {report.llm_calls} 次，工具 {report.tool_calls} 次，"
        f"tokens {report.token_usage['total_tokens']}，耗时 {report.duration_ms}ms，"
        f"模型 {report.model}"
    )
    if show_json:
        typer.echo(json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2))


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
