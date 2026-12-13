"""Typer command-line interface."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ValidationError

from fraud_detection.agent import ConfigurationError, UpstreamAgentError
from fraud_detection.config import Settings
from fraud_detection.data_builder import DEFAULT_CUTOFF, BuildOptions, build_database
from fraud_detection.logging_config import setup_logging
from fraud_detection.models import Transaction
from fraud_detection.repositories import FraudRepository, build_repository
from fraud_detection.service import InvestigationService

app = typer.Typer(no_args_is_help=True, help="信用卡欺诈调查 PoC")
data_app = typer.Typer(no_args_is_help=True, help="构建与查看本地 SQLite 数据集")
app.add_typer(data_app, name="data")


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
