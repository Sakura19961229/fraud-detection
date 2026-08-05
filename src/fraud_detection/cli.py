"""Typer command-line interface."""

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
from pydantic import ValidationError

from fraud_detection.agent import ConfigurationError, UpstreamAgentError
from fraud_detection.config import Settings
from fraud_detection.logging_config import setup_logging
from fraud_detection.models import Transaction
from fraud_detection.repositories import JsonFraudRepository
from fraud_detection.service import InvestigationService

app = typer.Typer(no_args_is_help=True, help="信用卡欺诈调查 PoC")


def _components(
    mode: Literal["mock", "live"] | None = None,
) -> tuple[Settings, JsonFraudRepository]:
    settings = Settings()
    if mode is not None:
        settings = Settings(**{**settings.model_dump(), "agent_mode": mode})
    setup_logging(settings)
    return settings, JsonFraudRepository(settings.data_dir)


@app.command("scenarios")
def list_scenarios() -> None:
    """列出内置的 6 个演示场景。"""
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


if __name__ == "__main__":
    app()
