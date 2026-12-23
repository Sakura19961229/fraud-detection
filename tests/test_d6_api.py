import json
from pathlib import Path

from fastapi.testclient import TestClient

from fraud_detection.api import create_app
from fraud_detection.config import Settings


def test_workbench_read_endpoints(settings: Settings, calibrated_db: Path, tmp_path: Path) -> None:
    eval_dir = tmp_path / "eval"
    (eval_dir / "run-a").mkdir(parents=True)
    (eval_dir / "run-a" / "summary.json").write_text(json.dumps({"records": 2}), encoding="utf-8")
    (eval_dir / "no-summary").mkdir()
    configured = Settings(
        **{
            **settings.model_dump(),
            "data_backend": "sqlite",
            "fraud_db_path": calibrated_db,
            "eval_dir": eval_dir,
        }
    )
    with TestClient(create_app(configured)) as client:
        scenarios = client.get("/v3/scenarios").json()
        assert scenarios and {"name", "description", "transaction"} <= set(scenarios[0])
        assert client.get("/v3/decisions").json() == []
        client.post("/v3/transactions", json=scenarios[0]["transaction"])
        recent = client.get("/v3/decisions").json()
        assert [item["transaction_id"] for item in recent] == [
            scenarios[0]["transaction"]["transaction_id"]
        ]
        assert client.get("/v3/evaluations").json() == ["run-a"]
        assert client.get("/v3/evaluations/run-a").json() == {"records": 2}
        assert client.get("/v3/evaluations/missing").status_code == 404
        assert client.get("/v3/evaluations/..").status_code == 404
