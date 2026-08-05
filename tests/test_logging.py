import logging
from pathlib import Path

from fraud_detection.config import Settings
from fraud_detection.logging_config import redact, setup_logging


def test_redaction() -> None:
    text = "api_key=secret sk-abcdefghijk card=4111 1111 1111 1111"
    result = redact(text)
    assert "secret" not in result
    assert "abcdefghijk" not in result
    assert "4111" not in result


def test_file_logging_and_rotation(tmp_path: Path) -> None:
    log_path = tmp_path / "app.log"
    settings = Settings(log_file=log_path, log_max_bytes=180, log_backup_count=2)
    setup_logging(settings)
    logger = logging.getLogger("fraud_detection.test")
    for _ in range(20):
        logger.info("authorization=very-secret-value %s", "x" * 40)
    for handler in logging.getLogger("fraud_detection").handlers:
        handler.flush()
    combined = "".join(path.read_text(encoding="utf-8") for path in tmp_path.glob("app.log*"))
    assert "very-secret-value" not in combined
    assert "authorization=***" in combined
    assert (tmp_path / "app.log.1").exists()
