"""Console and rotating-file logging with correlation fields and redaction."""

import logging
import re
from logging.handlers import RotatingFileHandler

from fraud_detection.config import Settings

_SECRET_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|authorization|bearer)\s*[:=]\s*[^\s,]+"),
    re.compile(r"\b(?:\d[ -]*?){13,19}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
)


def redact(value: str) -> str:
    """Mask common credentials and payment-card-like digit sequences."""
    result = value
    result = _SECRET_PATTERNS[0].sub(lambda match: f"{match.group(1)}=***", result)
    result = _SECRET_PATTERNS[1].sub("[REDACTED_CARD]", result)
    result = _SECRET_PATTERNS[2].sub("sk-***", result)
    return result


class SafeFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "investigation_id"):
            record.investigation_id = "-"
        if not hasattr(record, "transaction_id"):
            record.transaction_id = "-"
        return redact(super().format(record))


def setup_logging(settings: Settings) -> None:
    """Configure the application logger idempotently."""
    logger = logging.getLogger("fraud_detection")
    logger.handlers.clear()
    logger.setLevel(settings.log_level.upper())
    logger.propagate = False

    formatter = SafeFormatter(
        "%(asctime)s %(levelname)s %(name)s "
        "investigation_id=%(investigation_id)s transaction_id=%(transaction_id)s %(message)s"
    )

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    settings.log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        settings.log_file,
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
