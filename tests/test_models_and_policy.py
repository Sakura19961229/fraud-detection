from datetime import datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fraud_detection.models import RecommendedAction, RiskLevel, Transaction
from fraud_detection.service import map_risk_policy


def test_transaction_requires_timezone() -> None:
    with pytest.raises(ValidationError):
        Transaction(
            transaction_id="tx",
            user_id="user",
            amount=Decimal("10.00"),
            currency="USD",
            merchant_id="merchant",
            device_id="device",
            country="US",
            occurred_at=datetime(2026, 1, 1),
        )


@pytest.mark.parametrize(
    ("score", "level", "action"),
    [
        (29, RiskLevel.LOW, RecommendedAction.ALLOW),
        (30, RiskLevel.MEDIUM, RecommendedAction.REVIEW),
        (69, RiskLevel.MEDIUM, RecommendedAction.REVIEW),
        (70, RiskLevel.HIGH, RecommendedAction.BLOCK),
    ],
)
def test_exact_policy_boundaries(score: int, level: RiskLevel, action: RecommendedAction) -> None:
    assert map_risk_policy(score) == (level, action)
