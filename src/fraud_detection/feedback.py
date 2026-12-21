"""Feedback loop: backfill confirmed labels and measure how each decision source performed.

In production the confirmed label arrives days later (chargeback, cardholder confirmation).
Here the dataset ground truth plays that role, which closes the loop for offline evaluation:

    decision → feedback row (outcome, source) → confirmed_label backfill → per-source metrics
"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LABEL_SOURCE = "dataset_ground_truth"


def backfill_labels(app_db: Path, fraud_db: Path) -> int:
    """Fill confirmed_label for feedback rows that do not have one yet; returns rows updated."""
    source = sqlite3.connect(f"{fraud_db.resolve().as_uri()}?mode=ro", uri=True)
    target = sqlite3.connect(app_db)
    try:
        pending = [
            row[0]
            for row in target.execute(
                "SELECT transaction_id FROM feedback WHERE confirmed_label IS NULL"
            ).fetchall()
        ]
        now = datetime.now(UTC).isoformat()
        updated = 0
        for transaction_id in pending:
            label = source.execute(
                "SELECT is_fraud FROM transactions WHERE transaction_id = ?", (transaction_id,)
            ).fetchone()
            if label is None:
                continue  # not part of the dataset (e.g. a hand-written test transaction)
            target.execute(
                "UPDATE feedback SET confirmed_label = ?, label_source = ?, label_confirmed_at = ? "
                "WHERE transaction_id = ?",
                (int(label[0]), LABEL_SOURCE, now, transaction_id),
            )
            updated += 1
        target.commit()
        return updated
    finally:
        source.close()
        target.close()


def feedback_stats(app_db: Path) -> dict[str, Any]:
    """Confusion counts per decision source over labelled feedback rows."""
    connection = sqlite3.connect(app_db)
    try:
        rows = connection.execute(
            "SELECT decision_source, review_decision, confirmed_label FROM feedback"
        ).fetchall()
    finally:
        connection.close()
    stats: dict[str, dict[str, int]] = {}
    for source, outcome, label in rows:
        bucket = stats.setdefault(
            source or "UNKNOWN",
            {
                "decisions": 0,
                "unlabelled": 0,
                "approved_legit": 0,
                "approved_fraud": 0,
                "declined_fraud": 0,
                "declined_legit": 0,
            },
        )
        bucket["decisions"] += 1
        if label is None:
            bucket["unlabelled"] += 1
            continue
        verdict = "approved" if outcome == "APPROVED" else "declined"
        bucket[f"{verdict}_{'fraud' if label else 'legit'}"] += 1
    return stats
