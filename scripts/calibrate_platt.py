#!/usr/bin/env python3
"""
Offline Platt Scaling calibration script for pm-btc5m-shadow.
Reads settled paper trades from SQLite (data/shadow.db), fits:
    P_true = sigmoid(a * logit(P_fair) + b)
Evaluates Brier Score & Expected Calibration Error (ECE) before/after,
writes data/calibration.json, and records version in calibration_models.
"""

import argparse
import json
import math
import sqlite3
import time
from pathlib import Path


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def logit(p: float) -> float:
    p = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(p / (1.0 - p))


def brier_score(preds, labels) -> float:
    return sum((p - y) ** 2 for p, y in zip(preds, labels)) / len(labels)


def ece_score(preds, labels, bins: int = 10) -> float:
    total = len(labels)
    err = 0.0
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        bucket = [(p, y) for p, y in zip(preds, labels) if (lo <= p < hi) or (i == bins - 1 and p == 1.0)]
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        err += (len(bucket) / total) * abs(avg_p - avg_y)
    return err


def fit_platt(xs, ys, lr: float = 0.05, steps: int = 2000, l2: float = 1e-3):
    a, b = 1.0, 0.0
    n = float(len(ys))
    for _ in range(steps):
        ga, gb = 0.0, 0.0
        for x, y in zip(xs, ys):
            p = sigmoid(a * x + b)
            diff = p - y
            ga += diff * x
            gb += diff
        ga = ga / n + l2 * (a - 1.0)
        gb = gb / n + l2 * b
        a -= lr * ga
        b -= lr * gb
    return a, b


def main():
    parser = argparse.ArgumentParser(description="Offline Platt Scaling calibrator")
    parser.add_argument("--db", default="./data/shadow.db", help="Path to SQLite shadow.db")
    parser.add_argument("--out", default="./data/calibration.json", help="Output calibration JSON path")
    parser.add_argument("--min-samples", type=int, default=30, help="Minimum settled trades required")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[ERROR] Database not found: {db_path}")
        return 1

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        """
        SELECT p_fair, won
        FROM paper_trades
        WHERE fill_status = 'FILLED' AND won IS NOT NULL AND ledger_type IN ('plan_b', 'plan_c')
        """
    ).fetchall()

    if len(rows) < args.min_samples:
        print(f"[SKIP] Need at least {args.min_samples} settled trades, found {len(rows)}.")
        return 0

    p_fairs = [float(r[0]) for r in rows]
    labels = [float(r[1]) for r in rows]
    xs = [logit(p) for p in p_fairs]

    brier_before = brier_score(p_fairs, labels)
    ece_before = ece_score(p_fairs, labels)

    a, b = fit_platt(xs, labels)
    p_cal = [sigmoid(a * x + b) for x in xs]
    brier_after = brier_score(p_cal, labels)
    ece_after = ece_score(p_cal, labels)

    version_id = f"platt-{int(time.time())}"
    payload = {
        "version_id": version_id,
        "method": "PLATT",
        "a": round(a, 6),
        "b": round(b, 6),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    conn.execute("UPDATE calibration_models SET is_active = 0")
    conn.execute(
        """
        INSERT INTO calibration_models (
            version_id, method, params_json, train_samples,
            brier_before, brier_after, ece_after, is_active, created_at
        ) VALUES (?, 'PLATT', ?, ?, ?, ?, ?, 1, ?)
        """,
        (
            version_id,
            json.dumps({"a": a, "b": b}),
            len(rows),
            brier_before,
            brier_after,
            ece_after,
            time.time(),
        ),
    )
    conn.commit()
    conn.close()

    print(f"[OK] Saved {version_id} to {out_path}")
    print(f"     Samples: {len(rows)} | a={a:.4f}, b={b:.4f}")
    print(f"     Brier: {brier_before:.5f} -> {brier_after:.5f}")
    print(f"     ECE:   {ece_before*100:.2f}% -> {ece_after*100:.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
