#!/usr/bin/env python3
"""
Offline calibration script (v4) for pm-btc5m-shadow.

Key fixes over v1:
- Eliminates double-counting across plan_b and plan_c (deduplicates per window_id+direction,
  preferring the uncensored plan_b control ledger when calibrating from trades).
- Supports calibrating from ALL recorded market snapshots (--ticks-dir ./data/raw) joined
  with official market_windows.outcome, eliminating EV-filtered selection bias.
- Evaluates strictly out-of-sample with a chronological 80/20 Walk-Forward split.
- Refuses to overwrite calibration.json if OOS Brier Score does not improve.
- Supports single-parameter temperature scaling (--method temp) for moderate sample sizes
  and full Platt scaling (--method platt) for larger datasets.
"""

import argparse
import json
import math
import sqlite3
import time
from collections import defaultdict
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
    if total == 0:
        return 0.0
    err = 0.0
    for i in range(bins):
        lo = i / bins
        hi = (i + 1) / bins
        bucket = [
            (p, y)
            for p, y in zip(preds, labels)
            if (lo <= p < hi) or (i == bins - 1 and p == 1.0)
        ]
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        avg_y = sum(y for _, y in bucket) / len(bucket)
        err += (len(bucket) / total) * abs(avg_p - avg_y)
    return err


def fit_calibration(xs, ys, method: str = "temp", lr: float = 0.05, steps: int = 2500, l2: float = 1e-3):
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
        a -= lr * ga
        a = max(0.25, min(3.0, a))
        if method == "platt":
            gb = gb / n + l2 * b
            b -= lr * gb
            b = max(-1.5, min(1.5, b))
    return a, b


def student_t_cdf_approx(x: float, df: float = 5.0) -> float:
    # Fast numerical integration using Simpson's rule for offline ticks calibration
    if x == 0.0:
        return 0.5
    sign = 1.0 if x > 0 else -1.0
    ax = min(abs(x), 12.0)
    steps = 120
    h = ax / steps
    coef = math.gamma((df + 1.0) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))

    def pdf(t: float) -> float:
        return coef * (1.0 + (t * t) / df) ** (-(df + 1.0) / 2.0)

    total = pdf(0.0) + pdf(ax)
    for i in range(1, steps):
        total += (4.0 if i % 2 == 1 else 2.0) * pdf(i * h)
    area = (h / 3.0) * total
    return max(1e-6, min(1.0 - 1e-6, 0.5 + sign * area))


def student_t_iqr_scale(df: float = 5.0) -> float:
    q75_norm = 0.6744897501960817
    if df <= 1.0:
        return 1.0
    lo, hi = 0.5, 1.5
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if student_t_cdf_approx(mid, df) < 0.75:
            lo = mid
        else:
            hi = mid
    return (0.5 * (lo + hi)) / q75_norm


def load_samples_from_trades(conn: sqlite3.Connection):
    """Deduplicated settled samples preferring uncensored plan_b over plan_c."""
    rows = conn.execute(
        """
        SELECT window_id, direction, ledger_type, signal_ts, p_fair, won
        FROM paper_trades
        WHERE fill_status = 'FILLED' AND won IS NOT NULL AND ledger_type IN ('plan_b', 'plan_c')
        ORDER BY signal_ts ASC
        """
    ).fetchall()

    best_by_key = {}
    for win_id, direction, ledger, sig_ts, p_fair, won in rows:
        key = (win_id, direction)
        existing = best_by_key.get(key)
        # Prefer plan_b (uncensored control ledger) over plan_c
        if existing is None or (existing[0] != "plan_b" and ledger == "plan_b"):
            best_by_key[key] = (ledger, win_id, float(sig_ts), float(p_fair), float(won))

    samples = [(sig_ts, win_id, p_fair, won) for (_, win_id, sig_ts, p_fair, won) in best_by_key.values()]
    samples.sort(key=lambda x: x[0])
    return samples


def load_samples_from_ticks(conn: sqlite3.Connection, ticks_dir: Path, df: float, oracle_noise_bps: float):
    """Full-window unbiased samples (1 representative snapshot per 15s time slice per window)."""
    outcomes = {}
    for win_id, outcome in conn.execute(
        "SELECT window_id, outcome FROM market_windows WHERE outcome IS NOT NULL"
    ).fetchall():
        outcomes[win_id] = int(outcome)

    buckets = {}  # (window_id, t_slice) -> (ts, p_fair_up, outcome_up)
    for path in sorted(ticks_dir.glob("ticks_*.jsonl")):
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                win_id = rec.get("window_id")
                rem = rec.get("time_remaining_s")
                strike_k = rec.get("strike_k")
                spot = rec.get("spot_mid")
                sigma = rec.get("sigma_ewma")
                ts = rec.get("ts")
                if not win_id or win_id not in outcomes:
                    continue
                if rem is None or strike_k is None or not spot or not sigma or not ts:
                    continue
                if rec.get("strike_k_is_exact") is False:
                    continue
                if not (16.0 <= float(rem) <= 90.0):
                    continue
                if strike_k <= 0 or spot <= 0:
                    continue
                t_slice = int(float(rem) // 15)
                key = (win_id, t_slice)
                if key in buckets:
                    continue

                t = float(rem)
                w = 60.0
                if t < w:
                    elapsed = max(0.0, min(w, w - t))
                    realized = float(rec.get("twap_so_far") or spot)
                    mu = (elapsed / w) * realized + (t / w) * float(spot)
                    te = (t * t * t) / (3.0 * w * w)
                else:
                    mu = float(spot)
                    te = (t - w) + (w / 3.0)

                noise_usd = max(4.5, float(spot) * (oracle_noise_bps / 10000.0))
                inst_basis = rec.get("inst_basis")
                ema_basis = rec.get("basis_bn_cb")
                basis_drift = abs(float(inst_basis) - float(ema_basis)) if (inst_basis is not None and ema_basis is not None) else 0.0
                eff_oracle_usd = math.hypot(noise_usd, basis_drift * 0.5)
                var_tot = max(1e-16, float(sigma) ** 2 * te + (eff_oracle_usd / float(spot)) ** 2)
                d2 = (math.log(mu / float(strike_k)) - 0.5 * float(sigma) ** 2 * te) / math.sqrt(var_tot)
                t_scale = student_t_iqr_scale(df)
                p_up = student_t_cdf_approx(d2 * t_scale, df)
                buckets[key] = (float(ts), win_id, p_up, float(outcomes[win_id]))

    samples = sorted(buckets.values(), key=lambda x: x[0])
    return samples


def main():
    parser = argparse.ArgumentParser(description="Offline Walk-Forward calibrator (v7)")
    parser.add_argument("--db", default="./data/shadow.db", help="Path to SQLite shadow.db")
    parser.add_argument("--ticks-dir", default="", help="Optional raw JSONL ticks dir (eliminates selection bias)")
    parser.add_argument("--out", default="./data/calibration.json", help="Output calibration JSON path")
    parser.add_argument("--method", choices=["temp", "platt"], default="temp", help="temp (1-param) or platt (2-param)")
    parser.add_argument("--min-samples", type=int, default=200, help="Minimum independent samples required")
    parser.add_argument("--df", type=float, default=5.0, help="Student-t degrees of freedom")
    parser.add_argument("--oracle-noise-bps", type=float, default=1.0, help="Oracle noise bps floor (matches v7 config)")
    parser.add_argument("--force", action="store_true", help="Write even if OOS Brier does not improve")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[ERROR] Database not found: {db_path}")
        return 1

    conn = sqlite3.connect(str(db_path))
    if args.ticks_dir and Path(args.ticks_dir).exists():
        source = "RAW_TICKS_FULL_WINDOWS"
        samples = load_samples_from_ticks(conn, Path(args.ticks_dir), args.df, args.oracle_noise_bps)
    else:
        source = "DEDUP_TRADES_PLAN_B_PREF"
        samples = load_samples_from_trades(conn)

    if len(samples) < args.min_samples:
        print(f"[SKIP] Source={source}: need >= {args.min_samples} independent samples, found {len(samples)}.")
        conn.close()
        return 0

    # Strict chronological split by window_id so slices of the same 5m window never leak across train/val
    win_order = []
    seen_wins = set()
    for _, win_id, _, _ in samples:
        if win_id not in seen_wins:
            seen_wins.add(win_id)
            win_order.append(win_id)
    win_split = max(1, int(len(win_order) * 0.8))
    train_wins = set(win_order[:win_split])
    train = [s for s in samples if s[1] in train_wins]
    val = [s for s in samples if s[1] not in train_wins]
    if len(val) < 10:
        print(f"[SKIP] Validation split too small ({len(val)} samples).")
        conn.close()
        return 0

    tr_x = [logit(p) for _, _, p, _ in train]
    tr_y = [y for _, _, _, y in train]
    va_p = [p for _, _, p, _ in val]
    va_x = [logit(p) for _, _, p, _ in val]
    va_y = [y for _, _, _, y in val]

    brier_before = brier_score(va_p, va_y)
    ece_before = ece_score(va_p, va_y)

    a, b = fit_calibration(tr_x, tr_y, method=args.method)
    va_cal = [sigmoid(a * x + b) for x in va_x]
    brier_after = brier_score(va_cal, va_y)
    ece_after = ece_score(va_cal, va_y)

    print(f"[EVAL] Source={source} | Method={args.method.upper()} | Train={len(train)} | OOS_Val={len(val)}")
    print(f"       Params: a={a:.4f}, b={b:.4f}")
    print(f"       OOS Brier: {brier_before:.5f} -> {brier_after:.5f}")
    print(f"       OOS ECE:   {ece_before*100:.2f}% -> {ece_after*100:.2f}%")

    if brier_after >= brier_before and not args.force:
        print("[ABORT] OOS Brier did not improve; keeping existing calibration.json unchanged.")
        conn.close()
        return 0

    version_id = f"{args.method}-v5-{int(time.time())}"
    payload = {
        "version_id": version_id,
        "method": "PLATT",  # Pricing loader uses generic sigmoid(a * logit(p) + b)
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
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
        """,
        (
            version_id,
            args.method.upper(),
            json.dumps({"a": a, "b": b, "source": source, "oos_val": len(val)}),
            len(train),
            brier_before,
            brier_after,
            ece_after,
            time.time(),
        ),
    )
    conn.commit()
    conn.close()

    print(f"[OK] Saved {version_id} to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
