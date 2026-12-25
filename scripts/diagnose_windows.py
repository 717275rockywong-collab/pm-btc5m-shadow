#!/usr/bin/env python3
"""
Read-only offline diagnostic report for pm-btc5m-shadow.
Inspects shadow.db (and optional raw JSONL ticks) to report:
1. Ledger summary (plan_c / plan_b / probe)
2. Price-band calibration & PnL breakdown ([0.15-0.40), [0.40-0.70), [0.70-0.94])
3. Skip reasons breakdown (spot reversals, min_fill_edge, soft ban, watchdog)
4. Local TWAP60 vs official outcome agreement rate (when settle_price & strike_k exist)
"""

import argparse
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path


def band_label(price: float) -> str:
    if price < 0.40:
        return "[0.15, 0.40)"
    if price < 0.55:
        return "[0.40, 0.55)"
    if price < 0.70:
        return "[0.55, 0.70)"
    return "[0.70, 0.94]"


def main():
    parser = argparse.ArgumentParser(description="Read-only shadow DB diagnostics")
    parser.add_argument("--db", default="./data/shadow.db", help="Path to SQLite shadow.db")
    args = parser.parse_args()

    db_path = Path(args.db)
    if not db_path.exists():
        print(f"[ERROR] Database not found: {db_path}")
        return 1

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

    print("=== 1. Window Resolution Coverage ===")
    win_rows = conn.execute(
        "SELECT status, COUNT(*), SUM(CASE WHEN outcome IS NOT NULL THEN 1 ELSE 0 END) FROM market_windows GROUP BY status"
    ).fetchall()
    for status, total, with_out in win_rows:
        print(f"  {status:10s} total={total:5d} with_outcome={with_out or 0:5d}")

    agree, total_cmp = 0, 0
    for strike_k, settle_px, outcome in conn.execute(
        "SELECT strike_k, settle_price, outcome FROM market_windows WHERE strike_k IS NOT NULL AND settle_price IS NOT NULL AND outcome IS NOT NULL"
    ).fetchall():
        pred = 1 if settle_px >= strike_k else 0
        total_cmp += 1
        if pred == outcome:
            agree += 1
    if total_cmp > 0:
        print(f"  Local settle_price>=strike_k vs outcome agreement: {agree}/{total_cmp} ({100.0*agree/total_cmp:.1f}%)")

    print("\n=== 2. Ledger Summary & Price Band Breakdown (Settled FILLED) ===")
    for ledger in ("plan_c", "plan_b", "probe"):
        rows = conn.execute(
            """
            SELECT fill_price_vwap, p_true, won, net_pnl, realized_slippage, attribution
            FROM paper_trades
            WHERE ledger_type = ? AND fill_status = 'FILLED' AND won IS NOT NULL
            """,
            (ledger,),
        ).fetchall()
        if not rows:
            print(f"  [{ledger}] no settled filled trades yet")
            continue
        n = len(rows)
        wins = sum(r[2] for r in rows)
        avg_p = sum(r[1] for r in rows) / n
        pnl = sum(r[3] or 0.0 for r in rows)
        avg_slip = sum(r[4] or 0.0 for r in rows) / n
        attrs = Counter(r[5] or "NONE" for r in rows)
        print(
            f"  [{ledger}] n={n} win={100*wins/n:.1f}% pred={100*avg_p:.1f}% "
            f"err={abs(100*wins/n - 100*avg_p):.2f}% pnl=${pnl:+.2f} avg_slip={avg_slip:+.4f} attrs={dict(attrs)}"
        )

        by_band = defaultdict(list)
        for r in rows:
            by_band[band_label(r[0] or 0.0)].append(r)
        for band in ("[0.15, 0.40)", "[0.40, 0.55)", "[0.55, 0.70)", "[0.70, 0.94]"):
            br = by_band.get(band, [])
            if not br:
                continue
            bn = len(br)
            bw = sum(x[2] for x in br)
            bp = sum(x[1] for x in br) / bn
            bpnl = sum(x[3] or 0.0 for x in br)
            print(f"      {band:13s} n={bn:3d} win={100*bw/bn:5.1f}% pred={100*bp:5.1f}% pnl=${bpnl:+.2f}")

    print("\n=== 3. Non-Filled Signal Reasons ===")
    reasons = conn.execute(
        """
        SELECT ledger_type, fill_status, COALESCE(skip_reason, 'NONE'), COUNT(*)
        FROM paper_trades
        WHERE fill_status != 'FILLED'
        GROUP BY ledger_type, fill_status, skip_reason
        ORDER BY COUNT(*) DESC
        LIMIT 20
        """
    ).fetchall()
    if not reasons:
        print("  (none)")
    for ledger, status, reason, cnt in reasons:
        print(f"  {ledger:6s} | {status:16s} | {reason:38s} | {cnt}")

    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
