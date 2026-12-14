# AI-Generated Code - 2026-09-14 - Cursor Grok 4.6
"""
Locked walk-forward lab on settled Olymp DEMO tickets.

Labels are OT curs_open/curs_close (100% match). Candle sims are not used.
Splits are by calendar so later filters cannot peek at the test window.

  train  Aug 1–6
  val    Aug 7–9
  test   Aug 10–15

A rule is approved only if train, val, and test are all ≥ breakeven, test
n is large enough, and test EV is positive. Candidate list is fixed here
before looking at test — do not add a rule after seeing the report.

Default universe is current PHASE_A DEMO (FT-PHASE_A-soft + HARDENED).
Early unlabeled sessions are excluded so Aug 1's 74% does not leak in.

  .venv/bin/python ft_demo_lab.py
  .venv/bin/python ft_demo_lab.py --universe all
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ft_sim_accuracy import load_demo_trades, _wr
from ft_validation import breakeven_wr, wilson_lower

console = Console()
ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "ft_demo_lab.json"
PAYOUT_PCT = 85.0
BE = breakeven_wr(PAYOUT_PCT)
MIN_TEST_N = 25

TRAIN_END = "2026-08-07 00:00:00"
VAL_END = "2026-08-10 00:00:00"

RuleFn = Callable[[dict[str, Any]], bool]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _phase(ts: str) -> str:
    if ts < TRAIN_END:
        return "train"
    if ts < VAL_END:
        return "val"
    return "test"


# Fixed before the run. Names and predicates stay in this list.
RULES: list[tuple[str, RuleFn]] = [
    ("all", lambda t: True),
    (
        "phase_a_chg_0.003-0.0046",
        lambda t: 0.003 <= t["abs_chg"] <= 0.0046,
    ),
    (
        "chg_0.0035-0.008",
        lambda t: 0.0035 <= t["abs_chg"] < 0.008,
    ),
    (
        "chg_0.0035-0.0046",
        lambda t: 0.0035 <= t["abs_chg"] <= 0.0046,
    ),
    (
        "chg_0.0035-0.005",
        lambda t: 0.0035 <= t["abs_chg"] <= 0.005,
    ),
    ("down_only", lambda t: t["action"] == "DOWN"),
    (
        "down_chg_0.0035-0.008",
        lambda t: t["action"] == "DOWN" and 0.0035 <= t["abs_chg"] < 0.008,
    ),
    (
        "block_up_score_95",
        lambda t: not (t["action"] == "UP" and (t.get("score") or 0) >= 95),
    ),
    (
        "block_gbp_aud_base",
        lambda t: t.get("base") not in {"GBP", "AUD"},
    ),
    (
        "block_gbp_aud_and_up95",
        lambda t: t.get("base") not in {"GBP", "AUD"}
        and not (t["action"] == "UP" and (t.get("score") or 0) >= 95),
    ),
    (
        "phase_a_chg_and_block_up95",
        lambda t: 0.003 <= t["abs_chg"] <= 0.0046
        and not (t["action"] == "UP" and (t.get("score") or 0) >= 95),
    ),
    (
        "chg_0.0035-0.008_block_up95",
        lambda t: 0.0035 <= t["abs_chg"] < 0.008
        and not (t["action"] == "UP" and (t.get("score") or 0) >= 95),
    ),
]


def _is_phase_a(trade: dict[str, Any]) -> bool:
    policy = trade.get("policy") or ""
    return policy.startswith("FT-PHASE_A") or "was PHASE_A" in policy


def _score_rule(
    trades: list[dict[str, Any]],
    fn: RuleFn,
) -> dict[str, Any]:
    buckets: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for t in trades:
        if fn(t):
            buckets[_phase(t["place_ts"])].append(t["ot_result"])
    phases = {name: _wr(xs) for name, xs in buckets.items()}
    for name, xs in buckets.items():
        wins = sum(1 for x in xs if x == "win")
        phases[name]["wilson90_lower_pct"] = round(wilson_lower(wins, len(xs)), 2)
    train, val, test = phases["train"], phases["val"], phases["test"]
    candidate = (
        train["n"] >= MIN_TEST_N
        and val["n"] >= 12
        and test["n"] >= MIN_TEST_N
        and train["wr_pct"] >= BE
        and val["wr_pct"] >= BE
    )
    approved = (
        candidate
        and test["wr_pct"] >= BE
        and test["expectancy_per_1"] > 0
    )
    return {
        **phases,
        "candidate": candidate,
        "approved": approved,
    }


def run(*, universe: str = "phase_a") -> dict[str, Any]:
    trades = load_demo_trades()
    trades = sorted(trades, key=lambda t: t["place_ts"])
    if universe == "phase_a":
        trades = [t for t in trades if _is_phase_a(t)]
    split_counts = {"train": 0, "val": 0, "test": 0}
    for t in trades:
        split_counts[_phase(t["place_ts"])] += 1

    rows = []
    for name, fn in RULES:
        scored = _score_rule(trades, fn)
        rows.append({"rule": name, **scored})

    approved = [r for r in rows if r["approved"]]
    approved.sort(
        key=lambda r: (r["test"]["expectancy_per_1"], r["test"]["n"]),
        reverse=True,
    )
    winner = approved[0]["rule"] if approved else None

    report = {
        "generated_at": _now(),
        "universe": universe,
        "payout_pct": PAYOUT_PCT,
        "breakeven_wr_pct": round(BE, 2),
        "min_test_n": MIN_TEST_N,
        "split": {
            "train": f"place_ts < {TRAIN_END}",
            "val": f"{TRAIN_END} ≤ place_ts < {VAL_END}",
            "test": f"place_ts ≥ {VAL_END}",
            "counts": split_counts,
        },
        "label_note": (
            "Win/loss from Olymp curs_open → curs_close on DEMO tickets. "
            "Not a candle-close simulation."
        ),
        "universe_wr": _wr([t["ot_result"] for t in trades]),
        "rules": rows,
        "approved": [r["rule"] for r in approved],
        "winner": winner,
        "apply": {
            "phase_a_min_abs_chg": 0.0035 if winner and "0.0035" in winner else None,
            "phase_a_max_abs_chg": (
                0.008
                if winner and "0.008" in winner
                else 0.0046
                if winner and "0.0046" in winner
                else 0.005
                if winner and "0.005" in winner
                else None
            ),
        },
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print(report: dict[str, Any]) -> None:
    counts = report["split"]["counts"]
    console.print(
        Panel(
            f"Locked DEMO lab · train {counts['train']} · val {counts['val']} · "
            f"test {counts['test']}\n"
            f"Approve only if all three halves ≥ {report['breakeven_wr_pct']:.1f}% "
            f"and test n≥{report['min_test_n']}.\n"
            f"Universe: {report.get('universe', 'phase_a')}\n"
            f"Winner: {report['winner'] or 'none — keep live gates'}",
            title="1m DEMO walk-forward",
            border_style="cyan",
        )
    )
    table = Table(box=None)
    table.add_column("Rule")
    table.add_column("Train", justify="right")
    table.add_column("Val", justify="right")
    table.add_column("Test", justify="right")
    table.add_column("Test EV", justify="right")
    table.add_column("Gate")
    for row in report["rules"]:
        def cell(p: dict[str, Any]) -> str:
            return f"{p['wr_pct']:.1f}% n={p['n']}"

        gate = (
            "APPROVE"
            if row["approved"]
            else "candidate"
            if row["candidate"]
            else "no"
        )
        table.add_row(
            row["rule"],
            cell(row["train"]),
            cell(row["val"]),
            cell(row["test"]),
            f"{row['test']['expectancy_per_1']:+.3f}",
            gate,
        )
    console.print(table)
    console.print(f"[dim]Wrote {OUT_PATH}[/]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Locked DEMO walk-forward lab")
    ap.add_argument(
        "--universe",
        choices=("phase_a", "all"),
        default="phase_a",
        help="phase_a = current live policy only (default)",
    )
    args = ap.parse_args()
    _print(run(universe=args.universe))
