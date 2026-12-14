# AI-Generated Code - 2026-12-02 - Grok 4.7
"""
Expiry lab for Olymp Fixed Time.

Rules are locked before the score is read. No indicator search.

For each expiry H minutes, on non-overlapping blocks that do not cross a gap:
  follow  — bet the next block continues the previous block's direction
  fade    — bet the next block reverses the previous block's direction
  htf4    — bet the next block continues the net direction of the prior 4 blocks

Decision set is the last 40% of each pair (time-ordered). Train is reported
only so a lucky in-sample number cannot be mistaken for a pass.

A horizon passes only when its out-of-sample 90% Wilson lower bound is above
the breakeven win rate of the payout.

  .venv/bin/python ft_expiry_lab.py
  .venv/bin/python ft_expiry_lab.py --payout 85

Sub-minute expiries (5s, 15s, 30s) are not scored: the cache is 1-minute bars.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".ot_bt_cache"
OUT_PATH = ROOT / "ft_expiry_lab.json"

# Pre-declared. Do not add horizons after seeing the table.
HORIZONS_MIN = (1, 2, 3, 5, 10, 15, 30)
RULES = ("follow", "fade", "htf4")
GAP_BREAK_S = 180.0
PAYOUT_DEFAULT = 85.0


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _wilson_lower(wins: int, n: int, z: float = 1.645) -> float:
    if n <= 0:
        return 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2.0 * n)
    spread = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return 100.0 * max(0.0, (centre - spread) / denom)


def _breakeven(payout_pct: float) -> float:
    return 100.0 / (1.0 + payout_pct / 100.0)


def _load_pairs() -> dict[str, list[tuple[int, float]]]:
    out: dict[str, list[tuple[int, float]]] = {}
    for path in sorted(CACHE_DIR.glob("*.json")):
        if path.name.startswith("_"):
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        pts = sorted(
            (int(r["ts"]), float(r["Close"]))
            for r in rows
            if r.get("Close") is not None and r.get("ts") is not None
        )
        if len(pts) >= 40:
            out[path.stem] = pts
    return out


def _segments(pts: list[tuple[int, float]]) -> list[list[tuple[int, float]]]:
    segs: list[list[tuple[int, float]]] = []
    cur: list[tuple[int, float]] = []
    prev_ts: int | None = None
    for ts, px in pts:
        if prev_ts is not None and ts - prev_ts > GAP_BREAK_S:
            if len(cur) >= 2:
                segs.append(cur)
            cur = []
        cur.append((ts, px))
        prev_ts = ts
    if len(cur) >= 2:
        segs.append(cur)
    return segs


def _block_returns(pts: list[tuple[int, float]], horizon_min: int) -> list[tuple[int, int]]:
    """Non-overlapping block signs. +1 up, -1 down. Flats are dropped."""
    h = horizon_min * 60
    signs: list[tuple[int, int]] = []
    for seg in _segments(pts):
        # Walk by timestamp buckets of exactly h seconds when bars exist.
        i = 0
        n = len(seg)
        while i < n:
            start_ts, start_px = seg[i]
            end_ts = start_ts + h
            j = i
            while j + 1 < n and seg[j + 1][0] <= end_ts:
                j += 1
            if j == i or seg[j][0] < end_ts - 30:
                i += 1
                continue
            end_px = seg[j][1]
            if end_px > start_px:
                signs.append((start_ts, 1))
            elif end_px < start_px:
                signs.append((start_ts, -1))
            i = j
    return signs


def _score_rule(signs: list[tuple[int, int]], rule: str) -> list[bool]:
    """Each item is a settled bet on signs[i], using only earlier signs."""
    wins: list[bool] = []
    for i in range(len(signs)):
        if rule in {"follow", "fade"}:
            if i < 1:
                continue
            pred = signs[i - 1][1]
            if rule == "fade":
                pred = -pred
        elif rule == "htf4":
            if i < 4:
                continue
            net = sum(s for _, s in signs[i - 4 : i])
            if net == 0:
                continue
            pred = 1 if net > 0 else -1
        else:
            raise ValueError(rule)
        wins.append(pred == signs[i][1])
    return wins


def _pack(wins: list[bool], payout_pct: float) -> dict[str, Any]:
    n = len(wins)
    w = sum(1 for x in wins if x)
    wr = 100.0 * w / n if n else 0.0
    lower = _wilson_lower(w, n)
    ev = (w / n) * (payout_pct / 100.0) - ((n - w) / n) if n else 0.0
    return {
        "n": n,
        "wins": w,
        "losses": n - w,
        "wr_pct": round(wr, 2),
        "wilson90_lower_pct": round(lower, 2),
        "expectancy_per_1": round(ev, 4),
    }


def run_lab(payout_pct: float) -> dict[str, Any]:
    pairs = _load_pairs()
    if not pairs:
        raise RuntimeError(f"No candles in {CACHE_DIR}")

    be = _breakeven(payout_pct)
    rows: list[dict[str, Any]] = []
    for horizon in HORIZONS_MIN:
        by_rule_train: dict[str, list[bool]] = defaultdict(list)
        by_rule_oos: dict[str, list[bool]] = defaultdict(list)
        for _ticker, pts in pairs.items():
            signs = _block_returns(pts, horizon)
            if len(signs) < 8:
                continue
            cut = int(len(signs) * 0.60)
            train_signs = signs[:cut]
            oos_signs = signs[cut:]
            for rule in RULES:
                by_rule_train[rule].extend(_score_rule(train_signs, rule))
                by_rule_oos[rule].extend(_score_rule(oos_signs, rule))
        for rule in RULES:
            oos = _pack(by_rule_oos[rule], payout_pct)
            train = _pack(by_rule_train[rule], payout_pct)
            passed = (
                oos["n"] >= 200
                and oos["wilson90_lower_pct"] > be
                and oos["expectancy_per_1"] > 0
            )
            rows.append(
                {
                    "horizon_min": horizon,
                    "rule": rule,
                    "train": train,
                    "oos": oos,
                    "passed": passed,
                }
            )

    payload = {
        "generated_at": _ts(),
        "payout_pct": payout_pct,
        "breakeven_wr_pct": round(be, 2),
        "rules": {
            "follow": "next block continues the previous block",
            "fade": "next block reverses the previous block",
            "htf4": "next block continues the net sign of the prior 4 blocks",
        },
        "horizons_min": list(HORIZONS_MIN),
        "split": "per pair, first 60% train, last 40% out of sample",
        "sub_minute": "not scored; cache is 1-minute bars",
        "rows": rows,
        "passes": [r for r in rows if r["passed"]],
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _print(payload: dict[str, Any]) -> None:
    be = payload["breakeven_wr_pct"]
    console.print(
        Panel(
            "[bold]Expiry lab[/] · follow / fade / htf4\n"
            f"Payout {payload['payout_pct']}% · breakeven {be}%\n"
            "Decision column is out-of-sample. Sub-minute is not in this cache.",
            border_style="cyan",
        )
    )
    table = Table(title="Out of sample", box=None)
    table.add_column("Expiry")
    table.add_column("Rule")
    table.add_column("W/L")
    table.add_column("WR%")
    table.add_column("Wilson90")
    table.add_column("EV/$1")
    table.add_column("Pass")
    for row in payload["rows"]:
        oos = row["oos"]
        table.add_row(
            f"{row['horizon_min']}m",
            row["rule"],
            f"{oos['wins']}/{oos['losses']}",
            str(oos["wr_pct"]),
            str(oos["wilson90_lower_pct"]),
            str(oos["expectancy_per_1"]),
            "YES" if row["passed"] else "",
        )
    console.print(table)
    if payload["passes"]:
        console.print("[green]A horizon cleared breakeven out of sample.[/]")
    else:
        console.print(
            f"[yellow]No expiry cleared Wilson90 > {be}% on the decision set.[/]\n"
            f"[dim]Full dump → {OUT_PATH.name}[/]"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Locked-rule expiry lab")
    ap.add_argument("--payout", type=float, default=PAYOUT_DEFAULT)
    args = ap.parse_args()
    _print(run_lab(args.payout))


if __name__ == "__main__":
    main()
