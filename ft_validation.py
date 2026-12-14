# AI-Generated Code - 2026-08-09 - GPT-5.6
"""Shared, leakage-resistant validation helpers for Fixed Time research."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class CalendarSplit:
    train_end: pd.Timestamp
    validation_end: pd.Timestamp
    embargo: pd.Timedelta

    def phase(self, ts: Any) -> str | None:
        stamp = pd.Timestamp(ts)
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize("UTC")
        else:
            stamp = stamp.tz_convert("UTC")
        if abs(stamp - self.train_end) <= self.embargo:
            return None
        if abs(stamp - self.validation_end) <= self.embargo:
            return None
        if stamp < self.train_end:
            return "train"
        if stamp < self.validation_end:
            return "validation"
        return "test"


def calendar_split(
    timestamps: Iterable[Any],
    *,
    train_fraction: float = 0.50,
    validation_fraction: float = 0.25,
    embargo_bars: int = 180,
) -> CalendarSplit:
    """Create global UTC boundaries shared by every pair."""
    idx = pd.DatetimeIndex(pd.to_datetime(list(timestamps), utc=True)).sort_values()
    if len(idx) < 12:
        raise ValueError("Need at least 12 timestamps for calendar validation")
    train_i = max(1, min(len(idx) - 2, int(len(idx) * train_fraction)))
    val_i = max(
        train_i + 1,
        min(len(idx) - 1, int(len(idx) * (train_fraction + validation_fraction))),
    )
    return CalendarSplit(
        train_end=idx[train_i],
        validation_end=idx[val_i],
        embargo=pd.Timedelta(minutes=max(0, embargo_bars)),
    )


def breakeven_wr(payout_pct: float) -> float:
    return 100.0 / (1.0 + float(payout_pct) / 100.0)


def wilson_lower(wins: int, n: int, z: float = 1.645) -> float:
    """One-sided 90% Wilson lower confidence bound, in percent."""
    if n <= 0:
        return 0.0
    p = wins / n
    den = 1.0 + z * z / n
    center = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return 100.0 * (center - margin) / den


def expectancy_per_1(wins: int, n: int, payout_pct: float) -> float:
    if n <= 0:
        return 0.0
    return (wins / n) * (payout_pct / 100.0) - ((n - wins) / n)


def dedupe_episodes(
    trades: list[dict[str, Any]],
    *,
    min_gap_bars: int = 5,
) -> list[dict[str, Any]]:
    """Keep one independent episode per ticker/setup/side within the gap."""
    ordered = sorted(trades, key=lambda row: pd.Timestamp(row["bar_ts"]))
    kept: list[dict[str, Any]] = []
    last: dict[tuple[str, str, str], pd.Timestamp] = {}
    gap = pd.Timedelta(minutes=max(1, min_gap_bars))
    for row in ordered:
        ts = pd.Timestamp(row["bar_ts"])
        key = (
            str(row.get("ticker") or ""),
            str(row.get("setup_id") or ""),
            str(row.get("action") or ""),
        )
        if key in last and ts - last[key] < gap:
            continue
        kept.append(row)
        last[key] = ts
    return kept


def summarize(
    trades: list[dict[str, Any]],
    *,
    payout_pct: float = 85.0,
) -> dict[str, Any]:
    n = len(trades)
    wins = sum(str(t.get("result") or "").lower() == "win" for t in trades)
    by_pair: dict[str, int] = {}
    for trade in trades:
        ticker = str(trade.get("ticker") or "?")
        by_pair[ticker] = by_pair.get(ticker, 0) + 1
    max_pair_share = max(by_pair.values(), default=0) / n if n else 0.0
    return {
        "n": n,
        "wins": wins,
        "losses": n - wins,
        "wr_pct": round(100.0 * wins / n, 2) if n else 0.0,
        "wilson90_lower_pct": round(wilson_lower(wins, n), 2),
        "expectancy_per_1": round(expectancy_per_1(wins, n, payout_pct), 4),
        "max_pair_share_pct": round(100.0 * max_pair_share, 1),
    }
