# AI-Generated Code - 2026-09-15 - Composer
"""FT-style proximity ranking for the Forex hunter.

Binary qualify-or-skip made the book look "stuck" for long stretches. This
module ranks every pair by how close it is to a real tap — same idea as
ft_session_policy.proximity_key — so the live loop can sit on near-ready seats
and only full-rescan the book every ~30s.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


# Checks that can flip on the next 5m candle — worth waiting on a seat.
TRIGGER_CHECKS: frozenset[str] = frozenset(
    {
        "pullback_tag",
        "reclaim_candle",
        "don_break",
        "dir_candle",
        "macd_flip",
        "engulf_body",
        "engulf_range",
        # Closed-bar confirmation: the forming bar already qualifies, we are
        # only waiting for it to close (or the closed signal aged past the
        # entry window and the next bar decides).
        "bar_close",
        "signal_stale",
    }
)


@dataclass(frozen=True)
class MissBreakdown:
    structural: int
    trigger: int
    other: int


def miss_breakdown(missing: Sequence[str] | None) -> MissBreakdown:
    structural = trigger = other = 0
    for name in missing or ():
        if name in TRIGGER_CHECKS:
            trigger += 1
        else:
            # ADX / EMA stack / HTF / lab / cost are regime / gate — structural.
            structural += 1
    return MissBreakdown(structural, trigger, other)


def is_wrong_regime(missing: Sequence[str] | None, *, min_structural: int = 2) -> bool:
    return miss_breakdown(missing).structural >= min_structural


def is_near_ready(
    missing: Sequence[str] | None,
    *,
    max_structural: int = 0,
    max_trigger: int = 2,
) -> bool:
    mb = miss_breakdown(missing)
    return mb.structural <= max_structural and mb.trigger <= max_trigger


def watch_budget_s(missing: Sequence[str] | None) -> tuple[float, str]:
    """How long to park on this seat before re-ranking (seconds, reason)."""
    from forex.config import (
        WATCH_IDLE_BASE_S,
        WATCH_MAX_HOLD_S,
        WATCH_NEAR_EXTRA_S,
    )

    mb = miss_breakdown(missing)
    if mb.structural >= 2:
        return WATCH_IDLE_BASE_S, f"wrong regime ({mb.structural} structural)"
    if mb.structural == 0 and mb.trigger <= 2:
        tags = [m for m in (missing or ()) if m in TRIGGER_CHECKS]
        why = "+".join(tags) if tags else "armed"
        return min(WATCH_MAX_HOLD_S, WATCH_IDLE_BASE_S + WATCH_NEAR_EXTRA_S), (
            f"near-ready waiting on {why}"
        )
    if mb.structural <= 1:
        return min(WATCH_MAX_HOLD_S, WATCH_IDLE_BASE_S + 30.0), "one structural miss"
    return WATCH_IDLE_BASE_S, "distant"


def proximity_key(
    missing: Sequence[str] | None,
    *,
    quality: float = 0.0,
    adx: float = 0.0,
    cost_r: float = 0.0,
    class_rank: int = 9,
) -> tuple:
    """Ascending: closer to a live tap ranks first."""
    mb = miss_breakdown(missing)
    wrong = 1 if mb.structural >= 2 else 0
    return (
        wrong,
        mb.structural,
        mb.trigger,
        class_rank,
        round(cost_r, 3),
        -float(quality or 0.0),
        -float(adx or 0.0),
    )
