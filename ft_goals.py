# AI-Generated Code - 2026-08-02 - Composer
"""
Win-rate goals from lesson-learned demo sessions.

Used so each new auto-test has a clear target to beat, not just
“hope it wins.” Update after each validated long demo.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WrGoals:
    """Targets for Fixed Time 1m demo accuracy tests."""

    # Combined full OT demo history across long auto sessions
    # USDCAD lesson ~18/30 + NZDCHF test3 ~17/29 decided ≈ ~58–60%
    baseline_ot_wr: float = 59.0
    baseline_ot_n: int = 60
    # NZDCHF filter replay: |chg|≥0.003 kept 17W/6L
    baseline_logged_wr: float = 73.9
    baseline_logged_n: int = 23
    # Breakeven at typical ~85% FT payout
    breakeven_wr: float = 54.0
    target_wr: float = 58.0
    # Stretch after Phase A works — not the first gate
    stretch_wr: float = 65.0
    lesson_note: str = (
        "PHASE_A v3.1: ADX≥28 · |chg|≤0.005 · same-dir ladder · "
        "AUD avoid after 1L · FX-only · HARDENED kept · aim ≥56% @ 4–7/hr"
    )


GOALS = WrGoals()


def compare_session(wins: int, losses: int) -> dict:
    """Compare a session WR to baseline / target / stretch."""
    n = wins + losses
    wr = (100.0 * wins / n) if n else None
    g = GOALS
    if wr is None:
        return {
            "n": 0,
            "wr": None,
            "vs_baseline_ot": None,
            "vs_target": None,
            "vs_stretch": None,
            "vs_breakeven": None,
            "verdict": "no settled trades yet",
        }
    return {
        "n": n,
        "wr": round(wr, 1),
        "wins": wins,
        "losses": losses,
        "target_wr": g.target_wr,
        "stretch_wr": g.stretch_wr,
        "baseline_ot_wr": g.baseline_ot_wr,
        "breakeven_wr": g.breakeven_wr,
        "vs_baseline_ot": round(wr - g.baseline_ot_wr, 1),
        "vs_target": round(wr - g.target_wr, 1),
        "vs_stretch": round(wr - g.stretch_wr, 1),
        "vs_breakeven": round(wr - g.breakeven_wr, 1),
        "verdict": (
            "hit stretch"
            if wr >= g.stretch_wr
            else "hit target"
            if wr >= g.target_wr
            else "above baseline"
            if wr >= g.baseline_ot_wr
            else "above breakeven"
            if wr >= g.breakeven_wr
            else "below breakeven"
        ),
    }


def goals_banner() -> str:
    g = GOALS
    return (
        f"Goals (1m FT demo): breakeven ~{g.breakeven_wr:.0f}% · "
        f"baseline OT ~{g.baseline_ot_wr:.0f}% · "
        f"target {g.target_wr:.0f}% · stretch {g.stretch_wr:.0f}%\n"
        f"{g.lesson_note}"
    )
