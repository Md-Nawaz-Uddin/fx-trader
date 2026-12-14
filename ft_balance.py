# AI-Generated Code - 2026-08-05 - Composer
"""
Tap-frequency vs quality balancer for Fixed Time 1m DEMO.

PHASE_A (active): classic 1m FT playbook for DEMO learning.
  Aim WR ~60% (above ~54% BE) · taps/hr ~3–6 · sample ≥50 trades
  then tighten toward TARGET/QUALITY.

Lessons kept as hard vetoes:
  • Stoch never against · |chg|≥0.003 · no EMA chase
  • Circuit-breaker after loss streaks (session policy)
  • 5m must agree · 15m HTF priority (align boost / fight veto) — not fixed UP/DOWN favoritism
  • Loss cool 45m/ticker · JPY+AUD family cool · 8m pair gap

Softened vs prior TARGET flop (1 tap / 3h):
  • 30s = timing bonus when warm, not a hard gate
  • Rejection preferred for UP; required for DOWN
  • 5m bias filter (classic HTF continuation)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BalanceProfile:
    """One named trade-off between taps/hour and expected WR."""

    name: str
    aim_wr: float
    aim_taps_per_hour: str
    min_adx: float
    min_abs_chg: float
    max_abs_chg: float
    require_stoch_cross: bool
    block_opposing_stoch: bool
    prefer_rejection: bool
    require_rejection: bool
    max_ema_atr: float
    use_30s_entry: bool
    require_30s_entry: bool
    require_30s_stoch_turn: bool
    # Classic guides: only continue with higher-TF bias
    use_5m_bias: bool
    min_score: int
    min_gap_s: float
    max_same_dir: int
    pace_low_taps: int
    pace_high_taps: int
    pace_relax: int
    pace_tighten: int
    pace_floor: int
    note: str
    # Per-direction gates. Defaults reproduce the pre-v3.6 behaviour so other
    # profiles are unchanged; PHASE_A overrides them from session evidence.
    up_min_adx: float = 40.0
    up_max_adx: float = 999.0
    up_min_score: int = 0  # 0 = fall back to min_score
    up_require_rejection: bool = False
    down_min_adx: float = 45.0
    down_require_rejection: bool = True


# Phase A v3.7 — ~18h DEMO 11W/10L (52.4%): DOWN 71% (always had a required
# rejection wick), UP 43%. Splitting UP by that same wick: 60% with vs 33%
# without. So UP now mirrors DOWN structurally instead of using a score cutoff.
PHASE_A = BalanceProfile(
    name="PHASE_A",
    aim_wr=58.0,
    aim_taps_per_hour="3–6",
    min_adx=35.0,  # ADX<35 was 0W/3L prior session
    min_abs_chg=0.003,
    max_abs_chg=0.0046,
    require_stoch_cross=False,
    block_opposing_stoch=True,
    prefer_rejection=True,
    require_rejection=False,  # UP soft; DOWN hard-required in ft_eval
    max_ema_atr=1.8,
    use_30s_entry=True,
    require_30s_entry=False,
    require_30s_stoch_turn=False,
    use_5m_bias=True,
    min_score=74,  # DOWN floor; UP raised to ≥93 inside ft_eval
    min_gap_s=100.0,
    max_same_dir=2,
    pace_low_taps=3,
    pace_high_taps=6,
    pace_relax=6,
    pace_tighten=5,
    pace_floor=68,
    note=(
        "Phase A v3.7: ADX≥35 · UP ADX 40–49 + rejection (DOWN mirror) · "
        "DOWN≥45+reject · 5m agree · 15m HTF · |chg|≤0.0046 · loss-cool · "
        "JPY/AUD family 20m · circuit 15m · HARD DOWN@ADX55/sc95 · "
        "aim ≥56% @ 3–6/hr."
    ),
    up_min_adx=40.0,
    up_max_adx=50.0,
    # Structural filter replaces the arbitrary score≥93 cutoff: on the ~18h
    # session UP with a rejection wick was 60% vs 33% without.
    up_min_score=0,
    up_require_rejection=True,
    down_min_adx=45.0,
    down_require_rejection=True,
)

FREQUENCY = BalanceProfile(
    name="FREQUENCY",
    aim_wr=58.0,
    aim_taps_per_hour="6–10",
    min_adx=22.0,
    min_abs_chg=0.003,
    max_abs_chg=0.0065,
    require_stoch_cross=False,
    block_opposing_stoch=True,
    prefer_rejection=True,
    require_rejection=False,
    max_ema_atr=2.0,
    use_30s_entry=True,
    require_30s_entry=False,
    require_30s_stoch_turn=False,
    use_5m_bias=False,
    min_score=48,
    min_gap_s=75.0,
    max_same_dir=1,
    pace_low_taps=5,
    pace_high_taps=10,
    pace_relax=6,
    pace_tighten=4,
    pace_floor=44,
    note="Max sample rate — after PHASE_A if still under-tapping.",
)

TARGET = BalanceProfile(
    name="TARGET",
    aim_wr=70.0,
    aim_taps_per_hour="3–5",
    min_adx=28.0,
    min_abs_chg=0.003,
    max_abs_chg=0.005,
    require_stoch_cross=False,
    block_opposing_stoch=True,
    prefer_rejection=True,
    require_rejection=True,
    max_ema_atr=1.6,
    use_30s_entry=True,
    require_30s_entry=False,
    require_30s_stoch_turn=False,
    use_5m_bias=True,
    min_score=60,
    min_gap_s=140.0,
    max_same_dir=1,
    pace_low_taps=3,
    pace_high_taps=6,
    pace_relax=4,
    pace_tighten=6,
    pace_floor=54,
    note="After PHASE_A proves ≥58% on 50+ fills — tighten rejection + score.",
)

BALANCED = BalanceProfile(
    name="BALANCED",
    aim_wr=72.0,
    aim_taps_per_hour="3–5",
    min_adx=28.0,
    min_abs_chg=0.003,
    max_abs_chg=0.0055,
    require_stoch_cross=False,
    block_opposing_stoch=True,
    prefer_rejection=True,
    require_rejection=True,
    max_ema_atr=1.5,
    use_30s_entry=True,
    require_30s_entry=False,
    require_30s_stoch_turn=False,
    use_5m_bias=True,
    min_score=62,
    min_gap_s=150.0,
    max_same_dir=1,
    pace_low_taps=3,
    pace_high_taps=6,
    pace_relax=4,
    pace_tighten=6,
    pace_floor=56,
    note="Mid step between PHASE_A and QUALITY.",
)

QUALITY = BalanceProfile(
    name="QUALITY",
    aim_wr=75.0,
    aim_taps_per_hour="1–3",
    min_adx=32.0,
    min_abs_chg=0.0035,
    max_abs_chg=0.005,
    require_stoch_cross=True,
    block_opposing_stoch=True,
    prefer_rejection=True,
    require_rejection=True,
    max_ema_atr=1.3,
    use_30s_entry=True,
    require_30s_entry=True,
    require_30s_stoch_turn=True,
    use_5m_bias=True,
    min_score=68,
    min_gap_s=240.0,
    max_same_dir=1,
    pace_low_taps=1,
    pace_high_taps=4,
    pace_relax=2,
    pace_tighten=8,
    pace_floor=62,
    note="Only after PHASE_A/TARGET prove out on large DEMO sample.",
)

PROFILES = {
    "PHASE_A": PHASE_A,
    "FREQUENCY": FREQUENCY,
    "TARGET": TARGET,
    "BALANCED": BALANCED,
    "QUALITY": QUALITY,
}

ACTIVE_PROFILE = "PHASE_A"


def get_profile(name: str | None = None) -> BalanceProfile:
    key = (name or ACTIVE_PROFILE).strip().upper()
    return PROFILES.get(key, PHASE_A)


def profile_banner(p: BalanceProfile | None = None, *, pace_score: int | None = None) -> str:
    p = p or get_profile()
    need = pace_score if pace_score is not None else p.min_score
    if p.require_30s_entry:
        entry = "30s REQ"
    elif p.use_30s_entry:
        entry = "30s bonus"
    else:
        entry = "1m"
    rej = "REQ" if p.require_rejection else ("pref" if p.prefer_rejection else "off")
    htf = " · 5m bias" if p.use_5m_bias else ""
    return (
        f"Balance [{p.name}] soft-score · aim WR ~{p.aim_wr:.0f}% · "
        f"taps/hr ~{p.aim_taps_per_hour} · "
        f"ADX≥{p.min_adx:.0f} · |chg| {p.min_abs_chg}–{p.max_abs_chg}% · "
        f"score≥{need} · reject={rej} · EMA≤{p.max_ema_atr:.1f}·ATR · "
        f"entry={entry}{htf}\n"
        f"{p.note}"
    )
