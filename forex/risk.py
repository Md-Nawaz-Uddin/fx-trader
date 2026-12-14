# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Stop-loss / take-profit plan plus live management (trail to breakeven)."""

from __future__ import annotations

from dataclasses import dataclass, replace

from forex.config import (
    CONF_TIER_HIGH,
    CONF_TIER_MID,
    COST_BPS_BY_CLASS,
    EXIT_MODE,
    RR,
    SL_ATR,
    STOP_PROFILE_HIGH,
    STOP_PROFILE_LOW,
    STOP_PROFILE_MID,
    TOXIC_PAIRS,
    STAGNATION_AFTER_S,
    STAGNATION_MAX_MFE_R,
    TRAIL_AT_R,
    TRAIL_ATR_MULT,
    TRAIL_MAX_EXCURSION_R,
    TRAIL_MAX_LOCK_R,
    TRAIL_START_R,
)


@dataclass(frozen=True)
class TradePlan:
    side: str
    entry: float
    sl: float
    tp: float
    risk: float
    reward: float
    rr: float
    atr: float


@dataclass(frozen=True)
class StopProfile:
    """Stop/target geometry for one confidence tier."""

    name: str
    sl_atr: float
    rr: float
    min_atr_mult: float
    max_atr_mult: float
    time_stop_scale: float


def stop_profile(conf: float) -> StopProfile:
    """Geometry from the same confidence score that sizes the multiplicator.

    A weak setup gets a tight stop, a near target and a short leash so it
    resolves fast; a strong one is allowed room to run. Previously every trade
    used the same 2.5xATR ceiling and RR 2.0, so the target always sat 5xATR
    away and even losers took hours to settle.
    """
    c = float(conf or 0.0)
    if c < CONF_TIER_MID:
        vals, name = STOP_PROFILE_LOW, "low"
    elif c < CONF_TIER_HIGH:
        vals, name = STOP_PROFILE_MID, "mid"
    else:
        vals, name = STOP_PROFILE_HIGH, "high"
    sl_atr, rr, min_mult, max_mult, t_scale = vals
    return StopProfile(
        name=name,
        sl_atr=float(sl_atr),
        rr=float(rr),
        min_atr_mult=float(min_mult),
        max_atr_mult=float(max_mult),
        time_stop_scale=float(t_scale),
    )


# The one stop/target/clock the lab walks and the runner places.
# Until 2026-11-23 the runner picked a tier from a confidence score that
# included the lab row's own EV, so its stops were 2.0 or 2.5 ATR at 2.0R or
# 2.5R on a 3h or 4h clock while every lab trade was this geometry on 4h.
# Only 6 of 31 live fills had a lab trade on the same bar, and those 6
# carried a different stop. Tiers stay available to the lab as experiments.
BASE_PROFILE = StopProfile(
    name="base",
    sl_atr=float(SL_ATR),
    rr=float(RR),
    min_atr_mult=0.4,
    max_atr_mult=2.5,
    time_stop_scale=1.0,
)


def is_toxic(ticker: str) -> bool:
    raw = str(ticker or "").upper()
    for token in ("/", " ", "-", "_", "OTC"):
        raw = raw.replace(token, "")
    return raw in TOXIC_PAIRS


def plan_trade(
    side: str,
    entry: float,
    atr_v: float,
    swing_hi: float,
    swing_lo: float,
    *,
    sl_atr: float = SL_ATR,
    rr: float = RR,
    profile: StopProfile | None = None,
) -> TradePlan | None:
    """ATR stop, optionally widened to structure, then clamped to an ATR band.

    A swing that sits outside the ATR band used to return None and silently kill
    otherwise-valid signals (common on quiet FX). Clamp instead of reject.

    Pass ``profile`` to size the stop, target and clamp from confidence rather
    than the fixed SL_ATR / RR / 2.5xATR defaults.
    """
    if side not in {"UP", "DOWN"} or entry <= 0 or atr_v <= 0:
        return None
    if profile is not None:
        sl_atr, rr = profile.sl_atr, profile.rr
        min_mult, max_mult = profile.min_atr_mult, profile.max_atr_mult
    else:
        min_mult, max_mult = 0.4, 2.5
    atr_sl = sl_atr * atr_v
    min_risk = min_mult * atr_v
    max_risk = max_mult * atr_v
    if side == "UP":
        structure = swing_lo if swing_lo == swing_lo else entry - atr_sl
        sl = min(entry - atr_sl, structure)
        # Wider than max → pull up to max ATR; tighter than min → push down.
        sl = max(sl, entry - max_risk)
        sl = min(sl, entry - min_risk)
        risk = entry - sl
        if risk <= 0:
            return None
        tp = entry + rr * risk
    else:
        structure = swing_hi if swing_hi == swing_hi else entry + atr_sl
        sl = max(entry + atr_sl, structure)
        sl = min(sl, entry + max_risk)
        sl = max(sl, entry + min_risk)
        risk = sl - entry
        if risk <= 0:
            return None
        tp = entry - rr * risk
    return TradePlan(
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        risk=risk,
        reward=abs(tp - entry),
        rr=rr,
        atr=atr_v,
    )


def entry_plan(
    side: str,
    px: float,
    atr_v: float,
    swing_hi: float,
    swing_lo: float,
) -> TradePlan | None:
    """Stop and target for an entry at ``px`` off a closed signal bar.

    ``px`` is the first price after the bar closed: the next 1m open in the
    lab, the live quote in the runner. ATR and swings come from the signal
    bar. Same function, same numbers, both sides.
    """
    return plan_trade(side, px, atr_v, swing_hi, swing_lo, profile=BASE_PROFILE)


def cost_bps(asset_class: str, pair: str = "") -> float:
    """Round-trip cost of a trade in basis points of its entry price.

    Olymp Trade's published commission for the pair (e:1051) is the whole
    cost. Measured on the 62 demo fills from 28 Aug to 23 Nov 2026: dollars
    lost to costs matched the published rate pair by pair (FX 1.6bp paid vs
    1.5bp published, silver 10.4 vs 10.6, gold 5.0 vs 5.0, NQ 2.3 vs 2.4),
    and fills landed on the quoted price (+0.004R). Until 2026-11-24 a class
    estimate was used as a floor under the published rate; it charged FX and
    index trades about four times what the account paid. The class estimate
    now prices only a pair with no published rate.
    """
    if pair:
        from forex.costs import commission_bps

        bps = commission_bps(pair)
        if bps is not None and bps > 0:
            return float(bps)
    return float(COST_BPS_BY_CLASS.get(asset_class, COST_BPS_BY_CLASS["other"]))


def cost_r(
    asset_class: str,
    entry: float,
    risk: float,
    *,
    pair: str = "",
    bps: float | None = None,
) -> float:
    """Round-trip cost expressed in R (risk units).

    ``bps`` prices the trade with a rate the caller already holds (the rate
    logged with a live decision); otherwise ``cost_bps`` supplies it.
    """
    if entry <= 0 or risk <= 0:
        return 0.0
    rate = float(bps) if bps is not None and bps > 0 else cost_bps(asset_class, pair)
    return (entry * rate / 10_000.0) / risk


def stop_width_bps(entry: float, sl: float) -> float:
    """Stop distance in basis points of price. Under ~15bp a 5m bar's noise hits it."""
    if entry <= 0:
        return 0.0
    return abs(float(entry) - float(sl)) / float(entry) * 10_000.0


def trail_plan(
    plan: TradePlan,
    high: float,
    low: float,
    *,
    mode: str = EXIT_MODE,
    best_high: float | None = None,
    best_low: float | None = None,
) -> TradePlan:
    """Ratchet the stop. Never loosens it.

    be           — lock SL at entry after TRAIL_AT_R
    chandelier   — ATR trail from best price once TRAIL_START_R is reached
    be_then_atr  — breakeven floor at 1R, then ATR trail (default)

    Extremes beyond TRAIL_MAX_EXCURSION_R are clamped (bad ticks must not
    yank the stop to ~0). Locked profit is capped at TRAIL_MAX_LOCK_R.
    """
    if plan.risk <= 0:
        return plan
    up = plan.side == "UP"
    hi = max(high, best_high) if best_high is not None else high
    lo = min(low, best_low) if best_low is not None else low
    # Clamp poisoned extremes (e.g. a 0.0 tick on GBPUSD).
    max_move = plan.risk * TRAIL_MAX_EXCURSION_R
    hi = min(hi, plan.entry + max_move)
    lo = max(lo, plan.entry - max_move)
    if hi < plan.entry:
        hi = plan.entry
    if lo > plan.entry:
        lo = plan.entry

    reached_r = (hi - plan.entry) / plan.risk if up else (plan.entry - lo) / plan.risk

    new_sl = plan.sl
    if mode in {"be", "be_then_atr"} and reached_r >= TRAIL_AT_R:
        new_sl = max(new_sl, plan.entry) if up else min(new_sl, plan.entry)
    if mode in {"chandelier", "be_then_atr"} and reached_r >= TRAIL_START_R:
        # Prefer real ATR; fall back to risk if atr was stubbed (= risk).
        band_base = plan.atr if plan.atr > 0 else plan.risk
        band = TRAIL_ATR_MULT * band_base
        cand = hi - band if up else lo + band
        new_sl = max(new_sl, cand) if up else min(new_sl, cand)

    # Cap how much profit the trail may lock (keeps SL near the TP zone).
    lock_cap = plan.risk * TRAIL_MAX_LOCK_R
    if up:
        new_sl = min(new_sl, plan.entry + lock_cap)
    else:
        new_sl = max(new_sl, plan.entry - lock_cap)

    if (up and new_sl > plan.sl) or (not up and new_sl < plan.sl):
        return replace(plan, sl=new_sl)
    return plan


def bar_exit(plan: TradePlan, high: float, low: float) -> float | None:
    """Conservative fill price: stop is checked before target in the same bar."""
    if plan.side == "UP":
        if low <= plan.sl:
            return plan.sl
        if high >= plan.tp:
            return plan.tp
    else:
        if high >= plan.sl:
            return plan.sl
        if low <= plan.tp:
            return plan.tp
    return None


def _classify(r: float) -> str:
    if r > 0.005:
        return "win"
    if r < -0.005:
        return "loss"
    return "be"


def path_result(
    plan: TradePlan,
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    manage: bool = True,
    mode: str = EXIT_MODE,
    cost_in_r: float = 0.0,
    stag_after_min: int | None = None,
    stag_max_mfe_r: float | None = None,
    stop_pad_r: float = 0.0,
) -> tuple[str, int, float]:
    """Walk 1m bars to an exit. Returns (result, held_min, R net of costs).

    A trade that has not traveled ``stag_max_mfe_r`` in its favor by
    ``stag_after_min`` is closed there (``stag``). That is the live rule.
    Pass ``stag_after_min=0`` to hold until the stop, the target, or the
    end of the path.

    ``stop_pad_r`` pulls the stop toward the entry by that many R. Olymp
    Trade's dollar stop fires that far before the printed price stop,
    because the spread is already in the loss. R is still scored on the
    original risk.
    """
    if stag_after_min is None:
        stag_after_min = int(STAGNATION_AFTER_S // 60)
    if stag_max_mfe_r is None:
        stag_max_mfe_r = float(STAGNATION_MAX_MFE_R)
    up = plan.side == "UP"
    live = plan
    pad_r = min(0.5, max(0.0, float(stop_pad_r or 0.0)))
    if pad_r > 0 and plan.risk > 0:
        pad = plan.risk * pad_r
        if up:
            sl = min(plan.entry - plan.risk * 0.02, plan.sl + pad)
            sl = max(plan.sl, sl)
        else:
            sl = max(plan.entry + plan.risk * 0.02, plan.sl - pad)
            sl = min(plan.sl, sl)
        if sl != plan.sl:
            live = replace(plan, sl=sl)
    best_hi = plan.entry
    best_lo = plan.entry
    for i, (hi, lo, c) in enumerate(zip(highs, lows, closes, strict=False)):
        # Stop/target from the PREVIOUS bar's levels, then ratchet on this bar.
        exit_px = bar_exit(live, hi, lo)
        if exit_px is not None:
            r = (exit_px - live.entry) / live.risk if up else (live.entry - exit_px) / live.risk
            r -= cost_in_r
            return _classify(r), i + 1, round(r, 4)
        best_hi = max(best_hi, hi)
        best_lo = min(best_lo, lo)
        if stag_after_min > 0 and plan.risk > 0 and (i + 1) >= stag_after_min:
            mfe = (best_hi - plan.entry) / plan.risk if up else (plan.entry - best_lo) / plan.risk
            if mfe < stag_max_mfe_r:
                r = (c - plan.entry) / plan.risk if up else (plan.entry - c) / plan.risk
                r -= cost_in_r
                return "stag", i + 1, round(r, 4)
        if manage:
            live = trail_plan(live, hi, lo, mode=mode, best_high=best_hi, best_low=best_lo)
    last = closes[-1] if closes else live.entry
    r = (last - live.entry) / live.risk if up else (live.entry - last) / live.risk
    r -= cost_in_r
    return "time", len(closes), round(r, 4)
