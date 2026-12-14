# AI-Generated Code - 2026-09-15 - Composer
"""Forex hunter — FT-style proximity ranking over the CFD book.

Full-book scan is relatively expensive (resample+annotate). We:
  1. Score every allowed pair once (annotate once per pair)
  2. Rank by proximity (structural / trigger misses → quality → ADX)
  3. Surface fully-qualifying taps + near-ready seats
  4. Derive idle diagnostics from that same pass (no second walk)
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd

from forex.config import (
    ADX_TREND_HI,
    ADX_TREND_LO,
    HUNT_SETUP_IDS,
    HUNT_TAPE_MAX_AGE_S,
    MAX_COST_R,
    TIMEFRAMES,
)
from forex.memory import lab_row_for, preferred_combos, session_for_epoch
from forex.rank import is_near_ready, is_wrong_regime, proximity_key
from forex.risk import cost_r, is_toxic
from forex.setups import Candidate, score_pair
from forex.universe import asset_class_for, hunt_allowed

# Prefer liquid 24h books when proximity is otherwise equal (FT does regime first).
_CLASS_RANK = {
    "metal": 0,
    "crypto": 1,
    "fx": 2,
    "composite": 3,
    "commodity": 4,
    "index": 5,
    "stock": 6,
    "etf": 7,
}


def signal_cost_r_plan(ticker: str, plan_entry: float, plan_risk: float) -> float:
    return cost_r(asset_class_for(ticker), plan_entry, plan_risk, pair=ticker)


def _cand_cost(ticker: str, cand: Candidate) -> float:
    if cand.plan is None:
        return 0.0
    return signal_cost_r_plan(ticker, cand.plan.entry, cand.plan.risk)


def _apply_cost_gate(ticker: str, cand: Candidate) -> Candidate:
    if not cand.qualifies or cand.plan is None:
        return cand
    cr = _cand_cost(ticker, cand)
    if cr <= MAX_COST_R:
        return cand
    return Candidate(
        ticker=cand.ticker,
        setup_id=cand.setup_id,
        tf=cand.tf,
        side=cand.side,
        quality=cand.quality,
        missing=cand.missing + ("cost_gate",),
        adx=cand.adx,
        htf=cand.htf,
        plan=None,
        reason=cand.reason + f" · cost={cr:.2f}R",
        loc_1m=cand.loc_1m,
        qualifies=False,
        swing_hi=cand.swing_hi,
        swing_lo=cand.swing_lo,
        signal_bar=cand.signal_bar,
        bar_close_in_s=cand.bar_close_in_s,
        signal_age_s=cand.signal_age_s,
        signal_close_epoch=cand.signal_close_epoch,
    )


def _sort_key(ticker: str, cand: Candidate) -> tuple:
    return proximity_key(
        cand.missing,
        quality=cand.quality,
        adx=cand.adx,
        cost_r=_cand_cost(ticker, cand) if cand.plan else 0.0,
        class_rank=_CLASS_RANK.get(asset_class_for(ticker), 9),
    )


def _tape_age_s(df: pd.DataFrame, *, now: float) -> float | None:
    if df is None or len(df) == 0:
        return None
    ts = pd.Timestamp(df.index[-1])
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return now - ts.timestamp()


def stale_tape_tickers(
    histories: dict[str, pd.DataFrame],
    *,
    now: float | None = None,
    max_age_s: float = HUNT_TAPE_MAX_AGE_S,
) -> set[str]:
    """Pairs whose 1m tape stopped (market closed / dead feed) on a LIVE tape.

    Only meaningful when the book as a whole is live: if the freshest pair is
    itself older than ``max_age_s`` this is a historical tape (lab / tests)
    and nothing is marked stale.
    """
    now_s = time.time() if now is None else float(now)
    ages = {t: _tape_age_s(df, now=now_s) for t, df in histories.items()}
    live_ages = [a for a in ages.values() if a is not None]
    if not live_ages or min(live_ages) > max_age_s:
        return set()
    return {t for t, a in ages.items() if a is None or a > max_age_s}


def rank_universe(
    histories: dict[str, pd.DataFrame],
    *,
    loc_1m: int | None = None,
    skip: set[str] | None = None,
    now: float | None = None,
) -> list[tuple[str, Candidate | None, tuple]]:
    """Proximity-rank the hunt book. Returns (ticker, candidate, sort_key).

    On a live tape, pairs whose bars stopped (closed markets) are dropped: a
    15h-old MSFT bar must not out-rank XAUUSD for a WATCH seat.
    """
    skip = set(skip or set())
    if loc_1m is None:
        skip |= stale_tape_tickers(histories)
    scored: list[tuple[str, Candidate | None, tuple]] = []
    for ticker, df in histories.items():
        if ticker in skip or is_toxic(ticker) or not hunt_allowed(ticker):
            continue
        end = len(df) if loc_1m is None else min(loc_1m + 1, len(df))
        if end < 80:
            continue
        cand = score_pair(ticker, df.iloc[:end], now=now)
        if cand is not None:
            cand = _apply_cost_gate(ticker, cand)
        key = (
            _sort_key(ticker, cand)
            if cand is not None
            else (1, 9, 9, 9, 9.0, 0.0, 0.0)
        )
        # Fully qualifying always sorts ahead of near-ready.
        if cand is not None and cand.qualifies:
            key = (0, 0, 0, key[3], key[4], key[5], key[6])
        elif cand is not None:
            key = (0 if not is_wrong_regime(cand.missing) else 1, *key[1:])
        scored.append((ticker, cand, key))
    scored.sort(key=lambda x: (x[2], x[0]))
    return scored


def _idle_from_ranked(
    ranked: list[tuple[str, Candidate | None, tuple]],
) -> dict[str, Any]:
    counts = {
        "scanned": 0,
        "adx_high": 0,
        "adx_low": 0,
        "no_pattern": 0,
        "lab_block": 0,
        "plan_fail": 0,
        "cost_block": 0,
        "near": 0,
        "signal": 0,
        "wrong_regime": 0,
    }
    near: list[str] = []
    for ticker, cand, _key in ranked:
        counts["scanned"] += 1
        if cand is None:
            counts["no_pattern"] += 1
            continue
        if cand.qualifies:
            counts["signal"] += 1
            near.append(f"{ticker}:{cand.setup_id}/{cand.side}")
            continue
        if "lab_gate" in cand.missing:
            counts["lab_block"] += 1
        elif "cost_gate" in cand.missing:
            counts["cost_block"] += 1
        elif "plan" in cand.missing:
            counts["plan_fail"] += 1
        elif is_wrong_regime(cand.missing):
            counts["wrong_regime"] += 1
            if "adx_band" in cand.missing or "adx_min" in cand.missing:
                if cand.adx > ADX_TREND_HI:
                    counts["adx_high"] += 1
                elif cand.adx < ADX_TREND_LO:
                    counts["adx_low"] += 1
        elif is_near_ready(cand.missing):
            counts["near"] += 1
            near.append(
                f"{ticker}:{cand.setup_id}/miss={','.join(cand.missing)}"
            )
        else:
            counts["no_pattern"] += 1
            if cand.missing:
                near.append(
                    f"{ticker}:{cand.setup_id}/miss={','.join(cand.missing[:3])}"
                )
    return {"counts": counts, "near": near[:8]}


def _row_from_cand(
    t: str, c: Candidate, memory: list[dict[str, Any]]
) -> dict[str, Any]:
    combo = f"{c.setup_id}@{c.tf}"
    klass = asset_class_for(t)
    row = lab_row_for(c.setup_id, c.tf, klass, memory, session=session_for_epoch())
    cr = _cand_cost(t, c) if c.plan else None
    shadow_bits: dict[str, Any] = {}
    if c.shadow and c.shadow_plan is not None:
        sp = c.shadow_plan
        shadow_bits = {
            "shadow": True,
            "shadow_entry": sp.entry,
            "shadow_sl": sp.sl,
            "shadow_tp": sp.tp,
            "shadow_atr": sp.atr,
            "shadow_cost_r": round(signal_cost_r_plan(t, sp.entry, sp.risk), 4),
        }
    return {
        **shadow_bits,
        "ticker": t,
        "setup": c.setup_id,
        "tf": c.tf,
        "side": c.side,
        "reason": c.reason,
        "asset_class": klass,
        "lab_combo": combo,
        "lab_plus_ev": row is not None,
        "lab_scope": None if row is None else row.get("asset_class"),
        "lab_session": None if row is None else row.get("session"),
        "lab_n": None if row is None else row.get("n"),
        "lab_wr_pct": None if row is None else row["wr_pct"],
        "lab_expectancy_r": None if row is None else row["expectancy_r"],
        "entry": None if c.plan is None else c.plan.entry,
        "sl": None if c.plan is None else c.plan.sl,
        "tp": None if c.plan is None else c.plan.tp,
        "atr": None if c.plan is None else c.plan.atr,
        "risk": None if c.plan is None else c.plan.risk,
        "swing_hi": None if c.swing_hi != c.swing_hi else c.swing_hi,
        "swing_lo": None if c.swing_lo != c.swing_lo else c.swing_lo,
        "cost_r": None if cr is None else round(cr, 4),
        "quality": c.quality,
        "adx": round(c.adx, 1),
        "missing": list(c.missing),
        "near_ready": is_near_ready(c.missing),
        "qualifies": c.qualifies,
        "signal_bar": c.signal_bar,
        "bar_close_in_s": None if c.bar_close_in_s != c.bar_close_in_s else round(c.bar_close_in_s, 1),
        "signal_age_s": None if c.signal_age_s != c.signal_age_s else round(c.signal_age_s, 1),
        "signal_close_epoch": (
            None if c.signal_close_epoch != c.signal_close_epoch else c.signal_close_epoch
        ),
    }


def hunt_snapshot(
    histories: dict[str, pd.DataFrame],
    *,
    skip: set[str] | None = None,
    seat_n: int = 6,
    lab_memory: list[dict[str, Any]] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    stale = stale_tape_tickers(histories) - set(skip or ())
    ranked = rank_universe(histories, skip=skip, now=now)
    live = [(t, c) for t, c, _k in ranked if c is not None and c.qualifies]
    near = [
        (t, c)
        for t, c, _k in ranked
        if c is not None and not c.qualifies and is_near_ready(c.missing)
    ]
    # If nothing is near-ready, still show the closest few for the board.
    watch = near[:seat_n] or [
        (t, c)
        for t, c, _k in ranked
        if c is not None and not c.qualifies and not is_wrong_regime(c.missing)
    ][:seat_n]
    memory = lab_memory if lab_memory is not None else preferred_combos()
    top = [_row_from_cand(t, c, memory) for t, c in live[:8]]
    seats = [_row_from_cand(t, c, memory) for t, c in watch[:seat_n]]
    idle = _idle_from_ranked(ranked)
    # Full signals on candidate rows that only the closed gate held back.
    shadow = [
        _row_from_cand(t, c, memory) for t, c, _k in ranked if c is not None and c.shadow
    ]
    return {
        "shadow": shadow,
        "pairs_scanned": len(ranked),
        "qualifying": len(live),
        "near_ready": len(near),
        "skipped_unavailable": sorted(skip or []),
        "skipped_stale": sorted(stale),
        "session": session_for_epoch(),
        "lab_memory": memory,
        "top": top,
        "seats": seats,
        "idle": idle,
        "timeframes": [spec["rule"] for spec in TIMEFRAMES],
        "setups": list(HUNT_SETUP_IDS),
        "hunt_classes": list({asset_class_for(t) for t, _c, _k in ranked}),
    }


def rescore_tickers(
    histories: dict[str, pd.DataFrame],
    tickers: list[str],
    *,
    skip: set[str] | None = None,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Cheap seat refresh — only re-score the parked tickers."""
    skip = skip or set()
    memory = preferred_combos()
    out: list[tuple[str, Candidate, tuple]] = []
    for ticker in tickers:
        if ticker in skip or is_toxic(ticker) or not hunt_allowed(ticker):
            continue
        df = histories.get(ticker)
        if df is None or len(df) < 80:
            continue
        cand = score_pair(ticker, df, now=now)
        if cand is None:
            continue
        cand = _apply_cost_gate(ticker, cand)
        out.append((ticker, cand, _sort_key(ticker, cand)))
    out.sort(key=lambda x: ((0 if x[1].qualifies else 1), x[2], x[0]))
    return [_row_from_cand(t, c, memory) for t, c, _k in out]
