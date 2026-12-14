# AI-Generated Code - 2026-09-18 - Cursor Grok 4.6
"""Professional Forex setups. TF is chosen by the scanner, not hardcoded.

Classic / lab setups:
  ema_pullback   — trend pullback to EMA20 (EMA20/50 + ADX)
  donchian_break — Turtle-style 20-bar break with ADX + EMA stack
  macd_trend     — MACD hist flip with EMA stack + HTF agree
  engulfing      — engulfing with EMA stack + ADX
  rsi_reclaim    — lab-only (−EV on this tape); kept for research walks

OT Market ports (lab-gated; promote to HUNT_SETUP_IDS only if +EV@5min):
  duet           — Duet +1 / Trio: RSI + CCI + Williams %R extreme reclaim
  two_d          — 2D: close through SMA50/100/200 stack
  ichimoku_lines — Japanese Pearl/Classic: Tenkan/Kijun cross + cloud side
  macd_power     — Safari-like: MACD vs zero + Williams %R
  trend_hunter   — OT-inspired: EMA stack + MACD flip + strict ADX
  u_turn         — OT-inspired: RSI 30/70 reclaim in weak ADX

Live ranking uses named binary checks → quality + missing tags (FT-style
proximity). Lab walk_combo still uses the boolean checkers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd

from forex.config import (
    ADX_TREND_HI,
    ADX_TREND_LO,
    EMA_SLOW,
    ENGULF_MAX_TRAVEL_ATR,
    OT_DUET_ADX_MAX,
    OT_TREND_HUNTER_ADX_MIN,
    OT_UTURN_ADX_MAX,
    MIN_STOP_BPS,
    TIMEFRAMES,
)
from forex.indicators import annotate, htf_bias_closed, htf_bias_series, resample_ohlc
from forex.risk import TradePlan, is_toxic, plan_trade, stop_width_bps


@dataclass(frozen=True)
class Signal:
    ticker: str
    ts: str
    side: str
    setup_id: str
    tf: str
    reason: str
    plan: TradePlan
    loc_1m: int
    adx: float
    missing: tuple[str, ...] = ()
    quality: float = 1.0


@dataclass(frozen=True)
class Candidate:
    """Ranked opportunity — may be near-ready (not yet fully qualifying)."""

    ticker: str
    setup_id: str
    tf: str
    side: str | None
    quality: float
    missing: tuple[str, ...]
    adx: float
    htf: str
    plan: TradePlan | None
    reason: str
    loc_1m: int
    qualifies: bool = False
    # Structure levels from the signal bar — live re-plans SL/TP from these
    # using a confidence profile, so it needs them alongside the plan.
    swing_hi: float = float("nan")
    swing_lo: float = float("nan")
    # Closed-bar confirmation (2026-10-20): which bar produced the signal and
    # how long until the forming bar closes (for "armed — waiting on close").
    signal_bar: str = "closed"  # "closed" | "forming"
    bar_close_in_s: float = float("nan")
    signal_age_s: float = float("nan")
    # Wall-clock close of the signal bar. The place path refuses the order
    # when this is older than SIGNAL_ENTRY_WINDOW_S, even if a frozen 1m
    # tape made the bar look fresh at score time.
    signal_close_epoch: float = float("nan")
    # True when the lab gate is the only thing between this signal and an
    # order, and the combo is on the candidate list. The runner logs these
    # while the gate is closed so the lab can be checked against them.
    shadow: bool = False
    shadow_plan: TradePlan | None = None

    @property
    def block_tags(self) -> tuple[str, ...]:
        return self.missing


def _bar_timing(
    tf: pd.DataFrame,
    last_1m_ts: pd.Timestamp,
    tf_minutes: int,
    now_s: float | None,
) -> tuple[bool, float, float]:
    """(last_tf_bar_complete, seconds_until_forming_bar_closes, now_epoch).

    Bars are labelled at their OPEN. The last tf bar is complete when the 1m
    tape covers its final minute *and* the wall clock has passed its close.
    Without a wall clock (lab / backtest) the last 1m bar is assumed complete.
    """
    last_label = pd.Timestamp(tf.index[-1])
    if last_label.tzinfo is None:
        last_label = last_label.tz_localize("UTC")
    if last_1m_ts.tzinfo is None:
        last_1m_ts = last_1m_ts.tz_localize("UTC")
    bucket_end = last_label + pd.Timedelta(minutes=tf_minutes)
    tape_covers = last_1m_ts + pd.Timedelta(minutes=1) >= bucket_end
    if now_s is not None:
        now = float(now_s)
    else:
        # Live tape (last 1m bar is the current minute) → wall clock decides.
        # Historical tape (backtest / lab) → assume the last 1m bar is complete.
        wall = time.time()
        if 0.0 <= wall - last_1m_ts.timestamp() < 600.0:
            now = wall
        else:
            now = last_1m_ts.timestamp() + 60.0
    clock_passed = now >= bucket_end.timestamp()
    complete = bool(tape_covers and clock_passed)
    close_in = max(0.0, bucket_end.timestamp() - now)
    return complete, close_in, now


def _bar_close_epoch(tf: pd.DataFrame, i: int, tf_minutes: int) -> float:
    label = pd.Timestamp(tf.index[i])
    if label.tzinfo is None:
        label = label.tz_localize("UTC")
    return (label + pd.Timedelta(minutes=tf_minutes)).timestamp()


def _tf_spec(rule: str) -> dict:
    for spec in TIMEFRAMES:
        if spec["rule"] == rule:
            return spec
    return TIMEFRAMES[0]


def _frame(df_1m: pd.DataFrame, rule: str, end: int) -> pd.DataFrame | None:
    window = df_1m.iloc[:end]
    tf = annotate(resample_ohlc(window, rule))
    if len(tf) < EMA_SLOW + 4:
        return None
    return tf


def _plan_from_row(side: str, row: pd.Series) -> TradePlan | None:
    atr_v = float(row["atr"])
    if atr_v != atr_v or atr_v <= 0:
        return None
    return plan_trade(
        side,
        float(row["Close"]),
        atr_v,
        float(row["swing_hi"]),
        float(row["swing_lo"]),
    )


def _quality(adx_v: float, htf_ok: bool, setup_id: str) -> float:
    """Display bump on top of check-fraction quality."""
    q = 0.0
    if htf_ok:
        q += 0.05
    if 22.0 <= adx_v <= 35.0:
        q += 0.05
    if setup_id == "donchian_break":
        q += 0.03
    if setup_id == "ema_pullback":
        q += 0.02
    if setup_id in {"duet", "u_turn"} and adx_v < OT_DUET_ADX_MAX:
        q += 0.03  # counter-trend packs like quiet ADX
    if setup_id in {"two_d", "ichimoku_lines", "trend_hunter", "macd_power"}:
        q += 0.02
    return q


def _finite(*vals: float) -> bool:
    return all(v == v and abs(v) < 1e100 for v in vals)


def travel_atr(tf: pd.DataFrame, i: int, side: str, look: int = 20) -> float | None:
    """How many ATRs the close has already run from the lookback extreme.

    DOWN: (20-bar high − close) / ATR. UP: (close − 20-bar low) / ATR.
    """
    if side not in {"UP", "DOWN"} or i < 0 or i >= len(tf):
        return None
    atr_v = float(tf.iloc[i]["atr"])
    if atr_v != atr_v or atr_v <= 0:
        return None
    window = tf.iloc[max(0, i - (look - 1)) : i + 1]
    close = float(tf.iloc[i]["Close"])
    if side == "DOWN":
        return (float(window["High"].max()) - close) / atr_v
    return (close - float(window["Low"].min())) / atr_v


def move_is_spent(setup_id: str, travel: float | None) -> bool:
    """True when this setup's bar is the end of a move, not the start.

    Engulfing only. A breakout or macd_power bar can still be the trade
    when price is already extended; those stayed +EV past 8 ATR.
    """
    if setup_id != "engulfing" or travel is None:
        return False
    return float(travel) >= float(ENGULF_MAX_TRAVEL_ATR)


def _frac(checks: list[tuple[str, bool]]) -> float:
    return sum(1 for _n, ok in checks if ok) / max(1, len(checks))


def _failed(checks: list[tuple[str, bool]]) -> tuple[str, ...]:
    return tuple(name for name, ok in checks if not ok)


def _score_ema_pullback(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    adx_v = float(row["adx"]) if row["adx"] == row["adx"] else 0.0
    ema20 = float(row["ema_fast"])
    ema50 = float(row["ema_slow"])
    tagged = float(prev["Low"]) <= ema20 <= float(prev["High"])
    up_stack = ema20 > ema50
    dn_stack = ema20 < ema50
    # Score both directions; pick the closer one.
    up = [
        ("adx_band", ADX_TREND_LO <= adx_v <= ADX_TREND_HI),
        ("ema_stack", up_stack),
        ("htf_agree", htf == "up"),
        ("pullback_tag", tagged),
        (
            "reclaim_candle",
            float(row["Close"]) > ema20 and float(row["Close"]) > float(row["Open"]),
        ),
    ]
    dn = [
        ("adx_band", ADX_TREND_LO <= adx_v <= ADX_TREND_HI),
        ("ema_stack", dn_stack),
        ("htf_agree", htf == "down"),
        ("pullback_tag", tagged),
        (
            "reclaim_candle",
            float(row["Close"]) < ema20 and float(row["Close"]) < float(row["Open"]),
        ),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_donchian(
    row: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    adx_v = float(row["adx"]) if row["adx"] == row["adx"] else 0.0
    px = float(row["Close"])
    up_stack = float(row["ema_fast"]) > float(row["ema_slow"])
    dn_stack = float(row["ema_fast"]) < float(row["ema_slow"])
    up = [
        ("adx_band", ADX_TREND_LO <= adx_v <= ADX_TREND_HI),
        ("ema_stack", up_stack),
        ("htf_agree", htf == "up"),
        ("don_break", px > float(row["don_hi"])),
        ("dir_candle", float(row["Close"]) > float(row["Open"])),
    ]
    dn = [
        ("adx_band", ADX_TREND_LO <= adx_v <= ADX_TREND_HI),
        ("ema_stack", dn_stack),
        ("htf_agree", htf == "down"),
        ("don_break", px < float(row["don_lo"])),
        ("dir_candle", float(row["Close"]) < float(row["Open"])),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_macd(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    adx_v = float(row["adx"]) if row["adx"] == row["adx"] else 0.0
    h, hp = float(row["macd_hist"]), float(prev["macd_hist"])
    up_stack = float(row["ema_fast"]) > float(row["ema_slow"])
    dn_stack = float(row["ema_fast"]) < float(row["ema_slow"])
    up = [
        ("adx_min", adx_v >= ADX_TREND_LO),
        ("ema_stack", up_stack),
        ("htf_agree", htf == "up"),
        ("macd_flip", hp <= 0 < h),
    ]
    dn = [
        ("adx_min", adx_v >= ADX_TREND_LO),
        ("ema_stack", dn_stack),
        ("htf_agree", htf == "down"),
        ("macd_flip", hp >= 0 > h),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_engulfing(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    adx_v = float(row["adx"]) if row["adx"] == row["adx"] else 0.0
    body = abs(float(row["Close"]) - float(row["Open"]))
    prev_body = abs(float(prev["Close"]) - float(prev["Open"]))
    bull = float(row["Close"]) > float(row["Open"]) and float(prev["Close"]) < float(
        prev["Open"]
    )
    bear = float(row["Close"]) < float(row["Open"]) and float(prev["Close"]) > float(
        prev["Open"]
    )
    up_stack = float(row["ema_fast"]) > float(row["ema_slow"])
    dn_stack = float(row["ema_fast"]) < float(row["ema_slow"])
    up = [
        ("adx_band", ADX_TREND_LO <= adx_v <= ADX_TREND_HI),
        ("ema_stack", up_stack),
        ("htf_agree", htf == "up"),
        ("engulf_body", body >= prev_body * 1.1 and bull),
        ("engulf_range", float(row["Close"]) > float(prev["Open"])),
    ]
    dn = [
        ("adx_band", ADX_TREND_LO <= adx_v <= ADX_TREND_HI),
        ("ema_stack", dn_stack),
        ("htf_agree", htf == "down"),
        ("engulf_body", body >= prev_body * 1.1 and bear),
        ("engulf_range", float(row["Close"]) < float(prev["Open"])),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_rsi(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    r, rp = float(row["rsi"]), float(prev["rsi"])
    up = [
        ("htf_agree", htf == "up"),
        ("rsi_cross", rp < 30.0 <= r),
        ("dir_candle", float(row["Close"]) > float(row["Open"])),
    ]
    dn = [
        ("htf_agree", htf == "down"),
        ("rsi_cross", rp > 70.0 >= r),
        ("dir_candle", float(row["Close"]) < float(row["Open"])),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_duet(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    """Duet +1 / Trio: ≥2 of RSI / Williams %R / CCI reclaiming extremes."""
    adx_v = float(row["adx"]) if row["adx"] == row["adx"] else 0.0
    r, rp = float(row["rsi"]), float(prev["rsi"])
    w, wp = float(row["willr"]), float(prev["willr"])
    c, cp = float(row["cci"]), float(prev["cci"])
    ready = _finite(r, rp, w, wp, c, cp)
    rsi_up = ready and rp < 30.0 <= r
    willr_up = ready and wp < -80.0 <= w
    cci_up = ready and cp < -100.0 <= c
    rsi_dn = ready and rp > 70.0 >= r
    willr_dn = ready and wp > -20.0 >= w
    cci_dn = ready and cp > 100.0 >= c
    up_votes = sum((rsi_up, willr_up, cci_up))
    dn_votes = sum((rsi_dn, willr_dn, cci_dn))
    up = [
        ("adx_quiet", adx_v <= OT_DUET_ADX_MAX),
        ("rsi_extreme", rsi_up),
        ("willr_extreme", willr_up),
        ("cci_extreme", cci_up),
        ("duo_confirm", up_votes >= 2),
        ("dir_candle", float(row["Close"]) > float(row["Open"])),
    ]
    dn = [
        ("adx_quiet", adx_v <= OT_DUET_ADX_MAX),
        ("rsi_extreme", rsi_dn),
        ("willr_extreme", willr_dn),
        ("cci_extreme", cci_dn),
        ("duo_confirm", dn_votes >= 2),
        ("dir_candle", float(row["Close"]) < float(row["Open"])),
    ]
    # Prefer the side with more oscillator votes when both look similar.
    if up_votes != dn_votes:
        return ("UP", up) if up_votes > dn_votes else ("DOWN", dn)
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_two_d(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    """2D: price closes through the SMA50/100/200 stack."""
    px, pxp = float(row["Close"]), float(prev["Close"])
    s50 = float(row["sma_fast"])
    s100 = float(row["sma_mid"])
    s200 = float(row["sma_slow"])
    ready = _finite(px, pxp, s50, s100, s200)
    bull_stack = ready and s50 > s100 > s200
    bear_stack = ready and s50 < s100 < s200
    above_all = ready and px > s50 and px > s100 and px > s200
    below_all = ready and px < s50 and px < s100 and px < s200
    was_not_above = ready and not (pxp > s50 and pxp > s100 and pxp > s200)
    was_not_below = ready and not (pxp < s50 and pxp < s100 and pxp < s200)
    up = [
        ("sma_stack", bull_stack),
        ("price_break", above_all and was_not_above),
        ("htf_agree", htf == "up"),
        ("dir_candle", float(row["Close"]) > float(row["Open"])),
    ]
    dn = [
        ("sma_stack", bear_stack),
        ("price_break", below_all and was_not_below),
        ("htf_agree", htf == "down"),
        ("dir_candle", float(row["Close"]) < float(row["Open"])),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_ichimoku_lines(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    """Ichimoku Lines / Japanese Pearl: Tenkan/Kijun cross + cloud side."""
    t, tp = float(row["tenkan"]), float(prev["tenkan"])
    k, kp = float(row["kijun"]), float(prev["kijun"])
    sa, sb = float(row["span_a"]), float(row["span_b"])
    px = float(row["Close"])
    ready = _finite(t, tp, k, kp, sa, sb, px)
    cloud_top = max(sa, sb) if ready else float("nan")
    cloud_bot = min(sa, sb) if ready else float("nan")
    tk_up = ready and tp <= kp and t > k
    tk_dn = ready and tp >= kp and t < k
    above_cloud = ready and px > cloud_top
    below_cloud = ready and px < cloud_bot
    up = [
        ("tk_cross", tk_up),
        ("cloud_side", above_cloud),
        ("htf_agree", htf == "up"),
        ("dir_candle", float(row["Close"]) > float(row["Open"])),
    ]
    dn = [
        ("tk_cross", tk_dn),
        ("cloud_side", below_cloud),
        ("htf_agree", htf == "down"),
        ("dir_candle", float(row["Close"]) < float(row["Open"])),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_macd_power(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    """MACD Power (Safari-like): MACD hist vs zero + Williams %R confirm."""
    h, hp = float(row["macd_hist"]), float(prev["macd_hist"])
    w, wp = float(row["willr"]), float(prev["willr"])
    ready = _finite(h, hp, w, wp)
    macd_up = ready and h > 0 and (hp <= 0 or h > hp)
    macd_dn = ready and h < 0 and (hp >= 0 or h < hp)
    willr_up = ready and (wp < -80.0 <= w or w > -50.0)
    willr_dn = ready and (wp > -20.0 >= w or w < -50.0)
    up = [
        ("macd_dir", macd_up),
        ("willr_confirm", willr_up),
        ("htf_agree", htf == "up"),
        ("ema_stack", float(row["ema_fast"]) > float(row["ema_slow"])),
    ]
    dn = [
        ("macd_dir", macd_dn),
        ("willr_confirm", willr_dn),
        ("htf_agree", htf == "down"),
        ("ema_stack", float(row["ema_fast"]) < float(row["ema_slow"])),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_trend_hunter(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    """Trend Hunter (OT-inspired): EMA stack + MACD flip + strict ADX."""
    adx_v = float(row["adx"]) if row["adx"] == row["adx"] else 0.0
    h, hp = float(row["macd_hist"]), float(prev["macd_hist"])
    up_stack = float(row["ema_fast"]) > float(row["ema_slow"])
    dn_stack = float(row["ema_fast"]) < float(row["ema_slow"])
    up = [
        ("adx_strong", adx_v >= OT_TREND_HUNTER_ADX_MIN),
        ("ema_stack", up_stack),
        ("htf_agree", htf == "up"),
        ("macd_flip", hp <= 0 < h),
        ("dir_candle", float(row["Close"]) > float(row["Open"])),
    ]
    dn = [
        ("adx_strong", adx_v >= OT_TREND_HUNTER_ADX_MIN),
        ("ema_stack", dn_stack),
        ("htf_agree", htf == "down"),
        ("macd_flip", hp >= 0 > h),
        ("dir_candle", float(row["Close"]) < float(row["Open"])),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


def _score_u_turn(
    row: pd.Series, prev: pd.Series, htf: str
) -> tuple[str | None, list[tuple[str, bool]]]:
    """U Turn (OT-inspired): RSI 30/70 reclaim while ADX is not trending hard."""
    adx_v = float(row["adx"]) if row["adx"] == row["adx"] else 0.0
    r, rp = float(row["rsi"]), float(prev["rsi"])
    ready = _finite(r, rp)
    up = [
        ("adx_quiet", adx_v <= OT_UTURN_ADX_MAX),
        ("rsi_cross", ready and rp < 30.0 <= r),
        ("dir_candle", float(row["Close"]) > float(row["Open"])),
        ("not_strong_trend", adx_v < ADX_TREND_HI),
    ]
    dn = [
        ("adx_quiet", adx_v <= OT_UTURN_ADX_MAX),
        ("rsi_cross", ready and rp > 70.0 >= r),
        ("dir_candle", float(row["Close"]) < float(row["Open"])),
        ("not_strong_trend", adx_v < ADX_TREND_HI),
    ]
    if _frac(up) >= _frac(dn):
        return "UP", up
    return "DOWN", dn


_SCORERS = {
    "ema_pullback": lambda row, prev, htf: _score_ema_pullback(row, prev, htf),
    "donchian_break": lambda row, prev, htf: _score_donchian(row, htf),
    "macd_trend": lambda row, prev, htf: _score_macd(row, prev, htf),
    "engulfing": lambda row, prev, htf: _score_engulfing(row, prev, htf),
    "rsi_reclaim": lambda row, prev, htf: _score_rsi(row, prev, htf),
    "duet": lambda row, prev, htf: _score_duet(row, prev, htf),
    "two_d": lambda row, prev, htf: _score_two_d(row, prev, htf),
    "ichimoku_lines": lambda row, prev, htf: _score_ichimoku_lines(row, prev, htf),
    "macd_power": lambda row, prev, htf: _score_macd_power(row, prev, htf),
    "trend_hunter": lambda row, prev, htf: _score_trend_hunter(row, prev, htf),
    "u_turn": lambda row, prev, htf: _score_u_turn(row, prev, htf),
}


# Boolean wrappers — lab walk_combo + older call sites.
def _ema_pullback(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_ema_pullback(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _donchian_break(row: pd.Series, htf: str) -> str | None:
    side, checks = _score_donchian(row, htf)
    return side if all(ok for _n, ok in checks) else None


def _macd_trend(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_macd(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _engulfing(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_engulfing(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _rsi_reclaim(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_rsi(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _duet(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_duet(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _two_d(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_two_d(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _ichimoku_lines(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_ichimoku_lines(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _macd_power(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_macd_power(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _trend_hunter(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_trend_hunter(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


def _u_turn(row: pd.Series, prev: pd.Series, htf: str) -> str | None:
    side, checks = _score_u_turn(row, prev, htf)
    return side if all(ok for _n, ok in checks) else None


_CHECKERS = {
    "ema_pullback": lambda row, prev, htf: _ema_pullback(row, prev, htf),
    "donchian_break": lambda row, prev, htf: _donchian_break(row, htf),
    "macd_trend": lambda row, prev, htf: _macd_trend(row, prev, htf),
    "engulfing": lambda row, prev, htf: _engulfing(row, prev, htf),
    "rsi_reclaim": lambda row, prev, htf: _rsi_reclaim(row, prev, htf),
    "duet": lambda row, prev, htf: _duet(row, prev, htf),
    "two_d": lambda row, prev, htf: _two_d(row, prev, htf),
    "ichimoku_lines": lambda row, prev, htf: _ichimoku_lines(row, prev, htf),
    "macd_power": lambda row, prev, htf: _macd_power(row, prev, htf),
    "trend_hunter": lambda row, prev, htf: _trend_hunter(row, prev, htf),
    "u_turn": lambda row, prev, htf: _u_turn(row, prev, htf),
}


def score_setup(
    ticker: str,
    df_1m: pd.DataFrame,
    *,
    setup_id: str,
    tf_rule: str,
    loc_1m: int | None = None,
    tf: pd.DataFrame | None = None,
    htf: str | None = None,
    htf_series: pd.Series | None = None,
    now: float | None = None,
) -> Candidate | None:
    """Score one setup with miss tags. Annotate once when tf/htf are passed in.

    HTF bias is read per evaluated bar from HTF bars that closed before that
    bar's bucket (``htf_bias_series``) — the lab's definition. Pass ``htf``
    only to pin the bias (tests).

    Closed-bar confirmation (matches the lab, which only ever measured signals
    on *closed* bars and entered on the next 1m bar):

    * The trade signal is read from the last CLOSED tf bar. It qualifies only
      while that close is at most SIGNAL_ENTRY_WINDOW_S old (``signal_stale``
      afterwards — the lab's entry was the next 1m bar, not 4 minutes later).
    * The FORMING bar is still scored for the near-ready board. When it would
      qualify, the candidate reports ``missing=("bar_close",)`` — armed, wait
      for the candle to close — instead of firing mid-bar on a body that can
      still shrink back (the old behaviour; every WATCH showed engulf_body
      flickering and nothing ever placed on the closed bar).
    """
    from forex.config import SIGNAL_ENTRY_WINDOW_S

    if is_toxic(ticker) or df_1m is None or len(df_1m) < 80:
        return None
    end = len(df_1m) if loc_1m is None else loc_1m + 1
    spec = _tf_spec(tf_rule)
    if tf is None:
        tf = _frame(df_1m, tf_rule, end)
    if tf is None or len(tf) < 3:
        return None
    pinned_htf = htf
    if pinned_htf is None and htf_series is None:
        htf_series = htf_bias_series(df_1m.iloc[:end], spec["htf_rule"])
    scorer = _SCORERS.get(setup_id)
    if scorer is None:
        return None
    tf_minutes = int(spec["minutes"])
    last_1m_ts = pd.Timestamp(df_1m.index[end - 1])
    complete, close_in, now_s = _bar_timing(tf, last_1m_ts, tf_minutes, now)

    def _htf_at(i: int) -> str:
        if pinned_htf is not None:
            return pinned_htf
        return htf_bias_closed(htf_series, tf.index[i])

    def _eval(i: int) -> tuple[str | None, list[tuple[str, bool]], pd.Series]:
        r, p = tf.iloc[i], tf.iloc[i - 1]
        s, c = scorer(r, p, _htf_at(i))
        return s, c, r

    # 1) Closed signal bar.
    closed_i = len(tf) - 1 if complete else len(tf) - 2
    c_side, c_checks, c_row = _eval(closed_i)
    c_missing = _failed(c_checks)
    signal_age = max(0.0, now_s - _bar_close_epoch(tf, closed_i, tf_minutes))
    c_fresh = signal_age <= float(SIGNAL_ENTRY_WINDOW_S)
    c_qual = not c_missing and c_side in {"UP", "DOWN"} and c_fresh

    if c_qual or complete:
        side_hint, checks, row = c_side, c_checks, c_row
        row_i = closed_i
        missing = c_missing
        if not c_missing and side_hint in {"UP", "DOWN"} and not c_fresh:
            missing = missing + ("signal_stale",)
        signal_bar = "closed"
        signal_close_epoch = _bar_close_epoch(tf, closed_i, tf_minutes)
    else:
        # 2) Forming bar for the near-ready board.
        row_i = len(tf) - 1
        f_side, f_checks, f_row = _eval(row_i)
        f_missing = _failed(f_checks)
        side_hint, checks, row = f_side, f_checks, f_row
        missing = f_missing
        if not f_missing and side_hint in {"UP", "DOWN"}:
            missing = ("bar_close",)
        signal_bar = "forming"
        signal_close_epoch = float("nan")

    htf = _htf_at(row_i)
    qualifies = not missing and side_hint in {"UP", "DOWN"}
    adx_v = float(row["adx"]) if row["adx"] == row["adx"] else 0.0
    plan = _plan_from_row(side_hint, row) if qualifies and side_hint else None
    if qualifies and plan is None:
        missing = missing + ("plan",)
        qualifies = False
    if qualifies and plan is not None and stop_width_bps(plan.entry, plan.sl) < MIN_STOP_BPS:
        missing = missing + ("stop_noise",)
        qualifies = False
        plan = None
    travel = travel_atr(tf, row_i, side_hint or "")
    if move_is_spent(setup_id, travel):
        missing = missing + ("spent",)
        qualifies = False
        plan = None
    q = _frac(checks) + _quality(
        adx_v,
        (side_hint == "UP" and htf == "up") or (side_hint == "DOWN" and htf == "down"),
        setup_id,
    )
    reason = (
        f"{setup_id} {tf_rule} {side_hint or '?'} · HTF {htf} · "
        f"q={q:.2f} · miss={','.join(missing) or 'none'}"
    )
    if "bar_close" in missing:
        reason += f" · armed, {tf_rule} bar closes in {close_in:.0f}s"
    if "spent" in missing and travel is not None:
        reason += f" · spent {travel:.1f} ATR"
    if plan is not None:
        reason += f" · SL {plan.sl:.5f} TP {plan.tp:.5f} ({plan.rr:.1f}R)"
    return Candidate(
        ticker=ticker,
        setup_id=setup_id,
        tf=tf_rule,
        side=side_hint if qualifies else side_hint,
        quality=round(min(1.0, q), 3),
        missing=missing,
        adx=adx_v,
        htf=htf,
        plan=plan,
        reason=reason,
        loc_1m=end - 1,
        qualifies=qualifies,
        swing_hi=float(row["swing_hi"]) if row["swing_hi"] == row["swing_hi"] else float("nan"),
        swing_lo=float(row["swing_lo"]) if row["swing_lo"] == row["swing_lo"] else float("nan"),
        signal_bar=signal_bar,
        bar_close_in_s=close_in,
        signal_age_s=signal_age if signal_bar == "closed" else float("nan"),
        signal_close_epoch=signal_close_epoch,
    )


def score_pair(
    ticker: str,
    df_1m: pd.DataFrame,
    *,
    loc_1m: int | None = None,
    setups: tuple[str, ...] | None = None,
    now: float | None = None,
) -> Candidate | None:
    """Best Candidate for a pair: annotate once, score all live setups."""
    from forex.config import HUNT_SETUP_IDS, HUNT_TF_RULES, TIMEFRAMES
    from forex.memory import (
        combo_is_live_allowed,
        preferred_setup_order,
        session_for_epoch,
    )
    from forex.rank import proximity_key
    from forex.universe import asset_class_for

    if is_toxic(ticker) or df_1m is None or len(df_1m) < 80:
        return None
    klass = asset_class_for(ticker)
    wanted = setups or preferred_setup_order()
    wanted = tuple(s for s in wanted if s in HUNT_SETUP_IDS)
    specs = sorted(
        [s for s in TIMEFRAMES if s["rule"] in HUNT_TF_RULES],
        key=lambda s: s["minutes"],
    )
    end = len(df_1m) if loc_1m is None else loc_1m + 1
    # Session for the lab gate: the wall clock on a live tape, the tape's own
    # time on a historical one (same heuristic as _bar_timing).
    last_ts = pd.Timestamp(df_1m.index[end - 1])
    if last_ts.tzinfo is None:
        last_ts = last_ts.tz_localize("UTC")
    if now is not None:
        now_s = float(now)
    else:
        wall = time.time()
        now_s = wall if 0.0 <= wall - last_ts.timestamp() < 600.0 else last_ts.timestamp()
    session = session_for_epoch(now_s)
    best: Candidate | None = None
    best_key: tuple | None = None
    for spec in specs:
        tf = _frame(df_1m, spec["rule"], end)
        if tf is None:
            continue
        htf_s = htf_bias_series(df_1m.iloc[:end], spec["htf_rule"])
        for sid in wanted:
            lab_ok = combo_is_live_allowed(
                sid, spec["rule"], klass, session=session
            )
            cand = score_setup(
                ticker,
                df_1m,
                setup_id=sid,
                tf_rule=spec["rule"],
                loc_1m=loc_1m,
                tf=tf,
                htf_series=htf_s,
                now=now,
            )
            if cand is None:
                continue
            if not lab_ok:
                # A full signal on a candidate row, held back by the closed
                # gate alone: what the runner would have taken.
                shadow = bool(
                    cand.qualifies
                    and cand.plan is not None
                    and cand.signal_bar == "closed"
                    and combo_is_live_allowed(
                        sid, spec["rule"], klass, session=session, ignore_gate_check=True
                    )
                )
                # Keep it visible as near-miss with a lab gate tag.
                cand = Candidate(
                    ticker=cand.ticker,
                    setup_id=cand.setup_id,
                    tf=cand.tf,
                    side=cand.side,
                    quality=cand.quality * 0.5,
                    missing=cand.missing + ("lab_gate",),
                    adx=cand.adx,
                    htf=cand.htf,
                    plan=None,
                    reason=cand.reason + " · lab_gate",
                    loc_1m=cand.loc_1m,
                    qualifies=False,
                    swing_hi=cand.swing_hi,
                    swing_lo=cand.swing_lo,
                    signal_bar=cand.signal_bar,
                    bar_close_in_s=cand.bar_close_in_s,
                    signal_age_s=cand.signal_age_s,
                    signal_close_epoch=cand.signal_close_epoch,
                    shadow=shadow,
                    shadow_plan=cand.plan if shadow else None,
                )
            key = proximity_key(
                cand.missing,
                quality=cand.quality,
                adx=cand.adx,
            )
            # Qualifying always beats a shadow, a shadow beats near-ready.
            sort_key = (0 if cand.qualifies else 1 if cand.shadow else 2, *key)
            if best is None or best_key is None or sort_key < best_key:
                best = cand
                best_key = sort_key
    return best


def evaluate(
    ticker: str,
    df_1m: pd.DataFrame,
    *,
    loc_1m: int | None = None,
    setup_id: str,
    tf_rule: str,
) -> Signal | None:
    cand = score_setup(
        ticker, df_1m, setup_id=setup_id, tf_rule=tf_rule, loc_1m=loc_1m
    )
    if cand is None or not cand.qualifies or cand.plan is None or cand.side is None:
        return None
    return Signal(
        ticker=cand.ticker,
        ts=str(df_1m.iloc[cand.loc_1m].name),
        side=cand.side,
        setup_id=cand.setup_id,
        tf=cand.tf,
        reason=(
            f"{cand.setup_id} {cand.tf} {cand.side} · HTF {cand.htf} · "
            f"SL {cand.plan.sl:.5f} TP {cand.plan.tp:.5f} ({cand.plan.rr:.1f}R)"
        ),
        plan=cand.plan,
        loc_1m=cand.loc_1m,
        adx=cand.adx,
        missing=cand.missing,
        quality=cand.quality,
    )


def evaluate_any(
    ticker: str,
    df_1m: pd.DataFrame,
    *,
    loc_1m: int | None = None,
    setups: tuple[str, ...] | None = None,
) -> Signal | None:
    """Best fully-qualifying live setup (lab-gated)."""
    cand = score_pair(ticker, df_1m, loc_1m=loc_1m, setups=setups)
    if cand is None or not cand.qualifies or cand.plan is None or cand.side is None:
        return None
    return Signal(
        ticker=cand.ticker,
        ts=str(df_1m.iloc[cand.loc_1m].name),
        side=cand.side,
        setup_id=cand.setup_id,
        tf=cand.tf,
        reason=(
            f"{cand.setup_id} {cand.tf} {cand.side} · HTF {cand.htf} · "
            f"SL {cand.plan.sl:.5f} TP {cand.plan.tp:.5f} ({cand.plan.rr:.1f}R)"
        ),
        plan=cand.plan,
        loc_1m=cand.loc_1m,
        adx=cand.adx,
        missing=cand.missing,
        quality=cand.quality,
    )
