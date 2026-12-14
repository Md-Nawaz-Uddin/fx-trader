# AI-Generated Code - 2026-11-23 - Claude Fable 5.2
"""The lab's walk, made the same decision the runner makes.

Until 2026-11-23 a lab trade and a live trade were different trades: only 6
of 31 live fills had a lab trade on the same bar. The lab read the HTF bias
from closed bars and the runner from the forming one; the lab entered at the
signal close with one stop shape and the runner at the live price with
another; the runner skipped a spent engulfing and the lab took it.

Here every step is the runner's:

- the signal is ``setups._SCORERS`` on a closed bar with the closed-bar HTF
  bias (``indicators.htf_bias_series``), plus the engulfing travel gate;
- the scan plans off the bar close and drops a stop inside the noise or a
  stop too tight for the commission;
- the entry is the first price after the close: the open of the next 1m bar,
  which must print within ``SIGNAL_ENTRY_WINDOW_S``;
- stop, target and clock come from ``risk.BASE_PROFILE`` at that price, and
  the noise and cost gates are read again there;
- the path ends at the stop, the target, the stagnation rule, the time stop,
  or the last bar before the tape stops.

``python -m forex.replay`` checks the claim against what the runner logged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from forex.config import (
    ENTRY_MIN_OPEN_LEFT_MIN,
    ENTRY_MIN_SINCE_OPEN_MIN,
    EXIT_MODE,
    MAX_COST_R,
    MIN_STOP_BPS,
    MIN_WARM_1M,
    SIGNAL_ENTRY_WINDOW_S,
    TICKER_LOSS_COOLDOWN_S,
)
from forex.indicators import annotate, htf_bias_series, resample_ohlc
from forex.market_hours import tape_runs
from forex.risk import (
    BASE_PROFILE,
    StopProfile,
    TradePlan,
    cost_r,
    path_result,
    plan_trade,
    stop_width_bps,
)
from forex.setups import _SCORERS, move_is_spent
from forex.universe import asset_class_for

TRAVEL_LOOK = 20  # bars, same as setups.travel_atr
# Indicators that need a long history before a signal means anything.
_SLOW_SETUPS = frozenset({"two_d", "ichimoku_lines"})


@dataclass
class Tape:
    """One pair's 1m bars as arrays."""

    ticker: str
    index: pd.DatetimeIndex
    ts: np.ndarray  # epoch seconds of each bar's open
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    last_open: np.ndarray  # position of the last bar before the next hole
    run_start: np.ndarray  # position of the first bar after the previous hole


@dataclass
class Frame:
    """One pair on one timeframe: closed bars with indicators and HTF bias."""

    spec: dict
    labels: pd.DatetimeIndex
    open_s: np.ndarray  # epoch seconds of each bar's open
    rows: list[dict[str, Any]]
    bias: list[str]  # HTF bias from bars that closed before this bar opened
    hi_look: np.ndarray
    lo_look: np.ndarray


def _epoch_s(index: Any) -> np.ndarray:
    return pd.DatetimeIndex(index).as_unit("s").asi8


def prepare_tape(ticker: str, df_1m: pd.DataFrame) -> Tape:
    last_open, run_start = tape_runs(df_1m)
    return Tape(
        ticker=ticker,
        index=pd.DatetimeIndex(df_1m.index),
        ts=_epoch_s(df_1m.index),
        o=df_1m["Open"].to_numpy(dtype=float),
        h=df_1m["High"].to_numpy(dtype=float),
        l=df_1m["Low"].to_numpy(dtype=float),
        c=df_1m["Close"].to_numpy(dtype=float),
        last_open=last_open,
        run_start=run_start,
    )


def prepare_frame(df_1m: pd.DataFrame, spec: dict) -> Frame | None:
    tf = annotate(resample_ohlc(df_1m, spec["rule"]))
    if len(tf) < 55:
        return None
    bias_s = htf_bias_series(df_1m, spec["htf_rule"])
    if len(bias_s):
        pos = bias_s.index.searchsorted(tf.index, side="right") - 1
        vals = bias_s.to_numpy(dtype=object)
        bias = ["flat" if p < 0 else str(vals[p]) for p in pos]
    else:
        bias = ["flat"] * len(tf)
    return Frame(
        spec=spec,
        labels=pd.DatetimeIndex(tf.index),
        open_s=_epoch_s(tf.index),
        rows=tf.to_dict("records"),
        bias=bias,
        hi_look=tf["High"].rolling(TRAVEL_LOOK, min_periods=1).max().to_numpy(dtype=float),
        lo_look=tf["Low"].rolling(TRAVEL_LOOK, min_periods=1).min().to_numpy(dtype=float),
    )


# walk_combo is called once per setup on the same tape; build the arrays once.
_PREP: dict[tuple, tuple[pd.DataFrame, Tape, Frame | None]] = {}
_PREP_MAX = 6


def _prepared(ticker: str, df_1m: pd.DataFrame, spec: dict) -> tuple[Tape, Frame | None]:
    key = (id(df_1m), len(df_1m), str(spec["rule"]), str(spec["htf_rule"]))
    hit = _PREP.get(key)
    if hit is not None and hit[0] is df_1m:
        return hit[1], hit[2]
    tape = next(
        (t for (d, t, _f) in _PREP.values() if d is df_1m),
        None,
    ) or prepare_tape(ticker, df_1m)
    frame = prepare_frame(df_1m, spec)
    if len(_PREP) >= _PREP_MAX:
        _PREP.pop(next(iter(_PREP)))
    _PREP[key] = (df_1m, tape, frame)
    return tape, frame


def bar_signal(frame: Frame, i: int, setup_id: str) -> tuple[str | None, tuple[str, ...]]:
    """(side, what is missing) for closed bar ``i`` — the runner's score."""
    if i < 1 or i >= len(frame.rows):
        return None, ("no_bar",)
    row = frame.rows[i]
    side, checks = _SCORERS[setup_id](row, frame.rows[i - 1], frame.bias[i])
    missing = tuple(name for name, ok in checks if not ok)
    if missing or side not in {"UP", "DOWN"}:
        return side, missing
    atr_v = row["atr"]
    if not (atr_v == atr_v and atr_v > 0):
        return side, ("plan",)
    close = float(row["Close"])
    travel = (
        (float(frame.hi_look[i]) - close) / atr_v
        if side == "DOWN"
        else (close - float(frame.lo_look[i])) / atr_v
    )
    if move_is_spent(setup_id, travel):
        return side, ("spent",)
    return side, ()


def _plans(
    ticker: str,
    klass: str,
    side: str,
    row: dict[str, Any],
    px: float,
    *,
    profile: StopProfile,
    with_costs: bool,
    max_cost_r: float | None,
    bps: float | None = None,
) -> tuple[TradePlan | None, float, str]:
    """The scan's plan off the close, then the order's plan at ``px``.

    Returns (plan to place, cost in R, why it was dropped). ``bps`` is the
    commission the runner logged with this decision; without it the table
    in force prices the stop.
    """
    atr_v = float(row["atr"])
    hi, lo = float(row["swing_hi"]), float(row["swing_lo"])
    scan = plan_trade(side, float(row["Close"]), atr_v, hi, lo, profile=profile)
    if scan is None:
        return None, 0.0, "plan"
    if stop_width_bps(scan.entry, scan.sl) < MIN_STOP_BPS:
        return None, 0.0, "stop_noise"
    gate = with_costs and max_cost_r is not None
    if gate and cost_r(klass, scan.entry, scan.risk, pair=ticker, bps=bps) > float(max_cost_r):
        return None, 0.0, "cost_gate"
    plan = plan_trade(side, float(px), atr_v, hi, lo, profile=profile)
    if plan is None:
        return None, 0.0, "plan"
    if stop_width_bps(plan.entry, plan.sl) < MIN_STOP_BPS:
        return None, 0.0, "stop_noise"
    c_r = cost_r(klass, plan.entry, plan.risk, pair=ticker, bps=bps) if with_costs else 0.0
    if gate and c_r > float(max_cost_r):
        return None, c_r, "cost_gate"
    return plan, c_r, ""


def entry_bar(tape: Tape, close_s: float) -> tuple[int | None, str]:
    """Position of the 1m bar an order placed after ``close_s`` fills in.

    The first bar that opens at or after the signal close, when it prints
    inside the runner's entry window. ``(None, why)`` when there is none.
    """
    e = int(np.searchsorted(tape.ts, int(close_s), side="left"))
    if e >= len(tape.ts):
        return None, "tape_end"
    if float(tape.ts[e]) - float(close_s) > float(SIGNAL_ENTRY_WINDOW_S):
        return None, "no_bar_in_window"
    return e, ""


def walk_frame(
    tape: Tape,
    frame: Frame,
    setup_id: str,
    *,
    manage: bool = True,
    mode: str = EXIT_MODE,
    with_costs: bool = True,
    max_cost_r: float | None = MAX_COST_R,
    profile: StopProfile | None = None,
    time_stop_scale: float = 1.0,
    min_open_left: int | None = None,
    min_since_open: int | None = None,
) -> list[dict[str, Any]]:
    spec = frame.spec
    prof = profile or BASE_PROFILE
    scorer = _SCORERS[setup_id]
    ticker = tape.ticker
    klass = asset_class_for(ticker)
    tf_minutes = int(spec["minutes"])
    time_stop = max(1, int(int(spec["time_stop_min"]) * float(time_stop_scale)))
    need_left = int(ENTRY_MIN_OPEN_LEFT_MIN if min_open_left is None else min_open_left)
    need_since = int(ENTRY_MIN_SINCE_OPEN_MIN if min_since_open is None else min_since_open)
    cooldown = int(TICKER_LOSS_COOLDOWN_S // 60)
    window = float(SIGNAL_ENTRY_WINDOW_S)
    n1 = len(tape.ts)
    rows, bias = frame.rows, frame.bias
    close_s = frame.open_s + tf_minutes * 60
    # The 1m bar each signal would fill in: the first one at or after its close.
    ent = np.searchsorted(tape.ts, close_s, side="left")
    ts1, last_open, run_start = tape.ts, tape.last_open, tape.run_start
    warm = 210 if setup_id in _SLOW_SETUPS else 52
    last_i = -999
    # 1m position at which the seat is free again. A later bar of the same
    # move is not a new sample: live cannot open it while this trade is on.
    # Counting every 10-minute re-fire turned one silver afternoon
    # (2026-10-22 16:00–16:50) into six separate wins.
    busy_until = -1
    taps: list[dict[str, Any]] = []
    for i in range(warm, len(rows)):
        if i - last_i < 2:
            continue
        e = int(ent[i])
        if e + 2 >= n1:
            break
        if e < busy_until or e - 1 < MIN_WARM_1M:
            continue
        # The tape stops between the signal and the entry: no fill.
        delay = float(ts1[e] - close_s[i])
        if delay > window:
            continue
        open_left = int(last_open[e]) - e + 1
        since_open = e - int(run_start[e]) - tf_minutes
        if open_left < max(1, need_left) or since_open < need_since:
            continue
        row = rows[i]
        side, checks = scorer(row, rows[i - 1], bias[i])
        if side not in {"UP", "DOWN"}:
            continue
        ok = True
        for _name, passed in checks:
            if not passed:
                ok = False
                break
        if not ok:
            continue
        atr_v = row["atr"]
        if not (atr_v == atr_v and atr_v > 0):
            continue
        close = float(row["Close"])
        travel = (
            (float(frame.hi_look[i]) - close) / atr_v
            if side == "DOWN"
            else (close - float(frame.lo_look[i])) / atr_v
        )
        if move_is_spent(setup_id, travel):
            continue
        plan, c_r, _why = _plans(
            ticker,
            klass,
            side,
            row,
            float(tape.o[e]),
            profile=prof,
            with_costs=with_costs,
            max_cost_r=max_cost_r,
        )
        if plan is None:
            continue
        # The path ends where the tape does. Live flattens before the close;
        # it cannot step over a hole and fill the stop on the far side.
        cut = open_left < time_stop
        end = min(n1, e + min(time_stop, open_left))
        if end <= e:
            continue
        result, held, r_mult = path_result(
            plan,
            tape.h[e:end].tolist(),
            tape.l[e:end].tolist(),
            tape.c[e:end].tolist(),
            manage=manage,
            mode=mode,
            cost_in_r=c_r,
            # The dollar stop fills about one spread before the printed price
            # stop. The replay of the live fills matches only when this pad
            # is on. R is still charged cost_in_r once, on the original risk.
            stop_pad_r=c_r,
        )
        if cut and result == "time":
            result = "close"  # flattened at the last bar before the tape stopped
        last_i = i
        busy_until = e + max(int(held), 1)
        if result == "loss":
            # The runner leaves the pair alone for a while after a stop.
            busy_until += cooldown
        taps.append(
            {
                "ticker": ticker,
                "ts": str(frame.labels[i]),
                "entry_ts": str(tape.index[e]),
                "entry_delay_s": int(delay),
                "setup_id": setup_id,
                "tf": spec["rule"],
                "side": side,
                "result": result,
                "held_min": held,
                "open_left_min": open_left,
                "since_open_min": since_open,
                "r": r_mult,
                "cost_r": round(c_r, 4),
                "entry": plan.entry,
                "sl": plan.sl,
                "tp": plan.tp,
                "asset_class": klass,
            }
        )
    return taps


def walk_combo(
    ticker: str,
    df_1m: pd.DataFrame,
    setup_id: str,
    spec: dict,
    *,
    manage: bool = True,
    mode: str = EXIT_MODE,
    with_costs: bool = True,
    max_cost_r: float | None = MAX_COST_R,
    profile: StopProfile | None = None,
    time_stop_scale: float = 1.0,
    min_open_left: int | None = None,
    min_since_open: int | None = None,
) -> list[dict[str, Any]]:
    """Every trade one setup would have taken on one pair and timeframe."""
    tape, frame = _prepared(ticker, df_1m, spec)
    if frame is None:
        return []
    return walk_frame(
        tape,
        frame,
        setup_id,
        manage=manage,
        mode=mode,
        with_costs=with_costs,
        max_cost_r=max_cost_r,
        profile=profile,
        time_stop_scale=time_stop_scale,
        min_open_left=min_open_left,
        min_since_open=min_since_open,
    )


def walk_ticker(
    ticker: str,
    df_1m: pd.DataFrame,
    setups: tuple[str, ...],
    specs: tuple[dict, ...],
    *,
    manage: bool = True,
    mode: str = EXIT_MODE,
    with_costs: bool = True,
) -> list[dict[str, Any]]:
    """All setups × timeframes on one pair. Indicators are built once per timeframe."""
    tape = prepare_tape(ticker, df_1m)
    out: list[dict[str, Any]] = []
    for spec in specs:
        frame = prepare_frame(df_1m, spec)
        if frame is None:
            continue
        for setup_id in setups:
            out.extend(
                walk_frame(
                    tape,
                    frame,
                    setup_id,
                    manage=manage,
                    mode=mode,
                    with_costs=with_costs,
                )
            )
    return out


def decision_at(
    ticker: str,
    tape: Tape,
    frame: Frame,
    setup_id: str,
    signal_close_s: float,
    *,
    px: float | None = None,
    with_costs: bool = True,
    max_cost_r: float | None = MAX_COST_R,
    apply_entry_rules: bool = True,
    cost_bps: float | None = None,
) -> dict[str, Any]:
    """What the lab decides for the bar that closed at ``signal_close_s``.

    The runner logs the bar each fill and each shadow signal was read from;
    this answers the same question on Olymp Trade's official candles. Pass
    ``px`` to plan at the runner's own entry price and ``cost_bps`` to price
    the stop with the commission the runner read at that moment.
    """
    tf_s = int(frame.spec["minutes"]) * 60
    label_s = int(round(float(signal_close_s))) - tf_s
    i = int(np.searchsorted(frame.open_s, label_s, side="left"))
    out: dict[str, Any] = {"takes": False, "side": None, "missing": [], "bar": None}
    if i >= len(frame.open_s) or int(frame.open_s[i]) != label_s:
        out["missing"] = ["no_bar"]
        return out
    row = frame.rows[i]
    out["bar"] = {
        k: float(row[k]) for k in ("Open", "High", "Low", "Close") if row.get(k) == row.get(k)
    }
    out["htf"] = frame.bias[i]
    side, missing = bar_signal(frame, i, setup_id)
    out["side"] = side
    out["missing"] = list(missing)
    if missing or side not in {"UP", "DOWN"}:
        return out
    e, why = entry_bar(tape, float(signal_close_s))
    if e is None or e + 1 >= len(tape.ts):
        out["missing"] = [why or "tape_end"]
        return out
    out["entry_i"] = e
    out["entry_ts"] = str(tape.index[e])
    out["open_left_min"] = int(tape.last_open[e]) - e + 1
    out["since_open_min"] = e - int(tape.run_start[e]) - int(frame.spec["minutes"])
    if apply_entry_rules:
        if e - 1 < MIN_WARM_1M:
            out["missing"] = ["warm"]
            return out
        if out["open_left_min"] < max(1, int(ENTRY_MIN_OPEN_LEFT_MIN)):
            out["missing"] = ["closing"]
            return out
        if out["since_open_min"] < int(ENTRY_MIN_SINCE_OPEN_MIN):
            out["missing"] = ["just_opened"]
            return out
    plan, c_r, why = _plans(
        ticker,
        asset_class_for(ticker),
        side,
        row,
        float(tape.o[e]) if px is None else float(px),
        profile=BASE_PROFILE,
        with_costs=with_costs,
        max_cost_r=max_cost_r,
        bps=cost_bps,
    )
    if plan is None:
        out["missing"] = [why]
        return out
    out.update({"takes": True, "plan": plan, "cost_r": round(c_r, 4), "lab_entry": float(tape.o[e])})
    return out


def path_from(
    tape: Tape,
    plan: TradePlan,
    start_i: int,
    *,
    time_stop_min: int,
    cost_in_r: float,
    manage: bool = True,
    mode: str = EXIT_MODE,
) -> tuple[str, int, float]:
    """Walk a plan from 1m position ``start_i`` the way the lab walks its own."""
    open_left = int(tape.last_open[start_i]) - start_i + 1
    end = min(len(tape.ts), start_i + min(int(time_stop_min), open_left))
    if end <= start_i:
        return "none", 0, 0.0
    result, held, r_mult = path_result(
        plan,
        tape.h[start_i:end].tolist(),
        tape.l[start_i:end].tolist(),
        tape.c[start_i:end].tolist(),
        manage=manage,
        mode=mode,
        cost_in_r=cost_in_r,
        stop_pad_r=cost_in_r,
    )
    if open_left < int(time_stop_min) and result == "time":
        result = "close"
    return result, int(held), float(r_mult)
