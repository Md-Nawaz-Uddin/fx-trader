# AI-Generated Code - 2026-09-19 - Cursor Grok 4.6
"""Live OT tick loop — hunt when flat, focus when in a trade.

Flat: warm 1m history + hunt setups (like 1m FT seat scan).
Focus: one open DEMO/paper trade — no re-hunt; live price / PnL / R;
       trail SL→BE after 1R (paper locally, OT via e:1034); detect closes
       from e:1030 / closed status (manual or SL/TP).
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.table import Table

from forex.config import (
    DATA_DIR,
    DAILY_LOSS_HALT_R,
    DEFAULT_MULTIPLICATOR,
    ENTRY_MIN_OPEN_LEFT_MIN,
    ENTRY_MIN_SINCE_OPEN_MIN,
    FLATTEN_BEFORE_CLOSE_S,
    FOCUS_STATE_PATH,
    HUNT_BOOK_EVERY_S,
    HUNT_SEAT_EVERY_S,
    HUNT_SEAT_N,
    MAX_COST_R,
    MAX_OPEN,
    MAX_TRADES_PER_DAY,
    MIN_STOP_BPS,
    MIN_WARM_1M,
    MODIFY_MIN_INTERVAL_S,
    MODIFY_MIN_R_STEP,
    SESSIONS_PATH,
    SETUP_COOLDOWN_S,
    SETUP_LOSS_STREAK,
    SHADOW_LOG_PATH,
    SIGNAL_ENTRY_WINDOW_S,
    STAGNATION_AFTER_S,
    STAGNATION_MAX_MFE_R,
    TICKER_LOSS_COOLDOWN_S,
    TIMEFRAMES,
    TRAIL_AT_R,
    TRAIL_MAX_EXCURSION_R,
    TRAIL_MAX_LOCK_R,
    UNAVAILABLE_COOLDOWN_S,
    WATCH_MAX_HOLD_S,
    WATCH_MIN_HOLD_S,
    WATCH_PROGRESS_GRACE_S,
    WATCH_RESCORE_EVERY_S,
)
from forex.cache import persist_closed_bars
from forex.calendar import news_block, refresh_calendar
from forex.ot_trader import (
    PLACE_WAIT_S,
    DemoForexTrader,
    ForexOrder,
    parse_place_reply,
    parse_position_rows,
    price_levels_to_amount_sl_tp,
    legalize_amount_stops,
    summarize_position,
)
from forex.costs import (
    commission_age_s,
    commission_bps,
    confidence_score,
    is_tradable_now,
    refresh_commissions_async,
    multiplicator_for_confidence,
    size_for_fixed_risk,
    risk_budget_usd,
)
from forex.market_hours import (
    E_ASSET_INFO,
    WINDOW_REFRESH_S,
    PairSession,
    PairWindow,
    effective_window,
    is_closed,
    load_sessions,
    parse_asset_info,
    reopen_text,
    seconds_to_close,
    tape_open_minutes,
)
from forex.universe import asset_class_for
from forex.rank import is_near_ready, is_wrong_regime, miss_breakdown, watch_budget_s
from forex.risk import BASE_PROFILE, TradePlan, cost_r, plan_trade, stop_width_bps, trail_plan
from forex.scan import hunt_snapshot, rescore_tickers
from forex.session import DemoPrefs
from forex.universe import hunt_tickers, spot_ticker

console = Console()
SESSION_LOG = DATA_DIR / "fx_auto_trade.jsonl"
STATUS_EVERY_S = 5.0
FOCUS_STATUS_EVERY_S = 0.25  # Live table refresh cadence while focused
RESUB_SILENCE_S = 12.0
PING_EVERY_S = 20.0
FOCUS_FEED_EVERY_S = 1.0
# Re-select if e:1 never arrives (SELECT is what starts the FX tick stream).
FOCUS_RESELECT_EVERY_S = 3.0
# 5s/1m candles are hunt-tape history only — never last_px.
LIVE_CANDLE_MAX_AGE_S = 12.0
STALE_QUOTE_S = 8.0
# Place / watch need a current e:1 tick — not a closed 5s/1m candle.
LIVE_PX_MAX_AGE_S = 3.0
HIST_POLL_EVERY_S = 45.0
# After an ambiguous place (timeout), block new opens briefly — order may have filled.
PLACE_COOLDOWN_S = 60.0
# First e:1 after SELECT can take a beat.
WAKE_PAIR_WAIT_S = 5.0
# Adopted FOCUS from disk/journal must see the trade still open on OT within this window.
ADOPT_CONFIRM_S = 45.0
SCAN_WAKE_EVERY_S = 8.0
# OT streams e:1 ticks for only ~2 SELECTed pairs per socket (probed
# 2026-10-20), so the book cannot be tick-live. Scan prices come from
# rotating 5s-candle polls, which OT answers for every pair; the newest
# 5s close matched the e:1 tick to the last digit on EURUSD.
SCAN_POLL_EVERY_S = 2.0
SCAN_POLL_BATCH = 12
SCAN_PX_MAX_AGE_S = 45.0
# Place may use a 5s-candle close this fresh when no e:1 tick arrived after wake.
PLACE_CANDLE_PX_MAX_AGE_S = 10.0
# Write live-built closed 1m bars back to the cache this often (lab tape growth).
TAPE_PERSIST_EVERY_S = 10 * 60.0
SCAN_CANDLE_SIZE_S = 5
# Alias kept for older references; book cadence is HUNT_BOOK_EVERY_S.
HUNT_EVERY_S = HUNT_BOOK_EVERY_S


def _log(event: str, **kwargs: object) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "event": event,
        **kwargs,
    }
    with SESSION_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def _persist_focus(pos: OpenPos) -> None:
    """Write open FOCUS to disk so a restart cannot open a second DEMO seat."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "trade_id": pos.ot_trade_id,
        "ticker": pos.ticker,
        "side": pos.side,
        "setup": pos.setup,
        "tf": pos.tf,
        "entry": pos.plan.entry,
        "sl": pos.plan.sl,
        "tp": pos.plan.tp,
        "atr": pos.plan.atr,
        "risk": pos.plan.risk,
        "amount": pos.amount,
        "multiplicator": pos.multiplicator,
        "quality": pos.quality,
        "conf_score": pos.conf_score,
        "price_open": pos.price_open,
        "commission_open": pos.commission_open,
        "sl_amount": pos.sl_amount,
        "tp_amount": pos.tp_amount,
        "opened_at": pos.opened_at,
        "trailed_be": pos.trailed_be,
        "closed_s": pos.closed_s,
        "closed_since": pos.closed_since,
    }
    try:
        FOCUS_STATE_PATH.write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass


def _clear_persisted_focus() -> None:
    try:
        if FOCUS_STATE_PATH.exists():
            FOCUS_STATE_PATH.unlink()
    except OSError:
        pass


def _read_persisted_focus() -> dict[str, Any] | None:
    try:
        raw = json.loads(FOCUS_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return None
    return raw if isinstance(raw, dict) and raw.get("trade_id") else None


def _journal_orphan_open(*, max_age_h: float = 36.0) -> dict[str, Any] | None:
    """Latest recent place_ok whose trade_id has no later focus_close.

    Ignores ancient journal rows (manual closes / old sessions) so a restart
    cannot lock onto a trade from days ago.
    """
    if not SESSION_LOG.exists():
        return None
    try:
        lines = SESSION_LOG.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    closed: set[int] = set()
    opens: list[dict[str, Any]] = []
    cutoff = time.time() - max_age_h * 3600.0
    for line in lines[-4000:]:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev = row.get("event")
        tid = row.get("trade_id")
        try:
            tid_i = int(tid) if tid is not None else None
        except (TypeError, ValueError):
            tid_i = None
        if ev == "focus_close" and tid_i is not None:
            closed.add(tid_i)
        if ev == "place_ok" and tid_i is not None and row.get("ot_place"):
            ts = str(row.get("ts_utc") or "")
            # Parse "YYYY-MM-DD HH:MM:SS" as UTC epoch; skip unparsable / too old.
            try:
                dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                if dt.timestamp() < cutoff:
                    continue
            except ValueError:
                continue
            opens.append(row)
    for row in reversed(opens):
        try:
            tid_i = int(row["trade_id"])
        except (TypeError, ValueError, KeyError):
            continue
        if tid_i not in closed:
            return row
    return None


def _drop_stale_adopt(state: LiveState, *, reason: str) -> None:
    """Clear a disk/journal FOCUS that OT never confirmed as still open."""
    pos = state.focus
    if pos is None:
        return
    tid = pos.ot_trade_id
    ticker = pos.ticker
    console.print(
        Panel(
            f"[yellow]STALE ADOPT DROPPED[/] OT#{tid} {ticker}\n"
            f"[dim]{reason} · clearing lock · hunt resumes[/]",
            border_style="yellow",
            title="FOCUS → SCAN",
        )
    )
    _log(
        "focus_close",
        ticker=ticker,
        side=pos.side,
        setup=pos.setup,
        tf=pos.tf,
        result="manual",
        px=pos.price_current or pos.plan.entry,
        pnl=0.0,
        r=0.0,
        held_s=int(max(0.0, time.time() - pos.opened_at)),
        reason=reason,
        source="stale_adopt",
        trade_id=tid,
        trailed_be=pos.trailed_be,
    )
    state.focus = None
    state.placing = False
    state.mode = "SCAN"
    _clear_persisted_focus()


def _pending_exit(trade_id: int) -> dict[str, Any] | None:
    """A target, stop, time stop, scratch, news flatten, or flip we already sent."""
    if not SESSION_LOG.is_file():
        return None
    want = {
        "local_tp",
        "local_sl",
        "time_stop",
        "flip_exit",
        "stagnation_exit",
        "news_exit",
        "market_close_exit",
    }
    found: dict[str, Any] | None = None
    try:
        lines = SESSION_LOG.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        try:
            tid = int(row.get("trade_id") or 0)
        except (TypeError, ValueError):
            continue
        if tid != int(trade_id):
            continue
        ev = str(row.get("event") or "")
        if ev == "focus_close":
            found = None
        elif ev in want:
            found = row
    return found


def _hold_or_drop_adopt(state: LiveState, *, reason: str) -> bool:
    """Finish an unconfirmed adopt. True when FOCUS was cleared.

    A target we already sent is recorded as that exit. A disk lock still
    inside its time window is kept when the socket is quiet — 22 Oct silver
    was written as $0 and gold was opened on top of it. A journal orphan
    with no exit still drops, so a stale id cannot hold the seat.
    """
    pos = state.focus
    if pos is None:
        return False
    pending = _pending_exit(int(pos.ot_trade_id)) if pos.ot_trade_id else None
    if pending:
        ev = str(pending.get("event") or "")
        result = {
            "local_tp": "win",
            "local_sl": "loss",
            "time_stop": "time",
            "flip_exit": "flip",
            "stagnation_exit": "stag",
            "news_exit": "news",
            "market_close_exit": "close",
        }.get(ev, "manual")
        px = pending.get("px")
        console.print(
            f"[cyan]adopt exit[/] {pos.ticker} #{pos.ot_trade_id} "
            f"already sent {ev} — recording that, not $0"
        )
        _close_focus(
            state,
            result=result,
            price=float(px) if px is not None else pos.price_current,
            realized=None,
            reason=ev,
            source="adopt_exit",
        )
        return True
    limit = (pos.time_stop_s or 4 * 3600.0) + 30 * 60.0
    # A closed market sends no position echo. The trade is still on at the
    # broker, however old it is, so the seat is kept until the market opens.
    market_closed = is_closed(_window_for(state, pos.ticker), time.time()) is True
    if (
        pos.adopt_source == "focus_state"
        and reason == "adopt_confirm_timeout"
        and (market_closed or time.time() - pos.opened_at < limit)
    ):
        pos.adopt_deadline = time.time() + ADOPT_CONFIRM_S
        now = time.time()
        key = f"adopt:{pos.ot_trade_id}"
        if now - state.defer_log_at.get(key, 0.0) >= 60.0:
            console.print(
                f"[yellow]keeping[/] {pos.ticker} #{pos.ot_trade_id} — "
                f"OT has not echoed the open yet. Seat stays."
            )
            state.defer_log_at[key] = now
            _log(
                "adopt_hold",
                ticker=pos.ticker,
                trade_id=pos.ot_trade_id,
                reason=reason,
            )
        return False
    _drop_stale_adopt(state, reason=reason)
    return True


def _adopt_focus_from_snap(
    state: LiveState,
    snap: dict[str, Any],
    *,
    source: str,
    require_ot_confirm: bool = False,
) -> bool:
    """Restore FOCUS from persisted / journal / OT snapshot. Returns True if adopted."""
    if state.focus is not None or state.placing:
        return False
    try:
        tid = int(snap.get("trade_id") or snap.get("id") or 0)
    except (TypeError, ValueError):
        return False
    ticker = str(snap.get("ticker") or snap.get("pair") or "").upper()
    side_raw = str(snap.get("side") or snap.get("dir") or "").upper()
    side = "UP" if side_raw in {"UP", "BUY", "CALL"} else "DOWN" if side_raw in {
        "DOWN", "SELL", "PUT"
    } else ""
    if not tid or not ticker or side not in {"UP", "DOWN"}:
        return False

    entry = float(snap.get("price_open") or snap.get("entry") or 0)
    sl = float(snap.get("sl") or 0)
    tp = float(snap.get("tp") or 0)
    atr_v = float(snap.get("atr") or 0)
    amount = float(snap.get("amount") or 1.0)
    mult = int(snap.get("multiplicator") or DEFAULT_MULTIPLICATOR)
    # Rebuild SL/TP from OT amount objects when price levels missing.
    sl_amt = snap.get("sl_amount") if isinstance(snap.get("sl_amount"), dict) else None
    tp_amt = snap.get("tp_amount") if isinstance(snap.get("tp_amount"), dict) else None
    stop_loss = snap.get("stop_loss")
    take_profit = snap.get("take_profit")
    if isinstance(stop_loss, dict) and sl_amt is None:
        sl_amt = {
            "value": float(stop_loss["value"]) if stop_loss.get("value") is not None else None,
            "type": stop_loss.get("type") or "amount",
            "trailing": bool(stop_loss.get("trailing") or False),
            "trailing_step": float(stop_loss.get("trailing_step") or 0),
        }
    if isinstance(take_profit, dict) and tp_amt is None:
        tp_amt = {
            "value": float(take_profit["value"]) if take_profit.get("value") is not None else None,
            "type": take_profit.get("type") or "amount",
            "trailing": bool(take_profit.get("trailing") or False),
            "trailing_step": float(take_profit.get("trailing_step") or 0),
        }

    if entry <= 0:
        return False
    if (sl <= 0 or tp <= 0) and sl_amt and tp_amt and amount > 0 and mult >= 1:
        volume = amount * mult
        if volume > 0 and sl_amt.get("value") is not None and tp_amt.get("value") is not None:
            risk_px = abs(float(sl_amt["value"])) * entry / volume
            reward_px = abs(float(tp_amt["value"])) * entry / volume
            sl = entry - risk_px if side == "UP" else entry + risk_px
            tp = entry + reward_px if side == "UP" else entry - reward_px
    if sl <= 0 or tp <= 0:
        # Last resort: 1R synthetic from 0.3% so we can still manage/trail.
        risk = entry * 0.003
        sl = entry - risk if side == "UP" else entry + risk
        tp = entry + 2 * risk if side == "UP" else entry - 2 * risk

    plan = _plan_from_levels(side, entry, sl, tp, atr=atr_v if atr_v > 0 else None)
    minute = int(time.time() // 60)
    key = (
        ticker,
        str(snap.get("setup") or "adopted"),
        str(snap.get("tf") or "5min"),
        side,
        minute,
    )
    _set_focus(
        state,
        ticker=ticker,
        side=side,
        setup=str(snap.get("setup") or "adopted"),
        tf=str(snap.get("tf") or "5min"),
        plan=plan,
        amount=amount,
        key=key,
        ot_trade_id=tid,
        price_open=entry,
        commission_open=float(snap.get("commission_open") or 0.02),
        sl_amt=sl_amt,
        tp_amt=tp_amt,
        multiplicator=mult,
        quality=float(snap.get("quality") or 0.0),
        conf_score=float(snap.get("conf_score") or 0.0),
    )
    if state.focus is not None:
        if snap.get("opened_at"):
            try:
                state.focus.opened_at = float(snap["opened_at"])
            except (TypeError, ValueError):
                pass
        state.focus.trailed_be = bool(snap.get("trailed_be") or False)
        try:
            state.focus.closed_s = float(snap.get("closed_s") or 0.0)
            state.focus.closed_since = float(snap.get("closed_since") or 0.0)
        except (TypeError, ValueError):
            pass
        state.focus.adopt_source = str(source or "")
        # Don't count restart adopt as a new session open.
        state.stats.opens = max(0, state.stats.opens - 1)
        if require_ot_confirm:
            state.focus.ot_confirmed = False
            state.focus.adopt_deadline = time.time() + ADOPT_CONFIRM_S
            # Don't re-write a hard lock until OT confirms — keep candidate on disk
            # only as a hint; confirmation path will persist.
        else:
            state.focus.ot_confirmed = True
            state.focus.adopt_deadline = 0.0
            _persist_focus(state.focus)
    confirm_note = (
        f"confirming with OT ≤{ADOPT_CONFIRM_S:.0f}s — drop if already closed"
        if require_ot_confirm
        else "hunting paused until this DEMO closes"
    )
    console.print(
        Panel(
            f"[bold cyan]ADOPT FOCUS[/] OT#{tid} {ticker} {side} "
            f"{snap.get('setup', '?')}@{snap.get('tf', '?')}\n"
            f"entry={entry:.5f} SL={plan.sl:.5f} TP={plan.tp:.5f} · ×{mult}\n"
            f"[dim]source={source} · {confirm_note}[/]",
            border_style="cyan",
            title="RESTART → FOCUS",
        )
    )
    _log(
        "focus_adopt",
        ticker=ticker,
        side=side,
        trade_id=tid,
        source=source,
        entry=entry,
        sl=plan.sl,
        tp=plan.tp,
        require_ot_confirm=require_ot_confirm,
    )
    return True


def _restore_focus_on_boot(state: LiveState) -> bool:
    """Tentatively adopt orphan DEMO; OT must confirm it is still open."""
    snap = _read_persisted_focus()
    if snap and _adopt_focus_from_snap(
        state, snap, source="focus_state", require_ot_confirm=True
    ):
        return True
    orphan = _journal_orphan_open()
    if orphan and _adopt_focus_from_snap(
        state, orphan, source="journal_orphan", require_ot_confirm=True
    ):
        return True
    return False


def _try_adopt_from_ot_frame(
    state: LiveState, raw: str, account_id: int | None
) -> bool:
    """If flat in-memory but OT still has an open DEMO, adopt it (restart safety)."""
    if state.focus is not None or state.placing:
        return False
    candidates: list[dict[str, Any]] = []
    for row in parse_position_rows(raw):
        summary = summarize_position(row)
        if summary.get("id") is None:
            continue
        if account_id and summary.get("account_id") not in (None, account_id):
            continue
        if summary.get("group") and summary["group"] != "demo":
            continue
        status = summary.get("status") or ""
        if status == "closed" or summary.get("closing_reason"):
            continue
        if not summary.get("pair"):
            continue
        if status in {"proceed", "open", "opened", ""} or summary.get("price_open"):
            candidates.append(summary)
    if not candidates:
        return False
    # Prefer matching persisted trade_id if present.
    persisted = _read_persisted_focus() or _journal_orphan_open() or {}
    want_id = persisted.get("trade_id")
    pick = None
    if want_id is not None:
        for c in candidates:
            if c.get("id") == int(want_id):
                pick = {**persisted, **c, "trade_id": c["id"], "ticker": c.get("pair")}
                break
    if pick is None:
        c = candidates[0]
        pick = {
            **(persisted if persisted.get("trade_id") == c.get("id") else {}),
            **c,
            "trade_id": c["id"],
            "ticker": c.get("pair"),
            "side": "UP" if str(c.get("dir") or "").lower() in {"up", "buy", "call"} else "DOWN",
        }
    # Live OT open row → already confirmed.
    return _adopt_focus_from_snap(
        state, pick, source="ot_ws_open", require_ot_confirm=False
    )


def _reconcile_unconfirmed_adopt(
    state: LiveState, raw: str, account_id: int | None
) -> bool:
    """Confirm or drop a disk/journal adopt using live OT position frames.

    Returns True if FOCUS was cleared (caller should stop ingesting this frame).
    """
    pos = state.focus
    if pos is None or pos.ot_trade_id is None or pos.ot_confirmed:
        return False
    now = time.time()
    saw_our_open = False
    closed_summary: dict[str, Any] | None = None
    saw_other_open = False
    saw_any_pos_row = False
    for row in parse_position_rows(raw):
        summary = summarize_position(row)
        if summary.get("id") is None:
            continue
        if account_id and summary.get("account_id") not in (None, account_id):
            continue
        if summary.get("group") and summary["group"] != "demo":
            continue
        saw_any_pos_row = True
        status = str(summary.get("status") or "")
        is_closed = status == "closed" or bool(summary.get("closing_reason"))
        if summary.get("id") == pos.ot_trade_id:
            if is_closed:
                closed_summary = summary
            else:
                saw_our_open = True
        elif not is_closed and (
            status in {"proceed", "open", "opened", ""} or summary.get("price_open")
        ):
            saw_other_open = True

    if closed_summary is not None:
        realized = closed_summary.get("realized_pnl")
        reason = closed_summary.get("closing_reason") or "closed"
        result = _echo_result(
            pos,
            float(realized) if realized is not None else None,
            str(reason),
        )
        px = closed_summary.get("price_close") or closed_summary.get("price_current")
        _close_focus(
            state,
            result=result,
            price=float(px) if px is not None else None,
            realized=float(realized) if realized is not None else None,
            reason=str(reason),
            source="ot_ws",
        )
        return True

    if saw_our_open:
        pos.ot_confirmed = True
        pos.adopt_deadline = 0.0
        _persist_focus(pos)
        console.print(
            f"[cyan]ADOPT CONFIRMED[/] OT#{pos.ot_trade_id} {pos.ticker} still open on DEMO"
        )
        _log("focus_adopt_confirmed", trade_id=pos.ot_trade_id, ticker=pos.ticker)
        return False

    # Other DEMO positions streaming, but not ours → already closed on OT.
    if saw_other_open or (saw_any_pos_row and now >= pos.adopt_deadline):
        return _hold_or_drop_adopt(
            state,
            reason=(
                "ot_has_other_opens_not_this_id"
                if saw_other_open
                else "adopt_confirm_timeout"
            ),
        )

    if pos.adopt_deadline and now >= pos.adopt_deadline:
        return _hold_or_drop_adopt(state, reason="adopt_confirm_timeout")
    return False


def apply_tick(df: pd.DataFrame | None, ts: float, price: float) -> pd.DataFrame:
    """Fold a live tick into the 1m tape (update last bar or append)."""
    if price <= 0:
        return df
    bucket = pd.Timestamp(int(ts), unit="s", tz="UTC").floor("min")
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if df is None or df.empty:
        return pd.DataFrame(
            {
                "Open": [price],
                "High": [price],
                "Low": [price],
                "Close": [price],
                "Volume": [1.0],
            },
            index=pd.DatetimeIndex([bucket], name="Datetime"),
        )
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    if bucket in out.index:
        hi = max(float(out.at[bucket, "High"]), price)
        lo = min(float(out.at[bucket, "Low"]), price)
        vol = float(out.at[bucket, "Volume"]) + 1.0
        out.at[bucket, "High"] = hi
        out.at[bucket, "Low"] = lo
        out.at[bucket, "Close"] = price
        out.at[bucket, "Volume"] = vol
        return out
    if bucket > out.index[-1]:
        extra = pd.DataFrame(
            {
                "Open": [price],
                "High": [price],
                "Low": [price],
                "Close": [price],
                "Volume": [1.0],
            },
            index=pd.DatetimeIndex([bucket], name="Datetime"),
        )
        return pd.concat([out[cols], extra])
    return out


@dataclass
class OpenPos:
    ticker: str
    side: str
    setup: str
    tf: str
    plan: TradePlan
    amount: float
    opened_at: float
    high: float
    low: float
    key: tuple[str, str, str, str, int]
    ot_trade_id: int | None = None
    multiplicator: int = DEFAULT_MULTIPLICATOR
    quality: float = 0.0
    conf_score: float = 0.0
    price_open: float | None = None
    price_current: float | None = None
    floating_pnl: float | None = None
    commission_open: float = 0.02
    trailed_be: bool = False
    sl_amount: dict | None = None
    tp_amount: dict | None = None
    pnl_updated_at: float = 0.0
    levels_updated_at: float = 0.0
    last_level_note: str = ""
    last_modify_at: float = 0.0
    modifies: int = 0
    last_trail_skip: str = ""
    # True once OT WS has echoed this trade as still open (or we just placed it).
    ot_confirmed: bool = True
    adopt_deadline: float = 0.0
    # Flat the seat after this many seconds — the lab prices every setup with a
    # time stop, so leaving a dead trade open all day is not the tested system.
    time_stop_s: float = 0.0
    time_stop_sent: bool = False
    stagnation_sent: bool = False
    news_sent: bool = False
    # OT has echoed this position WITH a stop_loss object. Until then FOCUS
    # re-sends e:1034 and enforces the plan's SL/TP locally on every tick.
    stops_confirmed: bool = False
    stops_attempts: int = 0
    stops_last_try_at: float = 0.0
    local_exit_sent: bool = False
    # A later closed bar printed this same setup the other way. Close is in
    # flight; the echo is journaled as a flip, not as a full stop-out.
    flip_sent: bool = False
    flip_checked_at: float = 0.0
    # "focus_state" adopts are a trade we were managing. A quiet socket must
    # not zero them. "journal_orphan" adopts still expire.
    adopt_source: str = ""
    # The pair's market is closed (Olymp Trade locked it). The broker holds
    # the stop; nothing can be sent. Closed time does not count toward the
    # time stop or the stagnation check — the lab counts open bars only.
    closed_since: float = 0.0
    closed_s: float = 0.0
    # Flatten sent ahead of the market close; the echo is a scratch.
    close_flat_sent: bool = False


@dataclass
class SessionStats:
    opens: int = 0
    # UTC date the opens counter applies to — roll at midnight so a long-lived
    # process cannot silently burn the daily cap and then hunt for hours.
    opens_day: str = ""
    wins: int = 0
    losses: int = 0
    be: int = 0
    realized: float = 0.0
    # Cumulative R today (resets at UTC midnight). <= -DAILY_LOSS_HALT_R stops new opens.
    day_r: float = 0.0
    # setup_id -> consecutive losses today (reset on win or day roll)
    setup_loss_streak: dict[str, int] = field(default_factory=dict)


def _utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _roll_trade_day(stats: SessionStats) -> None:
    day = _utc_day()
    if stats.opens_day != day:
        if stats.opens_day:
            console.print(
                f"[dim]UTC day roll {stats.opens_day}→{day} — "
                f"trade counter reset (was {stats.opens} opens)[/]"
            )
        stats.opens = 0
        stats.opens_day = day
        stats.day_r = 0.0
        stats.setup_loss_streak.clear()


def _daily_trade_cap(prefs: DemoPrefs) -> int:
    return min(int(prefs.max_trades), MAX_TRADES_PER_DAY)


@dataclass
class WatchSeat:
    """Pre-trade focus: monitor the #1 ranked pair without opening yet."""

    ticker: str
    setup: str
    tf: str
    side: str | None
    quality: float
    missing: tuple[str, ...]
    adx: float
    reason: str
    started_at: float
    budget_s: float
    budget_why: str
    best_quality: float
    progress_at: float
    item: dict[str, Any] = field(default_factory=dict)
    rescores: int = 0
    rotates: int = 0


@dataclass
class LiveState:
    hist: dict[str, pd.DataFrame]
    last_px: dict[str, float] = field(default_factory=dict)
    last_tick_ts: dict[str, float] = field(default_factory=dict)
    # "tick" | "candle" | "ot" | "warm" — candle must not look as fresh as a live quote.
    last_px_src: dict[str, str] = field(default_factory=dict)
    # Scan quotes from rotating 5s/1m candle polls (all pairs). Display and
    # WATCH parking only — never the place gate, which still demands e:1.
    scan_px: dict[str, float] = field(default_factory=dict)
    scan_px_ts: dict[str, float] = field(default_factory=dict)
    scan_px_src: dict[str, str] = field(default_factory=dict)
    # Only e:1 ``q`` timestamps. Fill/OT mark must never count as a live tick.
    last_e1_ts: dict[str, float] = field(default_factory=dict)
    # Newest candle bar time per pair — same close on a newer bar still refreshes age.
    last_bar_ts: dict[str, float] = field(default_factory=dict)
    ticks: int = 0
    last_any_tick: float = 0.0
    focus: OpenPos | None = None
    # True from the moment we decide to open until FOCUS is set or the attempt ends.
    # Prevents a second place while the first await is still in flight.
    placing: bool = False
    place_block_until: float = 0.0
    # ticker -> unix ts when pair_unavailable cooldown expires
    unavailable_until: dict[str, float] = field(default_factory=dict)
    # ticker -> unix ts: after a stop-out, skip re-entry for a while
    ticker_cooldown_until: dict[str, float] = field(default_factory=dict)
    # After a target, "TICKER:SIDE" -> epoch of the next 5m bar close.
    # The move that just paid is not re-entered on the same bar.
    same_side_until: dict[str, float] = field(default_factory=dict)
    # After a stop, no new order until the next 5-minute boundary.
    # Gold stopped at 14:59:41 and Tesla was sold at 14:59:44.
    book_pause_until: float = 0.0
    # setup_id -> unix ts: pause a setup after a losing streak
    setup_cooldown_until: dict[str, float] = field(default_factory=dict)
    defer_log_at: dict[str, float] = field(default_factory=dict)
    paper_done: int = 0
    seen: set[tuple] = field(default_factory=set)
    last_hunt: list[dict[str, Any]] = field(default_factory=list)
    # Near-ready seats from the last book pass — bench for rotate targets.
    seats: list[dict[str, Any]] = field(default_factory=list)
    watch: WatchSeat | None = None
    recent_watch: list[str] = field(default_factory=list)  # rotate cooldown
    stats: SessionStats = field(default_factory=SessionStats)
    mode: str = "SCAN"  # SCAN | WATCH | FOCUS
    # ticker -> Olymp Trade's trading window (e:1054), refreshed on the socket.
    windows: dict[str, PairWindow] = field(default_factory=dict)
    windows_asked_at: float = 0.0
    # ticker -> daily quote hours learned from Olymp Trade's own candles. FX
    # and metals stop at 20:00 Cyprus time, which e:1054 does not report.
    sessions: dict[str, PairSession] = field(default_factory=dict)
    # ticker -> open time of the newest CLOSED 1m candle that came from
    # Olymp Trade's history (e:10), as opposed to bars sampled from 5s
    # closes. A signal is acted on only when its whole bar is official.
    official_ts: dict[str, float] = field(default_factory=dict)
    official_asked_at: dict[str, float] = field(default_factory=dict)
    # Shadow signals already written to the shadow log.
    shadow_seen: set[tuple] = field(default_factory=set)
    # When the commission table was last asked for, and last answered.
    commission_asked_at: float = 0.0
    commission_read_at: float = 0.0
    commission_task: Any = None
    # Reconnects in a row that did not bring the focus quote back. Past three
    # the socket is retried every five minutes, not every 50 seconds.
    focus_dead_n: int = 0
    focus_dead_retry_at: float = 0.0


def _px_age_s(state: LiveState, ticker: str) -> float | None:
    ts = state.last_tick_ts.get(ticker)
    if ts is None:
        return None
    return max(0.0, time.time() - float(ts))


def _has_live_px(state: LiveState, ticker: str, *, max_age_s: float = LIVE_PX_MAX_AGE_S) -> bool:
    """True only for a recent e:1 ``q`` — never warm cache, fill, or candle close."""
    t = spot_ticker(ticker)
    if state.last_px_src.get(t) not in _LIVE_PX_SOURCES:
        return False
    age = _px_age_s(state, t)
    if age is None:
        return False
    return age <= max_age_s


def _unix_ts(ts: float) -> float:
    return ts / 1000.0 if ts > 1e12 else ts


def _candle_size(item: dict[str, Any]) -> int | None:
    for k in ("size", "dim", "tf"):
        if item.get(k) is None:
            continue
        try:
            return int(item[k])
        except (TypeError, ValueError):
            continue
    return None


def _is_live_candle_size(size: int | None) -> bool:
    """5s (or omitted-but-fresh) only. 1m history must never become last_px."""
    return size is None or size <= 10


def _bar_is_fresh(
    bar_ts: float | None,
    now: float,
    *,
    max_age: float = LIVE_CANDLE_MAX_AGE_S,
) -> bool:
    if bar_ts is None or bar_ts <= 0:
        return False
    t = _unix_ts(float(bar_ts))
    if t < 1e9:
        return False
    age = now - t
    if age < -2.0:
        return False
    return age <= max_age


# How long a real e:1 tick stays "fresh" on the FOCUS card.
TICK_HOLDS_CANDLE_S = 3.0
# A half-open socket (the peer vanished without a close frame) makes recv()
# time out forever and send() succeed into the kernel buffer. AUDCHF
# #367533778 sat on a 2.5h-old quote until the TCP stack finally errored
# "no close frame received or sent". No frame for this long → reconnect.
FEED_RX_DEAD_S = 25.0
# Focus is open, the socket is up, but neither an e:1 tick nor a 5s candle
# has arrived for the pair. Re-SELECT alone did not bring the stream back.
FOCUS_QUOTE_DEAD_S = 45.0
_PX_RANK = {"tick": 3, "ot": 2, "candle": 1}
# e:1 tick is the only live quote. Candles / fill / warm never pass the gate.
_LIVE_PX_SOURCES = frozenset({"tick"})


def _merge_1m_rows(
    df: pd.DataFrame | None, rows: list[dict[str, Any]]
) -> pd.DataFrame:
    """Upsert completed 1m OT candles onto the warm tape so hunt sees live bars."""
    if not rows:
        return df if df is not None else pd.DataFrame()
    from forex.cache import rows_to_df

    extra = rows_to_df(rows)
    if extra.empty:
        return df if df is not None else extra
    if extra.index.tz is None:
        extra.index = extra.index.tz_localize("UTC")
    else:
        extra.index = extra.index.tz_convert("UTC")
    extra = extra[~extra.index.duplicated(keep="last")]
    if df is None or df.empty:
        return extra
    out = df.copy()
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    else:
        out.index = out.index.tz_convert("UTC")
    keep = out.loc[~out.index.isin(extra.index)]
    merged = pd.concat([keep, extra]).sort_index()
    return merged[~merged.index.duplicated(keep="last")]


# Two thirds of the 1m bars the runner builds from 5s closes differ from the
# candle Olymp Trade publishes for the same minute (EURUSD 2026-11-23: 111 of
# 359 identical). Eleven of 31 fills qualified on a sampled bar and fail on
# the official one. So before a signal is acted on, the pair's official
# candles are asked for and the signal is scored again on them.
OFFICIAL_CONFIRM_BARS = 600
OFFICIAL_CONFIRM_WAIT_S = 4.0
OFFICIAL_ASK_EVERY_S = 3.0


def _note_official(
    state: LiveState, ticker: str, rows: list[dict[str, Any]], *, now: float
) -> None:
    """Remember the newest closed minute Olymp Trade's history has given us."""
    newest = 0.0
    for row in rows:
        try:
            ts = _unix_ts(float(row["ts"]))
        except (KeyError, TypeError, ValueError):
            continue
        if ts + 60.0 <= now and ts > newest:
            newest = ts
    key = spot_ticker(ticker)
    if newest > state.official_ts.get(key, 0.0):
        state.official_ts[key] = newest


def _minute_is_official(state: LiveState, ticker: str, stamp: float) -> bool:
    """True when ``stamp`` falls in a minute the official history already owns."""
    newest = state.official_ts.get(spot_ticker(ticker))
    return newest is not None and float(stamp) < newest + 60.0


def _official_covers(state: LiveState, ticker: str, signal_close: float | None) -> bool:
    """True when every minute of the bar that closed at ``signal_close`` is official."""
    if signal_close is None or signal_close != signal_close:
        return False
    newest = state.official_ts.get(spot_ticker(ticker))
    return newest is not None and newest + 60.0 >= float(signal_close)


async def _ask_official(ws: object, state: LiveState, ticker: str, *, now: float) -> bool:
    """Request the pair's official 1m candles. False when asked moments ago."""
    from ot_ws_feed import E_GET_CANDLES, _fmt

    key = spot_ticker(ticker)
    if now - state.official_asked_at.get(key, 0.0) < OFFICIAL_ASK_EVERY_S:
        return False
    state.official_asked_at[key] = now
    try:
        await ws.send(  # type: ignore[attr-defined]
            _fmt(
                E_GET_CANDLES,
                [
                    {
                        "pair": key,
                        "size": 60,
                        "to": int(now),
                        "solid": True,
                        "count": OFFICIAL_CONFIRM_BARS,
                    }
                ],
            )
        )
    except Exception:  # noqa: BLE001
        return False
    return True


async def _confirm_official(
    state: LiveState,
    ws: object,
    ticker: str,
    signal_close: float,
    *,
    wait_s: float | None = None,
) -> bool:
    """Bring in Olymp Trade's own candles for the signal bar. True when they landed."""
    if _official_covers(state, ticker, signal_close):
        return True
    await _ask_official(ws, state, ticker, now=time.time())
    deadline = time.time() + float(OFFICIAL_CONFIRM_WAIT_S if wait_s is None else wait_s)
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=0.4)  # type: ignore[attr-defined]
        except asyncio.TimeoutError:
            continue
        except Exception:  # noqa: BLE001
            return False
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        now = time.time()
        _ingest_windows(state, raw, now=now)
        _ingest_price_frame(state, raw, ticker)
        if _official_covers(state, ticker, signal_close):
            return True
    return _official_covers(state, ticker, signal_close)


# Olymp Trade's commission is the whole cost of a trade and it moves: the FX
# rates read on 24 Nov 2026 were about double those of 15 Sep, and they drift
# a few percent a minute. The table is read again this often, and before an order when the
# pair's rate is older than COMMISSION_MAX_AGE_S. An order waits when the
# rate is older than COMMISSION_STALE_S and cannot be read.
COMMISSION_REFRESH_S = 5 * 60.0
COMMISSION_MAX_AGE_S = 10 * 60.0
COMMISSION_STALE_S = 60 * 60.0


async def _refresh_commissions(state: LiveState, *, wait_s: float = 4.0) -> int:
    """Read the live commission table and put it in force. Returns pairs read."""
    state.commission_asked_at = time.time()
    n = await refresh_commissions_async(wait_s=wait_s)
    if n:
        state.commission_read_at = time.time()
    _log("commission_refresh", pairs=n)
    return n


async def _commission_ready(state: LiveState, ticker: str) -> bool:
    """Is this pair's rate fresh enough to price an order with?"""
    age = commission_age_s(ticker)
    if age is not None and age <= COMMISSION_MAX_AGE_S:
        return True
    # One reading serves every pair; do not open a socket per candidate.
    if time.time() - state.commission_asked_at >= 20.0:
        await _refresh_commissions(state)
        age = commission_age_s(ticker)
    if age is None:
        # No published rate for this pair: the class estimate prices it.
        return commission_bps(ticker) is None
    return age <= COMMISSION_STALE_S


def _same_signal(a: dict[str, Any], b: dict[str, Any] | None) -> bool:
    """Is ``b`` the same closed-bar signal as ``a`` (pair, setup, side, bar)?"""
    if not b:
        return False
    try:
        same_bar = abs(float(a.get("signal_close_epoch")) - float(b.get("signal_close_epoch"))) < 1.0
    except (TypeError, ValueError):
        return False
    return (
        same_bar
        and str(a.get("ticker")) == str(b.get("ticker"))
        and str(a.get("setup")) == str(b.get("setup"))
        and str(a.get("tf")) == str(b.get("tf"))
        and str(a.get("side")) == str(b.get("side"))
    )


def _signal_snapshot(
    state: LiveState, ticker: str, tf_rule: str, signal_close: float | None
) -> dict[str, Any] | None:
    """The bar a decision was read from, as the runner saw it."""
    from forex.indicators import resample_ohlc

    tape = state.hist.get(spot_ticker(ticker))
    if tape is None or len(tape) == 0 or signal_close is None or signal_close != signal_close:
        return None
    spec = next((s for s in TIMEFRAMES if str(s["rule"]) == str(tf_rule)), None)
    if spec is None:
        return None
    tf_s = int(spec["minutes"]) * 60
    lo = pd.Timestamp(float(signal_close) - tf_s, unit="s", tz="UTC")
    hi = pd.Timestamp(float(signal_close), unit="s", tz="UTC")
    try:
        part = tape.loc[(tape.index >= lo) & (tape.index < hi)]
    except Exception:  # noqa: BLE001
        return None
    if part.empty:
        return None
    bars = resample_ohlc(part, str(tf_rule))
    if bars.empty:
        return None
    bar = bars.iloc[-1]
    return {
        "bar_open_epoch": float(signal_close) - tf_s,
        "o": float(bar["Open"]),
        "h": float(bar["High"]),
        "l": float(bar["Low"]),
        "c": float(bar["Close"]),
        "minutes": int(len(part)),
        "official": _official_covers(state, ticker, float(signal_close)),
    }


def _shadow_write(row: dict[str, Any]) -> None:
    """Append one decision record (shadow signal or fill) for the replay."""
    try:
        SHADOW_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with SHADOW_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    except OSError:
        pass


SHADOW_MAX_CONFIRMS_PER_PASS = 2


def _shadow_blockers(state: LiveState, item: dict[str, Any], now: float) -> list[str]:
    """Entry rules, other than the gate, that would have refused this order."""
    ticker = str(item.get("ticker") or "")
    out: list[str] = []
    if news_block(ticker, now):
        out.append("news")
    if ticker in _unavailable_skip(state):
        out.append("closed")
    left = seconds_to_close(_window_for(state, ticker), now)
    if left is not None and left < float(ENTRY_MIN_OPEN_LEFT_MIN) * 60.0:
        out.append("closing")
    tape = state.hist.get(ticker)
    if ENTRY_MIN_SINCE_OPEN_MIN > 0 and tape is not None and len(tape) > 0:
        tf_min = next(
            (int(s["minutes"]) for s in TIMEFRAMES if str(s["rule"]) == str(item.get("tf"))),
            5,
        )
        if tape_open_minutes(tape) - tf_min < int(ENTRY_MIN_SINCE_OPEN_MIN):
            out.append("just_opened")
    return out


async def _shadow_pass(
    state: LiveState,
    ws: object | None,
    rows: list[dict[str, Any]],
    *,
    now: float,
) -> int:
    """Record what the runner would have taken while the gate is closed.

    Places nothing. Each record is a full signal on a candidate row, read
    again on Olymp Trade's own candles, with the price an order would have
    gone in at. ``python -m forex.replay`` walks these on the official tape
    and checks that the lab makes the same decision on the same bar.
    """
    wrote = 0
    confirms = 0
    for item in rows:
        if not item.get("shadow"):
            continue
        ticker = str(item.get("ticker") or "")
        try:
            close_f = float(item.get("signal_close_epoch"))
        except (TypeError, ValueError):
            continue
        if not ticker or close_f != close_f:
            continue
        key = (
            ticker,
            str(item.get("setup")),
            str(item.get("tf")),
            str(item.get("side")),
            int(close_f),
        )
        if key in state.shadow_seen:
            continue
        if now - close_f > float(SIGNAL_ENTRY_WINDOW_S):
            state.shadow_seen.add(key)
            continue
        row = item
        confirmed = _official_covers(state, ticker, close_f)
        if not confirmed and ws is not None:
            if confirms >= SHADOW_MAX_CONFIRMS_PER_PASS:
                continue  # next pass, still inside the entry window
            confirms += 1
            if not await _confirm_official(state, ws, ticker, close_f):
                continue
            fresh = rescore_tickers(state.hist, [ticker], skip=set(), now=time.time())
            mine = next((it for it in fresh if str(it.get("ticker")) == ticker), None)
            if not (mine and mine.get("shadow") and _same_signal(item, mine)):
                state.shadow_seen.add(key)
                miss = list((mine or {}).get("missing") or [])
                _shadow_write(
                    {
                        "kind": "shadow",
                        "ts": time.time(),
                        "ticker": ticker,
                        "setup": item.get("setup"),
                        "tf": item.get("tf"),
                        "side": item.get("side"),
                        "signal_close_epoch": close_f,
                        "confirmed": False,
                        "official_missing": miss,
                    }
                )
                _log(
                    "shadow_unconfirmed",
                    ticker=ticker,
                    setup=item.get("setup"),
                    side=item.get("side"),
                    signal_close_epoch=close_f,
                    missing=miss,
                )
                continue
            row = mine
            confirmed = True
        state.shadow_seen.add(key)
        clock = time.time() if ws is not None else now
        key_t = spot_ticker(ticker)
        if _has_live_px(state, ticker):
            px, px_src, px_age = float(state.last_px[key_t]), "tick", _px_age_s(state, ticker)
        elif state.scan_px.get(key_t):
            px, px_src, px_age = (
                float(state.scan_px[key_t]),
                str(state.scan_px_src.get(key_t) or "candle"),
                _scan_age_s(state, ticker, now=clock),
            )
        else:
            px, px_src, px_age = None, "none", None
        blockers = _shadow_blockers(state, row, clock)
        rec = {
            "kind": "shadow",
            "ts": clock,
            "ticker": ticker,
            "setup": row.get("setup"),
            "tf": row.get("tf"),
            "side": row.get("side"),
            "asset_class": row.get("asset_class"),
            "signal_close_epoch": close_f,
            "confirmed": confirmed,
            "px": px,
            "px_src": px_src,
            "px_age_s": None if px_age is None else round(float(px_age), 1),
            "atr": row.get("shadow_atr"),
            "swing_hi": row.get("swing_hi"),
            "swing_lo": row.get("swing_lo"),
            "scan_entry": row.get("shadow_entry"),
            "scan_sl": row.get("shadow_sl"),
            "scan_tp": row.get("shadow_tp"),
            "scan_cost_r": row.get("shadow_cost_r"),
            "commission_bps": commission_bps(ticker),
            "commission_age_s": commission_age_s(ticker, now=clock),
            "adx": row.get("adx"),
            "blocked_by": blockers,
            "signal": _signal_snapshot(state, ticker, str(row.get("tf")), close_f),
        }
        _shadow_write(rec)
        _log(
            "shadow_signal",
            ticker=ticker,
            setup=row.get("setup"),
            side=row.get("side"),
            signal_close_epoch=close_f,
            confirmed=confirmed,
            px=px,
            blocked_by=blockers,
        )
        console.print(
            f"[dim]shadow {ticker} {row.get('side')} {row.get('setup')}@{row.get('tf')} "
            f"· gate closed, nothing placed · logged for the lab check"
            + (f" · would be blocked: {','.join(blockers)}" if blockers else "")
            + "[/]"
        )
        wrote += 1
    return wrote


def _apply_live_px(
    state: LiveState,
    ticker: str,
    price: float,
    *,
    source: str,
    now: float | None = None,
    update_hist: bool = False,
    bar_ts: float | None = None,
) -> bool:
    """Record a price. Live last_px is e:1 only.

    Candles update the hunt tape (when ``update_hist``) and never last_px.
    Repeated OT ``price_current`` (source=ot) must not refresh age, or a
    stuck fill looks live forever.
    """
    if price <= 0 or price != price:
        return False
    ts = time.time() if now is None else now
    t = spot_ticker(ticker)
    # Candles are history only — they must never become the Live OT quote.
    if source == "candle":
        if update_hist:
            hist_ts = float(bar_ts) if bar_ts is not None and bar_ts > 1e9 else ts
            # A late quote must not rewrite a minute the official candle owns.
            if not _minute_is_official(state, t, hist_ts):
                state.hist[t] = apply_tick(state.hist.get(t, pd.DataFrame()), hist_ts, price)
        return False
    prev = state.last_px.get(t)
    prev_src = state.last_px_src.get(t, "")
    e1_age = (
        ts - state.last_e1_ts[t]
        if t in state.last_e1_ts
        else 1e9
    )
    new_rank = _PX_RANK.get(source, 0)
    old_rank = _PX_RANK.get(prev_src, 0)
    # Weaker quote blocked only while a real e:1 is still flowing.
    if new_rank < old_rank and e1_age < TICK_HOLDS_CANDLE_S:
        return False
    same = prev is not None and abs(float(prev) - float(price)) < 1e-9
    # Stuck fill / e:1030 mark: ignore duplicates so age cannot fake-fresh.
    if same and source == "ot":
        return False
    state.last_px[t] = price
    state.last_px_src[t] = source
    if source in _LIVE_PX_SOURCES or t not in state.last_tick_ts or not same:
        state.last_tick_ts[t] = ts
    if source == "tick":
        state.last_e1_ts[t] = ts
    if bar_ts is not None and bar_ts > 0:
        state.last_bar_ts[t] = float(bar_ts)
    state.last_any_tick = ts
    if update_hist and source in _LIVE_PX_SOURCES:
        state.ticks += 1
        hist_ts = float(bar_ts) if bar_ts is not None and bar_ts > 1e9 else ts
        if not _minute_is_official(state, t, hist_ts):
            state.hist[t] = apply_tick(state.hist.get(t, pd.DataFrame()), hist_ts, price)
    return True


def _apply_scan_px(
    state: LiveState,
    ticker: str,
    price: float,
    *,
    source: str = "candle5",
    bar_ts: float | None = None,
    now: float | None = None,
    update_hist: bool = True,
) -> bool:
    """Record a scan quote from a candle poll. Never touches ``last_px``.

    Folds the close into the hunt tape's current 1m bar so book scores stop
    running on the warm cache, and stamps the scan age from the bar time
    (arrival time for 5s polls) so staleness stays honest in the display.
    """
    if price <= 0 or price != price:
        return False
    ts_now = time.time() if now is None else now
    t = spot_ticker(ticker)
    stamp = ts_now
    if bar_ts is not None and bar_ts > 1e9:
        stamp = _unix_ts(float(bar_ts))
        # A bar from the future / deep past is not a scan quote.
        if stamp > ts_now + 5.0 or ts_now - stamp > 3600.0:
            return False
    prev_ts = state.scan_px_ts.get(t)
    if prev_ts is not None and prev_ts > stamp:
        return False
    state.scan_px[t] = float(price)
    state.scan_px_ts[t] = stamp
    state.scan_px_src[t] = source
    if update_hist and not _minute_is_official(state, t, stamp):
        state.hist[t] = apply_tick(
            state.hist.get(t, pd.DataFrame()), stamp, float(price)
        )
    return True


def _scan_age_s(state: LiveState, ticker: str, *, now: float | None = None) -> float | None:
    ts = state.scan_px_ts.get(spot_ticker(ticker))
    if ts is None:
        return None
    return max(0.0, (time.time() if now is None else now) - float(ts))


def _has_fresh_scan_px(
    state: LiveState, ticker: str, *, max_age_s: float = SCAN_PX_MAX_AGE_S
) -> bool:
    """Tick-fresh or candle-fresh — good enough to park a WATCH seat on."""
    if _has_live_px(state, ticker, max_age_s=15.0):
        return True
    age = _scan_age_s(state, ticker)
    return age is not None and age <= max_age_s


def _fmt_px(px: float) -> str:
    if px >= 1000:
        return f"{px:.2f}"
    if px >= 100:
        return f"{px:.3f}"
    return f"{px:.5f}"


def _display_px(
    state: LiveState, ticker: str, *, now: float | None = None
) -> tuple[float | None, str]:
    """Best display quote + honest source/age tag for scan/WATCH lines.

    Preference: fresh e:1 tick → fresh candle-poll close → warm cache.
    The tag is what the user compares against the OT mobile app, so a
    cached close must never masquerade as a live price.
    """
    clock = time.time() if now is None else now
    t = spot_ticker(ticker)
    if _has_live_px(state, t, max_age_s=15.0):
        age = _px_age_s(state, t) or 0.0
        return float(state.last_px[t]), f"tick {age:.0f}s"
    scan_age = _scan_age_s(state, t, now=clock)
    if scan_age is not None and scan_age <= SCAN_PX_MAX_AGE_S:
        src = state.scan_px_src.get(t, "candle5")
        label = "5s" if src == "candle5" else "1m"
        return float(state.scan_px[t]), f"{label} {scan_age:.0f}s"
    if t in state.last_px:
        return float(state.last_px[t]), "cache"
    if scan_age is not None:
        return float(state.scan_px[t]), f"STALE {scan_age:.0f}s"
    return None, "?"


def _seat_px_bits(state: LiveState, tickers: list[str], *, now: float | None = None) -> str:
    """`EURUSD 1.12291(tick 0s) · XAUUSD 4122.90(5s 3s) · …` for scan lines."""
    clock = time.time() if now is None else now
    bits: list[str] = []
    seen: set[str] = set()
    for raw_t in tickers:
        t = spot_ticker(raw_t)
        if not t or t in seen:
            continue
        seen.add(t)
        px, tag = _display_px(state, t, now=clock)
        bits.append(f"{t} {_fmt_px(px)}({tag})" if px is not None else f"{t} ?")
    return " · ".join(bits)


def _parse_tick_q(raw: str, pair: str) -> float | None:
    """Only the live e:1 quote field ``q`` — never candle close or position mark."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    want = pair.upper()
    best: float | None = None
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        try:
            ev = int(msg.get("e"))
        except (TypeError, ValueError):
            continue
        if ev != 1:
            continue
        d = msg.get("d")
        rows = d if isinstance(d, list) else [d] if isinstance(d, dict) else []
        for item in rows:
            if not isinstance(item, dict):
                continue
            p = str(item.get("p") or item.get("pair") or "").upper()
            if p != want and spot_ticker(p) != want:
                continue
            q = item.get("q")
            if q is None:
                continue
            try:
                v = float(q)
            except (TypeError, ValueError):
                continue
            if v > 0:
                best = v
    return best


def _price_plausible(ref: float, price: float, *, atr: float = 0.0, risk: float = 0.0) -> bool:
    """Reject poisoned ticks (0.0, huge gaps) before they corrupt FOCUS high/low."""
    if price <= 0 or ref <= 0 or price != price or ref != ref:
        return False
    pct = abs(price - ref) / ref
    if pct > 0.08:
        return False
    band = max(float(atr or 0), float(risk or 0), ref * 0.0005) * 20.0
    if band > 0 and abs(price - ref) > band and pct > 0.015:
        return False
    return True


def _quote_age_str(age: float | None, src: str) -> str:
    """Render quote age so a dead feed can never read as a live price."""
    if src == "warm":
        if age is None:
            return "[red](warm cache — waiting for live feed)[/]"
        return f"[red](warm cache {age / 3600:.1f}h — no live feed)[/]"
    if age is None:
        return "[red](no feed)[/]"
    if age > STALE_QUOTE_S:
        unit = f"{age / 3600:.1f}h" if age >= 3600 else f"{age:.0f}s"
        return f"[red](STALE {unit}/{src or '?'} — OT not quoting)[/]"
    return f"({age:.0f}s/{src or '?'})"


def _stale_feed_note(state: LiveState, names: list[str]) -> str:
    """One-line reason when nothing is tradable because OT stopped quoting."""
    live = [t for t in names if _has_live_px(state, t, max_age_s=STALE_QUOTE_S)]
    if live:
        return ""
    ages = [
        _px_age_s(state, t)
        for t in names
        if state.last_px_src.get(t) in _LIVE_PX_SOURCES
    ]
    ages = [a for a in ages if a is not None]
    oldest = min(ages) if ages else None
    age_s = f"{oldest / 3600:.1f}h" if oldest is not None else "never"
    return (
        f"[red]no live quotes[/] — newest e:1 tick is {age_s} old. "
        "SELECT + SUBSCRIBE_TICKS is the live price; warm cache is not."
    )


def _have_post_open_e1(
    state: LiveState,
    pos: OpenPos,
    *,
    max_age_s: float = 3.0,
    now: float | None = None,
) -> bool:
    """True only when a real e:1 ``q`` arrived after FOCUS opened."""
    ts = state.last_e1_ts.get(pos.ticker)
    if ts is None or pos.opened_at <= 0:
        return False
    if ts < float(pos.opened_at) - 0.05:
        return False
    clock = time.time() if now is None else now
    return (clock - ts) <= max_age_s


def _price_from_floating(pos: OpenPos) -> float | None:
    """Invert OT floating PnL to a mark when ``price_current`` is stuck at fill."""
    if pos.floating_pnl is None:
        return None
    entry = float(pos.price_open or pos.plan.entry or 0)
    volume = float(pos.amount) * float(pos.multiplicator)
    if entry <= 0 or volume <= 0:
        return None
    net = float(pos.floating_pnl) + float(pos.commission_open or 0)
    frac = net / volume
    px = entry * (1.0 - frac) if pos.side == "DOWN" else entry * (1.0 + frac)
    if px <= 0 or px != px:
        return None
    if not _price_plausible(entry, px, atr=pos.plan.atr, risk=pos.plan.risk):
        return None
    return px


def _focus_display_quote(
    state: LiveState, pos: OpenPos, *, now: float | None = None
) -> tuple[float, str, float | None]:
    """FOCUS card quote: post-open e:1, else OT mark / PnL-implied, never the fill snapshot."""
    clock = time.time() if now is None else now
    t = pos.ticker
    entry = float(pos.price_open or pos.plan.entry or 0)
    e1_ts = state.last_e1_ts.get(t)
    if (
        e1_ts is not None
        and e1_ts >= float(pos.opened_at) - 0.05
        and (clock - e1_ts) <= TICK_HOLDS_CANDLE_S
        and state.last_px_src.get(t) == "tick"
        and t in state.last_px
    ):
        return float(state.last_px[t]), "tick", clock - e1_ts

    implied = _price_from_floating(pos)
    ot_px = float(pos.price_current) if pos.price_current else None
    ot_age = (clock - pos.pnl_updated_at) if pos.pnl_updated_at else None
    mark_stuck = ot_px is None or entry <= 0 or abs(ot_px - entry) < 1e-8
    ot_fresh = ot_age is not None and ot_age <= STALE_QUOTE_S
    if implied is not None and ot_fresh and mark_stuck:
        return implied, "ot-pnl", ot_age
    if ot_px is not None and ot_px > 0 and not mark_stuck and ot_fresh:
        return ot_px, "ot", ot_age
    if implied is not None and ot_fresh:
        return implied, "ot-pnl", ot_age
    # e:1 died and the broker mark is old. A 5s candle poll still has a price,
    # which is what the local stop and the card use until the tick stream
    # is back (AUDCHF showed "STALE 2.5h" while the socket was half-open).
    scan_age = _scan_age_s(state, t, now=clock)
    scan_px = state.scan_px.get(t)
    if (
        scan_px is not None
        and scan_age is not None
        and scan_age <= SCAN_PX_MAX_AGE_S
    ):
        return float(scan_px), "candle5", scan_age
    if ot_px is not None and ot_px > 0 and not mark_stuck:
        return ot_px, "ot", ot_age
    if implied is not None:
        return implied, "ot-pnl", ot_age
    last = state.last_px.get(t)
    if last:
        return float(last), state.last_px_src.get(t, "cache"), _px_age_s(state, t)
    return entry, "fill", clock - pos.opened_at


def _feed_should_reconnect(
    *,
    now: float,
    last_rx: float,
    connected_at: float,
    focus_open: bool,
    e1_age_s: float | None,
    candle_age_s: float | None,
    focus_market_closed: bool = False,
) -> str | None:
    """Why the live socket should be dropped, or None to keep it.

    A half-open connection delivers nothing and raises only when the OS
    finally gives up (hours). A live connection that has stopped quoting
    the focused pair is the same from the seat's point of view — unless
    Olymp Trade says that pair's market is closed. Then silence is the
    correct quote, and a new socket would be just as quiet (NQ 2026-11-23:
    178 reconnects in three hours).
    """
    silent = now - last_rx
    if silent >= FEED_RX_DEAD_S:
        return f"no WS frame for {silent:.0f}s"
    if focus_market_closed:
        return None
    if not focus_open or now - connected_at < FOCUS_QUOTE_DEAD_S:
        return None
    e1 = 1e9 if e1_age_s is None else e1_age_s
    candle = 1e9 if candle_age_s is None else candle_age_s
    if e1 >= FOCUS_QUOTE_DEAD_S and candle >= FOCUS_QUOTE_DEAD_S:
        return "focus has no tick and no candle"
    return None


def _demote_preopen_tick(state: LiveState, ticker: str, opened_at: float) -> None:
    """Fill / WATCH ticks must not look like a live e:1 after FOCUS opens."""
    t = spot_ticker(ticker)
    e1 = state.last_e1_ts.get(t)
    if e1 is not None and e1 >= float(opened_at) - 0.05:
        return
    if state.last_px_src.get(t) == "tick":
        state.last_px_src[t] = "ot"


def _update_focus_extremes(
    pos: OpenPos, price: float, *, set_current: bool = True
) -> bool:
    """Update monitored high/low only on plausible prices. Returns False if rejected.

    Plausibility is checked against the fill/entry, not the last printed price —
    otherwise one bad candle could pin price_current and reject every real tick.
    """
    ref = float(pos.price_open or pos.plan.entry or pos.price_current or 0)
    if not _price_plausible(ref, price, atr=pos.plan.atr, risk=pos.plan.risk):
        return False
    if set_current:
        pos.price_current = price
    pos.high = max(pos.high, price)
    pos.low = min(pos.low, price)
    # Keep extremes within excursion cap even if a borderline tick slipped through.
    max_move = pos.plan.risk * TRAIL_MAX_EXCURSION_R if pos.plan.risk > 0 else 0.0
    if max_move > 0:
        entry = float(pos.plan.entry)
        pos.high = min(pos.high, entry + max_move)
        pos.low = max(pos.low, entry - max_move)
    return True


def _can_open(state: LiveState) -> tuple[bool, str]:
    """Single-seat gate: no open trade, not mid-place, not in cooldown.

    WATCH mode is fine — watching is not an open position.
    """
    if state.focus is not None:
        return False, "already in FOCUS"
    if state.placing:
        return False, "place in flight"
    if time.time() < state.place_block_until:
        wait = state.place_block_until - time.time()
        return False, f"place cooldown {wait:.0f}s"
    if MAX_OPEN < 1:
        return False, "MAX_OPEN<1"
    return True, "ok"


def _item_to_watch(item: dict[str, Any], *, rotates: int = 0) -> WatchSeat:
    missing = tuple(str(x) for x in (item.get("missing") or []))
    budget, why = watch_budget_s(missing)
    q = float(item.get("quality") or 0.0)
    now = time.time()
    return WatchSeat(
        ticker=str(item["ticker"]),
        setup=str(item.get("setup") or ""),
        tf=str(item.get("tf") or "5min"),
        side=item.get("side"),
        quality=q,
        missing=missing,
        adx=float(item.get("adx") or 0.0),
        reason=str(item.get("reason") or ""),
        started_at=now,
        budget_s=budget,
        budget_why=why,
        best_quality=q,
        progress_at=now,
        item=dict(item),
        rotates=rotates,
    )


def _set_watch(state: LiveState, item: dict[str, Any], *, why: str) -> None:
    prev = state.watch.ticker if state.watch else None
    rotates = (state.watch.rotates + 1) if state.watch else 0
    state.watch = _item_to_watch(item, rotates=rotates)
    state.mode = "WATCH"
    t = state.watch.ticker
    if t not in state.recent_watch:
        state.recent_watch.append(t)
    state.recent_watch = state.recent_watch[-8:]
    miss = ",".join(state.watch.missing) or "none"
    console.print(
        f"[magenta]WATCH[/] {t} {state.watch.setup} "
        f"{state.watch.side or '?'} q={state.watch.quality:.2f} "
        f"miss={miss} · budget {state.watch.budget_s:.0f}s "
        f"({state.watch.budget_why}) · {why}"
        + (f" · left {prev}" if prev and prev != t else "")
    )
    _log(
        "watch_seat",
        ticker=t,
        setup=state.watch.setup,
        missing=list(state.watch.missing),
        budget_s=state.watch.budget_s,
        why=why,
        rotates=rotates,
    )


def _clear_watch(state: LiveState, *, why: str) -> None:
    if state.watch is None:
        return
    held = time.time() - state.watch.started_at
    console.print(
        f"[dim]WATCH end[/] {state.watch.ticker} after {held:.0f}s · {why}"
    )
    _log("watch_end", ticker=state.watch.ticker, held_s=round(held, 1), why=why)
    state.watch = None
    if state.focus is None and not state.placing:
        state.mode = "SCAN"


def _watch_should_rotate(state: LiveState, now: float | None = None) -> tuple[bool, str]:
    w = state.watch
    if w is None:
        return False, ""
    now = time.time() if now is None else now
    held = now - w.started_at
    if held < WATCH_MIN_HOLD_S:
        return False, "min hold"
    if is_wrong_regime(w.missing) and held >= WATCH_MIN_HOLD_S:
        return True, f"wrong regime miss={','.join(w.missing)}"
    budget = w.budget_s
    if (
        w.progress_at
        and (now - w.progress_at) < WATCH_PROGRESS_GRACE_S
        and not is_wrong_regime(w.missing)
    ):
        budget = min(WATCH_MAX_HOLD_S, budget + WATCH_PROGRESS_GRACE_S)
    # ARMED: the forming bar already qualifies and we are only waiting for it
    # to close (closed-bar confirmation). Leaving the seat now would hand the
    # confirmed signal to nobody. A 5m bar closes within 300s; hard cap after.
    if "bar_close" in w.missing and held < WATCH_MAX_HOLD_S + 300.0:
        return False, "armed — waiting for bar close"
    if held >= WATCH_MAX_HOLD_S:
        return True, f"max hold {WATCH_MAX_HOLD_S:.0f}s"
    if held >= budget:
        return True, f"budget {budget:.0f}s ({w.budget_why})"
    return False, ""


def _pick_watch_candidate(
    state: LiveState,
    pool: list[dict[str, Any]],
    *,
    skip: set[str] | None = None,
) -> dict[str, Any] | None:
    """Best candidate to monitor; avoid thrashing recent hops."""
    skip = skip or set()
    recent = set(state.recent_watch[-3:])
    cur = state.watch.ticker if state.watch else None

    def _ok(it: dict[str, Any]) -> bool:
        t = str(it.get("ticker") or "")
        if not t or t in skip:
            return False
        # Never park a seat on a pair OT is not quoting — the card would sit
        # on a frozen price. A fresh candle-poll close is enough to park:
        # setting WATCH SELECTs the pair, and the entry gate still demands
        # a real e:1 tick (waking it via _wake_pair_price) before placing.
        if not _has_fresh_scan_px(state, t):
            return False
        if t == cur:
            return True
        if t in recent and len(pool) > 3:
            return False
        return True

    near = [
        it
        for it in pool
        if _ok(it)
        and not it.get("qualifies")
        and is_near_ready(it.get("missing") or [])
    ]
    if near:
        return near[0]
    alive = [
        it
        for it in pool
        if _ok(it)
        and not it.get("qualifies")
        and not is_wrong_regime(it.get("missing") or [])
    ]
    if alive:
        return alive[0]
    rest = [it for it in pool if _ok(it) and not it.get("qualifies")]
    return rest[0] if rest else None


def _refresh_watch_from_item(state: LiveState, item: dict[str, Any]) -> None:
    w = state.watch
    if w is None or str(item.get("ticker")) != w.ticker:
        return
    missing = tuple(str(x) for x in (item.get("missing") or []))
    q = float(item.get("quality") or 0.0)
    budget, why = watch_budget_s(missing)
    if q > w.best_quality + 0.02:
        w.progress_at = time.time()
        w.best_quality = q
    w.quality = q
    w.missing = missing
    w.setup = str(item.get("setup") or w.setup)
    w.tf = str(item.get("tf") or w.tf)
    w.side = item.get("side")
    w.adx = float(item.get("adx") or w.adx)
    w.reason = str(item.get("reason") or w.reason)
    w.budget_s = budget
    w.budget_why = why
    w.item = dict(item)
    w.rescores += 1


def _watch_dashboard(state: LiveState) -> Panel:
    w = state.watch
    assert w is not None
    now = time.time()
    held = now - w.started_at
    left = max(0.0, w.budget_s - held)
    # Display the best quote we have (tick → 5s candle → cache). Reading
    # only last_px left FX watches on "(warm cache)" for their whole
    # budget: e:1 streams activate slowly and the first-watched pairs
    # (metals/crypto, ranked first) win them, so a later FX watch may
    # spend tens of seconds with a live candle price but no tick yet.
    px, tag = _display_px(state, w.ticker, now=now)
    age_s = f"({tag})"
    mb = miss_breakdown(w.missing)
    table = Table(box=None, show_header=False, padding=(0, 1))
    table.add_column("k", style="dim")
    table.add_column("v")
    table.add_row("pair", f"{w.ticker} · {asset_class_for(w.ticker)}")
    table.add_row("setup", f"{w.setup}@{w.tf} · lean {w.side or '?'}")
    table.add_row("quality", f"{w.quality:.2f} (best {w.best_quality:.2f})")
    table.add_row("ADX", f"{w.adx:.1f}")
    table.add_row(
        "missing",
        f"{', '.join(w.missing) or 'none'} "
        f"(struct={mb.structural} trigger={mb.trigger})",
    )
    # Closed-bar confirmation status: the signal is read from the last closed
    # bar; the forming bar only shows how close the next close is.
    item = w.item or {}
    close_in = item.get("bar_close_in_s")
    sig_bar = str(item.get("signal_bar") or "")
    if "bar_close" in w.missing:
        bar_txt = f"ARMED on forming bar — enter when {w.tf} closes in {float(close_in or 0):.0f}s"
    elif sig_bar == "closed":
        age = item.get("signal_age_s")
        bar_txt = f"last closed bar ({float(age or 0):.0f}s ago) did not qualify"
    elif close_in is not None:
        bar_txt = f"forming bar · closes in {float(close_in):.0f}s"
    else:
        bar_txt = "—"
    lab_scope = item.get("lab_scope")
    if lab_scope:
        sess = item.get("lab_session")
        bar_txt += (
            f" · lab {lab_scope}{' @ ' + str(sess) if sess else ''} "
            f"n={item.get('lab_n')} "
            f"EV {float(item.get('lab_expectancy_r') or 0):+.2f}R"
        )
    table.add_row("bar", bar_txt)
    table.add_row(
        "px",
        f"{_fmt_px(px)} {age_s}" if px is not None else f"waiting for feed {age_s}",
    )
    table.add_row(
        "budget",
        f"{held:.0f}s / {w.budget_s:.0f}s · {left:.0f}s left · {w.budget_why}",
    )
    table.add_row("rescores", str(w.rescores))
    table.add_row(
        "bench",
        ", ".join(str(s.get("ticker")) for s in state.seats[:5]) or "—",
    )
    table.add_row(
        "Day",
        f"opens {state.stats.opens}/{MAX_TRADES_PER_DAY} · "
        f"R {state.stats.day_r:+.2f} (halt −{DAILY_LOSS_HALT_R:.1f}R) · "
        f"${state.stats.realized:+.2f}",
    )
    return Panel(
        table,
        title=f"[WATCH] {w.ticker} — monitoring (no trade yet)",
        border_style="magenta",
        padding=(0, 1),
    )


def _window_for(state: LiveState, ticker: str) -> PairWindow | None:
    """Olymp Trade's window with the pair's learned daily quote stop."""
    key = spot_ticker(ticker)
    win = state.windows.get(key)
    sess = state.sessions.get(key)
    if sess is None:
        return win
    return effective_window(win, sess, time.time())


def _ingest_windows(state: LiveState, raw: str, *, now: float) -> int:
    """Store every trading window an e:1054 frame carries. Returns the count."""
    wins = parse_asset_info(raw, now=now)
    for win in wins:
        state.windows[spot_ticker(win.pair)] = win
    return len(wins)


async def _ask_windows(
    ws: object, state: LiveState, pairs: list[str], *, now: float
) -> None:
    """Ask Olymp Trade for trading windows. One batched e:1054, no SELECT.

    Probed 2026-11-23: a single request listing the pairs came back as one
    frame with the whole catalog (111 assets) in 1.4s.
    """
    from ot_ws_feed import _fmt

    state.windows_asked_at = now
    want = [{"pair": p} for p in pairs if p]
    if not want:
        return
    try:
        await ws.send(_fmt(E_ASSET_INFO, want))  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        pass


def _open_held_s(pos: OpenPos, now: float | None = None) -> float:
    """Seconds this trade has been open while its market was trading."""
    clock = time.time() if now is None else now
    closed = pos.closed_s + ((clock - pos.closed_since) if pos.closed_since else 0.0)
    return max(0.0, clock - pos.opened_at - closed)


def _broker_stop_note(pos: OpenPos) -> str:
    """Who is holding the stop while we cannot send anything."""
    if pos.ot_trade_id is None:
        return "paper trade"
    if pos.stops_confirmed:
        return "Olymp Trade holds the stop and target"
    return "[bold red]no stop confirmed at Olymp Trade[/] — check the app"


def _sync_focus_market(
    state: LiveState, *, now: float, quote_alive: bool = False
) -> bool:
    """Track the open trade's market. True while it is closed.

    Olymp Trade's window decides. When the window has run past its own
    boundary and no refresh has landed yet, the last known state stands,
    except that a quote arriving again means the market is open.
    """
    pos = state.focus
    if pos is None:
        return False
    win = _window_for(state, pos.ticker)
    status = is_closed(win, now)
    if status is True and win is not None and win.reason == "session" and quote_alive:
        # The learned hours say closed and a quote is arriving: the quote wins.
        status = False
    closed = status is True or (
        status is None and bool(pos.closed_since) and not quote_alive
    )
    if closed and not pos.closed_since:
        # The market stopped when its last bar printed, which can be well
        # before we notice (a restart finds it already closed).
        since = now
        tape = state.hist.get(pos.ticker)
        if tape is not None and len(tape) > 0:
            try:
                last_bar = float(pd.Timestamp(tape.index[-1]).timestamp()) + 60.0
            except (TypeError, ValueError):
                last_bar = now
            if pos.opened_at <= last_bar < now:
                since = last_bar
        pos.closed_since = since
        if pos.ot_confirmed:
            _persist_focus(pos)
        why = (win.reason if win else "") or "closed"
        console.print(
            f"[yellow]MARKET CLOSED[/] {pos.ticker} ({why}) · {reopen_text(win)} · "
            f"{_broker_stop_note(pos)} · waiting, no reconnects"
        )
        _log(
            "market_closed",
            ticker=pos.ticker,
            trade_id=pos.ot_trade_id,
            reason=why,
            open_at=None if win is None else win.open_at,
            stops_confirmed=pos.stops_confirmed,
        )
    elif not closed and pos.closed_since:
        was = now - pos.closed_since
        pos.closed_s += was
        pos.closed_since = 0.0
        state.focus_dead_n = 0
        if pos.ot_confirmed:
            _persist_focus(pos)
        console.print(
            f"[green]MARKET OPEN[/] {pos.ticker} · closed {was / 3600:.1f}h · managing again"
        )
        _log(
            "market_open",
            ticker=pos.ticker,
            trade_id=pos.ot_trade_id,
            closed_s=int(was),
        )
    return closed


def _unavailable_skip(state: LiveState) -> set[str]:
    """Pairs to leave alone: blacklisted after a refusal, or closed per OT."""
    now = time.time()
    dead = [t for t, until in state.unavailable_until.items() if until <= now]
    for t in dead:
        state.unavailable_until.pop(t, None)
    skip = set(state.unavailable_until.keys())
    # OT publishes each asset's trading window (e:1054) — honour it instead of
    # discovering closure by having an order refused. The window read on this
    # socket wins; the calibration file is the fallback when it has none.
    for ticker in state.hist:
        if ticker in skip:
            continue
        live_closed = is_closed(_window_for(state, ticker), now)
        if live_closed is True:
            skip.add(ticker)
        elif live_closed is None and is_tradable_now(ticker, now=now) is False:
            skip.add(ticker)
    return skip


def _mark_unavailable(state: LiveState, ticker: str, *, reason: str) -> None:
    until = time.time() + UNAVAILABLE_COOLDOWN_S
    state.unavailable_until[ticker] = until
    hrs = UNAVAILABLE_COOLDOWN_S / 3600.0
    console.print(
        f"[yellow]skip {ticker}[/] {reason} — blacklisted {hrs:.0f}h "
        f"(market closed / pair unavailable); hunting others"
    )
    _log(
        "pair_unavailable",
        ticker=ticker,
        reason=reason,
        cooldown_s=UNAVAILABLE_COOLDOWN_S,
        until=until,
    )


def _is_unavailable_error(msg: str) -> bool:
    low = (msg or "").lower()
    return (
        "pair_unavailable" in low
        or "currency pair is unavailable" in low
        or "instrument is unavailable" in low
        or "market is closed" in low
        or "asset is unavailable" in low
    )


def _is_bad_multiplicator_error(msg: str) -> bool:
    low = (msg or "").lower()
    return (
        "invalid_multiplicator" in low
        or "bad multiplier" in low
        or "bad multiplicator" in low
    )


def warm_summary(hist: dict[str, pd.DataFrame]) -> dict[str, Any]:
    lens = [len(df) for df in hist.values() if df is not None and not df.empty]
    if not lens:
        return {"n": 0, "median": 0, "min": 0, "thin": 0, "ok": False}
    lens_sorted = sorted(lens)
    mid = lens_sorted[len(lens_sorted) // 2]
    thin = sum(1 for n in lens if n < MIN_WARM_1M)
    return {
        "n": len(lens),
        "median": mid,
        "min": lens_sorted[0],
        "max": lens_sorted[-1],
        "thin": thin,
        "ok": mid >= MIN_WARM_1M and thin < max(3, len(lens) // 2),
    }


def _r_multiple(pos: OpenPos, price: float) -> float | None:
    risk = pos.plan.risk
    if risk <= 0:
        return None
    entry = pos.price_open or pos.plan.entry
    if pos.side == "UP":
        return (price - entry) / risk
    return (entry - price) / risk


def _pnl_dollars(pos: OpenPos, price: float) -> float:
    if pos.floating_pnl is not None:
        return float(pos.floating_pnl)
    entry = pos.price_open or pos.plan.entry
    if entry <= 0:
        return 0.0
    volume = float(pos.amount) * float(pos.multiplicator)
    move = (price - entry) / entry
    if pos.side == "DOWN":
        move = -move
    return round(move * volume - float(pos.commission_open or 0), 4)


def _local_pnl(pos: OpenPos, price: float) -> float:
    """Mark-to-market $ PnL from price (ignores OT floating field)."""
    entry = pos.price_open or pos.plan.entry
    if entry <= 0:
        return 0.0
    volume = float(pos.amount) * float(pos.multiplicator)
    move = (price - entry) / entry
    if pos.side == "DOWN":
        move = -move
    return round(move * volume - float(pos.commission_open or 0), 4)


def flip_due(
    pos_side: str,
    sig_side: str | None,
    qualifies: bool,
    signal_bar: str,
    signal_age_s: float,
    opened_at: float,
    now: float,
) -> bool:
    """True when a closed bar AFTER the entry qualifies the same setup opposite.

    The bar we entered on is not a flip. Its age is about the same as the
    trade. A later 5m bar is much younger than the trade.
    """
    if not qualifies or signal_bar != "closed":
        return False
    if sig_side not in {"UP", "DOWN"} or sig_side == pos_side:
        return False
    try:
        age = float(signal_age_s)
    except (TypeError, ValueError):
        return False
    if age != age:
        return False
    return age + 90.0 < (float(now) - float(opened_at))


def _exit_r(pos: OpenPos, price: float, realized: float | None) -> float | None:
    """R at the fill. Dollars from the broker when we have them, else the price."""
    entry = float(pos.price_open or pos.plan.entry or 0.0)
    if (
        realized is not None
        and entry > 0
        and pos.plan.risk > 0
        and float(pos.amount) > 0
    ):
        risk_usd = (float(pos.plan.risk) / entry) * float(pos.amount) * float(pos.multiplicator)
        if risk_usd > 0.05:
            return float(realized) / risk_usd
    return _r_multiple(pos, price)


def _echo_result(pos: OpenPos, realized: float | None, reason: str) -> str:
    """How to journal an OT close echo.

    A time stop or a flip that OT reports as a manual close must stay that
    exit. Otherwise a small red flatten was recorded as a full −1R stop.
    A real stop_loss or take_profit echo still wins.
    """
    reason_l = (reason or "").lower()
    if "take_profit" in reason_l or reason_l == "tp":
        return "win"
    if "stop_loss" in reason_l or reason_l == "sl":
        return _classify_close(pos, realized, reason)
    if pos.flip_sent:
        return "flip"
    if pos.news_sent:
        return "news"
    if pos.stagnation_sent:
        return "stag"
    if pos.time_stop_sent:
        return "time"
    if pos.close_flat_sent:
        return "close"
    return _classify_close(pos, realized, reason)


def _classify_close(pos: OpenPos, realized: float | None, reason: str) -> str:
    reason_l = (reason or "").lower()
    if "take_profit" in reason_l or reason_l == "tp":
        return "win"
    if "stop_loss" in reason_l or reason_l == "sl":
        if pos.trailed_be:
            return "be"
        return "loss"
    if realized is None:
        return "manual"
    if realized > 0.005:
        return "win"
    if realized < -0.005:
        return "loss" if not pos.trailed_be else "be"
    return "be" if abs(realized) <= 0.005 else "manual"


def _mfe_mae_r(pos: OpenPos) -> tuple[float, float]:
    """Favorable / adverse excursion in R from monitored extremes."""
    entry = float(pos.price_open or pos.plan.entry)
    risk = float(pos.plan.risk or 0.0)
    if risk <= 0:
        return 0.0, 0.0
    if pos.side == "UP":
        return (pos.high - entry) / risk, (entry - pos.low) / risk
    return (entry - pos.low) / risk, (pos.high - entry) / risk


def _close_focus(
    state: LiveState,
    *,
    result: str,
    price: float | None,
    realized: float | None,
    reason: str,
    source: str,
) -> None:
    pos = state.focus
    if pos is None:
        return
    held = int(time.time() - pos.opened_at)
    px = price if price is not None else pos.price_current or pos.plan.entry
    pnl = realized if realized is not None else _pnl_dollars(pos, float(px))
    r = _exit_r(pos, float(px), realized if realized is not None else None)
    if result == "win":
        state.stats.wins += 1
        r_log = float(r) if r is not None else pos.plan.rr
        state.stats.setup_loss_streak[pos.setup] = 0
        # The bar that just paid is not a new short (or long). Silver
        # #367787066 closed at the target at 13:45:15 and #367791433
        # re-entered the same direction at 13:45:17, then stopped out.
        step = 5 * 60
        until = (int(time.time()) // step + 1) * step
        state.same_side_until[f"{pos.ticker}:{pos.side}"] = float(until)
        console.print(
            f"[dim]{pos.ticker} {pos.side} waits for the next 5m bar "
            f"after the target[/]"
        )
    elif result == "loss":
        state.stats.losses += 1
        r_log = float(r) if r is not None else -1.0
        # Don't immediately re-enter the same ticker after a stop-out.
        until = time.time() + TICKER_LOSS_COOLDOWN_S
        state.ticker_cooldown_until[pos.ticker] = until
        # The impulse that just stopped us is not a new trade. Wait for the
        # next 5-minute bar (at most 5 minutes) before any other pair.
        step = 5 * 60
        state.book_pause_until = float((int(time.time()) // step + 1) * step)
        console.print(
            f"[dim]cooldown {pos.ticker} {TICKER_LOSS_COOLDOWN_S / 60:.0f}m "
            f"after loss — book waits for the next 5m bar[/]"
        )
        _log(
            "ticker_cooldown",
            ticker=pos.ticker,
            until=until,
            cooldown_s=TICKER_LOSS_COOLDOWN_S,
            reason="loss",
        )
        streak = state.stats.setup_loss_streak.get(pos.setup, 0) + 1
        state.stats.setup_loss_streak[pos.setup] = streak
        if streak >= SETUP_LOSS_STREAK:
            cool_until = time.time() + SETUP_COOLDOWN_S
            state.setup_cooldown_until[pos.setup] = cool_until
            console.print(
                f"[yellow]setup pause[/] {pos.setup} — {streak} losses today, "
                f"skip {SETUP_COOLDOWN_S / 3600:.1f}h"
            )
            _log(
                "setup_cooldown",
                setup=pos.setup,
                streak=streak,
                until=cool_until,
                cooldown_s=SETUP_COOLDOWN_S,
            )
    elif result == "be":
        state.stats.be += 1
        r_log = 0.0
    else:
        r_log = float(r) if r is not None else 0.0
    state.stats.day_r += float(r_log)
    state.stats.realized += float(pnl)
    kind = "OT" if pos.ot_trade_id else "PAPER"
    color = "green" if pnl >= 0 else "red"
    console.print(
        Panel(
            f"[bold]{kind} CLOSE[/] [{color}]{result.upper()}[/] "
            f"{pos.ticker} {pos.side} {pos.setup}@{pos.tf}\n"
            f"px={float(px):.5f} · pnl=${pnl:+.2f} · R={r_log:+.2f} · "
            f"held={held}s · reason={reason or source}"
            + (f" · id=#{pos.ot_trade_id}" if pos.ot_trade_id else ""),
            border_style=color,
            title="FOCUS → SCAN",
        )
    )
    _log(
        "focus_close",
        ticker=pos.ticker,
        side=pos.side,
        setup=pos.setup,
        tf=pos.tf,
        result=result,
        px=px,
        pnl=pnl,
        r=r_log,
        held_s=held,
        reason=reason,
        source=source,
        trade_id=pos.ot_trade_id,
        trailed_be=pos.trailed_be,
    )
    state.focus = None
    state.placing = False
    state.mode = "SCAN"
    state.paper_done += 1
    _clear_persisted_focus()


def _manage_paper_exit(state: LiveState, ticker: str, price: float) -> None:
    pos = state.focus
    if pos is None or pos.ticker != ticker or pos.ot_trade_id is not None:
        return
    pos.high = max(pos.high, price)
    pos.low = min(pos.low, price)
    pos.price_current = price
    pos.plan = trail_plan(pos.plan, pos.high, pos.low)
    if abs(pos.plan.sl - pos.plan.entry) < 1e-12:
        pos.trailed_be = True
    result = None
    if pos.side == "UP":
        if price <= pos.plan.sl:
            result = "be" if pos.trailed_be else "loss"
        elif price >= pos.plan.tp:
            result = "win"
    else:
        if price >= pos.plan.sl:
            result = "be" if pos.trailed_be else "loss"
        elif price <= pos.plan.tp:
            result = "win"
    if result is None:
        return
    _close_focus(
        state,
        result=result,
        price=price,
        realized=_pnl_dollars(pos, price),
        reason=result,
        source="paper_path",
    )


async def _maybe_trail_ot(
    state: LiveState,
    trader: DemoForexTrader | None,
    price: float,
) -> None:
    """Ratchet the live stop, but only when the move is worth an e:1034.

    The stop is recomputed from the monitored high/low on every tick, yet it is
    only pushed to OT when it improves by MODIFY_MIN_R_STEP and the previous
    modify is MODIFY_MIN_INTERVAL_S old. That keeps the stop responsive to real
    structure without rewriting levels on every wiggle.
    """
    pos = state.focus
    if pos is None or pos.ot_trade_id is None or trader is None:
        return
    if not _update_focus_extremes(pos, price):
        return

    new_plan = trail_plan(pos.plan, pos.high, pos.low)
    gain_r = abs(new_plan.sl - pos.plan.sl) / pos.plan.risk if pos.plan.risk else 0.0
    if gain_r < MODIFY_MIN_R_STEP:
        return
    now = time.time()
    if now - pos.last_modify_at < MODIFY_MIN_INTERVAL_S:
        return

    locked_r = (
        (new_plan.sl - new_plan.entry) / new_plan.risk
        if new_plan.side == "UP"
        else (new_plan.entry - new_plan.sl) / new_plan.risk
    )
    # Refuse absurd trail targets (poisoned extremes before sanitizers).
    if locked_r > TRAIL_MAX_LOCK_R + 0.05 or locked_r < -1.05:
        pos.last_trail_skip = f"absurd lock {locked_r:+.1f}R"
        _log(
            "trail_skip",
            ticker=pos.ticker,
            trade_id=pos.ot_trade_id,
            reason="absurd_lock",
            locked_r=round(locked_r, 3),
            sl_price=new_plan.sl,
            high=pos.high,
            low=pos.low,
        )
        return
    # SL must still be on the protective side of the live price.
    if new_plan.side == "UP" and new_plan.sl >= price:
        pos.last_trail_skip = "SL through price"
        return
    if new_plan.side == "DOWN" and new_plan.sl <= price:
        pos.last_trail_skip = "SL through price"
        return

    at_be = (new_plan.side == "UP" and new_plan.sl >= new_plan.entry) or (
        new_plan.side == "DOWN" and new_plan.sl <= new_plan.entry
    )
    sl_obj, tp_obj = price_levels_to_amount_sl_tp(
        side=pos.side,
        entry=pos.price_open or pos.plan.entry,
        sl=new_plan.sl,
        tp=new_plan.tp,
        amount=pos.amount,
        multiplicator=pos.multiplicator,
    )
    # Cap dollar SL magnitude — original risk × a small multiple, never thousands.
    entry = float(pos.price_open or pos.plan.entry)
    volume = float(pos.amount) * float(pos.multiplicator)
    if entry > 0 and volume > 0 and pos.plan.risk > 0:
        max_sl_abs = (pos.plan.risk * (TRAIL_MAX_LOCK_R + 1.0) / entry) * volume
        max_sl_abs = max(max_sl_abs, abs(float((pos.sl_amount or {}).get("value") or 0)) * 1.5)
        if abs(float(sl_obj["value"])) > max_sl_abs * 1.25:
            pos.last_trail_skip = f"SL $ cap {sl_obj['value']}"
            _log(
                "trail_skip",
                ticker=pos.ticker,
                trade_id=pos.ot_trade_id,
                reason="amount_cap",
                sl_amount=sl_obj,
                max_abs=round(max_sl_abs, 2),
            )
            return
    # Within a hair of entry counts as breakeven. An exact-equality test never
    # fired, because the ATR trail lands a fraction of a pip past entry — so
    # "trailed to BE" kept sending the original full-size stop.
    be_band = max(pos.plan.risk * 0.02, float(pos.plan.entry) * 1e-6)
    if at_be and abs(new_plan.sl - new_plan.entry) <= be_band:
        # Cover the commission so BE is really BE.
        sl_obj = {
            "value": -round(max(0.01, abs(float(pos.commission_open or 0.02))), 2),
            "type": "amount",
        }
    tp_obj = pos.tp_amount or tp_obj
    sl_obj, tp_obj = legalize_amount_stops(sl_obj, tp_obj, float(pos.amount))

    ok, msg = await trader.modify_async(
        pos.ot_trade_id, stop_loss=sl_obj, take_profit=tp_obj
    )
    if ok:
        pos.plan = new_plan
        pos.sl_amount = sl_obj
        pos.last_modify_at = now
        pos.modifies += 1
        pos.trailed_be = pos.trailed_be or at_be
        pos.last_trail_skip = ""
        console.print(
            f"[cyan]FOCUS TRAIL[/] {pos.ticker} #{pos.ot_trade_id} "
            f"SL→{new_plan.sl:.5f} (locks {locked_r:+.2f}R) · {msg}"
        )
        _log(
            "trail",
            ticker=pos.ticker,
            trade_id=pos.ot_trade_id,
            sl_price=new_plan.sl,
            sl_amount=sl_obj,
            locked_r=round(locked_r, 3),
            modifies=pos.modifies,
            high=pos.high,
            low=pos.low,
            message=msg,
        )
    else:
        console.print(f"[yellow]trail modify failed[/] {msg}")


def _amount_stops_to_prices(
    pos: OpenPos, sl_amt: float | None, tp_amt: float | None
) -> tuple[float | None, float | None]:
    """Map OT amount-type SL/TP ($ PnL) back to approximate price levels."""
    entry = float(pos.price_open or pos.plan.entry or 0)
    volume = float(pos.amount) * float(pos.multiplicator)
    if entry <= 0 or volume <= 0:
        return None, None
    sl_px = tp_px = None
    if sl_amt is not None:
        risk_px = abs(float(sl_amt)) * entry / volume
        sl_px = entry - risk_px if pos.side == "UP" else entry + risk_px
    if tp_amt is not None:
        reward_px = abs(float(tp_amt)) * entry / volume
        tp_px = entry + reward_px if pos.side == "UP" else entry - reward_px
    return sl_px, tp_px


def _apply_ot_stop_levels(pos: OpenPos, summary: dict) -> str | None:
    """Apply stop_loss / take_profit from an OT position row. Return note if changed."""
    changed: list[str] = []
    sl_obj = summary.get("stop_loss")
    tp_obj = summary.get("take_profit")
    new_sl_amt = pos.sl_amount
    new_tp_amt = pos.tp_amount

    if sl_obj != "missing":
        if sl_obj is None:
            if pos.sl_amount is not None:
                changed.append("SL cleared")
            new_sl_amt = None
        elif isinstance(sl_obj, dict) and sl_obj.get("value") is not None:
            cand = {
                "value": float(sl_obj["value"]),
                "type": sl_obj.get("type") or "amount",
                "trailing": bool(sl_obj.get("trailing") or False),
                "trailing_step": float(sl_obj.get("trailing_step") or 0),
            }
            old = (pos.sl_amount or {}).get("value")
            if old is None or abs(float(old) - cand["value"]) > 1e-9:
                changed.append(f"SL ${cand['value']:+.2f}")
            new_sl_amt = cand

    if tp_obj != "missing":
        if tp_obj is None:
            if pos.tp_amount is not None:
                changed.append("TP cleared")
            new_tp_amt = None
        elif isinstance(tp_obj, dict) and tp_obj.get("value") is not None:
            cand = {
                "value": float(tp_obj["value"]),
                "type": tp_obj.get("type") or "amount",
                "trailing": bool(tp_obj.get("trailing") or False),
                "trailing_step": float(tp_obj.get("trailing_step") or 0),
            }
            old = (pos.tp_amount or {}).get("value")
            if old is None or abs(float(old) - cand["value"]) > 1e-9:
                changed.append(f"TP ${cand['value']:+.2f}")
            new_tp_amt = cand

    if not changed:
        return None

    pos.sl_amount = new_sl_amt
    pos.tp_amount = new_tp_amt
    sl_v = float(new_sl_amt["value"]) if new_sl_amt and new_sl_amt.get("value") is not None else None
    tp_v = float(new_tp_amt["value"]) if new_tp_amt and new_tp_amt.get("value") is not None else None
    sl_px, tp_px = _amount_stops_to_prices(pos, sl_v, tp_v)
    entry = float(pos.price_open or pos.plan.entry)
    if sl_px is not None and tp_px is not None and entry > 0:
        pos.plan = _plan_from_levels(pos.side, entry, sl_px, tp_px, atr=pos.plan.atr)
        if abs(pos.plan.sl - entry) < 1e-9:
            pos.trailed_be = True
    pos.levels_updated_at = time.time()
    note = " · ".join(changed)
    pos.last_level_note = note
    return note


def _ingest_ot_frames(state: LiveState, raw: str, account_id: int | None) -> None:
    # Flat in-memory but OT still has an open DEMO → adopt before any new hunt.
    if state.focus is None:
        _try_adopt_from_ot_frame(state, raw, account_id)
        return
    # Disk/journal adopt must be confirmed still-open on OT (or dropped).
    if _reconcile_unconfirmed_adopt(state, raw, account_id):
        return
    pos = state.focus
    if pos is None or pos.ot_trade_id is None:
        return
    now = time.time()
    for row in parse_position_rows(raw):
        summary = summarize_position(row)
        if summary.get("id") != pos.ot_trade_id:
            continue
        if account_id and summary.get("account_id") not in (None, account_id):
            continue
        if summary.get("group") and summary["group"] != "demo":
            continue
        # Any live echo of our id proves the seat is real.
        if not pos.ot_confirmed:
            pos.ot_confirmed = True
            pos.adopt_deadline = 0.0
            _persist_focus(pos)
        have_e1 = _have_post_open_e1(
            state, pos, max_age_s=TICK_HOLDS_CANDLE_S, now=now
        )
        if summary.get("price_open") is not None:
            if not pos.price_open:
                pos.price_open = float(summary["price_open"])
        if summary.get("commission_open") is not None:
            pos.commission_open = float(summary["commission_open"])
        entry = float(pos.price_open or pos.plan.entry or 0)
        if summary.get("price_current") is not None:
            px = float(summary["price_current"])
            # Always keep the raw OT mark on the seat. A fill tagged as
            # "tick" used to block this path, so Live OT froze at open.
            if px > 0 and _price_plausible(
                entry or px, px, atr=pos.plan.atr, risk=pos.plan.risk
            ):
                pos.price_current = px
                mark_moved = entry <= 0 or abs(px - entry) >= 1e-8
                if mark_moved:
                    _update_focus_extremes(pos, px)
                if not have_e1 and mark_moved:
                    _apply_live_px(state, pos.ticker, px, source="ot", now=now)
        if summary.get("floating_pnl") is not None:
            pos.floating_pnl = float(summary["floating_pnl"])
            pos.pnl_updated_at = now
            implied = _price_from_floating(pos)
            mark_stuck = (
                pos.price_current is None
                or entry <= 0
                or abs(float(pos.price_current) - entry) < 1e-8
            )
            if implied is not None and mark_stuck:
                _update_focus_extremes(pos, implied, set_current=False)
                if not have_e1:
                    _apply_live_px(state, pos.ticker, implied, source="ot", now=now)
        sl_echo = summary.get("stop_loss")
        status_now = summary.get("status") or ""
        if isinstance(sl_echo, dict):
            if not pos.stops_confirmed:
                _log(
                    "stops_confirmed",
                    ticker=pos.ticker,
                    trade_id=pos.ot_trade_id,
                    sl=sl_echo,
                    tp=summary.get("take_profit"),
                    e=summary.get("_e"),
                )
            pos.stops_confirmed = True
        elif sl_echo is None and status_now not in {"closed"} and not summary.get("closing_reason"):
            # Explicit null on an OPEN row: OT has no stop for us right now.
            pos.stops_confirmed = False
        note = _apply_ot_stop_levels(pos, summary)
        if note:
            ev = summary.get("_e")
            _log(
                "levels_update",
                ticker=pos.ticker,
                trade_id=pos.ot_trade_id,
                note=note,
                e=ev,
                sl=pos.sl_amount,
                tp=pos.tp_amount,
                plan_sl=pos.plan.sl,
                plan_tp=pos.plan.tp,
            )
            _persist_focus(pos)
        status = summary.get("status") or ""
        if status == "closed" or summary.get("closing_reason"):
            # Ignore unrelated / stale closed rows (tests used id=99; OT may echo old rows).
            pair = str(summary.get("pair") or "").upper()
            if pair and pair != pos.ticker.upper():
                continue
            realized = summary.get("realized_pnl")
            reason = summary.get("closing_reason") or status
            result = _echo_result(
                pos,
                float(realized) if realized is not None else None,
                str(reason),
            )
            px = summary.get("price_close") or summary.get("price_current")
            _close_focus(
                state,
                result=result,
                price=float(px) if px is not None else None,
                realized=float(realized) if realized is not None else None,
                reason=str(reason),
                source="ot_ws",
            )
            return


STOPS_RETRY_EVERY_S = 15.0
STOPS_MAX_ATTEMPTS = 12


def _focus_stop_objs(pos: OpenPos) -> tuple[dict, dict]:
    """Amount-type SL/TP for the plan as it stands now (post-trail levels)."""
    sl_obj, tp_obj = legalize_amount_stops(
        *price_levels_to_amount_sl_tp(
            side=pos.side,
            entry=float(pos.price_open or pos.plan.entry),
            sl=pos.plan.sl,
            tp=pos.plan.tp,
            amount=float(pos.amount),
            multiplicator=int(pos.multiplicator),
        ),
        float(pos.amount),
    )
    return sl_obj, tp_obj


async def _ensure_ot_stops(state: LiveState, trader: DemoForexTrader | None) -> bool:
    """Re-send e:1034 until OT echoes the position with a stop_loss.

    XAUUSD #367489300 (2026-10-20) showed "+SL/TP" locally while OT had no
    stop at all for 27 minutes. Confirmation comes only from an OT position
    row carrying a stop_loss object (see _ingest_ot_frames); until then this
    retries on the dedicated modify socket. Returns True if a retry was sent.
    """
    pos = state.focus
    if (
        pos is None
        or pos.ot_trade_id is None
        or trader is None
        or pos.stops_confirmed
        or not pos.ot_confirmed
    ):
        return False
    now = time.time()
    if now - pos.stops_last_try_at < STOPS_RETRY_EVERY_S:
        return False
    if pos.stops_attempts >= STOPS_MAX_ATTEMPTS:
        return False
    pos.stops_last_try_at = now
    pos.stops_attempts += 1
    try:
        sl_obj, tp_obj = _focus_stop_objs(pos)
    except ValueError as exc:
        _log("stops_retry_fail", ticker=pos.ticker, trade_id=pos.ot_trade_id, error=str(exc))
        return False
    ok, msg = await trader.modify_async(pos.ot_trade_id, stop_loss=sl_obj, take_profit=tp_obj)
    if not ok and "incorrect_stop" in msg:
        # Same payload will not start working on attempt 12. Local SL/TP
        # still exits the trade; stop hammering the broker.
        pos.stops_attempts = STOPS_MAX_ATTEMPTS
    console.print(
        f"[bold red]OT STOPS MISSING[/] {pos.ticker} #{pos.ot_trade_id} — "
        f"re-sent SL {sl_obj['value']} / TP {tp_obj['value']} "
        f"(attempt {pos.stops_attempts}/{STOPS_MAX_ATTEMPTS}) · {msg} · "
        f"local SL/TP enforced meanwhile"
    )
    _log(
        "stops_retry",
        ticker=pos.ticker,
        trade_id=pos.ot_trade_id,
        attempt=pos.stops_attempts,
        ok=ok,
        message=msg,
        sl_amount=sl_obj,
        tp_amount=tp_obj,
    )
    return True


async def _maybe_local_stop(
    state: LiveState, trader: DemoForexTrader | None, price: float
) -> bool:
    """Enforce the plan's SL/TP from our own tick stream (e:1033 market close).

    This is the safety net under OT's server-side stop: it fires when OT has
    no stop attached (modify refused / lost) and also keeps the exit at the
    PLAN level when OT's $-floor widened the broker stop beyond it. Returns
    True when a close was sent.
    """
    pos = state.focus
    if pos is None or pos.ot_trade_id is None or trader is None:
        return False
    if pos.local_exit_sent or not pos.ot_confirmed or price <= 0:
        return False
    if not _price_plausible(
        float(pos.price_open or pos.plan.entry), price, atr=pos.plan.atr, risk=pos.plan.risk
    ):
        return False
    up = pos.side == "UP"
    hit_sl = price <= pos.plan.sl if up else price >= pos.plan.sl
    hit_tp = price >= pos.plan.tp if up else price <= pos.plan.tp
    if not (hit_sl or hit_tp):
        return False
    why = "local_sl" if hit_sl else "local_tp"
    r = _r_multiple(pos, price)
    pos.local_exit_sent = True
    if hit_sl:
        console.print(
            f"[bold red]LOCAL STOP[/] {pos.ticker} #{pos.ot_trade_id} "
            f"px={price:.5f} through SL {pos.plan.sl:.5f} — closing via e:1033 "
            f"(OT stops confirmed={pos.stops_confirmed})"
        )
    else:
        console.print(
            f"[bold green]LOCAL TARGET[/] {pos.ticker} #{pos.ot_trade_id} "
            f"px={price:.5f} through TP {pos.plan.tp:.5f} — closing via e:1033"
        )
    _log(
        why,
        ticker=pos.ticker,
        trade_id=pos.ot_trade_id,
        px=price,
        sl=pos.plan.sl,
        tp=pos.plan.tp,
        r=None if r is None else round(r, 3),
        ot_stops_confirmed=pos.stops_confirmed,
    )
    ok, msg = await trader.close_async(pos.ot_trade_id)
    if not ok:
        pos.local_exit_sent = False  # retry on the next tick
        console.print(f"[yellow]{why} close failed[/] {msg}")
        _log(f"{why}_fail", ticker=pos.ticker, trade_id=pos.ot_trade_id, message=msg)
        return False
    # OT echoes the closed row on e:1037/1030 → _close_focus runs there.
    return True


def _time_stop_s_for(tf: str, *, scale: float = 1.0) -> float:
    """Seconds a trade may stay open on this timeframe (lab's time stop)."""
    for spec in TIMEFRAMES:
        if str(spec.get("rule")) == str(tf):
            return float(spec.get("time_stop_min") or 0) * 60.0 * float(scale)
    return 4 * 3600.0 * float(scale)


async def _maybe_news_exit(state: LiveState, trader: DemoForexTrader | None) -> bool:
    """Flatten an open trade into a High-impact release on one of its currencies.

    A 5m stop is sized for ordinary bar noise, not for FOMC or CPI. If the
    trail has already locked breakeven, the broker stop is already protecting
    the entry, so only an unprotected trade is flattened.
    """
    pos = state.focus
    if (
        pos is None
        or not pos.ot_confirmed
        or pos.trailed_be
        or pos.news_sent
        or pos.time_stop_sent
        or pos.flip_sent
        or pos.local_exit_sent
        or pos.stagnation_sent
    ):
        return False
    why = news_block(pos.ticker, time.time())
    if not why:
        return False
    px = float(pos.price_current or state.last_px.get(pos.ticker) or pos.plan.entry)
    r = _exit_r(pos, px, pos.floating_pnl)
    r_s = f"{r:+.2f}R" if r is not None else "R=—"
    pos.news_sent = True
    console.print(
        f"[yellow]NEWS EXIT[/] {pos.ticker} #{pos.ot_trade_id} · {why} · {r_s} — closing"
    )
    _log(
        "news_exit",
        ticker=pos.ticker,
        trade_id=pos.ot_trade_id,
        message=why,
        r=None if r is None else round(r, 3),
        px=px,
    )
    if pos.ot_trade_id is None or trader is None:
        _close_focus(
            state,
            result="news",
            price=px,
            realized=None,
            reason=why,
            source="local",
        )
        return True
    ok, msg = await trader.close_async(pos.ot_trade_id)
    if not ok:
        pos.news_sent = False
        console.print(f"[yellow]news close failed[/] {msg}")
        _log("news_exit_fail", ticker=pos.ticker, trade_id=pos.ot_trade_id, message=msg)
        return False
    return True


async def _maybe_flip_exit(state: LiveState, trader: DemoForexTrader | None) -> bool:
    """Flatten when a later closed bar qualifies this same setup the other way.

    The new direction is not taken here. The hunt has to accept it on its
    own, inside the usual entry window. A flip is not a stop-out, so it
    does not start the ticker cooldown.
    """
    pos = state.focus
    if (
        pos is None
        or not pos.ot_confirmed
        or pos.time_stop_sent
        or pos.flip_sent
        or pos.local_exit_sent
        or pos.stagnation_sent
    ):
        return False
    now = time.time()
    if now - pos.flip_checked_at < 15.0:
        return False
    df = state.hist.get(pos.ticker)
    if df is None or len(df) < 80:
        return False
    pos.flip_checked_at = now
    from forex.memory import combo_is_live_allowed, session_for_epoch
    from forex.setups import score_setup

    cand = score_setup(pos.ticker, df, setup_id=pos.setup, tf_rule=pos.tf, now=now)
    if cand is None or not flip_due(
        pos.side,
        cand.side,
        cand.qualifies,
        cand.signal_bar,
        cand.signal_age_s,
        pos.opened_at,
        now,
    ):
        return False
    if not combo_is_live_allowed(
        pos.setup,
        pos.tf,
        asset_class_for(pos.ticker),
        session=session_for_epoch(now),
        # A closed gate stops entries; a trade that is already open still
        # leaves when its own setup turns the other way.
        ignore_gate_check=True,
    ):
        return False
    px = float(pos.price_current or state.last_px.get(pos.ticker) or pos.plan.entry)
    r = _exit_r(pos, px, pos.floating_pnl)
    r_s = f"{r:+.2f}R" if r is not None else "R=—"
    pos.flip_sent = True
    console.print(
        f"[yellow]FLIP[/] {pos.ticker} #{pos.ot_trade_id} {pos.setup} "
        f"closed bar is {cand.side} — idea is over · {r_s} — closing"
    )
    _log(
        "flip_exit",
        ticker=pos.ticker,
        trade_id=pos.ot_trade_id,
        setup=pos.setup,
        from_side=pos.side,
        to_side=cand.side,
        r=None if r is None else round(r, 3),
        px=px,
    )
    if pos.ot_trade_id is None or trader is None:
        _close_focus(
            state,
            result="flip",
            price=px,
            realized=None,
            reason="invalidated",
            source="local",
        )
        return True
    ok, msg = await trader.close_async(pos.ot_trade_id)
    if not ok:
        pos.flip_sent = False
        console.print(f"[yellow]flip close failed[/] {msg}")
        _log("flip_fail", ticker=pos.ticker, trade_id=pos.ot_trade_id, message=msg)
        return False
    return True


async def _maybe_time_stop(state: LiveState, trader: DemoForexTrader | None) -> bool:
    """Close a trade that has outlived its lab time stop. True if a close was sent.

    The lab only ever measured these setups with a time stop, so a trade that
    has not resolved by then is outside the tested edge and is just tying up
    the single seat.
    """
    pos = state.focus
    if pos is None or pos.time_stop_s <= 0 or pos.time_stop_sent:
        return False
    if not pos.ot_confirmed:
        return False
    # Open-market time only. The lab's clock is a count of 1m bars.
    held = _open_held_s(pos)
    if held < pos.time_stop_s:
        return False

    px = float(pos.price_current or state.last_px.get(pos.ticker) or pos.plan.entry)
    r = _r_multiple(pos, px)
    r_s = f"{r:+.2f}R" if r is not None else "R=—"
    pos.time_stop_sent = True
    console.print(
        f"[yellow]TIME STOP[/] {pos.ticker} #{pos.ot_trade_id} held "
        f"{held / 3600:.1f}h ≥ {pos.time_stop_s / 3600:.1f}h · {r_s} — closing"
    )
    _log(
        "time_stop",
        ticker=pos.ticker,
        trade_id=pos.ot_trade_id,
        held_s=int(held),
        limit_s=int(pos.time_stop_s),
        r=None if r is None else round(r, 3),
        px=px,
    )
    if pos.ot_trade_id is None or trader is None:
        _close_focus(
            state,
            result="time",
            price=px,
            realized=None,
            reason="time_stop",
            source="local",
        )
        return True
    ok, msg = await trader.close_async(pos.ot_trade_id)
    if not ok:
        # Let the next pass retry rather than stranding the seat.
        pos.time_stop_sent = False
        console.print(f"[yellow]time stop close failed[/] {msg}")
        _log("time_stop_fail", ticker=pos.ticker, trade_id=pos.ot_trade_id, message=msg)
        return False
    # OT will echo the closed row on e:1037/1030 and _close_focus runs there.
    return True


async def _maybe_stagnation_exit(
    state: LiveState, trader: DemoForexTrader | None
) -> bool:
    """Flatten a trade that never moved our way — frees the single seat.

    Live losers often print MFE ≈ 0.0–0.1R then eventually hit the full stop
    (GBPNZD #363004050 MFE 0.04R; USDCAD #363010187 sat 3h at MFE 0.11R).
    Waiting for SL / time-stop on a dead trade is just burning clock.
    """
    pos = state.focus
    if pos is None or pos.stagnation_sent or pos.time_stop_sent:
        return False
    if not pos.ot_confirmed or pos.trailed_be:
        return False
    held = _open_held_s(pos)
    if held < STAGNATION_AFTER_S:
        return False
    mfe, mae = _mfe_mae_r(pos)
    if mfe >= STAGNATION_MAX_MFE_R:
        return False

    px = float(pos.price_current or state.last_px.get(pos.ticker) or pos.plan.entry)
    r = _r_multiple(pos, px)
    r_s = f"{r:+.2f}R" if r is not None else "R=—"
    pos.stagnation_sent = True
    console.print(
        f"[yellow]STAGNATION[/] {pos.ticker} #{pos.ot_trade_id} held "
        f"{held / 60:.0f}m · MFE {mfe:+.2f}R < {STAGNATION_MAX_MFE_R:.2f}R "
        f"(MAE {mae:+.2f}R) · {r_s} — closing"
    )
    _log(
        "stagnation_exit",
        ticker=pos.ticker,
        trade_id=pos.ot_trade_id,
        held_s=int(held),
        mfe_r=round(mfe, 3),
        mae_r=round(mae, 3),
        r=None if r is None else round(r, 3),
        px=px,
    )
    if pos.ot_trade_id is None or trader is None:
        _close_focus(
            state,
            result="stag",
            price=px,
            realized=None,
            reason="stagnation",
            source="local",
        )
        return True
    ok, msg = await trader.close_async(pos.ot_trade_id)
    if not ok:
        pos.stagnation_sent = False
        console.print(f"[yellow]stagnation close failed[/] {msg}")
        _log(
            "stagnation_fail",
            ticker=pos.ticker,
            trade_id=pos.ot_trade_id,
            message=msg,
        )
        return False
    return True


async def _maybe_close_flat(state: LiveState, trader: DemoForexTrader | None) -> bool:
    """Flatten an open trade just before its market stops trading.

    The lab ends a path at the last bar before the tape stops. A trade left
    on over a close cannot be trailed, time-stopped or flattened, and it
    reopens wherever the market gaps to.
    """
    pos = state.focus
    if (
        pos is None
        or not pos.ot_confirmed
        or pos.close_flat_sent
        or pos.time_stop_sent
        or pos.flip_sent
        or pos.local_exit_sent
        or pos.stagnation_sent
        or pos.news_sent
    ):
        return False
    now = time.time()
    left = seconds_to_close(_window_for(state, pos.ticker), now)
    if left is None or left <= 0 or left > float(FLATTEN_BEFORE_CLOSE_S):
        return False
    # A refused close is retried, a few seconds apart, until the market shuts.
    if now - state.defer_log_at.get("close_flat_try", 0.0) < 10.0:
        return False
    state.defer_log_at["close_flat_try"] = now
    px = float(pos.price_current or state.last_px.get(pos.ticker) or pos.plan.entry)
    r = _exit_r(pos, px, pos.floating_pnl)
    r_s = f"{r:+.2f}R" if r is not None else "R=—"
    pos.close_flat_sent = True
    console.print(
        f"[yellow]MARKET CLOSE[/] {pos.ticker} #{pos.ot_trade_id} stops trading in "
        f"{left:.0f}s · {r_s} — closing"
    )
    _log(
        "market_close_exit",
        ticker=pos.ticker,
        trade_id=pos.ot_trade_id,
        left_s=int(left),
        held_s=int(_open_held_s(pos, now)),
        r=None if r is None else round(r, 3),
        px=px,
    )
    if pos.ot_trade_id is None or trader is None:
        _close_focus(
            state,
            result="close",
            price=px,
            realized=None,
            reason="market_close",
            source="local",
        )
        return True
    ok, msg = await trader.close_async(pos.ot_trade_id)
    if not ok:
        pos.close_flat_sent = False
        console.print(f"[yellow]market-close flatten failed[/] {msg}")
        _log("market_close_fail", ticker=pos.ticker, trade_id=pos.ot_trade_id, message=msg)
        return False
    return True


def _expire_unconfirmed_adopt(state: LiveState) -> None:
    """Drop disk adopts that never got an OT open echo (no position frames at all)."""
    pos = state.focus
    if pos is None or pos.ot_confirmed or not pos.adopt_deadline:
        return
    if time.time() < pos.adopt_deadline:
        return
    _hold_or_drop_adopt(state, reason="adopt_confirm_timeout")


def _plan_from_levels(
    side: str, entry: float, sl: float, tp: float, *, atr: float | None = None
) -> TradePlan:
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    atr_v = float(atr) if atr is not None and atr > 0 else risk
    return TradePlan(
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        risk=risk,
        reward=reward,
        rr=(reward / risk) if risk > 0 else 0.0,
        atr=atr_v,
    )


def _rebase_levels(
    side: str, entry: float, sl: float, tp: float, live_px: float
) -> tuple[float, float, float]:
    """Move SL/TP with the same distances onto the live price."""
    risk = abs(entry - sl)
    reward = abs(tp - entry)
    if side == "UP":
        return live_px, live_px - risk, live_px + reward
    return live_px, live_px + risk, live_px - reward


def _sl_still_valid(side: str, price: float, sl: float) -> bool:
    if side == "UP":
        return price > sl
    return price < sl


def _set_focus(
    state: LiveState,
    *,
    ticker: str,
    side: str,
    setup: str,
    tf: str,
    plan: TradePlan,
    amount: float,
    key: tuple[str, str, str, str, int],
    ot_trade_id: int | None,
    price_open: float,
    commission_open: float,
    sl_amt: dict | None,
    tp_amt: dict | None,
    multiplicator: int = DEFAULT_MULTIPLICATOR,
    quality: float = 0.0,
    conf_score: float = 0.0,
    time_stop_s: float = 0.0,
    stops_confirmed: bool = False,
) -> None:
    state.focus = OpenPos(
        ticker=ticker,
        side=side,
        setup=setup,
        tf=tf,
        plan=plan,
        amount=amount,
        opened_at=time.time(),
        high=price_open,
        low=price_open,
        key=key,
        ot_trade_id=ot_trade_id,
        multiplicator=int(multiplicator),
        quality=float(quality or 0.0),
        conf_score=float(conf_score or 0.0),
        price_open=price_open,
        price_current=price_open,
        commission_open=commission_open,
        sl_amount=sl_amt,
        tp_amount=tp_amt,
        time_stop_s=float(time_stop_s or 0.0) or _time_stop_s_for(tf),
        stops_confirmed=bool(stops_confirmed),
        stops_last_try_at=time.time(),
    )
    state.mode = "FOCUS"
    _demote_preopen_tick(state, ticker, state.focus.opened_at)
    # OT fill is the truth. A stale 1m/5s last_px must not trail off 66.811
    # when the book opened at 66.376.
    fill = float(price_open)
    t = spot_ticker(ticker)
    prev = state.last_px.get(t)
    if fill > 0 and (prev is None or abs(float(prev) - fill) / fill > 5e-4):
        state.last_px[t] = fill
        state.last_px_src[t] = "ot"
        state.last_tick_ts.pop(t, None)
        e1 = state.last_e1_ts.get(t)
        if e1 is not None and e1 < float(state.focus.opened_at) - 0.05:
            state.last_e1_ts.pop(t, None)
    _roll_trade_day(state.stats)
    state.stats.opens += 1
    state.placing = False
    if state.watch is not None:
        state.watch = None
    if ot_trade_id is not None and state.focus is not None:
        _persist_focus(state.focus)


async def _try_open_ranked(
    state: LiveState,
    items: list[dict[str, Any]],
    prefs: DemoPrefs,
    trader: DemoForexTrader | None,
    ws: object | None,
    *,
    label: str,
) -> bool:
    """Attempt place on ranked qualifying items. Returns True if FOCUS taken."""
    ready = [it for it in items if it.get("qualifies") and it.get("side") in {"UP", "DOWN"}]
    if not ready:
        return False
    ranked = sorted(
        ready,
        key=lambda it: (
            0 if _has_live_px(state, str(it["ticker"])) else 1,
            # Live book: macd/ema on FX is bleeding (2W/8L). Prefer metals /
            # crypto / stocks when several setups qualify at once.
            {
                "metal": 0,
                "crypto": 1,
                "composite": 2,
                "stock": 3,
                "commodity": 4,
                "etf": 5,
                "fx": 6,
                "index": 7,
            }.get(str(it.get("asset_class") or ""), 8),
            -float(it.get("quality") or 0),
            str(it["ticker"]),
        ),
    )
    console.print(
        f"[bold]{label}[/] qualifying {len(ranked)} · "
        f"scanned seats/book ready to place"
    )
    for item in ranked:
        mark = " +EV" if item.get("lab_plus_ev") else ""
        live = _has_live_px(state, str(item["ticker"]))
        age = _px_age_s(state, str(item["ticker"]))
        age_tag = (
            f"live {age:.0f}s"
            if live and age is not None
            else ("cache" if age is None else f"stale {age:.0f}s")
        )
        console.print(
            f"  [cyan]{item['ticker']:8}[/] "
            f"{item.get('asset_class', ''):8} {item['tf']:6} "
            f"{item['setup']:16} {item['side']:4} "
            f"q={float(item.get('quality') or 0):.2f} "
            f"{item['reason']}{mark} · {age_tag}"
        )
        if await _maybe_open(state, item, prefs, trader, ws):
            console.print("[dim]FOCUS locked — will not open a second trade[/]")
            return True
        if not _can_open(state)[0]:
            break
    return False


def _print_seat_board(seats: list[dict[str, Any]], *, title: str = "Seats") -> None:
    if not seats:
        return
    console.print(f"[dim]{title} (near-ready / closest)[/]")
    for item in seats[:HUNT_SEAT_N]:
        miss = ",".join(item.get("missing") or []) or "none"
        console.print(
            f"  [yellow]{item['ticker']:8}[/] "
            f"{item.get('setup', ''):16} {item.get('side') or '?':4} "
            f"q={float(item.get('quality') or 0):.2f} "
            f"adx={item.get('adx', 0)} miss={miss}"
        )


async def _maybe_open(
    state: LiveState,
    item: dict[str, Any],
    prefs: DemoPrefs,
    trader: DemoForexTrader | None,
    ws: object | None = None,
) -> bool:
    """Try one DEMO/paper open. Returns True if FOCUS was taken (stop hunting)."""
    if not prefs.enabled:
        return False
    ok_gate, why = _can_open(state)
    if not ok_gate:
        return state.focus is not None or state.placing
    _roll_trade_day(state.stats)
    if state.stats.day_r <= -float(DAILY_LOSS_HALT_R):
        now = time.time()
        if now - state.defer_log_at.get("daily_loss", 0.0) >= 60.0:
            msg = (
                f"daily loss {state.stats.day_r:+.2f}R ≤ -{DAILY_LOSS_HALT_R:.1f}R "
                f"(UTC {state.stats.opens_day}) — no new opens until next UTC day"
            )
            console.print(f"[yellow]halt[/] {msg}")
            state.defer_log_at["daily_loss"] = now
            _log(
                "daily_loss_halt",
                day_r=round(state.stats.day_r, 3),
                limit_r=DAILY_LOSS_HALT_R,
                day=state.stats.opens_day,
            )
        return False
    cap = _daily_trade_cap(prefs)
    if state.stats.opens >= cap:
        now = time.time()
        if now - state.defer_log_at.get("daily_cap", 0.0) >= 60.0:
            msg = (
                f"daily trade cap reached ({state.stats.opens}/{cap} UTC "
                f"{state.stats.opens_day}) — hunting continues, no new opens "
                f"until next UTC day"
            )
            console.print(f"[yellow]cap[/] {msg}")
            state.defer_log_at["daily_cap"] = now
            _log(
                "place_cap",
                opens=state.stats.opens,
                cap=cap,
                day=state.stats.opens_day,
                message=msg,
            )
        return False
    ticker = str(item["ticker"])
    cool_until = state.ticker_cooldown_until.get(ticker, 0.0)
    if cool_until > time.time():
        now = time.time()
        if now - state.defer_log_at.get(f"cool:{ticker}", 0.0) >= 60.0:
            left = cool_until - now
            console.print(
                f"[yellow]cooldown {ticker}[/] "
                f"{left / 60:.0f}m left after recent loss"
            )
            state.defer_log_at[f"cool:{ticker}"] = now
            _log(
                "place_cooldown",
                ticker=ticker,
                left_s=int(left),
                side=item.get("side"),
            )
        return False
    side_key = f"{ticker}:{item.get('side') or ''}"
    side_until = state.same_side_until.get(side_key, 0.0)
    if side_until > time.time():
        now = time.time()
        if now - state.defer_log_at.get(f"sameside:{side_key}", 0.0) >= 60.0:
            console.print(
                f"[yellow]skip {ticker} {item.get('side')}[/] "
                f"next 5m bar has not closed since the target"
            )
            state.defer_log_at[f"sameside:{side_key}"] = now
            _log(
                "place_same_side",
                ticker=ticker,
                side=item.get("side"),
                until=side_until,
            )
        return False
    setup = str(item.get("setup") or "")
    setup_until = state.setup_cooldown_until.get(setup, 0.0)
    if setup and setup_until > time.time():
        now = time.time()
        if now - state.defer_log_at.get(f"setup:{setup}", 0.0) >= 60.0:
            left = setup_until - now
            console.print(
                f"[yellow]setup pause[/] {setup} — "
                f"{left / 60:.0f}m left after loss streak"
            )
            state.defer_log_at[f"setup:{setup}"] = now
            _log(
                "place_setup_cooldown",
                setup=setup,
                left_s=int(left),
                ticker=ticker,
            )
        return False
    if state.book_pause_until > time.time():
        now = time.time()
        if now - state.defer_log_at.get("book_pause", 0.0) >= 60.0:
            left = state.book_pause_until - now
            console.print(
                f"[yellow]skip {ticker}[/] "
                f"next 5m bar in {left:.0f}s after the stop"
            )
            state.defer_log_at["book_pause"] = now
            _log(
                "place_book_pause",
                ticker=ticker,
                side=item.get("side"),
                left_s=int(left),
            )
        return False
    blocked = news_block(ticker, time.time())
    if blocked:
        now = time.time()
        if now - state.defer_log_at.get(f"news:{ticker}", 0.0) >= 60.0:
            console.print(f"[yellow]skip {ticker}[/] {blocked} — release, not a pattern")
            state.defer_log_at[f"news:{ticker}"] = now
            _log("skip_news", ticker=ticker, message=blocked, side=item.get("side"))
        return False
    if ticker in _unavailable_skip(state):
        return False
    # A trade bought minutes before its market stops cannot be managed: NQ
    # #372374858 filled at 14:00:32 and the market locked by 14:05.
    now_w = time.time()
    left = seconds_to_close(_window_for(state, ticker), now_w)
    if left is not None and left < float(ENTRY_MIN_OPEN_LEFT_MIN) * 60.0:
        if now_w - state.defer_log_at.get(f"closing:{ticker}", 0.0) >= 60.0:
            msg = (
                f"market stops trading in {left / 60:.0f}m "
                f"(need {ENTRY_MIN_OPEN_LEFT_MIN}m)"
            )
            console.print(f"[yellow]skip {ticker}[/] {msg}")
            state.defer_log_at[f"closing:{ticker}"] = now_w
            _log("skip_closing", ticker=ticker, left_s=int(left), side=item.get("side"))
        return False
    # Indicators read across a hole in the tape (a market that just opened,
    # or bars we never had) are not the pattern the lab measured.
    tape = state.hist.get(ticker)
    if ENTRY_MIN_SINCE_OPEN_MIN > 0 and tape is not None and len(tape) > 0:
        tf_min = next(
            (int(s["minutes"]) for s in TIMEFRAMES if str(s["rule"]) == str(item.get("tf"))),
            5,
        )
        behind = tape_open_minutes(tape) - tf_min
        if behind < int(ENTRY_MIN_SINCE_OPEN_MIN):
            if now_w - state.defer_log_at.get(f"opened:{ticker}", 0.0) >= 60.0:
                msg = (
                    f"only {max(0, behind)}m of unbroken tape behind the signal "
                    f"(need {ENTRY_MIN_SINCE_OPEN_MIN}m)"
                )
                console.print(f"[yellow]skip {ticker}[/] {msg}")
                state.defer_log_at[f"opened:{ticker}"] = now_w
                _log(
                    "skip_just_opened",
                    ticker=ticker,
                    tape_min=int(behind),
                    side=item.get("side"),
                )
            return False
    minute = int(time.time() // 60)
    key = (ticker, str(item["setup"]), str(item["tf"]), str(item["side"]), minute)
    if key in state.seen:
        return False
    # A frozen 1m tape used to make a 20-minute-old break look 60s fresh,
    # then the order was replanned onto the crashed live price (TSLA
    # #369819917, signal bar ~14:40, fill 14:59 at 347 after −10%).
    close_at = item.get("signal_close_epoch")
    try:
        close_at_f = float(close_at) if close_at is not None else None
    except (TypeError, ValueError):
        close_at_f = None
    if close_at_f is not None and close_at_f == close_at_f:
        sig_age = time.time() - close_at_f
        if sig_age > float(SIGNAL_ENTRY_WINDOW_S):
            msg = (
                f"signal closed {sig_age:.0f}s ago "
                f"(window {SIGNAL_ENTRY_WINDOW_S:.0f}s) — the move is gone"
            )
            console.print(f"[yellow]skip {ticker}[/] {msg}")
            _log(
                "skip_stale",
                ticker=ticker,
                side=item.get("side"),
                setup=item.get("setup"),
                signal_age_s=round(sig_age, 1),
                message=msg,
            )
            state.seen.add(key)
            return False

    # Olymp Trade's own candles decide. The signal was read off bars built
    # from 5s closes; bring in the official ones and read it again.
    if (
        ws is not None
        and close_at_f is not None
        and close_at_f == close_at_f
        and not _official_covers(state, ticker, close_at_f)
    ):
        landed = await _confirm_official(state, ws, ticker, close_at_f)
        now_c = time.time()
        if not landed:
            if now_c - state.defer_log_at.get(f"official:{ticker}", 0.0) >= 30.0:
                msg = "official 1m candles for the signal bar have not arrived"
                console.print(f"[yellow]defer {ticker}[/] {msg}")
                state.defer_log_at[f"official:{ticker}"] = now_c
                _log("place_defer_official", ticker=ticker, side=item.get("side"), message=msg)
            return False
        fresh = rescore_tickers(state.hist, [ticker], skip=set(), now=now_c)
        mine = next((it for it in fresh if str(it.get("ticker")) == ticker), None)
        if not (mine and mine.get("qualifies") and _same_signal(item, mine)):
            miss = list((mine or {}).get("missing") or [])
            msg = (
                "the signal is not on Olymp Trade's own candles"
                + (f" (missing {','.join(miss)})" if miss else "")
            )
            console.print(f"[yellow]skip {ticker}[/] {msg}")
            _log(
                "skip_unconfirmed",
                ticker=ticker,
                side=item.get("side"),
                setup=item.get("setup"),
                signal_close_epoch=close_at_f,
                missing=miss,
                message=msg,
            )
            state.seen.add(key)
            return False
        item = mine

    # Decisions need a live WS price — wake stock candle feed if quiet.
    px_src = "tick"
    if not _has_live_px(state, ticker):
        if ws is not None:
            console.print(f"[dim]waking {ticker} feed for live price…[/]")
            px, src = await _wake_pair_price(state, ws, ticker)
            if px is not None:
                console.print(f"[dim]{ticker} live px={px:.5f} ({src})[/]")
        if not _has_live_px(state, ticker):
            # OT streams e:1 for only ~2 SELECTed pairs per socket. A 5s
            # candle close ≤ PLACE_CANDLE_PX_MAX_AGE_S old tracks the tick
            # within ~0.2 bps (probed 2026-10-20) — good enough to place on
            # rather than deferring a closed-bar signal into staleness.
            c_age = _scan_age_s(state, ticker)
            c_src = state.scan_px_src.get(spot_ticker(ticker))
            if (
                c_age is not None
                and c_age <= PLACE_CANDLE_PX_MAX_AGE_S
                and c_src == "candle5"
                and state.scan_px.get(spot_ticker(ticker))
            ):
                px_src = f"candle5 {c_age:.0f}s"
            else:
                age = _px_age_s(state, ticker)
                age_s = f"{age:.0f}s" if age is not None else "never"
                msg = (
                    f"no fresh {ticker} tick (age={age_s}) and no 5s candle "
                    f"≤{PLACE_CANDLE_PX_MAX_AGE_S:.0f}s — wait for live price before place"
                )
                now = time.time()
                if now - state.defer_log_at.get(ticker, 0.0) >= 30.0:
                    console.print(f"[yellow]defer {ticker}[/] {msg}")
                    state.defer_log_at[ticker] = now
                    _log("place_defer", ticker=ticker, message=msg, side=item.get("side"))
                return False

    side = str(item["side"])
    entry = float(item.get("entry") or state.last_px.get(ticker) or 0)
    sl = float(item.get("sl") or 0)
    tp = float(item.get("tp") or 0)
    if px_src == "tick":
        live_px = float(state.last_px[ticker])
    else:
        live_px = float(state.scan_px[spot_ticker(ticker)])
        _log("place_px_candle", ticker=ticker, px=live_px, src=px_src, side=side)

    # Confidence first — it sizes the stop/target geometry AND the leverage.
    quality = float(item.get("quality") or 0.0)
    lab_ev = item.get("lab_expectancy_r")
    try:
        lab_ev_f = float(lab_ev) if lab_ev is not None else None
    except (TypeError, ValueError):
        lab_ev_f = None
    adx_v = float(item.get("adx") or 0.0)
    conf = confidence_score(quality=quality, lab_ev=lab_ev_f, adx=adx_v)
    # One geometry: the stop, target and clock the lab walks. Confidence
    # still sizes the dollars and the leverage; it no longer picks a
    # different stop than the one that was tested.
    profile = BASE_PROFILE

    # Re-plan SL/TP on the live price: same ATR and swings as the signal bar,
    # entry at the first price after its close (the lab's next 1m open).
    atr_v = float(item.get("atr") or 0)
    replanned = None
    if atr_v > 0 and live_px > 0:
        replanned = plan_trade(
            side,
            live_px,
            atr_v,
            float(item.get("swing_hi") or float("nan")),
            float(item.get("swing_lo") or float("nan")),
            profile=profile,
        )
    if replanned is not None:
        entry, sl, tp = replanned.entry, replanned.sl, replanned.tp
    elif entry > 0 and sl > 0 and tp > 0:
        entry, sl, tp = _rebase_levels(side, entry, sl, tp, live_px)
    if entry <= 0 or sl <= 0 or tp <= 0:
        return False
    if not _sl_still_valid(side, live_px, sl):
        console.print(
            f"[yellow]skip {ticker}[/] live px={live_px:.5f} already through SL={sl:.5f}"
        )
        _log("skip_through_sl", ticker=ticker, px=live_px, sl=sl, side=side)
        state.seen.add(key)
        return False
    risk = abs(entry - sl)
    if risk <= 0:
        return False

    # Price the stop with the commission Olymp Trade publishes right now.
    if ws is not None and not await _commission_ready(state, ticker):
        now = time.time()
        if now - state.defer_log_at.get(f"comm:{ticker}", 0.0) >= 60.0:
            state.defer_log_at[f"comm:{ticker}"] = now
            console.print(
                f"[yellow]wait {ticker}[/] commission rate is over "
                f"{COMMISSION_STALE_S / 60:.0f}m old and could not be read"
            )
            _log("place_defer_commission", ticker=ticker, age_s=commission_age_s(ticker))
        return False

    # A stop too tight to absorb the commission, or inside the noise, is not
    # a pattern — the next bar runs over it.
    c_r = cost_r(asset_class_for(ticker), entry, risk, pair=ticker)
    comm_bps = commission_bps(ticker)
    width_bps = stop_width_bps(entry, sl)
    if c_r > MAX_COST_R or width_bps < MIN_STOP_BPS:
        if width_bps < MIN_STOP_BPS:
            msg = (
                f"stop {width_bps:.1f}bp < {MIN_STOP_BPS:.0f}bp — "
                f"inside the noise, not a pattern"
            )
        else:
            msg = (
                f"cost {c_r:.2f}R of risk (> {MAX_COST_R:.2f}R cap) — "
                f"stop too tight vs spread"
            )
        now = time.time()
        if now - state.defer_log_at.get(f"cost:{ticker}", 0.0) >= 60.0:
            console.print(f"[yellow]skip {ticker}[/] {msg}")
            state.defer_log_at[f"cost:{ticker}"] = now
            _log("skip_cost", ticker=ticker, cost_r=round(c_r, 4), message=msg)
        state.seen.add(key)
        return False

    # Claim the single seat BEFORE any await so a second candidate cannot place.
    state.seen.add(key)
    state.placing = True
    state.mode = "FOCUS"

    atr_v = atr_v or risk

    plan = TradePlan(
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        risk=risk,
        reward=abs(tp - entry),
        rr=abs(tp - entry) / risk,
        atr=atr_v,
    )
    # The cap is the bankroll. 1R is 5–10% of it (size = dollars at risk ÷
    # stop distance). Lab edge only moves that percent.
    # Margin is whatever the stop needs, and Olymp Trade's 6% floor may
    # raise leverage without raising the dollars at risk.
    mult_conf = multiplicator_for_confidence(
        ticker, quality=quality, lab_ev=lab_ev_f, adx=adx_v
    )
    cap = float(prefs.amount)
    risk_usd = risk_budget_usd(cap, quality=quality, lab_ev=lab_ev_f)
    mult, stake, stop_usd = size_for_fixed_risk(
        ticker,
        entry=entry,
        risk_px=risk,
        reward_px=float(plan.reward),
        cap=cap,
        risk_usd=risk_usd,
        prefer=mult_conf,
    )
    console.print(
        f"[dim]{ticker} risk ${stop_usd:.2f} "
        f"({stop_usd / max(cap, 1e-9) * 100:.1f}% of ${cap:.0f} cap) · "
        f"margin ${stake:.2f} ×{mult} · lab EV {float(lab_ev_f or 0):+.2f}R[/]"
    )
    sl_amt, tp_amt = price_levels_to_amount_sl_tp(
        side=side,
        entry=entry,
        sl=sl,
        tp=tp,
        amount=stake,
        multiplicator=mult,
    )
    sl_amt, tp_amt = legalize_amount_stops(sl_amt, tp_amt, stake)
    ot_trade_id: int | None = None
    price_open = entry
    commission_open = 0.02
    try:
        if trader is not None:
            order = ForexOrder(
                pair=ticker,
                side=side,
                amount=stake,
                sl=sl,
                tp=tp,
                entry=entry,
                multiplicator=mult,
            )
            if ws is not None:
                ok, msg = await _place_on_live_ws(state, trader, ws, order)
            else:
                ok, msg = await trader.place_async(order)
            if ok:
                ot_trade_id = trader.last_trade_id
                if trader.last_place:
                    if trader.last_place.get("price_open"):
                        price_open = float(trader.last_place["price_open"])
                    if trader.last_place.get("commission_open") is not None:
                        commission_open = float(trader.last_place["commission_open"])
                    if trader.last_place.get("multiplicator") is not None:
                        try:
                            mult = int(trader.last_place["multiplicator"])
                        except (TypeError, ValueError):
                            pass
                # Rebase SL/TP onto OT fill (cache entry can be stale vs real open).
                planned_entry = entry
                slip_bps = (
                    (price_open - planned_entry) / planned_entry * 10_000.0
                    if side == "UP"
                    else (planned_entry - price_open) / planned_entry * 10_000.0
                ) if planned_entry > 0 else 0.0
                risk = abs(entry - sl)
                reward = abs(tp - entry)
                entry = price_open
                if side == "UP":
                    sl, tp = entry - risk, entry + reward
                else:
                    sl, tp = entry + risk, entry - reward
                plan = _plan_from_levels(side, entry, sl, tp, atr=atr_v)
                sl_amt, tp_amt = legalize_amount_stops(
                    *price_levels_to_amount_sl_tp(
                        side=side,
                        entry=entry,
                        sl=sl,
                        tp=tp,
                        amount=stake,
                        multiplicator=mult,
                    ),
                    stake,
                )
                _set_focus(
                    state,
                    ticker=ticker,
                    side=side,
                    setup=str(item["setup"]),
                    tf=str(item["tf"]),
                    plan=plan,
                    amount=stake,
                    key=key,
                    ot_trade_id=ot_trade_id,
                    price_open=price_open,
                    commission_open=commission_open,
                    sl_amt=sl_amt,
                    tp_amt=tp_amt,
                    multiplicator=mult,
                    quality=quality,
                    conf_score=conf,
                    time_stop_s=_time_stop_s_for(
                        str(item["tf"]), scale=profile.time_stop_scale
                    ),
                    stops_confirmed=bool(
                        getattr(trader, "last_stops_confirmed", False)
                    ),
                )
                sl_usd = abs(float(sl_amt["value"]))
                tp_usd = abs(float(tp_amt["value"]))
                console.print(
                    Panel(
                        f"[bold green]OT DEMO OPEN[/] {ticker} {side} "
                        f"{item['setup']}@{item['tf']}\n"
                        f"entry={price_open:.5f} SL={sl:.5f} TP={tp:.5f} · "
                        f"amt={stake:.2f} ×{mult} (conf={conf:.2f} q={quality:.2f})\n"
                        f"risk ${sl_usd:.2f} ({sl_usd / max(stake, 1e-9) * 100:.0f}% stake) · "
                        f"target ${tp_usd:.2f} ({tp_usd / max(stake, 1e-9) * 100:.0f}%) · "
                        f"{profile.name} profile {plan.risk / atr_v:.1f}×ATR @ {plan.rr:.1f}R\n"
                        f"{msg}\n"
                        f"[dim]FOCUS on — hunting paused · one trade only[/]",
                        border_style="green",
                        title="SCAN → FOCUS",
                    )
                )
                _log(
                    "place_ok",
                    ticker=ticker,
                    side=side,
                    setup=item["setup"],
                    tf=item["tf"],
                    entry=price_open,
                    planned_entry=planned_entry,
                    slip_bps=round(slip_bps, 2),
                    sl=sl,
                    tp=tp,
                    atr=atr_v,
                    amount=stake,
                    stake_cap=cap,
                    multiplicator=mult,
                    multiplicator_conf=mult_conf,
                    quality=quality,
                    conf_score=round(conf, 3),
                    lab_ev=lab_ev_f,
                    profile=profile.name,
                    atr_mult=round(plan.risk / atr_v, 2) if atr_v > 0 else None,
                    rr=round(plan.rr, 2),
                    sl_usd=round(sl_usd, 2),
                    tp_usd=round(tp_usd, 2),
                    risk_pct_stake=round(sl_usd / stake * 100, 1),
                    trade_id=ot_trade_id,
                    message=msg,
                    ot_place=True,
                    # What the decision was made on, so the replay can check
                    # that the lab takes the same bar on the official tape.
                    signal_close_epoch=close_at_f,
                    signal=_signal_snapshot(state, ticker, str(item["tf"]), close_at_f),
                    commission_bps=comm_bps,
                    cost_r=round(c_r, 4),
                    # Dollars Olymp Trade charged on the fill, to check the
                    # published rate against what the account pays.
                    commission_usd=commission_open,
                )
                _shadow_write(
                    {
                        "kind": "fill",
                        "ts": time.time(),
                        "ticker": ticker,
                        "setup": item["setup"],
                        "tf": item["tf"],
                        "side": side,
                        "signal_close_epoch": close_at_f,
                        "px": price_open,
                        "sl": sl,
                        "tp": tp,
                        "atr": atr_v,
                        "commission_bps": comm_bps,
                        "cost_r": round(c_r, 4),
                        "trade_id": ot_trade_id,
                        "confirmed": True,
                        "signal": _signal_snapshot(
                            state, ticker, str(item["tf"]), close_at_f
                        ),
                    }
                )
                if ws is not None:
                    await _pump_focus_feed(ws, ticker)
                return True

            low = msg.lower()
            # Ambiguous: order may have filled — cooldown, do not paper, do not retry soon.
            if "no place confirmation" in low or "timeout" in low:
                state.seen.discard(key)
                state.placing = False
                state.mode = "SCAN"
                state.place_block_until = time.time() + PLACE_COOLDOWN_S
                console.print(
                    f"[yellow]place unclear[/] {ticker}: {msg} — "
                    f"blocking new opens {PLACE_COOLDOWN_S:.0f}s (check Olymp UI)"
                )
                _log("place_unclear", ticker=ticker, message=msg, side=side)
                return True  # stop this hunt cycle
            if "no price" in low or "fresh" in low:
                state.seen.discard(key)
                state.placing = False
                state.mode = "SCAN" if state.watch is None else "WATCH"
                console.print(f"[yellow]defer {ticker}[/] {msg}")
                _log("place_defer", ticker=ticker, message=msg, side=side)
                return False
            # Market closed / bad leverage — blacklist and rotate (do not spam).
            state.seen.discard(key)
            state.placing = False
            if _is_unavailable_error(msg) or _is_bad_multiplicator_error(msg):
                _mark_unavailable(state, ticker, reason=msg)
                if state.watch and state.watch.ticker == ticker:
                    _clear_watch(state, why=f"place refused: {msg}")
                state.mode = "WATCH" if state.watch else "SCAN"
                console.print(
                    f"[yellow]OT place failed[/] {ticker}: {msg} · "
                    f"sent ×{mult} · rotating"
                )
                _log(
                    "place_fail",
                    ticker=ticker,
                    message=msg,
                    side=side,
                    multiplicator=mult,
                )
                return False
            state.mode = "WATCH" if state.watch else "SCAN"
            console.print(
                f"[yellow]OT place failed[/] {ticker}: {msg}\n"
                f"[dim]debug → forex/.ot_ws_debug.log · staying flat (no paper) · "
                f"sent ×{mult}[/]"
            )
            _log(
                "place_fail",
                ticker=ticker,
                message=msg,
                side=side,
                multiplicator=mult,
            )
            return False

        # Paper path (DEMO place off / no trader).
        _set_focus(
            state,
            ticker=ticker,
            side=side,
            setup=str(item["setup"]),
            tf=str(item["tf"]),
            plan=plan,
            amount=stake,
            key=key,
            ot_trade_id=None,
            price_open=price_open,
            commission_open=commission_open,
            sl_amt=sl_amt,
            tp_amt=tp_amt,
            multiplicator=mult,
            quality=quality,
            conf_score=conf,
            time_stop_s=_time_stop_s_for(str(item["tf"]), scale=profile.time_stop_scale),
        )
        console.print(
            Panel(
                f"[bold]PAPER OPEN[/] {ticker} {side} "
                f"{item['setup']}@{item['tf']}\n"
                f"entry={entry:.5f} SL={sl:.5f} TP={tp:.5f} · "
                f"×{mult} conf={conf:.2f} · live ticks\n"
                f"[dim]FOCUS on — hunt paused · one trade only[/]",
                border_style="yellow",
                title="SCAN → FOCUS",
            )
        )
        _log(
            "paper_open",
            ticker=ticker,
            side=side,
            setup=item["setup"],
            tf=item["tf"],
            entry=entry,
            sl=sl,
            tp=tp,
            atr=atr_v,
            amount=stake,
            multiplicator=mult,
            quality=quality,
            conf_score=round(conf, 3),
            ot_place=False,
        )
        return True
    except Exception:
        state.placing = False
        if state.focus is None:
            state.mode = "SCAN"
        raise


async def _ensure_pair_feed(ws: object, pair: str) -> None:
    """SELECT + tick subscribe so OT starts pushing e:1 ``q`` for this CFD."""
    from ot_ws_feed import (
        E_SELECT_ASSET,
        E_SUBSCRIBE_TICKS,
        E_SUBSCRIBE_TICKS_REL,
        _fmt,
    )

    await ws.send(_fmt(E_SELECT_ASSET, [{"pair": pair}]))  # type: ignore[attr-defined]
    for cat in ("forex", "digital", "stocks"):
        await ws.send(  # type: ignore[attr-defined]
            _fmt(E_SELECT_ASSET, [{"cat": cat, "pair": pair}])
        )
    await ws.send(_fmt(E_SUBSCRIBE_TICKS, [{"pair": pair}]))  # type: ignore[attr-defined]
    await ws.send(_fmt(E_SUBSCRIBE_TICKS_REL, [{"pair": pair}]))  # type: ignore[attr-defined]


async def _poll_1m_hist(ws: object, pair: str) -> None:
    """Refresh the hunt tape only — never used as last_px."""
    from ot_ws_feed import E_GET_CANDLES, _fmt

    try:
        await ws.send(  # type: ignore[attr-defined]
            _fmt(
                E_GET_CANDLES,
                [{"pair": pair, "size": 60, "to": int(time.time()), "solid": True, "count": 12}],
            )
        )
    except Exception:  # noqa: BLE001
        pass


def _candle5_bar_ts(raw: str) -> dict[str, float]:
    """Newest bar time per pair for short (≤10s) candle replies in ``raw``.

    Returns {} when the frame carries no short candles. Epoch seconds (ms
    inputs are normalised).
    """
    out: dict[str, float] = {}
    if '"candles"' not in raw:
        return out
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return out
    for msg in payload if isinstance(payload, list) else [payload]:
        if not isinstance(msg, dict) or not isinstance(msg.get("d"), list):
            continue
        for item in msg["d"]:
            if not isinstance(item, dict):
                continue
            size = _candle_size(item)
            if size is None or size > 10:
                continue
            candles = item.get("candles")
            if not isinstance(candles, list):
                continue
            pair = spot_ticker(str(item.get("p") or item.get("pair") or ""))
            best = out.get(pair, 0.0)
            for c in candles:
                if not isinstance(c, dict):
                    continue
                try:
                    t = float(c.get("t") or c.get("time") or c.get("ts") or 0)
                except (TypeError, ValueError):
                    continue
                if t > 0:
                    best = max(best, _unix_ts(t))
            if best > 0:
                out[pair] = best
    return out


def _ingest_price_frame(state: LiveState, raw: str, pair: str) -> float | None:
    """Update last_px from e:1 ticks only. 1m candles merge hunt tape. Return px if pair hit."""
    from ot_ws_feed import _parse_history_candles, _parse_prices

    now = time.time()
    want = spot_ticker(pair)
    got: float | None = None
    universe = {want, pair.upper(), pair} | set(state.hist.keys())
    candle_ts = _candle5_bar_ts(raw)
    for p, price, _f, src in _parse_prices(raw, universe):
        t = spot_ticker(p)
        if src == "candle":
            _apply_scan_px(
                state, t, price, source="candle5", bar_ts=candle_ts.get(t), now=now
            )
            continue
        if src != "tick":
            continue
        if _apply_live_px(state, t, price, source="tick", now=now, update_hist=True):
            if t == want:
                got = price
    for p, rows in _parse_history_candles(raw, {want} | universe):
        t = spot_ticker(p)
        if not rows:
            continue
        # 1m tape only — last completed minute is not the live quote.
        state.hist[t] = _merge_1m_rows(state.hist.get(t), rows)
        _note_official(state, t, rows, now=now)
        last = rows[-1]
        _apply_scan_px(
            state,
            t,
            float(last["Close"]),
            source="candle60",
            bar_ts=float(last["ts"]),
            now=now,
            update_hist=False,
        )
    return got


def _parse_loose_close(raw: str, pair: str) -> float | None:
    """Accept short candle arrays / quote frames that history parser rejects (<8 bars)."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    want = pair.upper()
    best: float | None = None
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        d = msg.get("d")
        rows = d if isinstance(d, list) else [d] if isinstance(d, dict) else []
        for item in rows:
            if not isinstance(item, dict):
                continue
            p = str(item.get("p") or item.get("pair") or "").upper()
            if not p or (spot_ticker(p) != want and p != want):
                continue
            # Never ingest price / price_current / bid / ask — fill marks and
            # unkeyed frames re-pin Live OT to the wrong pair.
            for k in ("q", "close", "c"):
                if item.get(k) is None:
                    continue
                try:
                    v = float(item[k])
                except (TypeError, ValueError):
                    continue
                if v > 0:
                    best = v
            candles = item.get("candles")
            if isinstance(candles, list) and candles:
                last = candles[-1]
                if isinstance(last, dict):
                    for k in ("close", "c", "q", "Close"):
                        if last.get(k) is None:
                            continue
                        try:
                            v = float(last[k])
                        except (TypeError, ValueError):
                            continue
                        if v > 0:
                            best = v
                elif isinstance(last, (list, tuple)) and len(last) >= 5:
                    try:
                        v = float(last[4] if len(last) > 4 else last[-1])
                    except (TypeError, ValueError):
                        v = 0.0
                    if v > 0:
                        best = v
    return best


async def _wake_pair_price(
    state: LiveState,
    ws: object,
    pair: str,
    *,
    wait_s: float = WAKE_PAIR_WAIT_S,
) -> tuple[float | None, str]:
    """SELECT + tick subscribe, then wait briefly for the first e:1 ``q``."""
    pair = pair.upper().replace("_OTC", "")
    if _has_live_px(state, pair):
        age = _px_age_s(state, pair) or 0.0
        return float(state.last_px[pair]), f"live ({age:.1f}s)"
    try:
        await _ensure_pair_feed(ws, pair)
    except Exception:  # noqa: BLE001
        pass
    deadline = time.time() + wait_s
    last_msg = "no reply"
    next_rewake = time.time() + 2.5
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=0.45)  # type: ignore[attr-defined]
        except asyncio.TimeoutError:
            # e:1 activation lags for pairs SELECTed late (FX after
            # metals/crypto took the early streams) — re-wake while waiting.
            if time.time() >= next_rewake:
                try:
                    await _ensure_pair_feed(ws, pair)
                except Exception:  # noqa: BLE001
                    pass
                next_rewake = time.time() + 2.5
            continue
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        hit = _ingest_price_frame(state, raw, pair)
        if hit is not None and _has_live_px(state, pair):
            return hit, "live tick (after wake)"
        last_msg = "frames without price"
    age = _px_age_s(state, pair)
    if _has_live_px(state, pair):
        return float(state.last_px[pair]), f"live ({age:.1f}s)"
    age_s = f"{age:.0f}s" if age is not None else "never"
    return None, f"no fresh {pair} tick (age={age_s}, {last_msg})"


async def _pump_focus_feed(
    ws: object,
    pair: str,
    *,
    tick_fresh: bool = False,
    reselect: bool = True,
) -> None:
    """Keep the e:1 tick stream alive for the parked pair.

    ``tick_fresh`` skips re-SELECT (which can drop an active e:1 stream).
    """
    from ot_ws_feed import (
        E_SELECT_ASSET,
        E_SUBSCRIBE_EVENTS,
        E_SUBSCRIBE_TICKS,
        E_SUBSCRIBE_TICKS_REL,
        _fmt,
    )

    if reselect and not tick_fresh:
        # Full wake (plain + cat SELECTs + tick subs), not a bare SELECT:
        # bare SELECTs left later FX watches tickless while the pairs
        # watched first (gold, LTC) kept the active e:1 streams.
        await _ensure_pair_feed(ws, pair)
    await ws.send(_fmt(E_SUBSCRIBE_TICKS, [{"pair": pair}]))  # type: ignore[attr-defined]
    await ws.send(_fmt(E_SUBSCRIBE_TICKS_REL, [{"pair": pair}]))  # type: ignore[attr-defined]
    await ws.send(  # type: ignore[attr-defined]
        _fmt(E_SUBSCRIBE_EVENTS, [1, 55, 1030, 1032, 1037, 1038, 1039])
    )


async def _poll_candles(ws: object, pairs: list[str]) -> None:
    """Re-subscribe e:1 ticks for the SCAN batch (not 5s candles)."""
    from ot_ws_feed import E_SUBSCRIBE_TICKS, E_SUBSCRIBE_TICKS_REL, _fmt

    for pair in pairs:
        if not pair:
            continue
        try:
            await ws.send(_fmt(E_SUBSCRIBE_TICKS, [{"pair": pair}]))  # type: ignore[attr-defined]
            await ws.send(_fmt(E_SUBSCRIBE_TICKS_REL, [{"pair": pair}]))  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


async def _poll_scan_candles(ws: object, pairs: list[str]) -> None:
    """Ask OT for the newest 5s candle of each pair — the scan price source.

    Probed 2026-10-20: OT answers this for every pair (FX, stocks, crypto)
    even though e:1 ticks stream for only ~2 SELECTed pairs per socket.
    Replies land in the recv loop and become scan quotes via _parse_prices.
    """
    from ot_ws_feed import E_GET_CANDLES, _fmt

    now = int(time.time())
    for pair in pairs:
        if not pair:
            continue
        try:
            await ws.send(  # type: ignore[attr-defined]
                _fmt(
                    E_GET_CANDLES,
                    [{"pair": pair, "size": SCAN_CANDLE_SIZE_S, "to": now, "solid": True}],
                )
            )
        except Exception:  # noqa: BLE001
            pass


def _candle_close_and_ts(
    raw: str, pair: str
) -> tuple[float | None, float | None]:
    """Newest candle close + bar time for one pair from e:10 / e:1003."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None, None
    want = spot_ticker(pair)
    best_px: float | None = None
    best_t = -1.0
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        try:
            ev = int(msg.get("e"))
        except (TypeError, ValueError):
            continue
        if ev not in (10, 1003):
            continue
        for item in msg.get("d") or []:
            if not isinstance(item, dict):
                continue
            p = spot_ticker(str(item.get("p") or item.get("pair") or ""))
            if p != want:
                continue
            if not _is_live_candle_size(_candle_size(item)):
                continue
            candles = item.get("candles")
            if not isinstance(candles, list):
                continue
            for c in candles:
                if not isinstance(c, dict):
                    continue
                cl = c.get("close")
                if cl is None:
                    cl = c.get("c")
                if cl is None:
                    cl = c.get("q")
                try:
                    t = float(c.get("t") or c.get("time") or c.get("ts") or 0)
                    cl_f = float(cl)
                except (TypeError, ValueError):
                    continue
                if t > 1e12:
                    t = t / 1000.0
                if cl_f > 0 and t >= best_t:
                    best_t = t
                    best_px = cl_f
    if best_px is None:
        return None, None
    ts = best_t if best_t > 0 else None
    if not _bar_is_fresh(ts, time.time()):
        return None, None
    return best_px, ts


def _parse_focus_closes(raw: str, pair: str) -> float | None:
    """Best-effort last close/tick for one pair from candle or quote frames.

    Requires an explicit pair match — unkeyed frames used to leak unrelated
    ``price``/``c`` fields into FOCUS and freeze the quote.
    """
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    want = pair.upper()
    best_tick: float | None = None
    best_candle: float | None = None
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        d = msg.get("d")
        rows = d if isinstance(d, list) else [d] if isinstance(d, dict) else []
        for item in rows:
            if not isinstance(item, dict):
                continue
            p = str(item.get("p") or item.get("pair") or "").upper()
            if not p or (p != want and spot_ticker(p) != want):
                continue
            # Only e:1 ``q`` is a tick. ``price`` / ``price_current`` are
            # fill/mark fields — ingesting them as candles re-froze FOCUS.
            if item.get("q") is not None:
                try:
                    v = float(item["q"])
                except (TypeError, ValueError):
                    v = 0.0
                if v > 0:
                    best_tick = v
            candles = item.get("candles")
            if isinstance(candles, list) and candles:
                last = candles[-1]
                if isinstance(last, dict):
                    for k in ("close", "c", "q"):
                        if k in last and last[k] is not None:
                            try:
                                v = float(last[k])
                            except (TypeError, ValueError):
                                continue
                            if v > 0:
                                best_candle = v
    return best_tick if best_tick is not None else best_candle


def _resolve_entry_price(state: LiveState, pair: str) -> tuple[float | None, str]:
    """Require a recent WS price for place; warm cache alone is not enough."""
    now = time.time()
    pair = spot_ticker(pair)
    if _has_live_px(state, pair):
        age = _px_age_s(state, pair) or 0.0
        src = state.last_px_src.get(pair, "?")
        return float(state.last_px[pair]), f"live {src} ({age:.1f}s)"
    if pair in state.last_px and pair in state.last_tick_ts:
        age = now - state.last_tick_ts[pair]
        return (
            None,
            f"no fresh {pair} tick (age={age:.1f}s/{state.last_px_src.get(pair, '?')}) "
            "— wait for live price before place",
        )
    df = state.hist.get(pair)
    if df is not None and not df.empty:
        try:
            bar_ts = float(df.index[-1].timestamp())
        except Exception:  # noqa: BLE001
            bar_ts = 0.0
        age = now - bar_ts if bar_ts > 0 else None
        age_s = f"{age:.0f}s" if age is not None else "unknown"
        return (
            None,
            f"no fresh {pair} tick (age={age_s}) — wait for live price before place",
        )
    if pair in state.last_px:
        return (
            None,
            f"no fresh {pair} tick (age=never) — wait for live price before place",
        )
    return None, f"no price for {pair} (no tick and empty cache)"


async def _place_on_live_ws(
    state: LiveState,
    trader: DemoForexTrader,
    ws: object,
    order: ForexOrder,
) -> tuple[bool, str]:
    """Send place on the hunting WS, then attach SL/TP via e:1034."""
    from forex.ot_trader import _write_place_debug

    pair = str(order.pair).upper().replace("_OTC", "")
    live_px, px_src = await _wake_pair_price(state, ws, pair, wait_s=WAKE_PAIR_WAIT_S)
    if live_px is None:
        return False, px_src

    try:
        uid, payload = await trader.send_place_on_ws(ws, order)
    except Exception as exc:  # noqa: BLE001
        return False, f"send failed: {type(exc).__name__}: {exc}"
    want_pair = str(payload[0]["pair"])
    want_dir = str(payload[0]["dir"])
    acc_id = int(trader.prefs.demo_account_id or 0)
    debug = [
        f"live-ws place uid={uid} {want_dir} {want_pair} amt={order.amount} "
        f"px={live_px} src={px_src} entry={order.entry} sl={order.sl} tp={order.tp}",
        f"payload={json.dumps(payload)}",
    ]
    deadline = time.time() + PLACE_WAIT_S
    placed_id: int | None = None
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=0.8)  # type: ignore[attr-defined]
        except asyncio.TimeoutError:
            continue
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        debug.append(f"recv {raw[:700]}")
        _ingest_price_frame(state, raw, want_pair)
        kind, data = parse_place_reply(
            raw,
            want_uuid=uid,
            pair=want_pair,
            direction=want_dir,
            account_id=acc_id,
        )
        if kind == "ok" and isinstance(data, dict):
            trader.trades_sent += 1
            trader.last_trade_id = int(data["id"])
            trader.last_place = data
            placed_id = int(data["id"])
            break
        if kind == "err":
            trader.last_place_error = str(data)
            _write_place_debug(debug + [f"ERR {data}"])
            return False, f"OT refused: {data}"
    else:
        _write_place_debug(debug + ["TIMEOUT no place confirmation"])
        return False, "no place confirmation (see forex/.ot_ws_debug.log)"

    # Attach SL/TP on the open id (capture path: place null → e:1034).
    fill = float(
        (trader.last_place or {}).get("price_open")
        or live_px
        or order.entry
    )
    risk = abs(float(order.entry) - float(order.sl))
    reward = abs(float(order.tp) - float(order.entry))
    if order.side.upper() in {"UP", "BUY", "LONG"}:
        sl_px, tp_px = fill - risk, fill + reward
    else:
        sl_px, tp_px = fill + risk, fill - reward
    sl_obj, tp_obj = legalize_amount_stops(
        *price_levels_to_amount_sl_tp(
            side=order.side,
            entry=fill,
            sl=sl_px,
            tp=tp_px,
            amount=float(order.amount),
            multiplicator=int(order.multiplicator),
        ),
        float(order.amount),
    )
    # A position row only proves the stops are on when it carries a stop_loss
    # object. The old check accepted ANY echo of the id — the e:1038 open push
    # (stop_loss:null) satisfied it, "+SL/TP" was printed, and XAUUSD
    # #367489300 ran 27 minutes with no stop on OT (2026-10-20).
    trader.last_stops_confirmed = False

    async def _wait_stops_on_ws(deadline_s: float, uid: str | None) -> tuple[bool, str | None]:
        from forex.ot_trader import extract_ot_error

        mod_deadline = time.time() + deadline_s
        while time.time() < mod_deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.6)  # type: ignore[attr-defined]
            except asyncio.TimeoutError:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            if "stop_loss" in raw or '"err"' in raw:
                debug.append(f"mod-recv {raw[:900]}")
            err = extract_ot_error(raw, want_uuid=uid) if uid else None
            if err:
                return False, str(err)
            for row in parse_position_rows(raw):
                summary = summarize_position(row)
                if summary.get("id") != placed_id:
                    continue
                if isinstance(summary.get("stop_loss"), dict):
                    return True, None
        return False, None

    verified = False
    err_note = ""
    try:
        mod_uid = await trader.send_modify_on_ws(
            ws, placed_id, stop_loss=sl_obj, take_profit=tp_obj
        )
        debug.append(f"modify uid={mod_uid} id={placed_id} sl={sl_obj} tp={tp_obj}")
        verified, err = await _wait_stops_on_ws(4.0, mod_uid)
        if err:
            err_note = f"on-ws modify refused: {err}"
            debug.append(f"MODIFY ERR {err}")
    except Exception as exc:  # noqa: BLE001
        err_note = f"on-ws modify failed: {type(exc).__name__}"
        debug.append(f"modify failed: {exc}")

    if not verified:
        # Fallback: the dedicated modify socket (the path smoke_e2e verifies).
        try:
            ok, msg = await trader.modify_async(
                placed_id, stop_loss=sl_obj, take_profit=tp_obj
            )
            debug.append(f"modify_async fallback ok={ok} {msg}")
            verified, _err = await _wait_stops_on_ws(3.0, None)
        except Exception as exc:  # noqa: BLE001
            debug.append(f"modify_async fallback failed: {exc}")

    trader.last_stops_confirmed = bool(verified)
    if verified:
        _write_place_debug(debug + [f"OK id={placed_id} stops VERIFIED on OT"])
        return True, f"placed demo #{placed_id} {want_dir} {want_pair} +SL/TP verified"
    _write_place_debug(debug + [f"WARN id={placed_id} stops NOT confirmed ({err_note or 'no echo'})"])
    _log(
        "stops_unconfirmed",
        ticker=want_pair,
        trade_id=placed_id,
        sl_amount=sl_obj,
        tp_amount=tp_obj,
        note=err_note or "no position row with stop_loss within timeout",
    )
    return (
        True,
        f"placed demo #{placed_id} {want_dir} {want_pair} "
        f"— SL/TP NOT confirmed on OT ({err_note or 'no echo'}); FOCUS will retry + enforce locally",
    )


def _focus_dashboard(state: LiveState) -> Panel:
    """FT-style live card — updated in-place via rich.Live."""
    pos = state.focus
    now = time.time()
    st = state.stats
    if pos is None:
        return Panel("flat", title="FOCUS", border_style="dim")

    # Pre-place / fill last_px is not a live quote. Use post-open e:1,
    # else the OT mark, else invert floating_pnl when price_current is stuck.
    px, quote_src, q_age = _focus_display_quote(state, pos, now=now)
    if quote_src == "tick":
        _update_focus_extremes(pos, px)
    entry = float(pos.price_open or pos.plan.entry)
    ot_pnl = pos.floating_pnl
    loc = _local_pnl(pos, px)
    ot_age = (now - pos.pnl_updated_at) if pos.pnl_updated_at else 1e9
    if ot_pnl is not None and ot_age <= 3.0:
        pnl = float(ot_pnl)
        src = "ot e:1030"
    else:
        pnl = loc
        src = f"mark/{quote_src}"
    r = _r_multiple(pos, px)
    chg = ((px - entry) / entry * 100.0) if entry else 0.0
    arrow = "▲" if chg >= 0 else "▼"
    chg_style = "green" if pnl >= 0 else "red"
    if q_age is not None:
        age_ms = q_age * 1000.0
        age_s = f"{age_ms:.0f}ms" if age_ms < 2000 else f"{age_ms/1000:.1f}s"
    elif pos.ticker in state.last_tick_ts:
        age_ms = (now - state.last_tick_ts[pos.ticker]) * 1000.0
        age_s = f"{age_ms:.0f}ms" if age_ms < 2000 else f"{age_ms/1000:.1f}s"
    else:
        age_s = "no-tick"
    win = _window_for(state, pos.ticker)
    market_closed = is_closed(win, now) is True
    if market_closed:
        age_s = "[yellow]market closed — last quote[/]"
    elif q_age is not None and q_age > STALE_QUOTE_S:
        unit = f"{q_age / 3600:.1f}h" if q_age >= 3600 else f"{q_age:.0f}s"
        age_s = f"[red]STALE {unit}/{quote_src} — OT not quoting[/]"
    elif quote_src == "candle":
        age_s = f"{age_s} [yellow]candle[/]"
    elif quote_src in {"tick", "ot", "ot-pnl", "fill"}:
        age_s = f"{age_s} {quote_src}"
    # Open-market seconds: the clock the time stop and the lab both use.
    held = int(_open_held_s(pos, now))
    sl_amt = (pos.sl_amount or {}).get("value")
    tp_amt = (pos.tp_amount or {}).get("value")
    sl_amt_s = f"${float(sl_amt):+.2f}" if sl_amt is not None else "—"
    tp_amt_s = f"${float(tp_amt):+.2f}" if tp_amt is not None else "—"
    kind = f"OT#{pos.ot_trade_id}" if pos.ot_trade_id else "paper"
    if pos.trailed_be:
        trail = f"BE locked · {pos.modifies} mods"
    elif pos.modifies:
        trail = f"active · {pos.modifies} mods"
    else:
        trail = "watching (BE @ +1R)"
    if pos.last_trail_skip:
        trail = f"{trail} · skip: {pos.last_trail_skip}"
    if not pos.ot_confirmed:
        left = max(0.0, (pos.adopt_deadline or 0.0) - now)
        trail = f"[yellow]confirming OT ≤{left:.0f}s[/] (drop if already closed)"

    # Favorable excursion in R from monitored extremes.
    mfe_r, mae_r = _mfe_mae_r(pos)

    table = Table(
        show_header=True,
        header_style="bold",
        box=None,
        expand=True,
        padding=(0, 1),
    )
    table.add_column("Field", style="dim", width=12)
    table.add_column("Value", overflow="fold")

    table.add_row(
        "Trade",
        f"[bold]{kind}[/]  {pos.ticker}  {pos.side}  {pos.setup}@{pos.tf}  "
        f"×{pos.multiplicator}  conf={pos.conf_score:.2f}",
    )
    table.add_row(
        "Live OT",
        f"[bold {chg_style}]{px:.5f}[/]  [{chg_style}]{arrow} {chg:+.3f}%[/]  "
        f"[dim]age {age_s} · compare to Olymp quote[/]",
    )
    table.add_row("Entry", f"{entry:.5f}")
    r_part = f"R={r:+.2f}" if r is not None else "R=—"
    table.add_row(
        "PnL",
        f"[bold {chg_style}]${pnl:+.2f}[/]  ({src})  {r_part}",
    )
    table.add_row(
        "Excursion",
        f"MFE {mfe_r:+.2f}R · MAE {mae_r:+.2f}R · "
        f"hi={pos.high:.5f} lo={pos.low:.5f}",
    )
    table.add_row(
        "SL / TP",
        f"price {pos.plan.sl:.5f} / {pos.plan.tp:.5f}   "
        f"amount {sl_amt_s} / {tp_amt_s}",
    )
    if pos.ot_trade_id is None:
        ot_stops = "[dim]paper — local SL/TP only[/]"
    elif pos.stops_confirmed:
        ot_stops = "[green]on OT (echoed stop_loss)[/] · local SL/TP enforced too"
    else:
        ot_stops = (
            f"[bold red]NOT ON OT[/] — retry {pos.stops_attempts}/{STOPS_MAX_ATTEMPTS} "
            f"every {STOPS_RETRY_EVERY_S:.0f}s · [yellow]local SL/TP enforced on every tick[/]"
        )
    table.add_row("OT stops", ot_stops)
    table.add_row("Trail", trail)
    if market_closed:
        why = (win.reason if win else "") or "closed"
        table.add_row(
            "Market",
            f"[bold yellow]CLOSED[/] ({why}) · {reopen_text(win)} · "
            f"{_broker_stop_note(pos)} · clock paused",
        )
    else:
        left_close = seconds_to_close(win, now)
        if left_close is not None and left_close != float("inf"):
            table.add_row(
                "Market",
                f"open · stops trading in {left_close / 60:.0f}m"
                + (
                    f" · [yellow]flatten {FLATTEN_BEFORE_CLOSE_S / 60:.0f}m before[/]"
                    if left_close <= 30 * 60
                    else ""
                ),
            )
    if pos.time_stop_s > 0:
        left = pos.time_stop_s - held
        if left <= 0:
            held_s = f"{held}s · [yellow]time stop due[/]"
        else:
            held_s = (
                f"{held}s · time stop in {left / 60:.0f}m "
                f"(limit {pos.time_stop_s / 3600:.1f}h)"
            )
    else:
        held_s = f"{held}s"
    # Dead-trade warning once past the stagnation window with no MFE.
    if (
        held >= STAGNATION_AFTER_S
        and mfe_r < STAGNATION_MAX_MFE_R
        and not pos.trailed_be
    ):
        held_s += f" · [yellow]stagnant MFE {mfe_r:+.2f}R[/]"
    elif held < STAGNATION_AFTER_S and not pos.trailed_be:
        left_stag = STAGNATION_AFTER_S - held
        if mfe_r < STAGNATION_MAX_MFE_R:
            held_s += f" · stag check in {left_stag / 60:.0f}m"
    table.add_row("Held", held_s)
    table.add_row(
        "Session",
        f"{st.wins}W / {st.losses}L / {st.be}BE · realized ${st.realized:+.2f}",
    )
    if pos.last_level_note and (now - pos.levels_updated_at) < 30:
        table.add_row("Levels", f"[cyan]updated[/] {pos.last_level_note}")

    if market_closed:
        title = f"FOCUS · {pos.ticker} · MARKET CLOSED · waiting · Ctrl+C stop"
    elif not pos.ot_confirmed:
        title = f"FOCUS · {pos.ticker} · CONFIRMING · Ctrl+C stop"
    else:
        title = f"FOCUS · {pos.ticker} · hunt PAUSED · Ctrl+C stop"
    return Panel(table, title=title, border_style=chg_style, padding=(0, 1))


def _status_line(state: LiveState, names: list[str]) -> str:
    now = time.time()
    st = state.stats
    _roll_trade_day(st)
    cool_n = sum(1 for u in state.ticker_cooldown_until.values() if u > now)
    sess = (
        f"session {st.wins}W/{st.losses}L/{st.be}BE "
        f"pnl=${st.realized:+.2f} opens={st.opens}/{MAX_TRADES_PER_DAY}"
        + (f" cool={cool_n}" if cool_n else "")
    )
    live_n = sum(1 for t in names if _has_live_px(state, t, max_age_s=15.0))
    pos = state.focus
    if pos is not None:
        px, qsrc, q_age = _focus_display_quote(state, pos, now=now)
        ot_pnl = pos.floating_pnl
        loc = _local_pnl(pos, float(px))
        # Prefer fresh OT floating (e:1030); else mark-to-market from live/cache px.
        if ot_pnl is not None and (now - pos.pnl_updated_at) <= 3.0:
            pnl = float(ot_pnl)
        else:
            pnl = loc
        r = _r_multiple(pos, float(px))
        held = int(now - pos.opened_at)
        if q_age is not None:
            age_s = f"{q_age:.0f}s"
        elif pos.ticker in state.last_tick_ts:
            age = now - state.last_tick_ts[pos.ticker]
            age_s = f"{age:.0f}s"
        else:
            age_s = "no-tick"
        if qsrc:
            age_s = f"{age_s}/{qsrc}"
        trail = "BE" if pos.trailed_be else "off"
        kind = f"OT#{pos.ot_trade_id}" if pos.ot_trade_id else "paper"
        r_s = f"{r:+.2f}R" if r is not None else "—"
        src = "ot" if ot_pnl is not None and (now - pos.pnl_updated_at) <= 3.0 else "mkt"
        pnl_s = f"${pnl:+.2f}[{src}]"
        return (
            f"[FOCUS] {kind} {pos.ticker} {pos.side} {pos.setup}@{pos.tf} · "
            f"px={float(px):.5f} ({age_s}) · entry={pos.price_open or pos.plan.entry:.5f} · "
            f"pnl={pnl_s} ({r_s}) · SL={pos.plan.sl:.5f} TP={pos.plan.tp:.5f} · "
            f"trail={trail} · held={held}s · hunt=PAUSED · {sess}"
        )

    w = state.watch
    if w is not None:
        held = now - w.started_at
        left = max(0.0, w.budget_s - held)
        px, tag = _display_px(state, w.ticker, now=now)
        age_s = f"({tag})"
        miss = ",".join(w.missing) or "none"
        px_s = _fmt_px(px) if px is not None else "?"
        return (
            f"[WATCH] {w.ticker} {w.setup}@{w.tf} lean={w.side or '?'} · "
            f"q={w.quality:.2f} miss={miss} · px={px_s}{age_s} · "
            f"budget {held:.0f}/{w.budget_s:.0f}s ({left:.0f}s left) · "
            f"bench={len(state.seats)} · {sess}"
        )

    # Show the current price for every seat (plus hunt candidates) with its
    # source/age — tick = e:1 stream, 5s/1m = candle poll, cache = warm tape.
    # This is the line to compare against the OT mobile app while scanning.
    show: list[str] = []
    for item in list(state.seats)[:6] + list(state.last_hunt)[:4]:
        t = str(item.get("ticker") or "")
        if not t or t in show:
            continue
        show.append(t)
    for t in names:
        if len(show) >= 6:
            break
        if t not in show and _has_fresh_scan_px(state, t):
            show.append(t)
    bits = _seat_px_bits(state, show[:6], now=now)
    scan_n = sum(1 for t in names if _has_fresh_scan_px(state, t))
    warm = warm_summary(state.hist)
    seat_n = len(state.seats)
    note = _stale_feed_note(state, names)
    if note and scan_n == 0:
        tail = note
    else:
        tail = bits if bits else "waiting for quotes …"
    return (
        f"[SCAN] ticks={state.ticks} live={live_n}/{len(names)} "
        f"scan={scan_n}/{len(names)} · "
        f"warm med={warm['median']} · hunt=on · seats={seat_n} · "
        f"day={state.stats.opens}/{MAX_TRADES_PER_DAY} {state.stats.day_r:+.2f}R · "
        f"skip={len(_unavailable_skip(state))} · {sess} · " + tail
    )


async def run_live(
    token: str,
    hist: dict[str, pd.DataFrame],
    prefs: DemoPrefs,
    trader: DemoForexTrader | None = None,
) -> None:
    import websockets

    from ot_ws_feed import (
        E_PING,
        E_SELECT_ASSET,
        E_SUBSCRIBE_EVENTS,
        E_SUBSCRIBE_TICKS,
        E_SUBSCRIBE_TICKS_REL,
        ORIGIN,
        USER_AGENT,
        WS_URIS,
        _fmt,
        _parse_history_candles,
        _parse_prices,
        _session_init,
        is_ws_auth_error,
    )

    names = hunt_tickers()
    wanted = set(names)
    state = LiveState(
        hist={k: v.copy() for k, v in hist.items() if k in wanted or k in hist}
    )
    for n in names:
        state.hist.setdefault(n, pd.DataFrame())
        df = state.hist.get(n)
        if df is not None and not df.empty:
            # Seed a display hint only. Never stamp last_tick_ts — a fresh
            # 1m cache close used to pass the live-px gate and skip SELECT,
            # which froze Live OT on that snapshot.
            state.last_px[n] = float(df["Close"].iloc[-1])
            state.last_px_src[n] = "warm"

    state.sessions = load_sessions(SESSIONS_PATH)
    if state.sessions:
        console.print(
            f"[dim]daily quote hours known for {len(state.sessions)} pairs "
            f"(no entry in the last {ENTRY_MIN_OPEN_LEFT_MIN}m, flat before the stop)[/]"
        )
    else:
        console.print(
            "[yellow]No learned quote hours (data/fx_sessions.json) — "
            "run: python -m forex.backfill[/]"
        )
    warm = warm_summary(state.hist)
    mode = "OT DEMO place e:1032" if (trader and prefs.enabled) else "paper SL/TP"
    console.print(
        Panel(
            f"[cyan]Live WS[/] · {len(names)} hunt assets (full OT Forex CFD book) · {mode}\n"
            f"Warm 1m bars: n={warm['n']} median={warm['median']} "
            f"min={warm['min']} thin(<{MIN_WARM_1M})={warm['thin']}\n"
            f"FOCUS = 1 open trade · WATCH = monitor #1 ranked (no trade yet) · "
            f"rotate when budget expires · book every {HUNT_BOOK_EVERY_S:.0f}s · "
            f"entries need live WS px (≤{LIVE_PX_MAX_AGE_S:.0f}s) · "
            f"trail→BE @ {TRAIL_AT_R:.0f}R · Ctrl+C stops",
            border_style="cyan",
            title="Forex live",
        )
    )
    if not warm["ok"]:
        console.print(
            "[yellow]Warm tape is thin — setups may be weak. "
            "Prefer: python -m forex.test --force-fetch[/]"
        )
    _log(
        "live_start",
        names=names,
        demo=prefs.enabled,
        ot_place=bool(trader and prefs.enabled),
        warm=warm,
    )
    if prefs.enabled:
        if _restore_focus_on_boot(state):
            console.print(
                f"[cyan]Pending DEMO adopt — OT must confirm within "
                f"{ADOPT_CONFIRM_S:.0f}s or lock is dropped.[/]"
            )
        else:
            # Stale lock file with no matching journal orphan — drop it.
            _clear_persisted_focus()
    account_id = int(prefs.demo_account_id or 0) or None
    live_ui: Live | None = None
    try:
        n_news = len(await asyncio.to_thread(refresh_calendar, force=True))
        console.print(f"[dim]calendar {n_news} high-impact releases this week[/]")
    except Exception as exc:  # noqa: BLE001
        console.print(f"[yellow]calendar unavailable[/] {exc}")
    last_news = time.time()
    try:
        n_comm = await _refresh_commissions(state)
    except Exception:  # noqa: BLE001
        n_comm = 0
    if n_comm:
        console.print(
            f"[dim]commission rates read for {n_comm} pairs · read again every "
            f"{COMMISSION_REFRESH_S / 60:.0f}m and before each order[/]"
        )
    else:
        console.print(
            "[yellow]Commission rates could not be read — using the last table "
            "(data/fx_costs.json)[/]"
        )

    uri_i = 0
    while True:
        uri = WS_URIS[uri_i % len(WS_URIS)]
        uri_i += 1
        try:
            async with websockets.connect(
                uri,
                origin=ORIGIN,
                additional_headers={
                    "Cookie": f"access_token={token}; session={token}",
                    "User-Agent": USER_AGENT,
                },
                ping_interval=None,
                ping_timeout=None,
                open_timeout=15,
                max_size=8 * 1024 * 1024,
                close_timeout=3,
            ) as ws:
                await _session_init(ws, light=True)
                await ws.send(
                    _fmt(
                        E_SUBSCRIBE_EVENTS,
                        [1, 10, 55, 95, 1030, 1032, 1033, 1034, 1037, 1038, 1039, E_ASSET_INFO],
                    )
                )
                # Trading windows for the whole book: which pairs are closed,
                # and when each one stops trading next.
                await _ask_windows(ws, state, names, now=time.time())
                # Do NOT SELECT the whole book: OT streams e:1 for only
                # ~2 SELECTed pairs per socket, so selecting 76 pairs leaves
                # the first two live and the rest frozen on warm cache (the
                # old `live=2/76` scan). Scan prices come from rotating 5s
                # candle polls; SELECT is reserved for WATCH/FOCUS/place.
                await ws.send(_fmt(E_PING, {}))
                last_ping = time.time()
                last_status = 0.0
                last_hunt = 0.0
                last_seat = 0.0
                last_resub = time.time()
                last_focus_feed = 0.0
                last_focus_reselect = 0.0
                last_scan_wake = 0.0
                last_scan_poll = 0.0
                last_hist_poll = 0.0
                last_tape_persist = time.time()
                scan_poll_i = 0
                was_focus = False
                connected_at = time.time()
                last_rx = connected_at
                last_focus_candle = 0.0

                def _sync_focus_ui() -> None:
                    nonlocal live_ui, was_focus
                    if state.focus is not None:
                        dash = _focus_dashboard(state)
                        if live_ui is None:
                            live_ui = Live(
                                dash,
                                console=console,
                                refresh_per_second=16,
                                transient=False,
                            )
                            live_ui.start()
                        else:
                            live_ui.update(dash)
                        was_focus = True
                    elif state.watch is not None:
                        dash = _watch_dashboard(state)
                        if live_ui is None:
                            live_ui = Live(
                                dash,
                                console=console,
                                refresh_per_second=8,
                                transient=False,
                            )
                            live_ui.start()
                        else:
                            live_ui.update(dash)
                        was_focus = True
                    elif was_focus and live_ui is not None:
                        live_ui.stop()
                        live_ui = None
                        was_focus = False

                while True:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.15)
                        last_rx = time.time()
                    except asyncio.TimeoutError:
                        now = time.time()
                        e1_ts = (
                            state.last_e1_ts.get(state.focus.ticker)
                            if state.focus is not None
                            else None
                        )
                        e1_age = None if e1_ts is None else now - e1_ts
                        candle_age = (
                            _scan_age_s(state, state.focus.ticker, now=now)
                            if state.focus is not None
                            else None
                        )
                        quote_alive = (
                            e1_age is not None and e1_age < FOCUS_QUOTE_DEAD_S
                        ) or (candle_age is not None and candle_age < FOCUS_QUOTE_DEAD_S)
                        # A silent or closed focus pair is asked about every
                        # 30s, so a close and a reopen are both seen quickly.
                        ask_every = (
                            30.0
                            if state.focus is not None
                            and (state.focus.closed_since or not quote_alive)
                            else WINDOW_REFRESH_S
                        )
                        if now - state.windows_asked_at >= ask_every:
                            await _ask_windows(ws, state, names, now=now)
                        focus_closed = _sync_focus_market(
                            state, now=now, quote_alive=quote_alive
                        )
                        if state.focus is None or quote_alive:
                            state.focus_dead_n = 0
                        dead = _feed_should_reconnect(
                            now=now,
                            last_rx=last_rx,
                            connected_at=connected_at,
                            focus_open=state.focus is not None,
                            e1_age_s=e1_age,
                            candle_age_s=candle_age,
                            focus_market_closed=focus_closed,
                        )
                        if dead and dead.startswith("focus has no tick"):
                            # Olymp Trade has not said the market is closed,
                            # yet new sockets keep coming back just as quiet.
                            # Ask for the window and stop hammering.
                            if state.focus_dead_n >= 3 and now < state.focus_dead_retry_at:
                                dead = None
                            else:
                                state.focus_dead_n += 1
                                if state.focus_dead_n >= 3:
                                    state.focus_dead_retry_at = now + 5 * 60.0
                                if state.focus_dead_n == 3:
                                    console.print(
                                        "[yellow]focus quote still silent after 3 "
                                        "reconnects — retrying every 5m[/]"
                                    )
                                    _log(
                                        "feed_backoff",
                                        ticker=state.focus.ticker if state.focus else None,
                                        retry_s=300,
                                    )
                        if dead:
                            _log(
                                "feed_dead",
                                reason=dead,
                                ticker=None if state.focus is None else state.focus.ticker,
                                e1_age_s=None if e1_age is None else round(e1_age, 1),
                                candle_age_s=None if candle_age is None else round(candle_age, 1),
                            )
                            console.print(f"[yellow]feed dead — {dead}; reconnecting[/]")
                            raise ConnectionError(dead)
                        if now - last_ping >= PING_EVERY_S:
                            await ws.send(_fmt(E_PING, {}))
                            last_ping = now
                        if (
                            state.focus is not None
                            and now - last_focus_feed >= FOCUS_FEED_EVERY_S
                        ):
                            have_e1 = _have_post_open_e1(
                                state, state.focus, max_age_s=5.0, now=now
                            )
                            do_reselect = (
                                not have_e1
                                and now - last_focus_reselect >= FOCUS_RESELECT_EVERY_S
                            )
                            try:
                                await _pump_focus_feed(
                                    ws,
                                    state.focus.ticker,
                                    tick_fresh=have_e1,
                                    reselect=do_reselect,
                                )
                            except Exception:  # noqa: BLE001
                                pass
                            last_focus_feed = now
                            if do_reselect:
                                last_focus_reselect = now
                        # Backup price for the open trade. e:1 can die while
                        # the socket still looks up; a 5s candle is enough
                        # for the card and the local stop.
                        if (
                            state.focus is not None
                            and now - last_focus_candle >= SCAN_POLL_EVERY_S
                        ):
                            await _poll_scan_candles(ws, [state.focus.ticker])
                            last_focus_candle = now
                        # SCAN: rotating 5s-candle polls keep every pair's
                        # scan price fresh. Seats/watch are polled every
                        # cycle; the rest of the book rotates through the
                        # remaining slots. No SELECT here — that would evict
                        # the WATCH/FOCUS pair's e:1 tick stream.
                        if (
                            state.focus is None
                            and not state.placing
                            and now - last_scan_poll >= SCAN_POLL_EVERY_S
                        ):
                            skip_u = _unavailable_skip(state)
                            always: list[str] = []
                            if state.watch is not None:
                                always.append(state.watch.ticker)
                            # Seats only — last_hunt duplicates them and
                            # used to eat the rotation slots, leaving
                            # non-seat (mostly FX) pairs unpolled for
                            # ~2min at a time so they read as cache/Stale.
                            for item in list(state.seats)[:6]:
                                t = str(item.get("ticker") or "")
                                if t and t not in always and t not in skip_u:
                                    always.append(t)
                            rest = [
                                n
                                for n in names
                                if n not in always and n not in skip_u
                            ]
                            batch = list(always[:SCAN_POLL_BATCH])
                            slots = SCAN_POLL_BATCH - len(batch)
                            if slots > 0 and rest:
                                start = scan_poll_i % len(rest)
                                batch += [
                                    rest[(start + i) % len(rest)]
                                    for i in range(min(slots, len(rest)))
                                ]
                                scan_poll_i += slots
                            try:
                                await _poll_scan_candles(ws, batch)
                            except Exception:  # noqa: BLE001
                                pass
                            last_scan_poll = now
                            last_scan_wake = now
                        if now - last_hist_poll >= HIST_POLL_EVERY_S:
                            hist_pair = (
                                state.focus.ticker
                                if state.focus is not None
                                else (
                                    state.watch.ticker if state.watch is not None else None
                                )
                            )
                            if hist_pair:
                                try:
                                    await _poll_1m_hist(ws, hist_pair)
                                except Exception:  # noqa: BLE001
                                    pass
                            last_hist_poll = now
                        if state.last_any_tick and now - state.last_any_tick >= RESUB_SILENCE_S:
                            if now - last_resub >= RESUB_SILENCE_S:
                                if state.focus is not None:
                                    await _pump_focus_feed(ws, state.focus.ticker)
                                elif state.watch is not None:
                                    await _pump_focus_feed(ws, state.watch.ticker)
                                else:
                                    revive = ["XAUUSD", "XAGUSD", "EURUSD", "ETHUSD"]
                                    skip_u = _unavailable_skip(state)
                                    for item in list(state.seats)[:4] + list(state.last_hunt)[:4]:
                                        t = str(item.get("ticker") or "")
                                        if t and t not in revive and t not in skip_u:
                                            revive.append(t)
                                    revive = [
                                        p
                                        for p in revive
                                        if p in wanted and p not in skip_u
                                    ]
                                    try:
                                        await _poll_scan_candles(ws, revive)
                                    except Exception:  # noqa: BLE001
                                        pass
                                last_resub = now
                                if live_ui is None:
                                    console.print(
                                        "[dim]re-wake feeds (silence) — "
                                        "stocks use candles, not e:1[/]"
                                    )
                        if state.focus is not None:
                            if now - last_status >= FOCUS_STATUS_EVERY_S:
                                _sync_focus_ui()
                                last_status = now
                        elif state.watch is not None:
                            if now - last_status >= FOCUS_STATUS_EVERY_S:
                                _sync_focus_ui()
                                last_status = now
                        elif now - last_status >= STATUS_EVERY_S:
                            console.print(f"[dim]{_status_line(state, names)}[/]")
                            last_status = now
                        _expire_unconfirmed_adopt(state)
                        # Grow the lab tape: write closed 1m bars built from
                        # live ticks/candles back to the cache (OT serves only
                        # ~10h per history request, so this is how the
                        # backtest sample gets longer than a few days).
                        if now - last_tape_persist >= TAPE_PERSIST_EVERY_S:
                            try:
                                n_new = persist_closed_bars(state.hist, now=now)
                                if n_new:
                                    _log("tape_persist", bars=n_new)
                            except Exception as exc:  # noqa: BLE001
                                _log("tape_persist_fail", error=str(exc)[:200])
                            last_tape_persist = now
                        if now - last_news >= 6 * 3600.0:
                            try:
                                await asyncio.to_thread(refresh_calendar, force=True)
                            except Exception:  # noqa: BLE001
                                pass
                            last_news = now
                        if now - state.commission_asked_at >= COMMISSION_REFRESH_S:
                            # Its own short socket, off the main loop: the
                            # open trade keeps being watched while it reads.
                            state.commission_asked_at = now
                            state.commission_task = asyncio.create_task(
                                _refresh_commissions(state)
                            )
                        # A closed market takes no order: no close, no modify.
                        # The broker holds the stop until it reopens.
                        if state.focus is not None and not focus_closed:
                            await _ensure_ot_stops(state, trader)
                            await _maybe_close_flat(state, trader)
                            if state.focus is not None:
                                await _maybe_news_exit(state, trader)
                            if state.focus is not None:
                                await _maybe_flip_exit(state, trader)
                            if state.focus is not None:
                                await _maybe_time_stop(state, trader)
                            if state.focus is not None:
                                await _maybe_stagnation_exit(state, trader)
                        can_hunt, _why = _can_open(state)
                        # --- Rank → WATCH top → open or rotate (FT-style) ---
                        if can_hunt and now - last_hunt >= HUNT_BOOK_EVERY_S:
                            skip = _unavailable_skip(state)
                            snap = hunt_snapshot(
                                state.hist, skip=skip, seat_n=HUNT_SEAT_N, now=now
                            )
                            state.last_hunt = snap["top"]
                            state.seats = snap.get("seats") or []
                            pool = list(snap["top"]) + list(state.seats)
                            if snap.get("shadow"):
                                try:
                                    await _shadow_pass(
                                        state, ws, snap["shadow"], now=now
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    _log("shadow_fail", error=str(exc)[:200])
                            if snap["qualifying"]:
                                # Fully armed setups place; otherwise park a watch.
                                opened = await _try_open_ranked(
                                    state,
                                    snap["top"],
                                    prefs,
                                    trader,
                                    ws,
                                    label="Hunt",
                                )
                                if opened:
                                    last_focus_feed = time.time()
                                    last_focus_reselect = last_focus_feed
                                    _sync_focus_ui()
                                elif state.watch is None:
                                    pick = _pick_watch_candidate(
                                        state, pool, skip=skip
                                    )
                                    if pick:
                                        _set_watch(
                                            state, pick, why="book: after defer"
                                        )
                                        _sync_focus_ui()
                            else:
                                idle = snap.get("idle") or {}
                                c = idle.get("counts") or {}
                                skip_n = len(skip)
                                seat_bits = _seat_px_bits(
                                    state,
                                    [
                                        str(it.get("ticker") or "")
                                        for it in list(state.seats)[:6]
                                    ],
                                )
                                stale_n = len(snap.get("skipped_stale") or [])
                                from forex.memory import gate_status

                                gate_txt = (
                                    ""
                                    if gate_status()["open"]
                                    else "GATE CLOSED (no entries) · "
                                )
                                console.print(
                                    f"[dim]{gate_txt}Book scan {snap['pairs_scanned']} "
                                    f"· {snap.get('session', '')} "
                                    f"· near={snap.get('near_ready', 0)} "
                                    f"· lab={c.get('lab_block', 0)} "
                                    f"· wrong={c.get('wrong_regime', 0)} "
                                    f"· pattern={c.get('no_pattern', 0)} "
                                    f"· skip={skip_n} · closed={stale_n} "
                                    f"· opens={state.stats.opens}/{MAX_TRADES_PER_DAY}"
                                    + (f" · {seat_bits}" if seat_bits else "")
                                    + "[/]"
                                )
                                pick = _pick_watch_candidate(state, pool, skip=skip)
                                armed = (
                                    state.watch is not None
                                    and "bar_close" in state.watch.missing
                                )
                                if armed:
                                    # Closed-bar confirmation: an ARMED seat
                                    # waits for its candle to close; the 30s
                                    # book re-rank must not displace it
                                    # (XAGUSD was dropped 60s before its bar
                                    # closed on the first live run).
                                    mine = next(
                                        (
                                            it
                                            for it in pool
                                            if str(it.get("ticker")) == state.watch.ticker
                                        ),
                                        None,
                                    )
                                    if mine is not None:
                                        _refresh_watch_from_item(state, mine)
                                elif pick is None:
                                    _clear_watch(state, why="book empty")
                                    _sync_focus_ui()
                                elif (
                                    state.watch is None
                                    or state.watch.ticker != str(pick["ticker"])
                                ):
                                    _set_watch(state, pick, why="book rank #1")
                                    _sync_focus_ui()
                                else:
                                    _refresh_watch_from_item(state, pick)
                            last_hunt = now
                            last_seat = now
                        # Watch seat: pump feed, re-score often, open or rotate.
                        elif can_hunt and state.watch is not None:
                            w = state.watch
                            if now - last_focus_feed >= FOCUS_FEED_EVERY_S:
                                # Only a real post-open / recent e:1 counts as tick_fresh.
                                e1 = state.last_e1_ts.get(w.ticker)
                                w_tick_fresh = (
                                    e1 is not None and (now - e1) < 5.0
                                )
                                w_reselect = (
                                    not w_tick_fresh
                                    and now - last_focus_reselect >= FOCUS_RESELECT_EVERY_S
                                )
                                try:
                                    await _pump_focus_feed(
                                        ws,
                                        w.ticker,
                                        tick_fresh=w_tick_fresh,
                                        reselect=w_reselect,
                                    )
                                except Exception:  # noqa: BLE001
                                    pass
                                last_focus_feed = now
                                if w_reselect:
                                    last_focus_reselect = now
                            if now - last_seat >= WATCH_RESCORE_EVERY_S:
                                skip = _unavailable_skip(state)
                                tickers = [w.ticker] + [
                                    str(it["ticker"])
                                    for it in state.seats
                                    if it.get("ticker") and it["ticker"] != w.ticker
                                ]
                                refreshed = rescore_tickers(
                                    state.hist,
                                    tickers[: HUNT_SEAT_N + 2],
                                    skip=skip,
                                    now=now,
                                )
                                ready = [
                                    it for it in refreshed if it.get("qualifies")
                                ]
                                shadows = [it for it in refreshed if it.get("shadow")]
                                if shadows:
                                    try:
                                        await _shadow_pass(
                                            state, ws, shadows, now=now
                                        )
                                    except Exception as exc:  # noqa: BLE001
                                        _log("shadow_fail", error=str(exc)[:200])
                                # Update bench (non-qualifying).
                                state.seats = [
                                    it
                                    for it in refreshed
                                    if not it.get("qualifies")
                                    and str(it.get("ticker")) != w.ticker
                                ][:HUNT_SEAT_N]
                                # Refresh current watch from rescore.
                                mine = next(
                                    (
                                        it
                                        for it in refreshed
                                        if str(it.get("ticker")) == w.ticker
                                    ),
                                    None,
                                )
                                if mine is not None:
                                    if mine.get("qualifies"):
                                        opened = await _try_open_ranked(
                                            state,
                                            [mine],
                                            prefs,
                                            trader,
                                            ws,
                                            label="Watch→GO",
                                        )
                                        if opened:
                                            last_focus_feed = time.time()
                                            last_focus_reselect = last_focus_feed
                                            _sync_focus_ui()
                                            last_seat = now
                                            continue
                                    else:
                                        _refresh_watch_from_item(state, mine)
                                # Another seat armed while we waited — take it.
                                if ready and (
                                    mine is None
                                    or str(ready[0].get("ticker")) != w.ticker
                                ):
                                    opened = await _try_open_ranked(
                                        state,
                                        ready,
                                        prefs,
                                        trader,
                                        ws,
                                        label="Bench→GO",
                                    )
                                    if opened:
                                        last_focus_feed = time.time()
                                        last_focus_reselect = last_focus_feed
                                        _sync_focus_ui()
                                        last_seat = now
                                        continue
                                rotate, rwhy = _watch_should_rotate(state, now)
                                if rotate:
                                    pool = list(ready) + list(state.seats)
                                    # Force a fresh book if bench is thin.
                                    if len(state.seats) < 2:
                                        last_hunt = 0.0
                                    pick = _pick_watch_candidate(
                                        state, pool, skip=skip
                                    )
                                    if pick and str(pick.get("ticker")) != w.ticker:
                                        _set_watch(
                                            state, pick, why=f"rotate: {rwhy}"
                                        )
                                    else:
                                        _clear_watch(state, why=f"rotate: {rwhy}")
                                        last_hunt = 0.0  # re-rank immediately
                                    _sync_focus_ui()
                                last_seat = now
                        # No watch yet — don't wait for the full book interval.
                        elif can_hunt and state.watch is None and now - last_hunt >= 8.0:
                            last_hunt = 0.0
                        continue
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    prev_focus = state.focus is not None
                    _ingest_ot_frames(state, raw, account_id)
                    now = time.time()
                    _ingest_windows(state, raw, now=now)
                    # OT's own mark (e:1030 price_current) also arms the local
                    # stop — not only our e:1 tick stream.
                    if (
                        state.focus is not None
                        and state.focus.price_current
                        and state.focus.pnl_updated_at >= now - 1.0
                    ):
                        await _maybe_local_stop(
                            state, trader, float(state.focus.price_current)
                        )
                        if state.focus is not None and state.focus.price_current:
                            await _maybe_trail_ot(
                                state, trader, float(state.focus.price_current)
                            )
                    if state.focus is not None:
                        tick_px = _parse_tick_q(raw, state.focus.ticker)
                        if tick_px is not None:
                            t = state.focus.ticker
                            if _apply_live_px(state, t, tick_px, source="tick", now=now, update_hist=True):
                                _update_focus_extremes(state.focus, tick_px)
                    elif state.watch is not None:
                        watch_px = _parse_tick_q(raw, state.watch.ticker)
                        if watch_px is not None:
                            _apply_live_px(
                                state,
                                state.watch.ticker,
                                watch_px,
                                source="tick",
                                now=now,
                                update_hist=True,
                            )
                    for pair, rows in _parse_history_candles(raw, wanted):
                        t = spot_ticker(pair)
                        if t not in wanted or not rows:
                            continue
                        # 1m history updates the hunt tape only.
                        state.hist[t] = _merge_1m_rows(state.hist.get(t), rows)
                        _note_official(state, t, rows, now=now)
                        last_row = rows[-1]
                        _apply_scan_px(
                            state,
                            t,
                            float(last_row["Close"]),
                            source="candle60",
                            bar_ts=float(last_row["ts"]),
                            now=now,
                            update_hist=False,
                        )
                    candle_ts = _candle5_bar_ts(raw)
                    for pair, price, _fmtp, src in _parse_prices(raw, wanted):
                        t = spot_ticker(pair)
                        if src == "candle":
                            if t in wanted and price > 0:
                                # Stamp with the bar's own time: a closed
                                # market answers 5s polls with its last
                                # candle, which must not read as "5s fresh"
                                # (NVDA/MSFT were parked on at 09:45 UTC).
                                _apply_scan_px(
                                    state,
                                    t,
                                    price,
                                    source="candle5",
                                    bar_ts=candle_ts.get(t),
                                    now=now,
                                )
                                if (
                                    state.focus is not None
                                    and state.focus.ticker == t
                                    and not _have_post_open_e1(
                                        state,
                                        state.focus,
                                        max_age_s=TICK_HOLDS_CANDLE_S,
                                        now=now,
                                    )
                                ):
                                    await _maybe_local_stop(state, trader, price)
                                    # The trail ran on e:1 ticks only. Silver
                                    # #370505136 was +1.2R at 09:10 on candle
                                    # quotes and the stop moved at 10:49, when
                                    # a tick finally arrived.
                                    c_age = _scan_age_s(state, t, now=now)
                                    if (
                                        state.focus is not None
                                        and c_age is not None
                                        and c_age <= PLACE_CANDLE_PX_MAX_AGE_S
                                    ):
                                        await _maybe_trail_ot(state, trader, price)
                            continue
                        if src != "tick":
                            continue
                        if t not in wanted:
                            continue
                        if price <= 0:
                            continue
                        applied = _apply_live_px(
                            state,
                            t,
                            price,
                            source="tick",
                            now=now,
                            update_hist=True,
                        )
                        if (
                            applied
                            and state.focus
                            and state.focus.ticker == t
                            and _update_focus_extremes(state.focus, price)
                        ):
                            _manage_paper_exit(state, t, price)
                            if state.focus is not None:
                                await _maybe_local_stop(state, trader, price)
                            if state.focus is not None:
                                await _maybe_trail_ot(state, trader, price)
                    # Refresh Live table on every WS frame while focused (ms feel).
                    if state.focus is not None or prev_focus:
                        _sync_focus_ui()
                        last_status = now
            if live_ui is not None:
                live_ui.stop()
                live_ui = None
        except asyncio.CancelledError:
            if live_ui is not None:
                live_ui.stop()
            raise
        except KeyboardInterrupt:
            if live_ui is not None:
                live_ui.stop()
            raise
        except Exception as exc:  # noqa: BLE001
            if live_ui is not None:
                try:
                    live_ui.stop()
                except Exception:  # noqa: BLE001
                    pass
                live_ui = None
            if is_ws_auth_error(exc):
                console.print("[red]AUTH FAIL — refresh forex/.ot_access_token[/]")
                return
            console.print(f"[yellow]WS reconnect: {exc}[/]")
            await asyncio.sleep(2)


def start_live(
    token: str,
    hist: dict[str, pd.DataFrame],
    prefs: DemoPrefs,
    trader: DemoForexTrader | None = None,
) -> None:
    try:
        asyncio.run(run_live(token, hist, prefs, trader))
    except KeyboardInterrupt:
        console.print("\n[dim]Live stop (Ctrl+C). Journal → fx_auto_trade.jsonl[/]")
