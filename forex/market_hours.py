# AI-Generated Code - 2026-11-23 - Claude Fable 5.2
"""When each pair trades: Olymp Trade's own window (e:1054) and tape holes.

Olymp Trade publishes, per asset, whether it is locked and the next time
trading stops and resumes. One e:1054 request returns the whole catalog and
needs no SELECT, so the live socket can refresh it without evicting the tick
stream of the pair on WATCH or FOCUS.

On 2026-11-23 NQ was bought at 14:00:32 UTC and the market locked
(``locked_reason=schedule``) by 14:05. The runner read the silent quote as a
dead feed and reconnected 178 times in three hours.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from forex.config import TAPE_HOLE_MIN

E_ASSET_INFO = 1054
# Ask again this often; a schedule can change (early close, maintenance).
WINDOW_REFRESH_S = 5 * 60.0


@dataclass(frozen=True)
class PairWindow:
    pair: str
    locked: bool
    reason: str
    # Next time trading stops / resumes (epoch). None when Olymp Trade gives
    # no boundary, e.g. an asset that never closes.
    close_at: float | None
    open_at: float | None
    endless: bool
    seen_at: float


def _epoch(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out > 0 else None


def window_from_item(item: dict[str, Any], *, now: float) -> PairWindow | None:
    pair = str(item.get("id") or "").upper()
    if not pair:
        return None
    reason = str(item.get("locked_trading_reason") or item.get("locked_reason") or "")
    locked = bool(item.get("locked_trading")) or bool(item.get("locked")) or bool(reason)
    # The *_trading boundaries are when orders stop and resume (a few minutes
    # inside the quote window). Fall back to the quote window.
    close_at = _epoch(item.get("time_close_trading")) or _epoch(item.get("time_close"))
    open_at = _epoch(item.get("time_open_trading")) or _epoch(item.get("time_open"))
    return PairWindow(
        pair=pair,
        locked=locked,
        reason=reason,
        close_at=close_at,
        open_at=open_at,
        endless=bool(item.get("is_endless")),
        seen_at=float(now),
    )


def parse_asset_info(raw: str, *, now: float) -> list[PairWindow]:
    """Every pair window carried by an e:1054 frame. Empty for other frames."""
    if "1054" not in raw:
        return []
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return []
    out: list[PairWindow] = []
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict) or msg.get("e") != E_ASSET_INFO:
            continue
        for item in msg.get("d") or []:
            if isinstance(item, dict):
                win = window_from_item(item, now=now)
                if win is not None:
                    out.append(win)
    return out


def is_closed(win: PairWindow | None, now: float) -> bool | None:
    """True when the pair is closed now, False when open, None when unknown.

    The snapshot is carried forward on its own boundaries: a pair that was
    open stays open until ``close_at``; a locked pair stays closed until
    ``open_at``. Past those the answer is unknown until the next refresh.
    """
    if win is None:
        return None
    if win.locked:
        if win.open_at is not None and now >= win.open_at:
            return None
        return True
    if win.endless or win.close_at is None:
        return False
    if now < win.close_at:
        return False
    if win.open_at is not None and win.open_at > win.close_at and now < win.open_at:
        return True
    return None


def seconds_to_close(win: PairWindow | None, now: float) -> float | None:
    """Seconds of trading left before the next close. None when unknown."""
    state = is_closed(win, now)
    if state is None or win is None:
        return None
    if state:
        return 0.0
    if win.endless or win.close_at is None:
        return float("inf")
    return max(0.0, win.close_at - now)


def reopen_text(win: PairWindow | None) -> str:
    if win is None or win.open_at is None:
        return "reopen time unknown"
    when = datetime.fromtimestamp(win.open_at, tz=timezone.utc)
    return f"reopens {when:%a %H:%M} UTC"


# Olymp Trade quotes FX and metals 01:00–13:00 on this clock, summer and
# winter (06:00–18:00 UTC in November, 05:00–17:00 UTC in October; in the
# week of 26–30 Oct 2026, after Europe's clock change and before America's,
# the stop stayed at 17:00 UTC, so the clock is New York's). Its e:1054
# window does not report that daily stop: on 2026-11-23 at 18:04 UTC EURUSD
# and XAUUSD read "open" there while the last candle was 17:59 and no quote
# arrived. The stop is learned from the official candles instead.
SESSION_TZ = "America/New_York"


@dataclass(frozen=True)
class PairSession:
    """Daily quote hours of a pair on the ``SESSION_TZ`` clock."""

    pair: str
    open_min: int | None  # first quoted minute of the day; None when not stable
    close_min: int  # minute after the last quoted one
    days: int
    share: float
    # Local weekdays the pair quoted on (Monday is 0). Empty means any day.
    weekdays: tuple[int, ...] = ()


def learn_sessions(
    histories: dict[str, pd.DataFrame],
    *,
    days: int = 20,
    min_share: float = 0.8,
) -> dict[str, PairSession]:
    """Pairs whose candles stop at the same local minute nearly every day.

    A pair that quotes through local midnight (crypto, index futures) has no
    daily stop here; its closes come from e:1054.
    """
    out: dict[str, PairSession] = {}
    for pair, df in histories.items():
        if df is None or len(df) < 600:
            continue
        idx = pd.DatetimeIndex(df.index)
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        local = idx.tz_convert(SESSION_TZ)
        mins = (local.hour * 60 + local.minute).to_numpy()
        frame = pd.DataFrame({"day": local.normalize(), "m": mins})
        grouped = frame.groupby("day")["m"].agg(["min", "max", "count"])
        grouped = grouped[grouped["count"] >= 60].tail(int(days))
        if len(grouped) < 5:
            continue
        last = grouped["max"].value_counts()
        close_mode, close_n = int(last.index[0]), int(last.iloc[0])
        share = close_n / len(grouped)
        if close_mode >= 1435 or share < float(min_share):
            continue
        first = grouped["min"].value_counts()
        open_mode, open_n = int(first.index[0]), int(first.iloc[0])
        weekdays = sorted({int(pd.Timestamp(v).weekday()) for v in grouped.index})
        out[str(pair)] = PairSession(
            pair=str(pair),
            open_min=open_mode if open_n / len(grouped) >= float(min_share) else None,
            close_min=close_mode + 1,
            days=int(len(grouped)),
            share=round(share, 3),
            weekdays=tuple(weekdays),
        )
    return out


def session_bounds(sess: PairSession, now: float) -> tuple[bool, float, float | None]:
    """(inside the daily session, epoch it stops today, epoch it next starts)."""
    from datetime import timedelta
    from zoneinfo import ZoneInfo

    tz = ZoneInfo(SESSION_TZ)
    here = datetime.fromtimestamp(float(now), tz=tz)
    midnight = here.replace(hour=0, minute=0, second=0, microsecond=0)

    def at(day: datetime, minute: int) -> float:
        # Built on the local calendar, so a clock change keeps 13:00 at 13:00.
        return day.replace(hour=minute // 60, minute=minute % 60).timestamp()

    def trades_on(day: datetime) -> bool:
        return not sess.weekdays or day.weekday() in sess.weekdays

    def next_day() -> datetime:
        for k in range(1, 8):
            day = (midnight + timedelta(days=k)).replace(hour=0, minute=0)
            if trades_on(day):
                return day
        return midnight + timedelta(days=1)

    close_today = at(midnight, min(int(sess.close_min), 1439))
    open_min = sess.open_min
    open_today = at(midnight, int(open_min)) if open_min is not None else None
    open_next = at(next_day(), int(open_min)) if open_min is not None else None
    if not trades_on(midnight) or now >= close_today:
        return False, close_today, open_next
    if open_today is not None and now < open_today:
        return False, close_today, open_today
    return True, close_today, open_next


def effective_window(
    win: PairWindow | None, sess: PairSession | None, now: float
) -> PairWindow | None:
    """Olymp Trade's window with the learned daily quote stop folded in.

    Whichever stop comes first wins. Outside the learned hours the pair reads
    closed (``reason="session"``) until its next start.
    """
    if sess is None:
        return win
    if win is not None and is_closed(win, now) is True:
        return win
    inside, close_at, open_next = session_bounds(sess, now)
    if not inside:
        return PairWindow(
            pair=sess.pair,
            locked=True,
            reason="session",
            close_at=None,
            open_at=open_next,
            endless=False,
            seen_at=float(now),
        )
    if (
        win is not None
        and not win.endless
        and win.close_at is not None
        and now < win.close_at <= close_at
    ):
        return win
    return PairWindow(
        pair=sess.pair,
        locked=False,
        reason="",
        close_at=close_at,
        open_at=open_next,
        endless=False,
        seen_at=float(now),
    )


def save_sessions(sessions: dict[str, PairSession], path: Any) -> None:
    payload = {
        "tz": SESSION_TZ,
        "learned_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pairs": {
            p: {
                "open_min": s.open_min,
                "close_min": s.close_min,
                "days": s.days,
                "share": s.share,
                "weekdays": list(s.weekdays),
            }
            for p, s in sorted(sessions.items())
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")


def load_sessions(path: Any) -> dict[str, PairSession]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if str(data.get("tz") or "") != SESSION_TZ:
        return {}
    out: dict[str, PairSession] = {}
    for pair, row in (data.get("pairs") or {}).items():
        try:
            out[str(pair)] = PairSession(
                pair=str(pair),
                open_min=None if row.get("open_min") is None else int(row["open_min"]),
                close_min=int(row["close_min"]),
                days=int(row.get("days") or 0),
                share=float(row.get("share") or 0.0),
                weekdays=tuple(int(x) for x in (row.get("weekdays") or [])),
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out


def tape_runs(
    df_1m: pd.DataFrame, hole_min: float = TAPE_HOLE_MIN
) -> tuple[np.ndarray, np.ndarray]:
    """Where the tape stops and starts, per 1m row.

    Returns ``(last_open, run_start)``: the position of the last bar before
    the next hole, and the position of the first bar after the previous one.
    A hole is ``hole_min`` minutes with no bar — the market closed, or the
    cache simply has no data there. Either way no trade can be walked
    through it: on 2026-11-07 the gate's whole +0.09R came from 53 trades
    carried across a hole (+0.64R each) while the 130 on continuous tape
    were −0.13R.
    """
    n = len(df_1m)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    idx = pd.DatetimeIndex(df_1m.index)
    minutes = idx.as_unit("s").asi8 // 60
    breaks = np.where(np.diff(minutes) > float(hole_min))[0]
    pos = np.arange(n)
    ends = np.append(breaks, n - 1)
    starts = np.append(0, breaks + 1)
    last_open = ends[np.searchsorted(ends, pos, side="left")]
    run_start = starts[np.searchsorted(starts, pos, side="right") - 1]
    return last_open.astype(np.int64), run_start.astype(np.int64)


def tape_open_minutes(df_1m: pd.DataFrame | None, hole_min: float = TAPE_HOLE_MIN) -> int:
    """1m bars of unbroken tape ending at the newest bar."""
    if df_1m is None or len(df_1m) == 0:
        return 0
    _last, run_start = tape_runs(df_1m, hole_min)
    return int(len(df_1m) - 1 - int(run_start[-1]))
