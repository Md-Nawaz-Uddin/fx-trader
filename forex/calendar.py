# AI-Generated Code - 2026-10-22 - Grok 4.7
"""Skip a 5-minute entry that lands on a high-impact release.

The week ahead comes from the public Forex Factory feed. Only High-impact
prints count, and only when that currency is actually in the pair. If the
feed is down, the last saved week is used; if there is no file, nothing
is blocked.
"""

from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime

from forex.config import DATA_DIR, NEWS_PAD_S

CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
CALENDAR_PATH = DATA_DIR / "fx_calendar.json"
NEWS_REFRESH_S = 6 * 3600.0
_QUOTES = ("USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF", "CNY")

# (epoch, currency, title)
_events: list[tuple[float, str, str]] = []
_loaded_at = 0.0


def currencies_for(ticker: str) -> set[str]:
    """Currencies whose High print can invalidate this symbol."""
    from forex.universe import asset_class_for, spot_ticker

    raw = spot_ticker(ticker).upper()
    klass = asset_class_for(raw)
    if klass == "fx" and len(raw) >= 6:
        return {raw[:3], raw[-3:]}
    for ccy in _QUOTES:
        if raw.endswith(ccy):
            return {ccy}
    if klass in {"stock", "etf", "index", "metal", "commodity"}:
        return {"USD"}
    return set()


def parse_events(rows: object) -> list[tuple[float, str, str]]:
    if not isinstance(rows, list):
        return []
    out: list[tuple[float, str, str]] = []
    for row in rows:
        if not isinstance(row, dict) or str(row.get("impact") or "") != "High":
            continue
        ccy = str(row.get("country") or "").upper()
        if ccy in {"", "ALL"}:
            continue
        try:
            at = datetime.fromisoformat(str(row.get("date") or "")).timestamp()
        except ValueError:
            continue
        out.append((at, ccy, str(row.get("title") or "release")))
    return out


def news_block(
    ticker: str,
    now: float,
    events: list[tuple[float, str, str]] | None = None,
    *,
    pad_s: float = NEWS_PAD_S,
) -> str | None:
    """Why this pair must not be entered, or None when the window is clear."""
    wanted = currencies_for(ticker)
    if not wanted:
        return None
    for at, ccy, title in events if events is not None else _events:
        if ccy not in wanted or abs(float(now) - at) > float(pad_s):
            continue
        mins = int(round((at - float(now)) / 60.0))
        if mins > 0:
            when = f"in {mins}m"
        elif mins < 0:
            when = f"{-mins}m ago"
        else:
            when = "now"
        return f"{ccy} {title} {when}"
    return None


def current_events() -> list[tuple[float, str, str]]:
    return list(_events)


def _read_file() -> list[tuple[float, str, str]]:
    try:
        rows = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return []
    return parse_events(rows)


def refresh_calendar(*, force: bool = False) -> list[tuple[float, str, str]]:
    """Load this week's High prints. Network at most once per NEWS_REFRESH_S."""
    global _events, _loaded_at
    now = time.time()
    if not force and _events and now - _loaded_at < NEWS_REFRESH_S:
        return list(_events)
    if not force and CALENDAR_PATH.is_file() and now - CALENDAR_PATH.stat().st_mtime < NEWS_REFRESH_S:
        _events = _read_file()
        _loaded_at = now
        return list(_events)
    try:
        req = urllib.request.Request(
            CALENDAR_URL, headers={"User-Agent": "forex-demo-calendar"}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = resp.read()
        rows = json.loads(raw.decode("utf-8"))
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CALENDAR_PATH.write_text(json.dumps(rows), encoding="utf-8")
        _events = parse_events(rows)
    except (OSError, ValueError, TypeError):
        _events = _read_file()
    _loaded_at = now
    return list(_events)
