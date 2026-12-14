# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Isolated Olymp Trade *Forex* (spot) 1m cache. Never FT OTC bars."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
from rich.console import Console

from forex.config import CACHE_DIR, MIN_WARM_1M, ROOT
from forex.ot_token import is_token_expired, load_token
from forex.universe import search_jobs

console = Console()
MARKET = "forex"


def rows_to_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.drop(columns=["ts"], errors="ignore")
    df.index.name = "Datetime"
    return df.sort_index()


def _meta_path() -> Path:
    return CACHE_DIR / "_meta.json"


def _is_forex_cache() -> bool:
    path = _meta_path()
    if not path.is_file():
        return False
    try:
        meta = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return str(meta.get("market") or "") == MARKET


def _read_dir(path: Path) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if not path.is_dir():
        return out
    for p in sorted(path.glob("*.json")):
        if p.name.startswith("_"):
            continue
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        df = rows_to_df(rows)
        if len(df) >= MIN_WARM_1M + 2:
            out[p.stem] = df
    return out


def load_cache() -> dict[str, pd.DataFrame]:
    """Load spot-Forex bars only. Does not copy the FT OTC tape."""
    if not _is_forex_cache():
        return {}
    return _read_dir(CACHE_DIR)


def persist_closed_bars(
    hist: dict[str, pd.DataFrame],
    *,
    now: float | None = None,
    cache_dir: Path | None = None,
) -> int:
    """Merge the live-built 1m tape back into the cache (closed bars only).

    OT serves only ~600 bars (≈10h) per history request, so the lab tape only
    grows if someone keeps fetching. The live loop folds every tick / 5s
    candle into ``state.hist``; writing those closed minutes back means each
    session the bot runs lengthens the backtest sample for the next lab.
    Returns the number of new bars written.
    """
    cache_dir = cache_dir or CACHE_DIR
    if not cache_dir.is_dir():
        return 0
    ts_now = time.time() if now is None else float(now)
    cur_minute = int(ts_now // 60) * 60
    written = 0
    for ticker, df in hist.items():
        if df is None or df.empty:
            continue
        path = cache_dir / f"{ticker}.json"
        try:
            rows = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        except (OSError, json.JSONDecodeError):
            rows = []
        merged = {int(r["ts"]): r for r in rows if isinstance(r, dict) and r.get("ts") is not None}
        before = len(merged)
        idx = df.index
        if idx.tz is None:
            idx = idx.tz_localize("UTC")
        for ts, row in zip(idx, df.itertuples(index=False), strict=False):
            epoch = int(ts.timestamp())
            if epoch >= cur_minute or epoch in merged:
                continue  # forming minute, or already on disk
            merged[epoch] = {
                "ts": epoch,
                "Open": float(row.Open),
                "High": float(row.High),
                "Low": float(row.Low),
                "Close": float(row.Close),
                "Volume": float(getattr(row, "Volume", 0.0) or 0.0),
            }
        if len(merged) == before:
            continue
        path.write_text(json.dumps([merged[k] for k in sorted(merged)]), encoding="utf-8")
        written += len(merged) - before
    return written


def newest_bar_age_s(hist: dict[str, pd.DataFrame]) -> float | None:
    """Age of the newest cached 1m bar across the book (None if empty).

    Bar *count* is not freshness: the 2026-10-20 incident ran a full hunt
    on a 758h-old tape because warm checks only counted bars.
    """
    newest: float | None = None
    for df in hist.values():
        if df is None or len(df) == 0:
            continue
        try:
            ts = float(df.index[-1].timestamp())
        except Exception:  # noqa: BLE001
            continue
        if newest is None or ts > newest:
            newest = ts
    if newest is None:
        return None
    return max(0.0, time.time() - newest)


def fetch_histories(*, force: bool = False, history_pages: int = 6) -> dict[str, pd.DataFrame]:
    """Pull OT Forex (spot) 1m history — ids like EURUSD, never EURUSD_OTC."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = _meta_path()
    if not force and _is_forex_cache() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            age = time.time() - float(meta.get("fetched_at", 0))
            if age < 1800:
                out = _read_dir(CACHE_DIR)
                if out:
                    console.print(
                        f"[dim]Forex spot cache ({len(out)} pairs, age {age / 60:.0f}m)[/]"
                    )
                    return out
        except Exception:  # noqa: BLE001
            pass

    tok = load_token()
    if not tok:
        console.print(
            f"[yellow]No Forex token at {ROOT / '.ot_access_token'}[/]\n"
            "[dim]Copy your OT access_token into that file (keep it out of git).[/]"
        )
        return load_cache()
    if is_token_expired(tok):
        console.print("[red]Forex access_token expired — paste a fresh one into forex/.ot_access_token[/]")
        return load_cache()

    from ot_ws_feed import fetch_watchlist_histories

    jobs = search_jobs()
    console.print(
        f"[cyan]Fetching OT Forex/CFD 1m history[/] · {len(jobs)} assets "
        "(FX, stocks, metals, crypto, …) · not FT OTC"
    )
    raw = fetch_watchlist_histories(
        tok,
        jobs,
        per_pair_timeout_s=3.5,
        history_pages=max(1, history_pages),
        on_status=lambda m: console.print(f"[dim]{m}[/]"),
    )
    out: dict[str, pd.DataFrame] = {}
    for ticker, rows in raw.items():
        cache_path = CACHE_DIR / f"{ticker}.json"
        merged = {int(row["ts"]): row for row in rows if row.get("ts") is not None}
        # Only merge prior *Forex* files, never leftover FT OTC json.
        if _is_forex_cache() and cache_path.is_file():
            try:
                for row in json.loads(cache_path.read_text(encoding="utf-8")):
                    if row.get("ts") is not None:
                        merged[int(row["ts"])] = row
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                pass
        merged_rows = [merged[ts] for ts in sorted(merged)]
        cache_path.write_text(json.dumps(merged_rows), encoding="utf-8")
        df = rows_to_df(merged_rows)
        if len(df) >= MIN_WARM_1M + 2:
            out[ticker] = df
    bars = sum(len(d) for d in out.values())
    meta_path.write_text(
        json.dumps(
            {
                "fetched_at": time.time(),
                "pairs": len(out),
                "bars": bars,
                "market": MARKET,
                "note": "Olymp Trade Forex/CFD spot — not Fixed Time OTC",
            }
        ),
        encoding="utf-8",
    )
    console.print(
        f"[green]Forex spot cache ready[/] · {len(out)} pairs · {bars} bars "
        f"→ {CACHE_DIR.name}"
    )
    return out
