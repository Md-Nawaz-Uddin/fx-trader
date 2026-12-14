# AI-Generated Code - 2026-11-23 - Claude Fable 5.2
"""Fill the lab tape with Olymp Trade's own closed 1m candles.

  python -m forex.backfill              # 365 days, every hunt pair
  python -m forex.backfill --days 730   # deeper
  python -m forex.backfill --pairs EURUSD,XAUUSD

Read-only: it asks for chart history (e:10) and nothing else. No order, no
account call. Olymp Trade answers 600 bars per request ending at ``to`` and
serves at least two years back (probed 2026-11-23), so the walk is: ask for
the page ending now, then the page ending one minute before its oldest bar,
until the wanted depth. A second run only fetches what is new and what is
deeper than the store already holds.
"""

from __future__ import annotations

import argparse
import asyncio
import time
from datetime import datetime, timezone

from rich.console import Console

from forex import tape
from forex.ot_token import is_token_expired, load_token
from forex.universe import search_jobs

console = Console()
PAGE_BARS = 600
BAR_S = 60


def _fmt_ts(ts: int | float | None) -> str:
    if not ts:
        return "—"
    return datetime.fromtimestamp(float(ts), timezone.utc).strftime("%Y-%m-%d %H:%M")


def next_to(
    page_oldest: int,
    stored: tuple[int, int, int] | None,
    start_ts: int,
) -> int | None:
    """Where the next (older) page must end, or None when the walk is done.

    ``stored`` is the span already on disk. Once the walk reaches its newest
    bar it jumps to just before its oldest bar instead of re-reading it.
    """
    to = int(page_oldest) - BAR_S
    if stored is not None and stored[0] <= to <= stored[1]:
        to = stored[0] - BAR_S
    if to < start_ts:
        return None
    return to


async def _page(ws, alias: str, to_ts: int, *, wait_s: float = 4.0) -> list[dict]:
    """One page of closed 1m candles ending at or before ``to_ts``."""
    from ot_ws_feed import E_GET_CANDLES, _fmt, _parse_history_candles

    await ws.send(
        _fmt(
            E_GET_CANDLES,
            [
                {
                    "pair": alias,
                    "size": BAR_S,
                    "to": int(to_ts),
                    "solid": True,
                    "count": PAGE_BARS,
                }
            ],
        )
    )
    deadline = time.time() + wait_s
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
        except asyncio.TimeoutError:
            continue
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        for _pair, rows in _parse_history_candles(raw, {alias}):
            rows = [r for r in rows if r.get("ts") is not None]
            if not rows:
                continue
            newest = max(int(r["ts"]) for r in rows)
            # An answer to an earlier (newer) request is not this page.
            if newest > int(to_ts) + BAR_S:
                continue
            return sorted(rows, key=lambda r: int(r["ts"]))
    return []


async def _connect(token: str):
    import websockets
    from ot_ws_feed import ORIGIN, USER_AGENT, WS_URIS, _session_init

    ws = await websockets.connect(
        WS_URIS[0],
        origin=ORIGIN,
        additional_headers={
            "Cookie": f"access_token={token}; session={token}",
            "User-Agent": USER_AGENT,
        },
        ping_interval=None,
        ping_timeout=None,
        open_timeout=12,
        max_size=8 * 1024 * 1024,
        close_timeout=2,
    )
    await _session_init(ws, light=False)
    return ws


async def _walk_pair(
    ws,
    ticker: str,
    aliases: list[str],
    *,
    start_ts: int,
    sleep_s: float,
) -> dict:
    """Fetch one pair back to ``start_ts``. Returns a small status dict."""
    from ot_ws_feed import E_PING, _fmt, _subscribe

    stored = tape.span(ticker)
    now = int(time.time())
    alias = ""
    first: list[dict] = []
    for cand in (aliases or [ticker])[:3]:
        first = await _page(ws, cand, now, wait_s=3.0)
        if not first:
            # Some ids answer history only after the asset is selected.
            await _subscribe(ws, [cand])
            first = await _page(ws, cand, now, wait_s=3.0)
        if first:
            alias = cand
            break
    if not first:
        return {"ticker": ticker, "ok": False, "why": "no history", "pages": 0}

    rows: list[dict] = list(first)
    pages = 1
    added_total = 0
    oldest = int(first[0]["ts"])
    last_ping = time.time()
    to = next_to(oldest, stored, start_ts)
    misses = 0
    while to is not None:
        page = await _page(ws, alias, to)
        if not page:
            misses += 1
            if misses >= 3:
                break  # as deep as Olymp Trade serves this pair
            await asyncio.sleep(0.5)
            continue
        misses = 0
        pages += 1
        rows.extend(page)
        page_oldest = int(page[0]["ts"])
        if page_oldest >= oldest:
            break  # no progress
        oldest = page_oldest
        if len(rows) >= 60 * PAGE_BARS:
            _n, added = tape.merge_rows(ticker, rows)
            added_total += added
            rows = []
        if time.time() - last_ping > 20.0:
            await ws.send(_fmt(E_PING, {}))
            last_ping = time.time()
        if sleep_s > 0:
            await asyncio.sleep(sleep_s)
        to = next_to(oldest, stored, start_ts)
    n, added = tape.merge_rows(ticker, rows) if rows else (0, 0)
    added_total += added
    got = tape.span(ticker)
    return {
        "ticker": ticker,
        "ok": True,
        "alias": alias,
        "pages": pages,
        "added": added_total,
        "bars": got[2] if got else n,
        "oldest": got[0] if got else None,
        "newest": got[1] if got else None,
    }


async def backfill_async(
    *,
    days: float = 365.0,
    pairs: list[str] | None = None,
    sleep_s: float = 0.1,
) -> list[dict]:
    token = load_token()
    if not token or is_token_expired(token):
        console.print("[red]Forex access_token missing or expired — paste a fresh one into forex/.ot_access_token[/]")
        return []
    jobs = search_jobs()
    if pairs:
        want = {p.strip() for p in pairs if p.strip()}
        jobs = [(t, a) for t, a in jobs if t in want]
    start_ts = int(time.time() - float(days) * 86400.0)
    console.print(
        f"[cyan]Backfill[/] · {len(jobs)} pairs · back to {_fmt_ts(start_ts)} UTC "
        f"({days:g} days) · official 1m candles → {tape.TAPE_DIR.name}"
    )
    out: list[dict] = []
    ws = await _connect(token)
    t0 = time.time()
    try:
        for i, (ticker, aliases) in enumerate(jobs, 1):
            t_pair = time.time()
            res: dict | None = None
            for attempt in (1, 2):
                try:
                    res = await _walk_pair(
                        ws, ticker, aliases, start_ts=start_ts, sleep_s=sleep_s
                    )
                    break
                except Exception as exc:  # noqa: BLE001 — socket dropped: reconnect once
                    console.print(f"[yellow]{ticker}: {type(exc).__name__} — reconnecting[/]")
                    try:
                        await ws.close()
                    except Exception:  # noqa: BLE001
                        pass
                    await asyncio.sleep(2.0 * attempt)
                    ws = await _connect(token)
            if res is None:
                res = {"ticker": ticker, "ok": False, "why": "socket", "pages": 0}
            out.append(res)
            if res.get("ok"):
                console.print(
                    f"[dim]{i:>2}/{len(jobs)}[/] {ticker:9} {res['bars']:>7} bars "
                    f"{_fmt_ts(res['oldest'])} → {_fmt_ts(res['newest'])} · "
                    f"+{res['added']} new · {res['pages']} pages · {time.time() - t_pair:.0f}s"
                )
            else:
                console.print(f"[dim]{i:>2}/{len(jobs)}[/] {ticker:9} [yellow]{res.get('why')}[/]")
        # Six EUR crosses answered "no history" in a row on 2026-11-23 and
        # served 104 pages each ten minutes later. Ask the silent ones again
        # on a fresh socket before believing them.
        silent = [
            (t, a)
            for (t, a), r in zip(jobs, out)
            if not r.get("ok") and r.get("why") == "no history"
        ]
        if silent:
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(2.0)
            ws = await _connect(token)
            for ticker, aliases in silent:
                try:
                    res = await _walk_pair(
                        ws, ticker, aliases, start_ts=start_ts, sleep_s=sleep_s
                    )
                except Exception:  # noqa: BLE001
                    continue
                if res.get("ok"):
                    out[[t for t, _a in jobs].index(ticker)] = res
                    console.print(
                        f"[dim]again[/] {ticker:9} {res['bars']:>7} bars "
                        f"{_fmt_ts(res['oldest'])} → {_fmt_ts(res['newest'])} · "
                        f"+{res['added']} new · {res['pages']} pages"
                    )
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass
    cov = tape.coverage()
    tape.write_meta(
        {
            "fetched_at": time.time(),
            "days": days,
            "source": "Olymp Trade e:10 closed 1m candles (Forex/CFD, not OTC)",
            **cov,
        }
    )
    console.print(
        f"[green]Tape ready[/] · {cov['pairs']} pairs · {cov['bars']} bars "
        f"({cov['pair_hours']:.0f} pair-hours) · {_fmt_ts(cov['oldest_ts'])} → "
        f"{_fmt_ts(cov['newest_ts'])} UTC · {(time.time() - t0) / 60:.1f} min"
    )
    n_sess = refresh_sessions()
    console.print(
        f"[dim]daily quote hours learned for {n_sess} pairs → data/fx_sessions.json "
        f"(the runner reads it at start)[/]"
    )
    # The lab prices every stop with the commission in force, and the rates
    # move from week to week: read them with the candles.
    from forex.costs import refresh_commissions_async

    n_comm = await refresh_commissions_async()
    console.print(
        f"[dim]commission rates read for {n_comm} pairs → data/fx_costs.json[/]"
        if n_comm
        else "[yellow]commission rates could not be read — the lab keeps the last table[/]"
    )
    return out


def refresh_sessions(days: int = 30) -> int:
    """Learn each pair's daily quote hours from the tape and store them."""
    from forex.config import SESSIONS_PATH
    from forex.market_hours import learn_sessions, save_sessions

    sessions = learn_sessions(tape.load_tape(since_days=days + 5), days=days)
    if sessions:
        save_sessions(sessions, SESSIONS_PATH)
    return len(sessions)


def main() -> None:
    ap = argparse.ArgumentParser(description="Backfill the lab tape with official OT 1m candles")
    ap.add_argument("--days", type=float, default=365.0, help="How far back to fetch")
    ap.add_argument("--pairs", default="", help="Comma list (default: every hunt pair)")
    ap.add_argument("--sleep", type=float, default=0.1, help="Pause between requests, seconds")
    args = ap.parse_args()
    pairs = [p for p in args.pairs.split(",") if p.strip()] or None
    asyncio.run(backfill_async(days=args.days, pairs=pairs, sleep_s=args.sleep))


if __name__ == "__main__":
    main()
