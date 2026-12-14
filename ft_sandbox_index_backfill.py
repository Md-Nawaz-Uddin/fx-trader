# AI-Generated Code - 2026-12-06 - Grok 4.7
"""
Read-only 1-minute history for the index test, into .ot_lab_data/60s_index/.

Same candle calls as ft_data_backfill.py. The difference is the stop: once a
pair has bars, eight empty pages in a row (80 hours with nothing) is treated
as the start of its history. The stock backfill keeps walking to the requested
start, which on a young index is hours of empty answers.

Two workers. Places no orders. Never prints the token.

  nice -n 10 .venv/bin/python ft_sandbox_index_backfill.py
"""

from __future__ import annotations

import asyncio
import time

from ft_data_backfill import (
    PAGE_BARS,
    _connect,
    _fetch_page,
    load_store,
    pick_token,
    save_store,
)

PAIRS = (
    "ASIA_X", "CRYPTO_X", "HSI", "NKD", "GOAL_X", "AGI_X",
    "CMDTY_X", "EUROPE_X", "METAL_X", "OIL_X", "STABLE_X",
)
# Far enough that the empty-page stop, not this cap, ends a series.
MAX_DAYS = 5000
EMPTY_STOP = 8
MARKET = "index"
SIZE = 60


def say(msg: str) -> None:
    print(msg, flush=True)


async def _one(name: int, token: str, queue: asyncio.Queue, start_ts: int, end_ts: int, stats: dict) -> None:
    ws = await _connect(token)
    try:
        while True:
            try:
                pair = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            bars = load_store(pair, SIZE, MARKET)
            have_lo = min(bars) if bars else None
            have_hi = max(bars) if bars else None
            ranges: list[tuple[int, int]] = []
            if bars:
                if have_hi + SIZE < end_ts:
                    ranges.append((have_hi + SIZE, end_ts))
                if have_lo - SIZE > start_ts:
                    ranges.append((start_ts, have_lo - SIZE))
            else:
                ranges.append((start_ts, end_ts))
            pages = fails = 0
            t0 = time.time()
            for lo, hi in ranges:
                to_ts = hi
                empty_run = 0
                while to_ts >= lo:
                    rows: list = []
                    for _attempt in range(3):
                        try:
                            rows = await _fetch_page(ws, pair, SIZE, to_ts)
                        except Exception:  # noqa: BLE001 — reconnect and retry
                            try:
                                await ws.close()
                            except Exception:  # noqa: BLE001
                                pass
                            await asyncio.sleep(1.0)
                            ws = await _connect(token)
                            rows = []
                        if rows:
                            break
                    pages += 1
                    if not rows:
                        fails += 1
                        empty_run += 1
                        to_ts -= PAGE_BARS * SIZE
                        if empty_run >= EMPTY_STOP:
                            say(f"[w{name}] {pair}: history ended after {empty_run} empty pages · {len(bars):,} bars")
                            break
                        if fails >= EMPTY_STOP and not bars:
                            break
                        continue
                    empty_run = 0
                    for t, ohlc in rows:
                        if t + SIZE <= end_ts:
                            bars[t] = ohlc
                    to_ts = rows[0][0] - SIZE
                    await asyncio.sleep(0.02)
                    if pages % 40 == 0 and bars:
                        save_store(pair, SIZE, bars, MARKET)
                        say(f"[w{name}] {pair}: {len(bars):,} bars so far")
            if bars:
                save_store(pair, SIZE, bars, MARKET)
            stats[pair] = {"bars": len(bars), "pages": pages, "fails": fails}
            span = (max(bars) - min(bars)) / 86400 if bars else 0
            say(
                f"[w{name}] {pair}: {len(bars):,} bars · {span:.1f}d · "
                f"{pages} pages · {fails} empty · {time.time() - t0:.0f}s"
            )
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


async def main_async() -> None:
    token = pick_token()
    if not token:
        raise SystemExit("No unexpired OT token on disk.")
    end_ts = (int(time.time()) // SIZE) * SIZE - SIZE
    start_ts = end_ts - int(MAX_DAYS * 86400)
    queue: asyncio.Queue = asyncio.Queue()
    for pair in PAIRS:
        queue.put_nowait(pair)
    stats: dict = {}
    await asyncio.gather(*[_one(i, token, queue, start_ts, end_ts, stats) for i in range(2)])
    total = sum(s["bars"] for s in stats.values())
    say(f"done: {len(stats)} pairs · {total:,} bars")


if __name__ == "__main__":
    asyncio.run(main_async())
