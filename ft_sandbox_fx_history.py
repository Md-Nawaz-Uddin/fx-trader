# AI-Generated Code - 2026-12-09 - Claude Fable 5.2
"""
Older 1-minute bars for real currency pairs, into a sandbox folder.

Writes only .ot_lab_data/60s_spot_long/<PAIR>.npz. The live runner's store
(.ot_lab_data/60s_spot/) is read once to seed each pair and is never written.
Requests are read-only candle pages on one connection, the same call
ft_data_backfill.py uses. The token comes from ft_data_backfill.pick_token()
and is never printed or stored. Places no order.

For each pair: bars newer than what is stored, then pages walking back from
the oldest stored bar until --from, or until the feed has nothing older.
Safe to stop and rerun: it continues from what is on disk.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_history.py --from 2019-01-01 EURUSD EURGBP
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_data_backfill as bf

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / ".ot_lab_data" / "60s_spot"  # read only
LONG = ROOT / ".ot_lab_data" / "60s_spot_long"
SIZE = 60
PAUSE_S = 0.05  # between pages; the live runners share this account
SAVE_EVERY = 150


def say(msg: str) -> None:
    print(msg, flush=True)


def day(t: int) -> str:
    return datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M")


def load(pair: str):
    path = LONG / f"{pair}.npz"
    src = path if path.is_file() else LIVE / f"{pair}.npz"
    if not src.is_file():
        return np.array([], np.int64), np.zeros((0, 4))
    z = np.load(src)
    return z["ts"].astype(np.int64), np.column_stack([z[k] for k in "ohlc"]).astype(np.float64)


def merge(ts, arr, pages):
    if pages:
        ts = np.concatenate([ts] + [np.array([r[0] for r in rows], np.int64) for rows in pages])
        arr = np.concatenate([arr] + [np.array([r[1] for r in rows], np.float64).reshape(-1, 4) for rows in pages])
    ts, keep = np.unique(ts, return_index=True)  # stored bars win over a refetched copy
    return ts, arr[keep]


def save(pair: str, ts, arr) -> None:
    LONG.mkdir(parents=True, exist_ok=True)
    path = LONG / f"{pair}.npz"
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(tmp, ts=ts, o=arr[:, 0], h=arr[:, 1], l=arr[:, 2], c=arr[:, 3])
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


async def page(ws, token: str, pair: str, to_ts: int):
    """One page, three tries, reconnecting on an error. Returns (ws, rows)."""
    for _ in range(3):
        try:
            rows = await bf._fetch_page(ws, pair, SIZE, to_ts)
        except Exception:  # noqa: BLE001: reconnect and try again
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
            await asyncio.sleep(1.5)
            ws = await bf._connect(token)
            rows = []
        if rows:
            return ws, rows
    return ws, []


async def run(pairs: list[str], start_ts: int) -> None:
    token = bf.pick_token()
    if not token:
        raise SystemExit("No unexpired token on disk.")
    end_ts = (int(time.time()) // SIZE) * SIZE - SIZE
    ws = await bf._connect(token)
    try:
        for pair in pairs:
            t0 = time.time()
            ts, arr = load(pair)
            if len(ts) == 0:
                say(f"{pair}: nothing stored to start from, skipped")
                continue
            pages, n_pages, empty = [], 0, 0
            # Newer than stored (closed bars only).
            to_ts, hi = end_ts, int(ts[-1])
            while to_ts > hi:
                ws, rows = await page(ws, token, pair, to_ts)
                n_pages += 1
                if not rows:
                    break
                pages.append([r for r in rows if r[0] + SIZE <= end_ts])
                if rows[0][0] <= hi:
                    break
                to_ts = rows[0][0] - SIZE
                await asyncio.sleep(PAUSE_S)
            # Older than stored.
            lo = int(ts[0])
            to_ts = lo - SIZE
            while to_ts >= start_ts:
                ws, rows = await page(ws, token, pair, to_ts)
                n_pages += 1
                if not rows:
                    empty += 1
                    if empty >= 4:
                        break  # the feed has nothing older
                    to_ts -= bf.PAGE_BARS * SIZE
                    continue
                empty = 0
                if rows[0][0] >= lo:
                    break  # no progress
                pages.append(rows)
                lo = rows[0][0]
                to_ts = lo - SIZE
                await asyncio.sleep(PAUSE_S)
                if n_pages % SAVE_EVERY == 0:
                    ts, arr = merge(ts, arr, pages)
                    pages = []
                    save(pair, ts, arr)
                    say(f"  {pair}: back to {day(lo)} · {len(ts):,} bars · {n_pages} pages · {time.time() - t0:.0f}s")
            ts, arr = merge(ts, arr, pages)
            ts_keep = ts >= start_ts
            save(pair, ts[ts_keep], arr[ts_keep])
            say(f"{pair}: {int(ts_keep.sum()):,} bars · {day(ts[ts_keep][0])} → {day(ts[-1])} · "
                f"{n_pages} pages · {time.time() - t0:.0f}s")
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Older currency bars into the sandbox store")
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--from", dest="start", default="2019-01-01", help="oldest UTC date wanted")
    ap.add_argument("--market", default="spot", choices=("spot", "crypto", "crypto_long"),
                    help="spot: 60s_spot → 60s_spot_long. crypto: 60s_crypto → 60s_crypto_paper. "
                         "crypto_long: 60s_crypto → 60s_crypto_long. The source is only read.")
    args = ap.parse_args()
    global LIVE, LONG
    if args.market in ("crypto", "crypto_long"):
        LIVE = ROOT / ".ot_lab_data" / "60s_crypto"  # read only
        LONG = ROOT / ".ot_lab_data" / ("60s_crypto_paper" if args.market == "crypto" else "60s_crypto_long")
    start_ts = int(datetime.strptime(args.start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    asyncio.run(run(args.pairs, start_ts))


if __name__ == "__main__":
    main()
