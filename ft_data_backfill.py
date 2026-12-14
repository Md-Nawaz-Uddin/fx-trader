# AI-Generated Code - 2026-12-02 - Claude Fable 5.2
"""
Deep, read-only history backfill for the Fixed Time strategy lab.

Olymp's candle endpoint returns 600 bars ending at any `to` timestamp, for
any bar size (1s / 5s / 15s / 30s / 60s / 300s). This pages backward and
stores gap-checked arrays so the lab can test on weeks of data instead of
the two-day cache.

  .venv/bin/python ft_data_backfill.py --days 60                 # 1m, all FX OTC
  .venv/bin/python ft_data_backfill.py --size 5 --days 7 --pairs EURUSD,GBPUSD
  .venv/bin/python ft_data_backfill.py --market spot --days 300   # real-market FX
  .venv/bin/python ft_data_backfill.py --market stock --days 200  # also crypto, macro

Output: .ot_lab_data/<size>s/<PAIR>_OTC.npz  (ts, o, h, l, c)
        .ot_lab_data/<size>s_<market>/<ID>.npz for real-market groups
        (ids per group come from .ot_lab_data/assets.json)
Re-running only fetches what is missing (older than stored, newer than stored).
Places no trades. Never prints the token.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np

import ot_ws_feed as F

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / ".ot_lab_data"
TOKEN_PATHS = (ROOT / ".ot_access_token", ROOT / "forex" / ".ot_access_token")
PAGE_BARS = 600
FX_TICKERS = (
    "AUDCAD AUDCHF AUDJPY AUDNZD AUDUSD CADCHF CADJPY CHFJPY EURAUD EURCAD "
    "EURCHF EURGBP EURJPY EURNZD EURUSD GBPAUD GBPCAD GBPCHF GBPJPY GBPNZD "
    "GBPUSD NZDCAD NZDCHF NZDJPY NZDUSD USDCAD USDCHF USDJPY"
).split()


def pick_token() -> str:
    """First unexpired token on disk. Read-only use; never logged."""
    for path in TOKEN_PATHS:
        if not path.is_file():
            continue
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        tok = lines[0].strip() if lines else ""
        if tok and not F.is_token_expired(tok):
            return tok
    return ""


def store_path(pair: str, size: int, market: str = "otc") -> Path:
    # Each real-market group lives apart so the OTC lab never mixes them in.
    folder = f"{size}s" if market == "otc" else f"{size}s_{market}"
    return DATA_DIR / folder / f"{pair}.npz"


def market_ids(market: str) -> list[str]:
    """Asset ids of one real-market group (spot / stock / crypto / macro)."""
    table = json.loads((DATA_DIR / "assets.json").read_text(encoding="utf-8"))
    if market not in table:
        raise SystemExit(f"Unknown market '{market}' — see {DATA_DIR / 'assets.json'}")
    return list(table[market])


def load_store(pair: str, size: int, market: str = "otc") -> dict[int, tuple[float, float, float, float]]:
    path = store_path(pair, size, market)
    if not path.is_file():
        return {}
    z = np.load(path)
    return {
        int(t): (float(o), float(h), float(l), float(c))
        for t, o, h, l, c in zip(z["ts"], z["o"], z["h"], z["l"], z["c"])
    }


def save_store(pair: str, size: int, bars: dict[int, tuple], market: str = "otc") -> None:
    path = store_path(pair, size, market)
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = np.array(sorted(bars), dtype=np.int64)
    arr = np.array([bars[int(t)] for t in ts], dtype=np.float64).reshape(-1, 4)
    # One temp file per process: two updates running at once (runner start + forward
    # test) must not write into each other's file. Readers skip "*.tmp.npz".
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(tmp, ts=ts, o=arr[:, 0], h=arr[:, 1], l=arr[:, 2], c=arr[:, 3])
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _parse_page(raw: str, pair: str, size: int) -> list[tuple[int, tuple]]:
    """Candle arrays for `pair` whose spacing equals `size` seconds."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return []
    out: list[tuple[int, tuple]] = []
    msgs = payload if isinstance(payload, list) else [payload]
    for msg in msgs:
        if not isinstance(msg, dict) or not isinstance(msg.get("d"), list):
            continue
        for item in msg["d"]:
            if not isinstance(item, dict):
                continue
            if str(item.get("p") or item.get("pair") or "") != pair:
                continue
            candles = item.get("candles")
            if not isinstance(candles, list) or len(candles) < 20:
                continue
            rows = []
            for c in candles:
                try:
                    t = int(c["t"])
                    rows.append(
                        (t, (float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])))
                    )
                except (KeyError, TypeError, ValueError):
                    continue
            if len(rows) < 20:
                continue
            rows.sort()
            gaps = sorted(b[0] - a[0] for a, b in zip(rows, rows[1:]))
            if gaps[len(gaps) // 2] != size:
                continue
            out = rows if len(rows) > len(out) else out
    return out


async def _fetch_page(ws, pair: str, size: int, to_ts: int, wait_s: float = 6.0):
    await ws.send(
        F._fmt(F.E_GET_CANDLES, [{"pair": pair, "size": size, "to": int(to_ts), "solid": True}])
    )
    deadline = time.time() + wait_s
    while time.time() < deadline:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
        except asyncio.TimeoutError:
            continue
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        rows = _parse_page(raw, pair, size)
        # The server sends the last 600 bars at or before `to`. When `to` falls in
        # a closed market the page ends at the last session bar, hours earlier,
        # and is still the right answer. A stale reply to an earlier request
        # ends *after* `to` (we page backward), so this bound alone rejects it.
        if rows and rows[-1][0] <= to_ts:
            return rows
    return []


async def _connect(token: str):
    import websockets

    ws = await websockets.connect(
        F.WS_URIS[0],
        origin=F.ORIGIN,
        additional_headers={
            "Cookie": f"access_token={token}; session={token}",
            "User-Agent": F.USER_AGENT,
        },
        ping_interval=None,
        ping_timeout=None,
        open_timeout=12,
        max_size=8 * 1024 * 1024,
        close_timeout=2,
    )
    await F._session_init(ws, light=True)
    return ws


async def _worker(name: int, token: str, queue: asyncio.Queue, size: int, start_ts: int,
                  end_ts: int, stats: dict, market: str = "otc") -> None:
    ws = await _connect(token)
    try:
        while True:
            try:
                pair = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            bars = load_store(pair, size, market)
            have_lo = min(bars) if bars else None
            have_hi = max(bars) if bars else None
            # Ranges still missing: newer than stored, then older than stored.
            ranges: list[tuple[int, int]] = []
            if bars:
                if have_hi + size < end_ts:
                    ranges.append((have_hi + size, end_ts))
                if have_lo - size > start_ts:
                    ranges.append((start_ts, have_lo - size))
            else:
                ranges.append((start_ts, end_ts))
            pages = fails = 0
            t0 = time.time()
            for lo, hi in ranges:
                to_ts = hi
                while to_ts >= lo:
                    rows: list = []
                    for _attempt in range(3):
                        try:
                            rows = await _fetch_page(ws, pair, size, to_ts)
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
                        to_ts -= PAGE_BARS * size  # skip an unanswered window
                        if fails >= 6 and not bars:
                            break  # pair not served at all
                        continue
                    for t, ohlc in rows:
                        if t + size <= end_ts:  # closed bars only
                            bars[t] = ohlc
                    to_ts = rows[0][0] - size
                    await asyncio.sleep(0.02)
                    if pages % 40 == 0:
                        save_store(pair, size, bars, market)
            if bars:
                save_store(pair, size, bars, market)
            stats[pair] = {"bars": len(bars), "pages": pages, "fails": fails}
            span = (max(bars) - min(bars)) / 86400 if bars else 0
            print(
                f"[w{name}] {pair}: {len(bars):,} bars · {span:.1f}d · "
                f"{pages} pages · {fails} empty · {time.time() - t0:.0f}s",
                flush=True,
            )
    finally:
        try:
            await ws.close()
        except Exception:  # noqa: BLE001
            pass


async def backfill(pairs: list[str], size: int, days: float, workers: int, market: str = "otc") -> dict:
    token = pick_token()
    if not token:
        raise SystemExit("No unexpired OT token on disk — refresh .ot_access_token.")
    end_ts = (int(time.time()) // size) * size - size
    start_ts = end_ts - int(days * 86400)
    queue: asyncio.Queue = asyncio.Queue()
    for p in pairs:
        queue.put_nowait(p)
    stats: dict = {}
    await asyncio.gather(
        *[
            _worker(i, token, queue, size, start_ts, end_ts, stats, market)
            for i in range(min(workers, len(pairs)))
        ]
    )
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only deep OT history backfill")
    ap.add_argument("--size", type=int, default=60, help="bar seconds (1/5/15/30/60/300)")
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--pairs", default="", help="comma ids; default = every id of the market")
    ap.add_argument("--market", default="otc", help="otc | spot | stock | crypto | macro")
    ap.add_argument("--spot", action="store_true", help="same as --market spot")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    market = "spot" if args.spot else args.market
    chosen = [t.strip() for t in args.pairs.split(",") if t.strip()]
    if market == "otc":
        pairs = [t if t.endswith("_OTC") else f"{t}_OTC" for t in (chosen or FX_TICKERS)]
    else:
        pairs = chosen or market_ids(market)  # ids are case-sensitive (e.g. Bitcoin)
    t0 = time.time()
    stats = asyncio.run(backfill(pairs, args.size, args.days, args.workers, market))
    total = sum(s["bars"] for s in stats.values())
    print(
        f"done: {len(stats)} pairs · {total:,} bars · size {args.size}s · "
        f"{time.time() - t0:.0f}s → {store_path('x', args.size, market).parent}"
    )


if __name__ == "__main__":
    main()
