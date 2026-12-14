# AI-Generated Code - 2026-12-06 - Grok 4.7
"""
Binance 1-minute spot bars for the extra large coins used to test whether
Crypto Composite Index follows an outside price.

Same archive as ft_sandbox_extdata.py (data.binance.vision, no key). Files
land in the same folder, .ot_lab_data/ext_binance_1m/. Spot only: the test
uses the close. At most two download threads.

  nice -n 10 .venv/bin/python ft_sandbox_index_ext.py
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from ft_sandbox_extdata import BASE, COLS, EXT, RAW, _get, _months, _read_zip

# Olymp's own ids for the large coins, so a later join can use the same names.
EXTRA = {
    "BNBUSDT": "BNBUSD",
    "SOLUSDT": "SOLUSD",
    "XRPUSDT": "XRPUSD",
    "DOGEUSDT": "DOGUSD",
    "ADAUSDT": "ADAUSD",
    "AVAXUSDT": "AVXUSD",
    "LINKUSDT": "LNKUSD",
    "DOTUSDT": "DOTUSD",
    "TONUSDT": "TONUSD",
    "BCHUSDT": "BCHUSD",
    "TRXUSDT": "TRXUSD",
}


def say(msg: str) -> None:
    print(msg, flush=True)


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date()
    jobs = []
    for sym in EXTRA:
        for y, m in _months(today):
            name = f"{sym}-1m-{y}-{m:02d}.zip"
            url = f"{BASE}/spot/monthly/klines/{sym}/1m/{name}"
            jobs.append((sym, (y, m), url, RAW / f"spot_{name}"))
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(lambda j: _get(j[2], j[3]), jobs))
    missing = [(j[0], j[1]) for j, r in zip(jobs, res) if r == "missing"]
    failed = [j[2] for j, r in zip(jobs, res) if r == "failed"]
    say(f"monthly files: {sum(r in ('ok', 'have') for r in res)} ready · {len(missing)} not published · {len(failed)} failed")
    djobs = []
    for sym, (y, m) in missing:
        d = date(y, m, 1)
        while d.month == m and d < today:
            name = f"{sym}-1m-{d.isoformat()}.zip"
            djobs.append((f"{BASE}/spot/daily/klines/{sym}/1m/{name}", RAW / f"spot_{name}"))
            d += timedelta(days=1)
    with ThreadPoolExecutor(2) as ex:
        dres = list(ex.map(lambda j: _get(j[0], j[1]), djobs))
    say(
        f"daily files:   {sum(r in ('ok', 'have') for r in dres)} ready · "
        f"{sum(r == 'missing' for r in dres)} not published · {sum(r == 'failed' for r in dres)} failed"
    )
    if failed or any(r == "failed" for r in dres):
        raise SystemExit("some downloads failed — run again")


def build() -> None:
    EXT.mkdir(parents=True, exist_ok=True)
    for sym, asset in EXTRA.items():
        files = sorted(RAW.glob(f"spot_{sym}-1m-*.zip"))
        if not files:
            say(f"  {asset}: no files")
            continue
        import pandas as pd

        df = pd.concat([_read_zip(f) for f in files], ignore_index=True)
        df = df.drop_duplicates("ts").sort_values("ts")
        out = {k: df[k].to_numpy(dtype=np.int64 if k == "ts" else np.float64) for k in COLS}
        np.savez_compressed(EXT / f"spot_{asset}.npz", **out)
        t = out["ts"]
        say(
            f"  {asset:<8} {len(t):>9,} bars · "
            f"{datetime.fromtimestamp(int(t[0]), timezone.utc):%Y-%m-%d} → "
            f"{datetime.fromtimestamp(int(t[-1]), timezone.utc):%Y-%m-%d %H:%M}"
        )


def main() -> None:
    t0 = time.time()
    download()
    build()
    say(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
