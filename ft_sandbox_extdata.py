# AI-Generated Code - 2026-12-05 - Claude Fable 5.2
"""
Public exchange 1-minute bars WITH volume, for sandbox research only.

Olymp's history feed has price only. The same three coins trade on a public
exchange whose archive (data.binance.vision, no account or key needed) gives,
per minute: volume, number of trades and how much of the volume was bought
at the ask ("taker buy"). This script downloads that archive for the spot
market and for the perpetual futures, and stores it next to — never inside —
the lab's own bar store.

  .venv/bin/python ft_sandbox_extdata.py            # download + build
  .venv/bin/python ft_sandbox_extdata.py --check    # compare with Olymp's bars
"""

from __future__ import annotations

import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXT = ROOT / ".ot_lab_data" / "ext_binance_1m"
RAW = EXT / "raw"
BASE = "https://data.binance.vision/data"
SYMBOLS = {"Bitcoin": "BTCUSDT", "ETHUSD": "ETHUSDT", "LTCUSD": "LTCUSDT"}
VENUES = {"spot": "spot", "perp": "futures/um"}
FIRST = date(2024, 6, 1)
COLS = ("ts", "o", "h", "l", "c", "v", "qv", "n", "tb", "tbq")


def say(msg: str = "") -> None:
    print(msg, flush=True)


def _get(url: str, dest: Path) -> str:
    """Download one archive file. Returns "have", "ok" or "missing"."""
    if dest.is_file() and dest.stat().st_size > 0:
        return "have"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sandbox-research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            zipfile.ZipFile(io.BytesIO(data)).testzip()
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "missing"
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return "failed"


def _months(last: date) -> list[tuple[int, int]]:
    out, y, m = [], FIRST.year, FIRST.month
    while (y, m) <= (last.year, last.month):
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date()
    jobs = []
    for venue, path in VENUES.items():
        for sym in SYMBOLS.values():
            for y, m in _months(today):
                name = f"{sym}-1m-{y}-{m:02d}.zip"
                jobs.append((venue, sym, (y, m), f"{BASE}/{path}/monthly/klines/{sym}/1m/{name}", RAW / f"{venue}_{name}"))
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda j: _get(j[3], j[4]), jobs))
    missing = [(j[0], j[1], j[2]) for j, r in zip(jobs, res) if r == "missing"]
    failed = [j[3] for j, r in zip(jobs, res) if r == "failed"]
    say(f"monthly files: {sum(r in ('ok', 'have') for r in res)} ready · {len(missing)} not published yet · {len(failed)} failed")
    # A month the archive has not published yet is taken day by day.
    djobs = []
    for venue, sym, (y, m) in missing:
        d = date(y, m, 1)
        while d.month == m and d < today:
            name = f"{sym}-1m-{d.isoformat()}.zip"
            djobs.append((f"{BASE}/{VENUES[venue]}/daily/klines/{sym}/1m/{name}", RAW / f"{venue}_{name}"))
            d += timedelta(days=1)
    with ThreadPoolExecutor(6) as ex:
        dres = list(ex.map(lambda j: _get(j[0], j[1]), djobs))
    say(f"daily files:   {sum(r in ('ok', 'have') for r in dres)} ready · {sum(r == 'missing' for r in dres)} not published yet · {sum(r == 'failed' for r in dres)} failed")
    if failed or any(r == "failed" for r in dres):
        raise SystemExit("some downloads failed — run again")


def _read_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            df = pd.read_csv(fh, header=None, usecols=[0, 1, 2, 3, 4, 5, 7, 8, 9, 10], low_memory=False)
    df.columns = list(COLS)
    if isinstance(df.iloc[0, 0], str) and not df.iloc[0, 0].isdigit():
        df = df.iloc[1:]  # futures files carry a header line
    df = df.astype(float)
    t = df["ts"].to_numpy()
    # Spot archives switched from milliseconds to microseconds in 2025.
    df["ts"] = np.where(t > 1e14, t // 1_000_000, t // 1000).astype(np.int64)
    return df


def build() -> None:
    for venue in VENUES:
        for asset, sym in SYMBOLS.items():
            files = sorted(RAW.glob(f"{venue}_{sym}-1m-*.zip"))
            df = pd.concat([_read_zip(f) for f in files], ignore_index=True)
            df = df.drop_duplicates("ts").sort_values("ts")
            out = {k: df[k].to_numpy(dtype=np.int64 if k == "ts" else np.float64) for k in COLS}
            np.savez_compressed(EXT / f"{venue}_{asset}.npz", **out)
            t = out["ts"]
            span = (t[-1] - t[0]) // 60 + 1
            say(f"  {venue:<5}{asset:<8} {len(t):>9,} bars · "
                f"{datetime.fromtimestamp(int(t[0]), timezone.utc):%Y-%m-%d} → "
                f"{datetime.fromtimestamp(int(t[-1]), timezone.utc):%Y-%m-%d %H:%M} · "
                f"{100 * len(t) / span:.2f}% of minutes · zero-volume minutes {100 * (out['v'] == 0).mean():.2f}%")


def load_ext(venue: str, asset: str, ts: np.ndarray) -> dict[str, np.ndarray]:
    """Exchange bars placed on the lab's time grid. Missing minutes are NaN."""
    z = np.load(EXT / f"{venue}_{asset}.npz")
    pos = np.searchsorted(z["ts"], ts)
    pos = np.clip(pos, 0, len(z["ts"]) - 1)
    hit = z["ts"][pos] == ts
    out = {}
    for k in COLS[1:]:
        a = np.full(len(ts), np.nan)
        a[hit] = z[k][pos[hit]]
        out[k] = a
    return out


def check() -> None:
    """Does Olymp's price history follow the real market? Minute returns side by side."""
    g = np.load(ROOT / ".ot_lab_data" / "sbx_review" / "grid.npz")
    ts, present = g["ts"], g["present"]
    month = pd.to_datetime(ts, unit="s").to_period("M").astype(str).to_numpy()
    say("Olymp bars against the exchange's spot bars (same minute, UTC)")
    for j, asset in enumerate(SYMBOLS):
        ext = load_ext("spot", asset, ts)
        oc, bc = g["c"][:, j], ext["c"]
        ro = np.diff(np.log(oc), prepend=np.nan)
        rb = np.diff(np.log(bc), prepend=np.nan)
        ok = present[:, j] & np.r_[False, present[:-1, j]] & np.isfinite(rb) & np.isfinite(ro)
        say(f"\n  {asset}: minutes on both sides {int(ok.sum()):,} of {len(ts):,}")
        line = "   minute-return correlation by offset (exchange earlier → later):"
        for lag in (-2, -1, 0, 1, 2):
            a = ro[max(lag, 0): len(ro) + min(lag, 0)]
            b = rb[max(-lag, 0): len(rb) + min(-lag, 0)]
            m = ok[max(lag, 0): len(ok) + min(lag, 0)] & ok[max(-lag, 0): len(ok) + min(-lag, 0)]
            line += f"  {lag:+d}: {np.corrcoef(a[m], b[m])[0, 1]:+.3f}"
        say(line)
        basis = np.log(oc) - np.log(bc)
        say(f"   price gap Olymp − exchange: median {1e4 * np.nanmedian(basis[ok]):+.2f} bp · "
            f"5%..95% {1e4 * np.nanquantile(basis[ok], 0.05):+.2f}..{1e4 * np.nanquantile(basis[ok], 0.95):+.2f} bp · "
            f"typical 1-minute move {1e4 * np.nanstd(ro[ok]):.1f} bp")
        rows = []
        for mth in sorted(set(month)):
            m = (month == mth)
            mm = m & ok
            if mm.sum() < 1000:
                continue
            flat = (g["h"][m, j] == g["l"][m, j]) & present[m, j]
            rows.append((mth, 100 * present[m, j].mean(), 100 * flat.mean(), np.corrcoef(ro[mm], rb[mm])[0, 1],
                         100 * (np.sign(ro[mm]) == np.sign(rb[mm])).mean(), 1e4 * np.std(ro[mm]), 1e4 * np.std(rb[mm])))
        say("   month     bars stored  flat bars  return corr  same direction  move bp (Olymp / exchange)")
        for r in rows:
            say(f"   {r[0]}   {r[1]:8.2f}%  {r[2]:7.2f}%  {r[3]:10.3f}  {r[4]:12.1f}%  {r[5]:8.1f} / {r[6]:.1f}")


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        EXT.mkdir(parents=True, exist_ok=True)
        download()
        build()
