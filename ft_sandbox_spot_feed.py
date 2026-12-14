# AI-Generated Code - 2026-12-07 - Grok 4.7
"""Is Olymp's non-OTC currency price the real market?

Sandbox only. Reads the 60s_spot bar store. Places no orders.

  nice -n 15 .venv/bin/python -u ft_sandbox_spot_feed.py triangle
  nice -n 15 .venv/bin/python -u ft_sandbox_spot_feed.py download
  nice -n 15 .venv/bin/python -u ft_sandbox_spot_feed.py join

Triangle: EURJPY against EURUSD*USDJPY and the same identity for other
crosses. Gap is quoted minus synthetic, in pips (0.01 on JPY crosses,
0.0001 otherwise), on minutes where all three legs print.

Join: Dukascopy hourly bid/ask ticks, rolled up to 1-minute mid closes,
against Olymp's close. Same-minute log returns at lags -2..+2.
R-squared is the squared correlation (ordinary regression of one return
on the other). Pass is R-squared >= 0.9 at lag 0.
"""

from __future__ import annotations

import lzma
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SPOT = ROOT / ".ot_lab_data" / "60s_spot"
EXT = ROOT / ".ot_lab_data" / "ext_duka_1m"
RAW = EXT / "raw"
BASE = "https://datafeed.dukascopy.com/datafeed"
# A few months that sit inside the bars already stored (through 2026-12-03).
FIRST = datetime(2026, 9, 1, tzinfo=timezone.utc)
LAST = datetime(2026, 11, 30, 23, tzinfo=timezone.utc)
PAIRS = ("EURUSD", "USDJPY")
POINT = {"EURUSD": 100_000, "USDJPY": 1_000}
THREADS = 2

# cross, left, right, op. synthetic = left * right, or left / right.
TRIANGLES = (
    ("EURJPY", "EURUSD", "USDJPY", "mul"),
    ("GBPJPY", "GBPUSD", "USDJPY", "mul"),
    ("AUDJPY", "AUDUSD", "USDJPY", "mul"),
    ("NZDJPY", "NZDUSD", "USDJPY", "mul"),
    ("CADJPY", "USDJPY", "USDCAD", "div"),
    ("CHFJPY", "USDJPY", "USDCHF", "div"),
    ("EURGBP", "EURUSD", "GBPUSD", "div"),
    ("EURAUD", "EURUSD", "AUDUSD", "div"),
    ("EURCHF", "EURUSD", "USDCHF", "mul"),
    ("EURCAD", "EURUSD", "USDCAD", "mul"),
    ("GBPAUD", "GBPUSD", "AUDUSD", "div"),
    ("GBPCHF", "GBPUSD", "USDCHF", "mul"),
    ("AUDCAD", "AUDUSD", "USDCAD", "mul"),
    ("AUDNZD", "AUDUSD", "NZDUSD", "div"),
    ("NZDCAD", "NZDUSD", "USDCAD", "mul"),
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def pip_size(pair: str) -> float:
    return 0.01 if pair.endswith("JPY") else 0.0001


def load_close(pair: str) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(SPOT / f"{pair}.npz")
    return z["ts"].astype(np.int64), z["c"].astype(np.float64)


def _on(ts: np.ndarray, px: np.ndarray, grid: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(ts, grid)
    pos = np.clip(pos, 0, len(ts) - 1)
    out = np.full(len(grid), np.nan)
    hit = ts[pos] == grid
    out[hit] = px[pos[hit]]
    return out


def triangle() -> None:
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    need = {p for row in TRIANGLES for p in row[:3]}
    for pair in sorted(need):
        cache[pair] = load_close(pair)
    say(f"triangles on Olymp closes · {len(TRIANGLES)} identities")
    say(f"{'cross':8} {'minutes':>10} {'median |gap| pips':>18} {'p99 |gap| pips':>16} {'within 1 pip':>12}")
    for cross, left, right, op in TRIANGLES:
        ts_c, c = cache[cross]
        ts_l, l = cache[left]
        ts_r, r = cache[right]
        grid = np.intersect1d(ts_c, np.intersect1d(ts_l, ts_r), assume_unique=False)
        pc, pl, pr = _on(ts_c, c, grid), _on(ts_l, l, grid), _on(ts_r, r, grid)
        synth = pl * pr if op == "mul" else pl / pr
        ok = np.isfinite(pc) & np.isfinite(synth) & (synth > 0) & (pc > 0)
        gap = np.abs(pc[ok] - synth[ok]) / pip_size(cross)
        med = float(np.median(gap))
        p99 = float(np.quantile(gap, 0.99))
        within = float((gap <= 1.0).mean())
        say(f"{cross:8} {int(ok.sum()):10,} {med:18.3f} {p99:16.3f} {100 * within:11.2f}%")


def _hours() -> list[datetime]:
    out = []
    t = FIRST
    while t <= LAST:
        # Spot FX is shut from Friday 22:00 UTC to Sunday 22:00 UTC.
        wd, hour = t.weekday(), t.hour
        shut = (wd == 4 and hour >= 22) or wd == 5 or (wd == 6 and hour < 22)
        if not shut:
            out.append(t)
        t += timedelta(hours=1)
    return out


def _get(url: str, dest: Path) -> str:
    if dest.is_file() and dest.stat().st_size > 0:
        return "have"
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sandbox-research/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                data = r.read()
            if not data:
                return "empty"
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "missing"
            time.sleep(1.0 * (attempt + 1))
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return "failed"


def download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    hours = _hours()
    jobs = []
    for pair in PAIRS:
        for t in hours:
            # Dukascopy months are zero-based.
            name = f"{pair}_{t:%Y%m%d}_{t:%H}.bi5"
            url = f"{BASE}/{pair}/{t:%Y}/{t.month - 1:02d}/{t:%d}/{t:%H}h_ticks.bi5"
            jobs.append((url, RAW / name))
    say(f"hours {len(hours)} · files {len(jobs)} · threads {THREADS}")
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(THREADS) as ex:
        for res in ex.map(lambda j: _get(j[0], j[1]), jobs):
            done += 1
            if done % 200 == 0 or done == len(jobs):
                say(f"  {done}/{len(jobs)} · {time.time() - t0:.0f}s · last {res}")
    counts: dict[str, int] = {}
    for url, dest in jobs:
        status = "have" if dest.is_file() and dest.stat().st_size > 0 else "missing"
        counts[status] = counts.get(status, 0) + 1
    say(f"on disk: {counts}")


def _hour_minutes(path: Path, pair: str) -> dict[int, float]:
    """Minute-open unix ts → mid close, for one Dukascopy hour file."""
    raw = path.read_bytes()
    try:
        data = lzma.decompress(raw)
    except lzma.LZMAError:
        return {}
    if len(data) < 20:
        return {}
    # EURUSD_YYYYMMDD_HH.bi5
    stamp = path.stem.split("_", 1)[1]
    hour = datetime.strptime(stamp, "%Y%m%d_%H").replace(tzinfo=timezone.utc)
    base = int(hour.timestamp())
    scale = POINT[pair]
    n = len(data) // 20
    ticks = np.frombuffer(
        data[: n * 20],
        dtype=np.dtype([("ms", ">u4"), ("ask", ">u4"), ("bid", ">u4"), ("av", ">f4"), ("bv", ">f4")]),
    )
    minute = ticks["ms"] // 60_000
    mid = (ticks["ask"].astype(np.float64) + ticks["bid"].astype(np.float64)) / (2 * scale)
    # last tick in each minute is the close
    order = np.argsort(minute * 10_000_000 + (ticks["ms"] % 60_000), kind="mergesort")
    minute, mid = minute[order], mid[order]
    change = np.r_[True, minute[1:] != minute[:-1]]
    # close is the last tick of the minute: take the value just before each change, plus the tail
    ends = np.r_[np.flatnonzero(change)[1:] - 1, n - 1]
    out = {}
    for i in ends:
        m = int(minute[i])
        if 0 <= m <= 59:
            out[base + m * 60] = float(mid[i])
    return out


def build() -> None:
    for pair in PAIRS:
        files = sorted(RAW.glob(f"{pair}_*.bi5"))
        bars: dict[int, float] = {}
        for i, path in enumerate(files, 1):
            bars.update(_hour_minutes(path, pair))
            if i % 400 == 0 or i == len(files):
                say(f"  {pair} {i}/{len(files)} hours · {len(bars):,} minutes")
        ts = np.array(sorted(bars), dtype=np.int64)
        c = np.array([bars[int(t)] for t in ts], dtype=np.float64)
        np.savez_compressed(EXT / f"{pair}.npz", ts=ts, c=c)
        if len(ts):
            say(
                f"  {pair} {len(ts):,} minutes · "
                f"{datetime.fromtimestamp(int(ts[0]), timezone.utc):%Y-%m-%d %H:%M} → "
                f"{datetime.fromtimestamp(int(ts[-1]), timezone.utc):%Y-%m-%d %H:%M}"
            )


def _r2(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 100:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1] ** 2)


HIST = ROOT / ".ot_lab_data" / "ext_histdata_1m"
HIST_MONTHS = ((2026, 9), (2026, 10), (2026, 11))
HIST_PAIRS = ("EURUSD", "USDJPY")


def _hist_zip(session, pair: str, year: int, month: int) -> bytes:
    import requests

    page = (
        "https://www.histdata.com/download-free-forex-historical-data/"
        f"?/ascii/1-minute-bar-quotes/{pair.lower()}/{year}/{month}"
    )
    got = session.get(page, timeout=30)
    got.raise_for_status()
    fields = dict(re.findall(r'name="([^"]+)"[^>]*value="([^"]*)"', got.text))
    data = {k: fields[k] for k in ("tk", "date", "datemonth", "platform", "timeframe", "fxpair")}
    posted = session.post(
        "https://www.histdata.com/get.php",
        data=data,
        timeout=90,
        headers={"Referer": page},
    )
    posted.raise_for_status()
    if not posted.content.startswith(b"PK"):
        raise RuntimeError(f"{pair} {year}-{month:02d} was not a zip ({posted.headers.get('content-type')})")
    return posted.content


def _hist_parse(blob: bytes) -> tuple[np.ndarray, np.ndarray]:
    """HistData clock, stored as unix seconds of that clock (not yet shifted to UTC)."""
    with zipfile.ZipFile(BytesIO(blob)) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".csv"))
        text = zf.read(name).decode("ascii", errors="replace")
    ts, close = [], []
    for line in text.splitlines():
        if not line or ";" not in line:
            continue
        stamp, _o, _h, _l, c, *_rest = line.split(";")
        day, hm = stamp.split()
        wall = datetime(
            int(day[0:4]), int(day[4:6]), int(day[6:8]), int(hm[0:2]), int(hm[2:4]), tzinfo=timezone.utc
        )
        ts.append(int(wall.timestamp()))
        close.append(float(c))
    return np.array(ts, dtype=np.int64), np.array(close, dtype=np.float64)


def histdata() -> None:
    """A few months of public 1-minute bars. Dukascopy's hour files stalled; this source answers."""
    import requests

    HIST.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"
    for pair in HIST_PAIRS:
        chunks = []
        for year, month in HIST_MONTHS:
            dest = HIST / f"{pair}_{year}{month:02d}.zip"
            if dest.is_file() and dest.stat().st_size > 1000:
                blob = dest.read_bytes()
                say(f"  {pair} {year}-{month:02d} already on disk")
            else:
                blob = _hist_zip(session, pair, year, month)
                dest.write_bytes(blob)
                say(f"  {pair} {year}-{month:02d} {len(blob):,} bytes")
            chunks.append(_hist_parse(blob))
        ts = np.concatenate([c[0] for c in chunks])
        close = np.concatenate([c[1] for c in chunks])
        order = np.argsort(ts, kind="mergesort")
        ts, close = ts[order], close[order]
        keep = np.r_[True, ts[1:] != ts[:-1]]
        ts, close = ts[keep], close[keep]
        np.savez_compressed(HIST / f"{pair}.npz", ts=ts, c=close)
        say(
            f"  {pair} {len(ts):,} minutes · "
            f"{datetime.fromtimestamp(int(ts[0]), timezone.utc):%Y-%m-%d %H:%M} → "
            f"{datetime.fromtimestamp(int(ts[-1]), timezone.utc):%Y-%m-%d %H:%M} (file clock)"
        )


def _aligned_returns(ots, oc, dts, dc, shift_s: int):
    """Log returns on minutes present, this minute and the one before, on both feeds."""
    want = dts + shift_s
    pos = np.clip(np.searchsorted(want, ots), 0, len(want) - 1)
    hit = want[pos] == ots
    both = np.full(len(ots), np.nan)
    both[hit] = dc[pos[hit]]
    ro = np.diff(np.log(oc), prepend=np.nan)
    rb = np.diff(np.log(both), prepend=np.nan)
    prev = np.r_[False, hit[:-1]]
    ok = hit & prev & np.isfinite(ro) & np.isfinite(rb) & (oc > 0) & (both > 0)
    return ro, rb, ok, both


# Read off the day-by-day match, not from a label in the file. Through the
# weekend of 25 Oct 2026 the file clock is 4 hours behind Olymp's UTC; from
# 26 Oct 2026 it is 5 hours behind. One shift for the whole file drops the
# R-squared well below the real same-minute match.
HIST_CLOCK_CUT = int(datetime(2026, 10, 26, tzinfo=timezone.utc).timestamp())


def _hist_utc(dts: np.ndarray) -> np.ndarray:
    prov = dts + 4 * 3600
    return np.where(prov < HIST_CLOCK_CUT, prov, dts + 5 * 3600)


def join_hist() -> None:
    """Same-minute log returns after the measured clock shift. Lags -2..+2."""
    say("Olymp close against HistData close, log return")
    say("file clock +4h before 2026-10-26, +5h from 2026-10-26 (measured)")
    for pair in HIST_PAIRS:
        oz, dz = np.load(SPOT / f"{pair}.npz"), np.load(HIST / f"{pair}.npz")
        ots, oc = oz["ts"].astype(np.int64), oz["c"].astype(np.float64)
        dts, dc = dz["ts"].astype(np.int64), dz["c"].astype(np.float64)
        utc = _hist_utc(dts)
        pos = np.clip(np.searchsorted(utc, ots), 0, len(utc) - 1)
        hit = utc[pos] == ots
        both = np.full(len(ots), np.nan)
        both[hit] = dc[pos[hit]]
        ro = np.diff(np.log(oc), prepend=np.nan)
        rb = np.diff(np.log(both), prepend=np.nan)
        prev = np.r_[False, hit[:-1] & ((ots[1:] - ots[:-1]) == 60)]
        ok = hit & prev & np.isfinite(ro) & np.isfinite(rb) & (oc > 0) & (both > 0)
        say(f"\n  {pair}: minutes on both sides {int(ok.sum()):,}")
        line = "   R-squared by lag (public feed earlier → later):"
        for lag in (-2, -1, 0, 1, 2):
            a = ro[max(lag, 0): len(ro) + min(lag, 0)]
            b = rb[max(-lag, 0): len(rb) + min(-lag, 0)]
            m = ok[max(lag, 0): len(ok) + min(lag, 0)] & ok[max(-lag, 0): len(ok) + min(-lag, 0)]
            line += f"  {lag:+d}: {_r2(a[m], b[m]):.3f} (n={int(m.sum()):,})"
        say(line)
        pip = 0.01 if pair.endswith("JPY") else 0.0001
        gap = (oc[ok] - both[ok]) / pip
        say(
            f"   price gap Olymp − HistData: median {np.median(gap):+.2f} pips · "
            f"|gap| p50 {np.median(np.abs(gap)):.2f} · p99 {np.quantile(np.abs(gap), 0.99):.2f} · "
            f"within 1 pip {100 * (np.abs(gap) <= 1).mean():.2f}%"
        )


def join() -> None:
    say("Olymp close against Dukascopy mid close, log return")
    for pair in PAIRS:
        oz, dz = np.load(SPOT / f"{pair}.npz"), np.load(EXT / f"{pair}.npz")
        ots, oc = oz["ts"].astype(np.int64), oz["c"].astype(np.float64)
        dts, dc = dz["ts"].astype(np.int64), dz["c"].astype(np.float64)
        pos = np.clip(np.searchsorted(dts, ots), 0, len(dts) - 1)
        hit = dts[pos] == ots
        both = np.full(len(ots), np.nan)
        both[hit] = dc[pos[hit]]
        ro = np.diff(np.log(oc), prepend=np.nan)
        rb = np.diff(np.log(both), prepend=np.nan)
        # a return needs this minute and the previous minute on both feeds
        prev = np.r_[False, hit[:-1]]
        ok = hit & prev & np.isfinite(ro) & np.isfinite(rb)
        say(f"\n  {pair}: minutes on both sides {int(ok.sum()):,}")
        line = "   R-squared of minute returns by lag (Dukascopy earlier → later):"
        for lag in (-2, -1, 0, 1, 2):
            a = ro[max(lag, 0): len(ro) + min(lag, 0)]
            b = rb[max(-lag, 0): len(rb) + min(-lag, 0)]
            m = ok[max(lag, 0): len(ok) + min(lag, 0)] & ok[max(-lag, 0): len(ok) + min(-lag, 0)]
            line += f"  {lag:+d}: {_r2(a[m], b[m]):.3f} (n={int(m.sum()):,})"
        say(line)
        basis = np.log(oc) - np.log(both)
        say(
            f"   price gap Olymp − Dukascopy: median {1e4 * np.nanmedian(basis[ok]):+.2f} bp · "
            f"5%..95% {1e4 * np.nanquantile(basis[ok], 0.05):+.2f}.."
            f"{1e4 * np.nanquantile(basis[ok], 0.95):+.2f} bp"
        )


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "triangle"
    if cmd == "triangle":
        triangle()
    elif cmd == "download":
        download()
        build()
    elif cmd == "histdata":
        histdata()
        join_hist()
    elif cmd == "join":
        join()
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
