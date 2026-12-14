# AI-Generated Code - 2026-12-07 - Grok 4.7
"""
Currency-only rules and models for the 28 non-OTC pairs.

Sandbox. No orders. Does not read the account token and does not touch the
crypto runner. The last 120 trading days are the exam. Nothing in this file
prints a win rate on those days unless `exam` is called, and `exam` returns
immediately unless the build-period gate was already passed.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_book.py all

Calendar: forex/calendar.py only stores this week's high-impact names from a
live feed. It has no history of past release times, so the release rules use
08:30 and 10:00 America/New_York, the two clocks named in the brief.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gc
import heapq
import json
import resource
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import ft_sandbox_review as rv
import ft_strategy_lab as lab
from ft_sandbox_retrain import fit_boost, score_model

ROOT = Path(__file__).resolve().parent
SPOT = ROOT / ".ot_lab_data" / "60s_spot"
PAYLOG = ROOT / ".ot_lab_data" / "60s_index" / "payout_minute.jsonl"
OUTD = ROOT / ".ot_lab_data" / "fx_book"
META = OUTD / "meta.json"
FEAT = OUTD / "feat.f32"
RULES_JSON = ROOT / "ft_sandbox_fx_rules.json"
MODEL_JSON = ROOT / "ft_sandbox_fx_model.json"
GATE_JSON = ROOT / "ft_sandbox_fx_gate.json"
EXAM_JSON = ROOT / "ft_sandbox_fx_exam.json"
TICKETS = OUTD / "build_tickets.npz"

LOOKBACK = lab.LOOKBACK
BE = 55.56
EXAM_N = 120
WARM = 150
BLOCK = 60
PIP_JPY = 0.01
PIP = 0.0001
CCYS = ("AUD", "CAD", "CHF", "EUR", "GBP", "JPY", "NZD", "USD")
MAJORS = set(lab.MAJORS)
CLOSE_FALLBACK = 17 * 60  # used only if the build sample has no last-bar minute
BUCKETS = (
    ("top20_5", 0.80, 0.95),
    ("top5_1", 0.95, 0.99),
    ("top1_0.2", 0.99, 0.998),
    ("top0.2", 0.998, 1.01),
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def mem_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def utc_day(day: int) -> str:
    return datetime.fromtimestamp(int(day) * 86400, timezone.utc).strftime("%Y-%m-%d")


def pip_of(pair: str) -> float:
    return PIP_JPY if "JPY" in pair else PIP


def load_meta() -> dict:
    return json.loads(META.read_text(encoding="utf-8"))


def _test_thin() -> None:
    ts = np.arange(0, 600, 60, dtype=np.int64)
    out = thin_time(np.arange(10), ts, 3)
    if list(out) != [0, 3, 6, 9]:
        raise SystemExit(f"thin_time self-test failed: {list(out)}")


def thin_time(idx: np.ndarray, ts: np.ndarray, hold: int) -> np.ndarray:
    """Next ticket only once the previous one has settled, hold minutes later."""
    if len(idx) == 0 or hold <= 1 and len(idx) < 2:
        return idx
    if hold <= 1:
        return idx
    t = ts[idx]
    nxt = np.searchsorted(t, t + hold * 60, side="left")
    keep = []
    k = 0
    n = len(idx)
    while k < n:
        keep.append(k)
        nk = int(nxt[k])
        if nk <= k:
            nk = k + 1
        k = nk
    return idx[np.asarray(keep, dtype=np.int64)]


# ── grid and the locked split ────────────────────────────────────────────
def build_grid() -> dict:
    OUTD.mkdir(parents=True, exist_ok=True)
    pairs = sorted(p.stem for p in SPOT.glob("*.npz") if ".tmp." not in p.name and p.suffix == ".npz")
    if len(pairs) != 28:
        raise SystemExit(f"expected 28 pairs, found {len(pairs)}")
    loaded = []
    for name in pairs:
        z = np.load(SPOT / f"{name}.npz")
        loaded.append((z["ts"].astype(np.int64), *[z[k].astype(np.float32) for k in "ohlc"]))
    ts = np.unique(np.concatenate([a[0] for a in loaded]))
    T, P = len(ts), len(pairs)
    o = np.full((T, P), np.nan, np.float32)
    h = np.full((T, P), np.nan, np.float32)
    l = np.full((T, P), np.nan, np.float32)
    c = np.full((T, P), np.nan, np.float32)
    for j, (t, oo, hh, ll, cc) in enumerate(loaded):
        ix = np.searchsorted(ts, t)
        o[ix, j], h[ix, j], l[ix, j], c[ix, j] = oo, hh, ll, cc
    present = np.isfinite(c)
    day = (ts // 86400).astype(np.int32)
    dow = (day + 3) % 7
    # A trading day is a weekday with a real session on EURUSD.
    eur = pairs.index("EURUSD")
    counts = np.bincount(day[present[:, eur]], minlength=int(day.max()) + 1)
    days = np.flatnonzero((counts >= 100) & (((np.arange(len(counts)) + 3) % 7) < 5))
    if len(days) <= EXAM_N + WARM + BLOCK:
        raise SystemExit(f"only {len(days)} trading days")
    exam_days = days[-EXAM_N:]
    build_days = days[:-EXAM_N]
    forward_days = build_days[WARM:]
    blocks = []
    for s in range(0, len(forward_days), BLOCK):
        blocks.append([int(x) for x in forward_days[s:s + BLOCK]])
    # A short tail is part of the last full step, not a seventh block.
    if len(blocks) >= 2 and len(blocks[-1]) < 30:
        blocks[-2].extend(blocks.pop())
    # Scheduled close, measured on build days only: median last printed minute.
    is_build = np.isin(day, build_days)
    last_mod = []
    for d in build_days:
        m = present[:, eur] & (day == d)
        if m.any():
            last_mod.append(int((ts[m][-1] % 86400) // 60))
    close_min = int(np.median(last_mod)) if last_mod else CLOSE_FALLBACK
    meta = {
        "pairs": pairs,
        "T": int(T),
        "exam_days": [int(x) for x in exam_days],
        "build_days": [int(x) for x in build_days],
        "forward_days": [int(x) for x in forward_days],
        "blocks": blocks,
        "warmup_days": WARM,
        "close_minute": close_min,
        "exam_first": utc_day(int(exam_days[0])),
        "exam_last": utc_day(int(exam_days[-1])),
        "build_first": utc_day(int(build_days[0])),
        "build_last": utc_day(int(build_days[-1])),
        "n_forward_days": int(len(forward_days)),
        "n_build_days": int(len(build_days)),
        "n_blocks": len(blocks),
    }
    META.write_text(json.dumps(meta), encoding="utf-8")
    np.savez(OUTD / "grid.npz", ts=ts, o=o, h=h, l=l, c=c, present=present.astype(np.uint8), day=day)
    say(f"EXAM LOCKED {meta['exam_first']} → {meta['exam_last']} ({EXAM_N} trading days). Not scored.")
    say(f"BUILD {meta['build_first']} → {meta['build_last']} ({meta['n_build_days']} trading days).")
    say(f"FORWARD {utc_day(int(forward_days[0]))} → {meta['build_last']} "
        f"({meta['n_forward_days']} days, {len(blocks)} blocks, first block {len(blocks[0])} days, "
        f"last block {len(blocks[-1])} days).")
    say(f"grid {T:,} minutes × {P} pairs · scheduled close {close_min // 60:02d}:{close_min % 60:02d} UTC "
        f"(median last build bar) · mem {mem_gb():.2f} GB")
    _triangle_check(ts, c, present, day, pairs, build_days)
    return meta


def _usd_per(c: np.ndarray, present: np.ndarray, pairs: list[str]) -> np.ndarray:
    """USD per 1 unit of each currency. Shape (8, T). NaN when that leg is missing."""
    T = c.shape[0]
    out = np.full((8, T), np.nan, np.float64)
    out[CCYS.index("USD")] = 1.0
    ix = {p: i for i, p in enumerate(pairs)}
    for k, ccy in enumerate(CCYS):
        if ccy == "USD":
            continue
        direct = f"{ccy}USD"
        inv = f"USD{ccy}"
        if direct in ix:
            j = ix[direct]
            m = present[:, j]
            out[k, m] = c[m, j]
        elif inv in ix:
            j = ix[inv]
            m = present[:, j] & (c[:, j] > 0)
            out[k, m] = 1.0 / c[m, j]
    return out


def _triangle_gap(c, present, pairs) -> np.ndarray:
    usd = _usd_per(c, present, pairs)
    T, P = c.shape
    gap = np.full((T, P), np.nan, np.float32)
    ci = {name: i for i, name in enumerate(CCYS)}
    for j, pair in enumerate(pairs):
        b, q = pair[:3], pair[3:]
        if "USD" in (b, q):
            continue
        implied = usd[ci[b]] / usd[ci[q]]
        m = present[:, j] & np.isfinite(implied) & (implied > 0)
        gap[m, j] = ((c[m, j] - implied[m]) / pip_of(pair)).astype(np.float32)
    return gap


def _triangle_check(ts, c, present, day, pairs, build_days) -> None:
    gap = _triangle_gap(c, present, pairs)
    j = pairs.index("EURJPY")
    m = present[:, j] & np.isfinite(gap[:, j]) & np.isin(day, build_days)
    med = float(np.median(np.abs(gap[m, j])))
    say(f"triangle check EURJPY median |gap| on build days {med:.3f} pips ({int(m.sum()):,} minutes)")
    if not np.isfinite(med) or med > 1.5:
        raise SystemExit("triangle formula does not match a real cross; stopping before any scoring")


def load_grid() -> dict:
    z = np.load(OUTD / "grid.npz")
    meta = load_meta()
    return {
        "ts": z["ts"].astype(np.int64),
        "o": z["o"].astype(np.float32),
        "h": z["h"].astype(np.float32),
        "l": z["l"].astype(np.float32),
        "c": z["c"].astype(np.float32),
        "present": z["present"].astype(bool),
        "day": z["day"].astype(np.int32),
        "pairs": meta["pairs"],
        "meta": meta,
    }


def day_mask(day: np.ndarray, days: list[int], nmax: int) -> np.ndarray:
    m = np.zeros(nmax + 1, dtype=bool)
    m[np.asarray(days, dtype=np.int64)] = True
    return m[day]


# ── features ─────────────────────────────────────────────────────────────
def build_features() -> None:
    t0 = time.time()
    g = load_grid()
    meta = g["meta"]
    ts, o, h, l, c, present, day = g["ts"], g["o"], g["h"], g["l"], g["c"], g["present"], g["day"]
    pairs = g["pairs"]
    T, P = c.shape
    # Lab path: ffilled prices, same construction as ft_strategy_lab.load_grid.
    c64 = pd.DataFrame(c).ffill().bfill().to_numpy(dtype=np.float64)
    o64 = np.where(present, o, c64)
    h64 = np.where(present, h, c64)
    l64 = np.where(present, l, c64)
    lab_g = {
        "ts": ts, "o": o64, "h": h64, "l": l64, "c": c64, "present": present,
        "pairs": pairs, "size": 60, "horizons": (1,), "ml_h": [0], "d1": 0,
    }
    say("cross-pair features for the lab's 50…")
    lab_g["xfeat"] = lab.cross_pair_features(lab_g)
    lab._G.clear()
    lab._G.update(lab_g)
    frozen_names = None
    pkl = ROOT / ".ot_lab_data" / "frozen_spot_60s.pkl"
    if pkl.is_file():
        import pickle
        with pkl.open("rb") as fh:
            frozen_names = list(pickle.load(fh)["features"])
    extra_names = [
        "str_g1", "str_r1", "str_g5", "str_r5", "str_g15", "str_r15", "str_g60", "str_r60",
        "tri_pips", "tri_z60",
        "clk_lon", "clk_ny", "clk_since", "clk_until", "clk_minute",
        "day_open", "day_high", "day_low", "day_yday", "day_range",
        "rnd_00", "rnd_50",
    ]
    F = 50 + len(extra_names)
    mm = np.lib.format.open_memmap(FEAT, mode="w+", dtype=np.float32, shape=(P, T, F))
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    names0 = None
    for j in range(P):
        _j, names, X, Y = lab._feature_worker(j)
        if names0 is None:
            names0 = names
            if frozen_names is not None and names != frozen_names:
                raise SystemExit("lab feature names do not match the frozen spot model")
            if len(names) != 50:
                raise SystemExit(f"expected 50 lab features, got {len(names)}")
        elif names != names0:
            raise SystemExit(f"{pairs[j]} feature list differs")
        mm[j, :, :50] = X
        del X, Y
        if (j + 1) % 4 == 0 or j + 1 == P:
            say(f"  lab features {j + 1}/{P} · {time.time() - t0:.0f}s · mem {mem_gb():.2f} GB")
    del lab_g, c64, o64, h64, l64
    lab._G.clear()
    gc.collect()
    say("currency features…")
    extra = _extra_features(g)
    if extra.shape != (P, T, len(extra_names)):
        raise SystemExit(f"extra feature shape {extra.shape}")
    mm[:, :, 50:] = np.clip(np.nan_to_num(extra, nan=0.0, posinf=0.0, neginf=0.0), -5, 5)
    mm.flush()
    del mm, extra
    meta["features"] = names0 + extra_names
    meta["n_features"] = F
    META.write_text(json.dumps(meta), encoding="utf-8")
    say(f"features {F} columns · {time.time() - t0:.0f}s · mem {mem_gb():.2f} GB")


def _scaled_moves(c, ts, present) -> dict[int, np.ndarray]:
    T, P = c.shape
    r = np.full((T, P), np.nan, np.float64)
    step = np.zeros(T, dtype=bool)
    step[1:] = ts[1:] - ts[:-1] == 60
    r[1:] = np.where(step[1:, None] & present[1:] & present[:-1], c[1:] - c[:-1], np.nan)
    vol = pd.DataFrame(r).rolling(60, min_periods=20).std().shift(1).to_numpy()
    out = {}
    for k in (1, 5, 15, 60):
        mv = np.full((T, P), np.nan, np.float64)
        dt = ts[k:] - ts[:-k]
        good = (dt == 60 * k)[:, None] & present[k:] & present[:-k]
        v = vol[k:]
        mv[k:] = np.where(good & np.isfinite(v) & (v > 0), (c[k:] - c[:-k]) / (v * np.sqrt(k)), np.nan)
        out[k] = mv
    return out


def _strength(move: np.ndarray, pairs: list[str]) -> np.ndarray:
    """Average signed vol-scaled move of each currency. Shape (8, T)."""
    T = move.shape[0]
    acc = np.zeros((8, T), np.float64)
    cnt = np.zeros((8, T), np.float64)
    ci = {n: i for i, n in enumerate(CCYS)}
    for j, pair in enumerate(pairs):
        b, q = ci[pair[:3]], ci[pair[3:]]
        m = move[:, j]
        good = np.isfinite(m)
        acc[b, good] += m[good]
        cnt[b, good] += 1
        acc[q, good] += -m[good]
        cnt[q, good] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        s = acc / cnt
    s[cnt < 1] = np.nan
    return s


def _extra_features(g: dict) -> np.ndarray:
    ts, o, h, l, c = g["ts"], g["o"], g["h"], g["l"], g["c"]
    present, day, pairs = g["present"], g["day"], g["pairs"]
    meta = g["meta"]
    T, P = c.shape
    moves = _scaled_moves(c, ts, present)
    # Per pair: base−quote strength excluding itself, and own move minus that.
    str_cols = {}
    ci = {n: i for i, n in enumerate(CCYS)}
    for k, mv in moves.items():
        acc = np.zeros((8, T), np.float64)
        cnt = np.zeros((8, T), np.float64)
        for j, pair in enumerate(pairs):
            m = mv[:, j]
            good = np.isfinite(m)
            b, q = ci[pair[:3]], ci[pair[3:]]
            acc[b, good] += m[good]
            cnt[b, good] += 1
            acc[q, good] += -m[good]
            cnt[q, good] += 1
        gap = np.zeros((T, P), np.float32)
        resid = np.zeros((T, P), np.float32)
        for j, pair in enumerate(pairs):
            b, q = ci[pair[:3]], ci[pair[3:]]
            m = mv[:, j]
            good = np.isfinite(m)
            sb = np.where(good, acc[b] - m, acc[b])
            sq = np.where(good, acc[q] - (-m), acc[q])
            cb = np.where(good, cnt[b] - 1, cnt[b])
            cq = np.where(good, cnt[q] - 1, cnt[q])
            with np.errstate(invalid="ignore", divide="ignore"):
                gb = sb / cb
                gq = sq / cq
            ok = (cb >= 1) & (cq >= 1) & np.isfinite(gb) & np.isfinite(gq)
            gg = np.where(ok, gb - gq, 0.0)
            gap[:, j] = gg.astype(np.float32)
            resid[:, j] = np.where(ok & np.isfinite(m), m - gg, 0.0).astype(np.float32)
        str_cols[k] = (gap, resid)

    gap_pips = _triangle_gap(c, present, pairs)
    tri_z = np.zeros((T, P), np.float32)
    for j in range(P):
        z = pd.Series(gap_pips[:, j]).rolling(60, min_periods=20).mean()
        sd = pd.Series(gap_pips[:, j]).rolling(60, min_periods=20).std()
        zz = (pd.Series(gap_pips[:, j]) - z) / sd.where(sd > 0)
        tri_z[:, j] = np.nan_to_num(zz.to_numpy(), nan=0.0).astype(np.float32) / 3.0

    idx = pd.to_datetime(ts, unit="s", utc=True)
    lon = idx.tz_convert("Europe/London")
    ny = idx.tz_convert("America/New_York")
    lon_m = (np.asarray(lon.hour) * 60 + np.asarray(lon.minute) - 480).astype(np.float32)
    ny_m = (np.asarray(ny.hour) * 60 + np.asarray(ny.minute) - 480).astype(np.float32)
    minute = ((ts % 3600) // 60).astype(np.float32)

    close_mod = int(meta["close_minute"]) * 60
    until = ((close_mod - (ts % 86400)) / 60.0).astype(np.float32)

    # ATR for day distances, and the day-structure / clock-since columns.
    prev_c = np.vstack([np.full((1, P), np.nan, np.float32), c[:-1]])
    step = np.zeros(T, dtype=bool)
    step[1:] = ts[1:] - ts[:-1] == 60
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    tr = np.where(present, np.where(step[:, None], tr, h - l), np.nan)
    tr_f = pd.DataFrame(tr).ffill().to_numpy()
    atr = pd.DataFrame(tr_f).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()
    atr = np.where(present & (atr > 0), atr, np.nan)

    since = np.zeros((T, P), np.float32)
    d_open = np.zeros((T, P), np.float32)
    d_high = np.zeros((T, P), np.float32)
    d_low = np.zeros((T, P), np.float32)
    d_yday = np.zeros((T, P), np.float32)
    d_range = np.zeros((T, P), np.float32)
    # Completed ranges per pair, for the 20-day median. Build days and exam days
    # both get a causal value: only days already finished.
    cuts = np.flatnonzero(np.diff(day)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, T]
    hist: list[list[float]] = [[] for _ in range(P)]
    yday = np.full(P, np.nan, np.float64)
    for s, e in zip(starts, ends):
        sl = slice(s, e)
        for j in range(P):
            pr = present[sl, j]
            if not pr.any():
                continue
            first = int(np.flatnonzero(pr)[0])
            last = int(np.flatnonzero(pr)[-1])
            since[s:e, j] = np.where(pr, (np.arange(e - s) - first), 0).astype(np.float32)
            op = float(o[s + first, j])
            cc = c[sl, j]
            hh = np.where(pr, h[sl, j], -np.inf)
            ll = np.where(pr, l[sl, j], np.inf)
            rh = np.maximum.accumulate(hh)
            rl = np.minimum.accumulate(ll)
            a = atr[sl, j]
            ok = pr & np.isfinite(a)
            d_open[sl, j] = np.where(ok, (cc - op) / a, 0).astype(np.float32)
            d_high[sl, j] = np.where(ok & np.isfinite(rh), (cc - rh) / a, 0).astype(np.float32)
            d_low[sl, j] = np.where(ok & np.isfinite(rl), (cc - rl) / a, 0).astype(np.float32)
            if np.isfinite(yday[j]):
                d_yday[sl, j] = np.where(ok, (cc - yday[j]) / a, 0).astype(np.float32)
            today_range = float(h[s + first:s + last + 1, j][pr[first:last + 1]].max()
                                - l[s + first:s + last + 1, j][pr[first:last + 1]].min()) if pr.any() else np.nan
            prior = hist[j][-20:]
            if prior and np.isfinite(today_range):
                med = float(np.median(prior))
                if med > 0:
                    run_hi = np.where(np.isfinite(rh), rh, np.nan)
                    run_lo = np.where(np.isfinite(rl), rl, np.nan)
                    run = run_hi - run_lo
                    d_range[sl, j] = np.where(ok & np.isfinite(run), run / med - 1, 0).astype(np.float32)
            if pr.any() and np.isfinite(today_range):
                hist[j].append(today_range)
                yday[j] = float(c[s + last, j])

    rnd00 = np.zeros((T, P), np.float32)
    rnd50 = np.zeros((T, P), np.float32)
    for j, pair in enumerate(pairs):
        pips = c[:, j] / pip_of(pair)
        d00 = np.abs(pips - np.round(pips / 100.0) * 100.0)
        d50 = np.abs(pips - (np.round((pips - 50.0) / 100.0) * 100.0 + 50.0))
        m = present[:, j]
        rnd00[m, j] = (d00[m] / 25.0).astype(np.float32)
        rnd50[m, j] = (d50[m] / 25.0).astype(np.float32)

    # Stack per pair: (P, T, 22)
    out = np.zeros((P, T, 22), np.float32)
    for j in range(P):
        cols = []
        for k in (1, 5, 15, 60):
            cols.append(str_cols[k][0][:, j] / 3.0)
            cols.append(str_cols[k][1][:, j] / 3.0)
        cols.append(np.nan_to_num(gap_pips[:, j], nan=0.0) / 3.0)
        cols.append(tri_z[:, j])
        cols.append(lon_m / 240.0)
        cols.append(ny_m / 240.0)
        cols.append(since[:, j] / 240.0)
        cols.append(until / 240.0)
        cols.append(minute / 30.0)
        cols.append(d_open[:, j])
        cols.append(d_high[:, j])
        cols.append(d_low[:, j])
        cols.append(d_yday[:, j])
        cols.append(d_range[:, j])
        cols.append(rnd00[:, j])
        cols.append(rnd50[:, j])
        out[j] = np.column_stack(cols).astype(np.float32)
    # lon_m was computed once; the column stack above references it. Done.
    del lon_m
    return out


# The clock columns above use lon_m / ny_m computed inside _extra_features.
# They are created there; this placeholder keeps the name list honest.


def make_valid(ts, o, c, present, hold: int):
    T, P = c.shape
    ok = np.zeros((T, P), dtype=bool)
    diff = np.full((T, P), np.nan, np.float32)
    if T <= LOOKBACK + hold:
        return ok, diff
    cs = np.vstack([np.zeros((1, P), np.int32), np.cumsum(present, axis=0, dtype=np.int32)])
    idx = np.arange(LOOKBACK, T - hold)
    count = cs[idx + hold + 1] - cs[idx - LOOKBACK]
    span = ts[idx + hold] - ts[idx - LOOKBACK]
    good = (count == LOOKBACK + hold + 1) & (span == 60 * (LOOKBACK + hold))[:, None]
    ok[idx] = good
    diff[idx] = np.where(good, c[idx + hold] - o[idx + 1], np.nan)
    return ok, diff


def forward_table(meta: dict, day: np.ndarray):
    nmax = int(max(int(day.max()), max(meta["build_days"] + meta["exam_days"])))
    is_fwd = np.zeros(nmax + 1, dtype=bool)
    is_fwd[np.asarray(meta["forward_days"], dtype=np.int64)] = True
    is_exam = np.zeros(nmax + 1, dtype=bool)
    is_exam[np.asarray(meta["exam_days"], dtype=np.int64)] = True
    if np.any(is_fwd & is_exam):
        raise SystemExit("forward and exam days overlap")
    return is_fwd, is_exam, nmax


# ── rules ────────────────────────────────────────────────────────────────
def variants() -> list[dict]:
    out = []
    for k in (1.0, 1.5, 2.0, 3.0):
        for h in (1, 2, 3, 5):
            out.append({"id": f"tri_{k:g}|{h}m", "kind": "tri", "k": k, "hold": h})
    for win in (15, 60):
        for side in ("follow", "fade"):
            for h in (5, 10, 15):
                out.append({"id": f"str_{win}_{side}|{h}m", "kind": "str", "win": win, "side": side, "hold": h})
    for sess in ("lon", "ny"):
        for window in (15, 30):
            for side in ("follow", "fade"):
                for h in (5, 10, 15):
                    out.append({"id": f"open_{sess}_{window}_{side}|{h}m",
                                "kind": "open", "sess": sess, "window": window, "side": side, "hold": h})
    for hm, label in (((8, 30), "0830"), ((10, 0), "1000")):
        for side in ("follow", "fade"):
            for h in (2, 5, 10):
                out.append({"id": f"rel_{label}_{side}|{h}m", "kind": "rel", "hm": hm, "side": side, "hold": h})
    for side in ("follow", "fade"):
        for h in (5, 10):
            out.append({"id": f"round_{side}|{h}m", "kind": "round", "side": side, "hold": h})
    for side in ("follow", "fade"):
        for h in (5, 10, 15):
            out.append({"id": f"extreme_{side}|{h}m", "kind": "ext", "side": side, "hold": h})
    if len(out) > 150:
        raise SystemExit(f"{len(out)} variants exceeds the cap of 150")
    return out


def _clocks(ts: np.ndarray):
    idx = pd.to_datetime(ts, unit="s", utc=True)
    lon = idx.tz_convert("Europe/London")
    ny = idx.tz_convert("America/New_York")
    lon_m = np.asarray(lon.hour, dtype=np.int16) * 60 + np.asarray(lon.minute, dtype=np.int16)
    ny_m = np.asarray(ny.hour, dtype=np.int16) * 60 + np.asarray(ny.minute, dtype=np.int16)
    return lon_m, ny_m


def _prepare_rule_signals(g: dict) -> dict:
    ts, o, h, l, c = g["ts"], g["o"], g["h"], g["l"], g["c"],
    present, day, pairs = g["present"], g["day"], g["pairs"]
    T, P = c.shape
    gap = _triangle_gap(c, present, pairs)
    moves = _scaled_moves(c, ts, present)
    ci = {n: i for i, n in enumerate(CCYS)}
    strength = {k: _strength(mv, pairs) for k, mv in moves.items()}
    str_fire = {}
    for k in (15, 60):
        S = strength[k]
        finite = np.isfinite(S).all(0)
        Shi = np.where(np.isfinite(S), S, -np.inf)
        Slo = np.where(np.isfinite(S), S, np.inf)
        strong = np.argmax(Shi, axis=0)
        weak = np.argmin(Slo, axis=0)
        fire = np.zeros((T, P), dtype=bool)
        for j, pair in enumerate(pairs):
            b, q = ci[pair[:3]], ci[pair[3:]]
            fire[:, j] = finite & (strong == b) & (weak == q) & present[:, j]
        str_fire[k] = fire
    lon_m, ny_m = _clocks(ts)
    # Session open: exact 08:00 bar must exist, then the next `window` minutes.
    open_sig = {}
    for sess, minutes in (("lon", lon_m), ("ny", ny_m)):
        at_open = minutes == 480
        for window in (15, 30):
            sig = np.zeros((T, P), np.int8)
            in_win = (minutes >= 480) & (minutes < 480 + window)
            # open price carried forward from the exact open bar, per day
            for s, e in _day_slices(day):
                for j in range(P):
                    rows = np.flatnonzero(at_open[s:e] & present[s:e, j])
                    if len(rows) == 0:
                        continue
                    op = float(o[s + int(rows[0]), j])
                    sl = slice(s, e)
                    m = in_win[sl] & present[sl, j]
                    mv = c[sl, j] - op
                    sig[sl, j] = np.where(m & (mv != 0), np.sign(mv), 0).astype(np.int8)
            open_sig[(sess, window)] = sig
    # Release minutes. Usual move = median of prior days' median |close-open|.
    rel = {}
    day_med = np.full((int(day.max()) + 1, P), np.nan, np.float64)
    for s, e in _day_slices(day):
        d = int(day[s])
        for j in range(P):
            m = present[s:e, j]
            if m.sum() < 30:
                continue
            day_med[d, j] = float(np.median(np.abs(c[s:e, j][m] - o[s:e, j][m])))
    usual = np.full((T, P), np.nan, np.float64)
    hist = [[] for _ in range(P)]
    for s, e in _day_slices(day):
        d = int(day[s])
        for j in range(P):
            prior = hist[j][-20:]
            if len(prior) >= 5:
                usual[s:e, j] = float(np.median(prior))
            if np.isfinite(day_med[d, j]):
                hist[j].append(float(day_med[d, j]))
    for hm in ((8, 30), (10, 0)):
        at = ny_m == hm[0] * 60 + hm[1]
        sig = np.zeros((T, P), np.int8)
        for j in range(P):
            m = at & present[:, j] & np.isfinite(usual[:, j]) & (usual[:, j] > 0)
            mv = c[:, j] - o[:, j]
            big = m & (np.abs(mv) > 3.0 * usual[:, j]) & (mv != 0)
            sig[big, j] = np.sign(mv[big]).astype(np.int8)
        rel[hm] = sig
    # Round-number crosses and day extremes.
    rnd = np.zeros((T, P), np.int8)
    ext = np.zeros((T, P), np.int8)
    for j, pair in enumerate(pairs):
        pips = c[:, j] / pip_of(pair)
        prev = np.r_[np.nan, pips[:-1]]
        step = np.r_[False, ts[1:] - ts[:-1] == 60]
        both = present[:, j] & np.r_[False, present[:-1, j]] & step & np.isfinite(prev)
        crossed = both & (np.floor(prev / 100.0) != np.floor(pips / 100.0))
        rnd[crossed, j] = np.sign(pips[crossed] - prev[crossed]).astype(np.int8)
    for s, e in _day_slices(day):
        for j in range(P):
            pr = present[s:e, j]
            if pr.sum() < 180:
                continue
            first = int(np.flatnonzero(pr)[0])
            hh = np.where(pr, h[s:e, j], -np.inf)
            ll = np.where(pr, l[s:e, j], np.inf)
            prior_hi = np.r_[-np.inf, np.maximum.accumulate(hh)[:-1]]
            prior_lo = np.r_[np.inf, np.minimum.accumulate(ll)[:-1]]
            mins = np.arange(e - s) - first
            late = mins >= 180
            nh = pr & late & (h[s:e, j] > prior_hi) & np.isfinite(prior_hi)
            nl = pr & late & (l[s:e, j] < prior_lo) & np.isfinite(prior_lo)
            both = nh & nl
            sig = np.zeros(e - s, np.int8)
            sig[nh & ~both] = 1
            sig[nl & ~both] = -1
            ext[s:e, j] = sig
    return {"gap": gap, "str": str_fire, "open": open_sig, "rel": rel, "round": rnd, "ext": ext}


def _day_slices(day: np.ndarray):
    cuts = np.flatnonzero(np.diff(day)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(day)]
    return list(zip(starts, ends))


def _sig_of(spec: dict, prep: dict) -> np.ndarray:
    if spec["kind"] == "tri":
        g = prep["gap"]
        sig = np.zeros(g.shape, np.int8)
        m = np.isfinite(g) & (np.abs(g) > spec["k"])
        sig[m] = np.sign(-g[m]).astype(np.int8)
        return sig
    if spec["kind"] == "str":
        fire = prep["str"][spec["win"]]
        return np.where(fire, 1 if spec["side"] == "follow" else -1, 0).astype(np.int8)
    if spec["kind"] == "open":
        base = prep["open"][(spec["sess"], spec["window"])]
        return base if spec["side"] == "follow" else (-base).astype(np.int8)
    if spec["kind"] == "rel":
        base = prep["rel"][tuple(spec["hm"])]
        return base if spec["side"] == "follow" else (-base).astype(np.int8)
    if spec["kind"] == "round":
        base = prep["round"]
        return base if spec["side"] == "follow" else (-base).astype(np.int8)
    base = prep["ext"]
    return base if spec["side"] == "follow" else (-base).astype(np.int8)


def _collect(sig, hold, ts, valid, diff, day, is_fwd, pairs):
    days, wins, hours, majors, pair_i, tss, sides = [], [], [], [], [], [], []
    ties = 0
    hour = (ts % 86400) // 3600
    for j, name in enumerate(pairs):
        idx = np.flatnonzero((sig[:, j] != 0) & valid[:, j] & is_fwd[day])
        idx = thin_time(idx, ts, hold)
        if len(idx) == 0:
            continue
        mv = diff[idx, j] * sig[idx, j]
        tie = mv == 0
        ties += int(tie.sum())
        keep = ~tie
        if not keep.any():
            continue
        ii = idx[keep]
        days.append(day[ii])
        wins.append(mv[keep] > 0)
        hours.append(hour[ii])
        majors.append(np.full(len(ii), name in MAJORS, dtype=bool))
        pair_i.append(np.full(len(ii), j, dtype=np.uint8))
        tss.append(ts[ii])
        sides.append(sig[ii, j].astype(np.int8))
    if not days:
        return {
            "day": np.empty(0, np.int32), "win": np.empty(0, bool), "hour": np.empty(0, np.int8),
            "major": np.empty(0, bool), "pair": np.empty(0, np.uint8), "ts": np.empty(0, np.int64),
            "side": np.empty(0, np.int8), "ties": ties,
        }
    return {
        "day": np.concatenate(days).astype(np.int32),
        "win": np.concatenate(wins).astype(bool),
        "hour": np.concatenate(hours).astype(np.int8),
        "major": np.concatenate(majors),
        "pair": np.concatenate(pair_i),
        "ts": np.concatenate(tss).astype(np.int64),
        "side": np.concatenate(sides).astype(np.int8),
        "ties": ties,
    }


def _block_wrs(day, win, blocks) -> list[float | None]:
    out = []
    for b in blocks:
        m = np.isin(day, np.asarray(b, dtype=np.int32))
        n = int(m.sum())
        out.append(None if n == 0 else 100.0 * float(win[m].mean()))
    return out


def _alive(st: dict, block_wrs: list[float | None], n_blocks: int) -> bool:
    lo = st.get("lo")
    n_above = sum(w is not None and w > BE for w in block_wrs)
    return bool(lo is not None and lo > BE and n_above * 3 >= 2 * n_blocks)


def _record(kind: str, ident: str, pack: dict, meta: dict, hold: int) -> dict:
    if np.any(np.isin(pack["day"], np.asarray(meta["exam_days"], dtype=np.int32))):
        raise SystemExit("exam day leaked into a build score")
    st = rv.rate(pack["day"], pack["win"]) if len(pack["win"]) else {"n": 0, "wr": None, "lo": None, "hi": None, "days": 0}
    bw = _block_wrs(pack["day"], pack["win"], meta["blocks"])
    n_above = sum(w is not None and w > BE for w in bw)
    alive = _alive(st, bw, meta["n_blocks"])
    tpd = (st.get("n") or 0) / meta["n_forward_days"]
    decided = st.get("n") or 0
    return {
        "kind": kind, "id": ident, "hold": hold, "alive": alive,
        "n": decided, "ties": int(pack["ties"]),
        "tie_share": round(pack["ties"] / (pack["ties"] + decided), 4) if (pack["ties"] + decided) else None,
        "wr": st.get("wr"), "lo": st.get("lo"), "hi": st.get("hi"), "days": st.get("days"),
        "tickets_per_day": round(tpd, 3),
        "blocks_above": n_above, "block_wr": [None if w is None else round(w, 2) for w in bw],
        "payout_needed": None if not st.get("wr") else round((1 - st["wr"] / 100) / (st["wr"] / 100), 4),
    }


def tie_shares(g, meta, is_fwd) -> dict:
    out = {}
    for hold in (1, 2, 3, 5, 10, 15, 30):
        valid, diff = make_valid(g["ts"], g["o"], g["c"], g["present"], hold)
        m = valid & is_fwd[g["day"]][:, None]
        d = diff[m]
        d = d[np.isfinite(d)]
        out[str(hold)] = {
            "entries": int(len(d)),
            "tie_share": round(float((d == 0).mean()), 4) if len(d) else None,
        }
    return out


def run_rules() -> None:
    t0 = time.time()
    _test_thin()
    g = load_grid()
    meta = g["meta"]
    is_fwd, is_exam, nmax = forward_table(meta, g["day"])
    say(f"rule grid: {len(variants())} variants (cap 150). Release times are 08:30 and 10:00 New York; "
        f"forex/calendar.py has no historical releases.")
    say("tie share by expiry on forward build entries (not a rule):")
    shares = tie_shares(g, meta, is_fwd)
    for k, v in shares.items():
        say(f"  {k:>2}m  {v['tie_share']} of {v['entries']:,}")
    say("preparing rule signals…")
    prep = _prepare_rule_signals(g)
    say(f"  signals ready · mem {mem_gb():.2f} GB")
    cache: dict[int, tuple] = {}
    rows = []
    packs = {}
    for spec in variants():
        hold = spec["hold"]
        if hold not in cache:
            cache[hold] = make_valid(g["ts"], g["o"], g["c"], g["present"], hold)
        valid, diff = cache[hold]
        sig = _sig_of(spec, prep)
        # Hard mask: exam minutes cannot become a ticket.
        sig = sig.copy()
        sig[is_exam[g["day"]]] = 0
        sig[~is_fwd[g["day"]]] = 0
        pack = _collect(sig, hold, g["ts"], valid, diff, g["day"], is_fwd, g["pairs"])
        pack["hold"] = hold
        rec = _record("rule", spec["id"], pack, meta, hold)
        rows.append(rec)
        if pack["day"].size:
            packs[spec["id"]] = pack
        mark = "ALIVE" if rec["alive"] else "    "
        say(f"  {mark} {spec['id']:<28} n {rec['n']:>7}  {rec['wr']}%  "
            f"[{rec['lo']}–{rec['hi']}]  {rec['tickets_per_day']}/day  "
            f"blocks {rec['blocks_above']}/{meta['n_blocks']} {rec['block_wr']}")
    alive = [r for r in rows if r["alive"]]
    say(f"rules alive {len(alive)} / {len(rows)} · {time.time() - t0:.0f}s")
    _save_tickets({k: packs[k] for k in packs}, "rule")
    RULES_JSON.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "n_variants": len(rows),
        "release_clock": "08:30 and 10:00 America/New_York; calendar.py has no past release times",
        "tie_share_by_expiry_min": shares,
        "rules": rows,
    }, indent=1), encoding="utf-8")
    say(f"wrote {RULES_JSON.name}")


def _save_tickets(packs: dict, prefix: str) -> None:
    # Stored as compressed npz. Build tickets only.
    OUTD.mkdir(parents=True, exist_ok=True)
    path = OUTD / f"tickets_{prefix}.npz"
    blob = {}
    for i, (ident, pack) in enumerate(packs.items()):
        if pack["day"].size == 0:
            continue
        blob[f"id_{i}"] = np.array(ident)
        blob[f"d_{i}"] = pack["day"]
        blob[f"w_{i}"] = pack["win"].astype(np.uint8)
        blob[f"p_{i}"] = pack["pair"]
        blob[f"t_{i}"] = pack["ts"]
        blob[f"s_{i}"] = pack["side"]
        blob[f"h_{i}"] = np.int16(pack.get("hold", 0))
    if blob:
        np.savez_compressed(path, **blob)


# ── models ───────────────────────────────────────────────────────────────
def _feat():
    meta = load_meta()
    mm = np.lib.format.open_memmap(FEAT, mode="r", dtype=np.float32, shape=(len(meta["pairs"]), meta["T"], meta["n_features"]))
    return mm, meta


def _iter_rows(feat, j, idx, cols):
    for s in range(0, len(idx), 250_000):
        sl = idx[s:s + 250_000]
        yield np.ascontiguousarray(feat[j, sl][:, cols])


def fit_logit_stream(feat, valid, diff, day, day_ok, pairs_n, cols, hold_unused=None) -> np.ndarray:
    d = len(cols)
    w = np.zeros(d + 1, np.float64)
    reg = 5.0 * np.eye(d + 1)
    def chunks():
        for j in range(pairs_n):
            idx = np.flatnonzero(day_ok[day] & valid[:, j] & np.isfinite(diff[:, j]) & (diff[:, j] != 0))
            for X in _iter_rows(feat, j, idx, cols):
                y = None
                yield j, idx, X
        return
    # Rebuilt each iteration so the fit sees the same rows.
    def pass_chunks():
        out = []
        for j in range(pairs_n):
            idx = np.flatnonzero(day_ok[day] & valid[:, j] & np.isfinite(diff[:, j]) & (diff[:, j] != 0))
            y_full = (diff[idx, j] > 0).astype(np.float64)
            for s in range(0, len(idx), 250_000):
                sl = slice(s, s + 250_000)
                X = np.ascontiguousarray(feat[j, idx[sl]][:, cols], dtype=np.float64)
                out.append((X, y_full[sl]))
        return out
    # Materialising the chunk list would copy all X. Stream per iteration instead.
    for _it in range(8):
        grad = np.zeros(d + 1)
        hess = np.zeros((d + 1, d + 1))
        n = 0
        for j in range(pairs_n):
            idx = np.flatnonzero(day_ok[day] & valid[:, j] & np.isfinite(diff[:, j]) & (diff[:, j] != 0))
            y_full = (diff[idx, j] > 0).astype(np.float64)
            for s in range(0, len(idx), 250_000):
                sl = slice(s, s + 250_000)
                xb = np.ascontiguousarray(feat[j, idx[sl]][:, cols], dtype=np.float64)
                y = y_full[sl]
                lin = np.clip(xb @ w[:-1] + w[-1], -30.0, 30.0)
                p = 1.0 / (1.0 + np.exp(-lin))
                r = p - y
                ww = p * (1.0 - p)
                grad[:-1] += xb.T @ r
                grad[-1] += float(r.sum())
                xw = xb * ww[:, None]
                hess[:-1, :-1] += xb.T @ xw
                cross = np.asarray(xw.sum(axis=0)).reshape(-1)
                hess[:-1, -1] += cross
                hess[-1, :-1] += cross
                hess[-1, -1] += float(ww.sum())
                n += len(y)
        if n < 1000:
            raise SystemExit("logit saw fewer than 1000 training rows")
        w -= np.linalg.solve(hess + reg, grad + 5.0 * w)
    return w


def _quantiles(feat, model, kind, valid, diff, day, day_ok, n_pairs, cols) -> np.ndarray:
    parts = []
    for j in range(n_pairs):
        idx = np.flatnonzero(day_ok[day] & valid[:, j] & np.isfinite(diff[:, j]))
        for s in range(0, len(idx), 250_000):
            sl = idx[s:s + 250_000]
            X = np.ascontiguousarray(feat[j, sl][:, cols])
            sc = score_model(kind, model, X)
            parts.append(np.abs(sc).astype(np.float32))
    ab = np.concatenate(parts) if parts else np.zeros(1, np.float32)
    return np.quantile(ab, [0.80, 0.95, 0.99, 0.998]).astype(np.float64)


def _sample_boost(feat, valid, diff, day, day_ok, n_pairs, cols, seed: int):
    rng = np.random.default_rng(seed)
    idxs = []
    total = 0
    for j in range(n_pairs):
        idx = np.flatnonzero(day_ok[day] & valid[:, j] & np.isfinite(diff[:, j]) & (diff[:, j] != 0))
        idxs.append(idx)
        total += len(idx)
    if total < 1000:
        raise SystemExit("boost saw fewer than 1000 training rows")
    cap = min(500_000, total)
    pick = np.sort(rng.choice(total, size=cap, replace=False))
    X = np.empty((cap, len(cols)), np.float32)
    y = np.empty(cap, np.float64)
    cursor = 0
    filled = 0
    for j, idx in enumerate(idxs):
        n = len(idx)
        if n == 0:
            continue
        lo = int(np.searchsorted(pick, cursor, side="left"))
        hi = int(np.searchsorted(pick, cursor + n, side="left"))
        if hi > lo:
            local = pick[lo:hi] - cursor
            X[filled:filled + len(local)] = feat[j, idx[local]][:, cols]
            y[filled:filled + len(local)] = (diff[idx[local], j] > 0).astype(np.float64)
            filled += len(local)
        cursor += n
    return X[:filled], y[:filled]


def _apply_window(feat, model, kind, cols, valid, diff, day, day_ok, ts, pairs, hold, qs):
    """Tickets of the four buckets on one test window. Exam days must not be in day_ok."""
    q80, q95, q99, q998 = qs
    packs = [ {"day": [], "win": [], "hour": [], "major": [], "pair": [], "ts": [], "side": [], "ties": 0} for _ in range(4) ]
    hour = ((ts % 86400) // 3600).astype(np.int8)
    # AUC rows
    sc_all, y_all, d_all = [], [], []
    edges = (q80, q95, q99, q998)
    for j, name in enumerate(pairs):
        idx = np.flatnonzero(day_ok[day] & valid[:, j] & np.isfinite(diff[:, j]))
        if len(idx) == 0:
            continue
        sc = score_model(kind, model, np.ascontiguousarray(feat[j, idx][:, cols]))
        dv = diff[idx, j]
        decided = dv != 0
        if decided.any():
            sc_all.append(sc[decided])
            y_all.append((dv[decided] > 0).astype(np.uint8))
            d_all.append(day[idx[decided]])
        ab = np.abs(sc)
        sgn = np.sign(sc).astype(np.int8)
        masks = (
            (ab >= q80) & (ab < q95),
            (ab >= q95) & (ab < q99),
            (ab >= q99) & (ab < q998),
            ab >= q998,
        )
        for b, mask in enumerate(masks):
            sig_idx = idx[mask & (sgn != 0)]
            if len(sig_idx) == 0:
                continue
            sig_side = sgn[mask & (sgn != 0)]
            # thin in time
            order = np.argsort(sig_idx)
            sig_idx, sig_side = sig_idx[order], sig_side[order]
            kept = thin_time(sig_idx, ts, hold)
            # map side back
            side_of = dict(zip(sig_idx.tolist(), sig_side.tolist()))
            mv = diff[kept, j] * np.array([side_of[int(i)] for i in kept])
            tie = mv == 0
            packs[b]["ties"] += int(tie.sum())
            keep = ~tie
            if not keep.any():
                continue
            ii = kept[keep]
            packs[b]["day"].append(day[ii])
            packs[b]["win"].append(mv[keep] > 0)
            packs[b]["hour"].append(hour[ii])
            packs[b]["major"].append(np.full(len(ii), name in MAJORS))
            packs[b]["pair"].append(np.full(len(ii), j, np.uint8))
            packs[b]["ts"].append(ts[ii])
            packs[b]["side"].append(np.array([side_of[int(i)] for i in ii], np.int8))
    out_packs = []
    for p in packs:
        if not p["day"]:
            out_packs.append({
                "day": np.empty(0, np.int32), "win": np.empty(0, bool), "hour": np.empty(0, np.int8),
                "major": np.empty(0, bool), "pair": np.empty(0, np.uint8), "ts": np.empty(0, np.int64),
                "side": np.empty(0, np.int8), "ties": p["ties"], "hold": hold,
            })
        else:
            out_packs.append({
                "day": np.concatenate(p["day"]).astype(np.int32),
                "win": np.concatenate(p["win"]).astype(bool),
                "hour": np.concatenate(p["hour"]).astype(np.int8),
                "major": np.concatenate(p["major"]).astype(bool),
                "pair": np.concatenate(p["pair"]),
                "ts": np.concatenate(p["ts"]).astype(np.int64),
                "side": np.concatenate(p["side"]).astype(np.int8),
                "ties": p["ties"], "hold": hold,
            })
    if sc_all:
        return out_packs, np.concatenate(sc_all), np.concatenate(y_all), np.concatenate(d_all)
    return out_packs, np.empty(0, np.float32), np.empty(0, np.uint8), np.empty(0, np.int32)


def _auc(score: np.ndarray, y: np.ndarray) -> float | None:
    if len(score) < 100 or y.min() == y.max():
        return None
    order = np.argsort(score)
    y = y[order]
    n1 = float(y.sum())
    n0 = float(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return None
    ranks = np.arange(1, len(y) + 1, dtype=np.float64)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _merge(a: dict, b: dict) -> dict:
    if a["day"].size == 0:
        return b
    if b["day"].size == 0:
        a["ties"] = a.get("ties", 0) + b.get("ties", 0)
        return a
    return {
        "day": np.concatenate([a["day"], b["day"]]),
        "win": np.concatenate([a["win"], b["win"]]),
        "hour": np.concatenate([a["hour"], b["hour"]]),
        "major": np.concatenate([a["major"], b["major"]]),
        "pair": np.concatenate([a["pair"], b["pair"]]),
        "ts": np.concatenate([a["ts"], b["ts"]]),
        "side": np.concatenate([a["side"], b["side"]]),
        "ties": a["ties"] + b["ties"],
        "hold": a.get("hold", b.get("hold")),
    }


def _empty_pack(hold: int) -> dict:
    return {
        "day": np.empty(0, np.int32), "win": np.empty(0, bool), "hour": np.empty(0, np.int8),
        "major": np.empty(0, bool), "pair": np.empty(0, np.uint8), "ts": np.empty(0, np.int64),
        "side": np.empty(0, np.int8), "ties": 0, "hold": hold,
    }


def _steps(meta: dict):
    blocks = meta["blocks"]
    # Training days grow: warmup + all forward blocks before the one being scored.
    warm = meta["build_days"][:WARM]
    scored = []
    out = []
    for b in blocks:
        train = warm + scored
        out.append((train, b))
        scored = scored + b
    return out


def _day_ok_from(days: list[int], nmax: int) -> np.ndarray:
    m = np.zeros(nmax + 1, dtype=bool)
    m[np.asarray(days, dtype=np.int64)] = True
    return m


def run_models() -> None:
    t0 = time.time()
    g = load_grid()
    meta = g["meta"]
    feat, meta = _feat()
    if "features" not in meta:
        raise SystemExit("features have not been built")
    is_fwd, is_exam, nmax = forward_table(meta, g["day"])
    cols_all = list(range(meta["n_features"]))
    say(f"models · {meta['n_features']} features · forward {meta['n_forward_days']} days · mem {mem_gb():.2f} GB")
    results = []
    ticket_blob = {}
    aucs = {}
    group_gain = {}
    # Main models.
    for hold in (1, 2, 5, 10, 15, 30):
        kinds = ["logit"] + (["boost"] if hold in (5, 15) else [])
        valid, diff = make_valid(g["ts"], g["o"], g["c"], g["present"], hold)
        for kind in kinds:
            say(f"{kind} {hold}m")
            merged = [_empty_pack(hold) for _ in range(4)]
            sc_f, y_f = [], []
            for step, (train_days, test_days) in enumerate(_steps(meta), 1):
                tr = _day_ok_from(train_days, nmax)
                te = _day_ok_from(test_days, nmax)
                if np.any(te & is_exam):
                    raise SystemExit("test window includes the exam")
                say(f"  step {step} train {len(train_days)}d score {len(test_days)}d")
                if kind == "logit":
                    model = fit_logit_stream(feat, valid, diff, g["day"], tr, len(g["pairs"]), cols_all)
                else:
                    X, y = _sample_boost(feat, valid, diff, g["day"], tr, len(g["pairs"]), cols_all, seed=100 + hold)
                    say(f"    boost sample {len(y):,} rows")
                    model = fit_boost(X, y, seed=100 + hold)
                    del X, y
                qs = _quantiles(feat, model, kind, valid, diff, g["day"], tr, len(g["pairs"]), cols_all)
                packs, sc, yy, dd = _apply_window(
                    feat, model, kind, cols_all, valid, diff, g["day"], te, g["ts"], g["pairs"], hold, qs)
                if np.any(np.isin(dd, meta["exam_days"])):
                    raise SystemExit("exam row in a model score")
                for b in range(4):
                    merged[b] = _merge(merged[b], packs[b])
                sc_f.append(sc)
                y_f.append(yy)
                del model
                gc.collect()
            auc = _auc(np.concatenate(sc_f), np.concatenate(y_f)) if sc_f and sc_f[0].size else None
            aucs[f"{kind}_{hold}m"] = None if auc is None else round(auc, 4)
            say(f"  AUC {aucs[f'{kind}_{hold}m']}")
            for b, (name, _a, _c) in enumerate(BUCKETS):
                ident = f"{kind}_{hold}m_{name}"
                rec = _record("model", ident, merged[b], meta, hold)
                rec["auc"] = aucs[f"{kind}_{hold}m"]
                rec["by_book"] = {
                    "majors": _subset_rate(merged[b], merged[b]["major"]),
                    "crosses": _subset_rate(merged[b], ~merged[b]["major"]),
                }
                rec["by_hour"] = _by_hour(merged[b])
                results.append(rec)
                ticket_blob[ident] = merged[b]
                mark = "ALIVE" if rec["alive"] else "    "
                say(f"  {mark} {ident:<22} n {rec['n']:>7}  {rec['wr']}%  [{rec['lo']}–{rec['hi']}]  "
                    f"{rec['tickets_per_day']}/day  blocks {rec['blocks_above']}/{meta['n_blocks']}")
        del valid, diff
        gc.collect()
    say("feature-group gain over the lab's 50, 5-minute logit, forward days")
    group_gain = _group_gain(feat, g, meta, nmax, is_exam)
    for name, info in group_gain.items():
        say(f"  {name:<10} AUC {info['auc_base']} → {info['auc_group']}  "
            f"day-mean AUC gain {info['day_mean_auc_gain']}  days higher {info['days_higher']}/{info['days_used']}")
    _save_tickets(ticket_blob, "model")
    MODEL_JSON.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "auc": aucs,
        "slices": results,
        "feature_group_gain_5m": group_gain,
        "seconds": round(time.time() - t0, 1),
    }, indent=1), encoding="utf-8")
    say(f"wrote {MODEL_JSON.name} · {time.time() - t0:.0f}s · mem {mem_gb():.2f} GB")


def _subset_rate(pack, mask) -> dict:
    if pack["day"].size == 0 or not np.any(mask):
        return {"n": 0, "wr": None, "lo": None, "hi": None}
    st = rv.rate(pack["day"][mask], pack["win"][mask])
    return {"n": st["n"], "wr": st["wr"], "lo": st["lo"], "hi": st["hi"]}


def _by_hour(pack) -> dict:
    out = {}
    if pack["day"].size == 0:
        return out
    for h in range(24):
        m = pack["hour"] == h
        if not np.any(m):
            continue
        st = rv.rate(pack["day"][m], pack["win"][m])
        out[str(h)] = {"n": st["n"], "wr": st["wr"], "lo": st["lo"], "hi": st["hi"]}
    return out


def _group_gain(feat, g, meta, nmax, is_exam) -> dict:
    """Each added group against the lab's 50, on 5-minute forward rows."""
    hold = 5
    valid, diff = make_valid(g["ts"], g["o"], g["c"], g["present"], hold)
    groups = {
        "strength": list(range(50, 58)),
        "triangle": list(range(58, 60)),
        "clock": list(range(60, 65)),
        "day": list(range(65, 70)),
        "round": list(range(70, 72)),
    }
    base_cols = list(range(50))
    # Collect forward scores for the base and each group.
    base_sc, base_y, base_d = [], [], []
    group_sc = {k: [] for k in groups}
    for step, (train_days, test_days) in enumerate(_steps(meta), 1):
        tr = _day_ok_from(train_days, nmax)
        te = _day_ok_from(test_days, nmax)
        if np.any(te & is_exam):
            raise SystemExit("feature-gain test window includes the exam")
        say(f"  group step {step}")
        base = fit_logit_stream(feat, valid, diff, g["day"], tr, len(g["pairs"]), base_cols)
        # score test, base
        sc, yy, dd = _score_decided(feat, base, "logit", base_cols, valid, diff, g["day"], te, g["pairs"])
        base_sc.append(sc); base_y.append(yy); base_d.append(dd)
        del base
        for name, extra in groups.items():
            cols = base_cols + extra
            model = fit_logit_stream(feat, valid, diff, g["day"], tr, len(g["pairs"]), cols)
            sc, yy, dd = _score_decided(feat, model, "logit", cols, valid, diff, g["day"], te, g["pairs"])
            group_sc[name].append((sc, yy, dd))
            del model
        gc.collect()
    bsc = np.concatenate(base_sc) if base_sc else np.empty(0)
    by = np.concatenate(base_y) if base_y else np.empty(0)
    bd = np.concatenate(base_d) if base_d else np.empty(0)
    auc_base = _auc(bsc, by)
    out = {}
    for name in groups:
        parts = group_sc[name]
        sc = np.concatenate([p[0] for p in parts]) if parts else np.empty(0)
        yy = np.concatenate([p[1] for p in parts]) if parts else np.empty(0)
        dd = np.concatenate([p[2] for p in parts]) if parts else np.empty(0)
        gains = []
        for d in np.unique(bd):
            mb = bd == d
            mg = dd == d
            if mb.sum() < 80 or mg.sum() < 80:
                continue
            ab, ag = _auc(bsc[mb], by[mb]), _auc(sc[mg], yy[mg])
            if ab is None or ag is None:
                continue
            gains.append(ag - ab)
        gains = np.array(gains, np.float64)
        out[name] = {
            "auc_base": None if auc_base is None else round(auc_base, 4),
            "auc_group": None if _auc(sc, yy) is None else round(_auc(sc, yy), 4),
            "day_mean_auc_gain": None if len(gains) == 0 else round(float(gains.mean()), 4),
            "days_higher": int((gains > 0).sum()) if len(gains) else 0,
            "days_used": int(len(gains)),
        }
    return out


def _score_decided(feat, model, kind, cols, valid, diff, day, day_ok, pairs):
    sc_all, y_all, d_all = [], [], []
    for j in range(len(pairs)):
        idx = np.flatnonzero(day_ok[day] & valid[:, j] & np.isfinite(diff[:, j]) & (diff[:, j] != 0))
        if len(idx) == 0:
            continue
        for s in range(0, len(idx), 250_000):
            sl = idx[s:s + 250_000]
            sc = score_model(kind, model, np.ascontiguousarray(feat[j, sl][:, cols]))
            sc_all.append(sc.astype(np.float32))
            y_all.append((diff[sl, j] > 0).astype(np.uint8))
            d_all.append(day[sl])
    if not sc_all:
        return np.empty(0, np.float32), np.empty(0, np.uint8), np.empty(0, np.int32)
    return np.concatenate(sc_all), np.concatenate(y_all), np.concatenate(d_all)


# ── gate, cap, exam ──────────────────────────────────────────────────────
def _best(rows: list[dict]) -> dict | None:
    ranked = [r for r in rows if r.get("n")]
    if not ranked:
        return None
    return max(ranked, key=lambda r: (r["lo"] if r["lo"] is not None else -1e9, r["wr"] or 0))


def run_gate() -> bool:
    rules = json.loads(RULES_JSON.read_text())["rules"] if RULES_JSON.is_file() else []
    models = json.loads(MODEL_JSON.read_text())["slices"] if MODEL_JSON.is_file() else []
    meta = load_meta()
    rows = rules + models
    alive = [r for r in rows if r.get("alive")]
    total_n = sum(r["n"] for r in alive)
    tpd = total_n / meta["n_forward_days"]
    best = _best(rows)
    opened = bool(alive) and tpd >= 5
    say(f"alive {len(alive)}  together {total_n} tickets  {tpd:.2f} per trading day")
    if best:
        say(f"best slice {best['id']}  wr {best['wr']}%  lo {best['lo']}  n {best['n']}  "
            f"payout needed {best['payout_needed']}")
    if not opened:
        say("STOP. Exam block stays closed.")
    GATE_JSON.write_text(json.dumps({
        "opened_exam": opened,
        "alive": [r["id"] for r in alive],
        "together_tickets": total_n,
        "tickets_per_day": round(tpd, 3),
        "best": best,
    }, indent=1), encoding="utf-8")
    return opened


def _load_ticket_file(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    z = np.load(path, allow_pickle=False)
    out = {}
    i = 0
    while f"id_{i}" in z.files:
        ident = str(z[f"id_{i}"])
        out[ident] = {
            "day": z[f"d_{i}"], "win": z[f"w_{i}"].astype(bool), "pair": z[f"p_{i}"],
            "ts": z[f"t_{i}"], "side": z[f"s_{i}"], "hold": int(z[f"h_{i}"]),
        }
        i += 1
    return out


def _exposures(pair: str, side: int):
    b, q = pair[:3], pair[3:]
    if side > 0:
        return ((b, 1), (q, -1))
    return ((b, -1), (q, 1))


def apply_cap(tickets: dict, cap: int, pairs: list[str]) -> np.ndarray:
    """Boolean mask of tickets kept. A ticket is long the base and short the quote, or the reverse."""
    n = len(tickets["ts"])
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(tickets["ts"], kind="mergesort")
    keep = np.zeros(n, dtype=bool)
    heap: list[tuple[int, str, int]] = []
    open_n: dict[tuple[str, int], int] = {}
    hold = int(tickets["hold"]) if np.ndim(tickets["hold"]) == 0 else int(tickets["hold"])
    # hold may be stored once; model file stores one hold per slice via the record, but
    # the npz stores a scalar. Tickets from one slice share a hold.
    for i in order:
        t = int(tickets["ts"][i])
        while heap and heap[0][0] <= t:
            _ts, ccy, sgn = heapq.heappop(heap)
            open_n[(ccy, sgn)] -= 1
        exps = _exposures(pairs[int(tickets["pair"][i])], int(tickets["side"][i]))
        if any(open_n.get(e, 0) >= cap for e in exps):
            continue
        for e in exps:
            open_n[e] = open_n.get(e, 0) + 1
            heapq.heappush(heap, (t + hold * 60, e[0], e[1]))
        keep[i] = True
    return keep


def choose_cap(alive_ids: list[str], pairs: list[str]) -> int | None:
    """Keep a cap only when the tickets it drops have more losses than wins."""
    bags = []
    for prefix in ("rule", "model"):
        bags.append(_load_ticket_file(OUTD / f"tickets_{prefix}.npz"))
    merged = {}
    for b in bags:
        merged.update(b)
    # Stack alive tickets. Holds differ, so simulate per slice then we need a joint sim.
    # Joint: tag each ticket with its hold.
    ts_l, win_l, pair_l, side_l, hold_l = [], [], [], [], []
    for ident in alive_ids:
        pack = merged.get(ident)
        if not pack or pack["day"].size == 0:
            continue
        ts_l.append(pack["ts"])
        win_l.append(pack["win"])
        pair_l.append(pack["pair"])
        side_l.append(pack["side"])
        hold_l.append(np.full(len(pack["ts"]), pack["hold"] if np.ndim(pack["hold"]) == 0 else int(pack["hold"]), np.int16))
    if not ts_l:
        return None
    book = {
        "ts": np.concatenate(ts_l), "win": np.concatenate(win_l),
        "pair": np.concatenate(pair_l), "side": np.concatenate(side_l),
        "hold": np.concatenate(hold_l),
    }
    best = None
    for cap in (2, 3):
        keep = _cap_mixed(book, cap, pairs)
        removed = book["win"][~keep]
        losses = int((~removed).sum()) if len(removed) else 0
        wins = int(removed.sum()) if len(removed) else 0
        say(f"  cap {cap}: removes {len(removed)} tickets, wins {wins}, losses {losses}")
        if len(removed) and losses > wins:
            net = losses - wins
            if best is None or net > best[0]:
                best = (net, cap)
    if best:
        say(f"  keeping cap {best[1]}")
        return best[1]
    say("  no cap kept")
    return None


def _cap_mixed(book: dict, cap: int, pairs: list[str]) -> np.ndarray:
    n = len(book["ts"])
    order = np.argsort(book["ts"], kind="mergesort")
    keep = np.zeros(n, dtype=bool)
    heap: list[tuple[int, str, int]] = []
    open_n: dict[tuple[str, int], int] = {}
    for i in order:
        t = int(book["ts"][i])
        while heap and heap[0][0] <= t:
            _ts, ccy, sgn = heapq.heappop(heap)
            open_n[(ccy, sgn)] -= 1
        exps = _exposures(pairs[int(book["pair"][i])], int(book["side"][i]))
        if any(open_n.get(e, 0) >= cap for e in exps):
            continue
        hold = int(book["hold"][i])
        for e in exps:
            open_n[e] = open_n.get(e, 0) + 1
            heapq.heappush(heap, (t + hold * 60, e[0], e[1]))
        keep[i] = True
    return keep


def pairs_at_80() -> list[str]:
    """Pairs whose median unlocked payout in the payout log is at least 80. Read only at exam time."""
    if not PAYLOG.is_file():
        return []
    acc: dict[str, list[float]] = {}
    with PAYLOG.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            locked = set(row.get("locked") or [])
            for pair, pay in (row.get("payout") or {}).items():
                if pair in locked:
                    continue
                acc.setdefault(pair, []).append(float(pay))
    meta = load_meta()
    out = []
    for pair in meta["pairs"]:
        vals = acc.get(pair) or []
        if vals and float(np.median(vals)) >= 80:
            out.append(pair)
    return out


def run_exam() -> None:
    gate = json.loads(GATE_JSON.read_text()) if GATE_JSON.is_file() else {"opened_exam": False}
    if not gate.get("opened_exam"):
        say("exam not opened")
        return
    say("OPENING THE EXAM BLOCK ONCE")
    # The frozen book is the alive slices, refit on every build day, cutoffs from those rows.
    # Implemented in run_exam_fit. This function is the only place exam days are scored.
    run_exam_fit(gate)


def run_exam_fit(gate: dict) -> None:
    t0 = time.time()
    g = load_grid()
    meta = g["meta"]
    feat, meta = _feat()
    alive = set(gate["alive"])
    rules = json.loads(RULES_JSON.read_text())["rules"]
    models = json.loads(MODEL_JSON.read_text())["slices"]
    alive_rules = [r for r in rules if r["id"] in alive]
    alive_models = [r for r in models if r["id"] in alive]
    nmax = int(max(meta["build_days"] + meta["exam_days"]))
    is_exam = _day_ok_from(meta["exam_days"], nmax)
    is_build = _day_ok_from(meta["build_days"], nmax)
    cap = choose_cap(gate["alive"], meta["pairs"])
    packs = []
    # Rules: signals are fixed, so the build tickets are already the rule. Recompute on exam days only.
    if alive_rules:
        prep = _prepare_rule_signals(g)
        by_id = {v["id"]: v for v in variants()}
        for rec in alive_rules:
            spec = by_id[rec["id"]]
            hold = spec["hold"]
            valid, diff = make_valid(g["ts"], g["o"], g["c"], g["present"], hold)
            sig = _sig_of(spec, prep)
            sig = sig.copy()
            sig[~is_exam[g["day"]]] = 0
            pack = _collect(sig, hold, g["ts"], valid, diff, g["day"], is_exam, g["pairs"])
            pack["hold"] = hold
            packs.append(pack)
    # Models: refit on all build days, cutoffs from those scores, apply to exam once.
    for rec in alive_models:
        kind, rest = rec["id"].split("_", 1)
        hold_s, bucket = rest.split("m_")
        hold = int(hold_s)
        b_index = [b[0] for b in BUCKETS].index(bucket)
        valid, diff = make_valid(g["ts"], g["o"], g["c"], g["present"], hold)
        cols = list(range(meta["n_features"]))
        say(f"refit {rec['id']} on the build period")
        if kind == "logit":
            model = fit_logit_stream(feat, valid, diff, g["day"], is_build, len(g["pairs"]), cols)
        else:
            X, y = _sample_boost(feat, valid, diff, g["day"], is_build, len(g["pairs"]), cols, seed=100 + hold)
            model = fit_boost(X, y, seed=100 + hold)
            del X, y
        qs = _quantiles(feat, model, kind, valid, diff, g["day"], is_build, len(g["pairs"]), cols)
        window, _sc, _y, _d = _apply_window(
            feat, model, kind, cols, valid, diff, g["day"], is_exam, g["ts"], g["pairs"], hold, qs)
        pack = window[b_index]
        pack["hold"] = hold
        packs.append(pack)
        del model
    book = _empty_pack(0)
    for p in packs:
        p["hold"] = p.get("hold", 0)
        book = _merge(book, p)
    if cap:
        mixed = {
            "ts": book["ts"], "win": book["win"], "pair": book["pair"], "side": book["side"],
            "hold": np.full(len(book["ts"]), 0, np.int16),
        }
        # Holds differ across slices; _merge dropped per-slice holds. Rebuild with holds.
        mixed = _stack_with_hold(packs)
        keep = _cap_mixed(mixed, cap, meta["pairs"])
        book = {k: (mixed[k][keep] if k != "ties" else book["ties"]) for k in ("day", "win", "hour", "major", "pair", "ts", "side")}
        book["ties"] = 0
        book["hold"] = mixed["hold"][keep]
    _report_exam(book, meta, cap, t0)


def _stack_with_hold(packs: list[dict]) -> dict:
    parts = [p for p in packs if p["day"].size]
    if not parts:
        out = _empty_pack(0)
        out["hold"] = np.empty(0, np.int16)
        return out
    return {
        "day": np.concatenate([p["day"] for p in parts]),
        "win": np.concatenate([p["win"] for p in parts]),
        "hour": np.concatenate([p["hour"] for p in parts]) if parts[0].get("hour") is not None else np.zeros(0, np.int8),
        "major": np.concatenate([p["major"] for p in parts]),
        "pair": np.concatenate([p["pair"] for p in parts]),
        "ts": np.concatenate([p["ts"] for p in parts]),
        "side": np.concatenate([p["side"] for p in parts]),
        "hold": np.concatenate([np.full(len(p["day"]), int(p["hold"]), np.int16) for p in parts]),
        "ties": sum(p["ties"] for p in parts),
    }


def _report_exam(book, meta, cap, t0) -> None:
    exam_days = meta["exam_days"]
    half = len(exam_days) // 2
    h1, h2 = set(exam_days[:half]), set(exam_days[half:])

    def stats(mask, label):
        if book["day"].size == 0 or not np.any(mask):
            say(f"  {label}: no tickets")
            return {"n": 0, "wr": None, "lo": None, "hi": None, "half1": None, "half2": None}
        st = rv.rate(book["day"][mask], book["win"][mask])
        d, w = book["day"][mask], book["win"][mask]
        m1, m2 = np.isin(d, list(h1)), np.isin(d, list(h2))
        a = None if not m1.any() else 100.0 * float(w[m1].mean())
        b = None if not m2.any() else 100.0 * float(w[m2].mean())
        say(f"  {label}: n {st['n']}  wr {st['wr']}%  [{st['lo']}–{st['hi']}]  "
            f"halves {None if a is None else round(a, 2)}% / {None if b is None else round(b, 2)}%")
        return {"n": st["n"], "wr": st["wr"], "lo": st["lo"], "hi": st["hi"],
                "half1": None if a is None else round(a, 2), "half2": None if b is None else round(b, 2)}

    say("exam, all pairs the book traded")
    all_stats = stats(np.ones(len(book["day"]), dtype=bool), "all")
    pay_pairs = pairs_at_80()
    say("pairs with median unlocked payout >= 80 in the payout log: " + ", ".join(pay_pairs))
    idx = {name: i for i, name in enumerate(meta["pairs"])}
    want = np.array([i for name, i in idx.items() if name in set(pay_pairs)], dtype=np.int32)
    sub = np.isin(book["pair"], want) if book["day"].size else np.zeros(0, dtype=bool)
    say("exam, only those pairs")
    sub_stats = stats(sub, "pay80")

    def passed(st):
        return bool(st.get("n", 0) >= 600 and st.get("wr") is not None and st["wr"] >= 57
                    and st.get("half1") is not None and st["half1"] > BE
                    and st.get("half2") is not None and st["half2"] > BE)

    # The book that would actually be sent is the one paid at 80%.
    ok = passed(sub_stats)
    say(f"EXAM {'PASS' if ok else 'FAIL'}")
    EXAM_JSON.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "cap": cap,
        "alive": json.loads(GATE_JSON.read_text())["alive"],
        "all_pairs": all_stats,
        "pay80_pairs": pay_pairs,
        "pay80": sub_stats,
        "pass": ok,
        "seconds": round(time.time() - t0, 1),
    }, indent=1), encoding="utf-8")
    if ok:
        _freeze(cap)


def _freeze(cap) -> None:
    gate = json.loads(GATE_JSON.read_text())
    rules = json.loads(RULES_JSON.read_text())
    models = json.loads(MODEL_JSON.read_text())
    frozen = {
        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "cap_per_currency_side": cap,
        "rules": [r for r in rules["rules"] if r["id"] in set(gate["alive"])],
        "slices": [r for r in models["slices"] if r["id"] in set(gate["alive"])],
        "note": "Model weights for an exam refit are re-estimated by ft_sandbox_fx_book.py exam from build rows. This file is the rule list and the slice definitions.",
    }
    path = ROOT / "ft_sandbox_fx_frozen.json"
    path.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    say(f"wrote {path.name}")


def main() -> None:
    _test_thin()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "grid":
        build_grid()
    elif cmd == "features":
        build_features()
    elif cmd == "rules":
        run_rules()
    elif cmd == "model":
        run_models()
    elif cmd == "gate":
        run_gate()
    elif cmd == "exam":
        run_exam()
    elif cmd == "all":
        build_grid()
        run_rules()
        build_features()
        run_models()
        if run_gate():
            run_exam()
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
