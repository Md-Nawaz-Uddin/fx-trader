# AI-Generated Code - 2026-12-02 - Claude Fable 5.2
"""
Fixed Time strategy lab — many methodologies, one honest protocol.

Data      .ot_lab_data/<size>s/*.npz from ft_data_backfill.py (weeks of bars).
Trade     Signal on a closed bar i → enter at the next bar's open → settle at
          the close H bars later (what a ticket placed at second 0 gets).
          One open ticket per pair per rule (no overlapping trades).
          Ties are reported; win rate is on decided trades, strict (tie=loss)
          is shown beside it.
Protocol  Days are split in time order: discovery 50% / validation 25% /
          holdout 25%. Every rule × its inverse × regime filter × expiry ×
          (one pair | 7 majors | all pairs) is scored on discovery. Only rules
          that clear discovery AND validation are ever looked up on the
          holdout, and the holdout bound is widened for the number of looks
          (Bonferroni, cumulative across runs via the ledger file).

Pass      holdout decided n >= 200 and the adjusted lower bound of the win
          rate is above breakeven (54.05% at an 85% payout).

Honesty   The 28 OTC pairs are only 7 independent feeds (the USD majors);
          every cross is the product of two majors. Trades on different
          pairs are therefore not independent, so every significance test
          also uses a day-clustered z and takes the weaker of the two.
          Machine-learned rules (--ml) are fitted on discovery days only.

  .venv/bin/python ft_strategy_lab.py                  # 1m bars
  .venv/bin/python ft_strategy_lab.py --ml             # + logistic / bins / small net
  .venv/bin/python ft_strategy_lab.py --size 5 --ml    # 5s bars (5s … 5m expiry)
  .venv/bin/python ft_strategy_lab.py --market spot --ml   # real-market pairs
  .venv/bin/python ft_strategy_lab.py --payout 92

Places no trades.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import pickle
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / ".ot_lab_data"
OUT_PATH = ROOT / "ft_strategy_lab.json"
LEDGER_PATH = ROOT / "ft_strategy_lab_ledger.jsonl"

HORIZONS_BY_SIZE = {
    60: (1, 2, 3, 5, 10, 15, 30, 60),  # 1m … 60m
    5: (1, 3, 6, 12, 24, 36, 60),  # 5s, 15s, 30s, 1m, 2m, 3m, 5m
}
MAJORS = ("EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "NZDUSD", "USDCAD", "USDCHF")
LOOKBACK = 250  # bars that must be gap-free before a signal
FILTERS = ("all", "adx_lo", "adx_hi", "vol_lo", "vol_hi", "weekend", "weekday")
SPLIT = (0.50, 0.75)  # discovery | validation | holdout boundaries
ML_QUANTILES = ((0.80, "top20"), (0.95, "top5"), (0.99, "top1"))

MIN_N_DISC, MIN_N_VAL, MIN_N_HOLD = 300, 100, 200
Z_VAL = 1.645

_G: dict = {}  # shared with forked workers


# ── stats ────────────────────────────────────────────────────────────────
def breakeven(payout_pct: float) -> float:
    return 1.0 / (1.0 + payout_pct / 100.0)


def wilson_lower(wins: float, n: float, z: float) -> float:
    if n <= 0:
        return 0.0
    p = wins / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - spread) / den


def robust_z(wins: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    z against a coin flip from per-day counts (last axis = days).

    Returns (z_iid, z_robust). z_robust is the smaller of the plain binomial z
    and a day-clustered z, so correlated tickets (same minute on linked
    pairs, or back-to-back trades) cannot inflate significance.
    """
    e = wins - 0.5 * n
    s = e.sum(-1)
    nn = n.sum(-1)
    q = np.sqrt((e * e).sum(-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        z_iid = np.where(nn > 0, s / np.sqrt(0.25 * nn), 0.0)
        z_cl = np.where(q > 0, s / q, 0.0)
    return z_iid, np.where(s > 0, np.minimum(z_iid, z_cl), z_iid)


# ── data ─────────────────────────────────────────────────────────────────
def load_grid(
    size: int, last_days: float | None = None, block_s: int = 86400, market: str = "otc"
) -> dict:
    """
    All pairs on one time grid. Missing bars are forward-filled and masked.

    "day" is the time block used for splitting and for clustered tests:
    a UTC day for 1m bars, a 6-hour block for sub-minute bars.
    """
    folder = DATA_DIR / (f"{size}s" if market == "otc" else f"{size}s_{market}")
    files = sorted(
        f for f in folder.glob("*_OTC.npz" if market == "otc" else "*.npz")
        if not f.name.endswith(".tmp.npz")  # a history update in progress is not an asset
    )
    if not files:
        raise SystemExit(f"No data in {folder} — run ft_data_backfill.py first.")
    raw = {f.stem: dict(np.load(f)) for f in files}
    return grid_from_raw(raw, size, last_days, block_s)


def grid_from_raw(
    raw: dict[str, dict], size: int, last_days: float | None = None, block_s: int = 86400
) -> dict:
    """Same grid from bars already in memory ({asset: ts/o/h/l/c arrays}) — used live."""
    t0 = min(int(z["ts"][0]) for z in raw.values())
    t1 = max(int(z["ts"][-1]) for z in raw.values())
    if last_days:
        t0 = max(t0, t1 - int(last_days * 86400))
    t0 = (t0 // 86400) * 86400  # grid starts on a UTC midnight
    T = (t1 - t0) // size + 1
    pairs = list(raw)
    P = len(pairs)
    arr = {k: np.full((T, P), np.nan) for k in "ohlc"}
    for j, name in enumerate(pairs):
        z = raw[name]
        idx = (z["ts"] - t0) // size
        keep = idx >= 0
        for k in "ohlc":
            arr[k][idx[keep], j] = z[k][keep]
    present = ~np.isnan(arr["c"])
    close = pd.DataFrame(arr["c"]).ffill().to_numpy()
    for k in "ohl":
        arr[k] = np.where(present, arr[k], close)
    arr["c"] = close
    ts = t0 + np.arange(T, dtype=np.int64) * size
    return {
        "size": size,
        "pairs": pairs,
        "ts": ts,
        "o": arr["o"],
        "h": arr["h"],
        "l": arr["l"],
        "c": arr["c"],
        "present": present,
        "day": ((ts - t0) // block_s).astype(np.int32),
        "block_s": block_s,
    }


def cross_pair_features(g: dict) -> dict[str, np.ndarray]:
    """
    Features that need every pair at once.

    tri_dev   log price minus the average price implied by the other six
              currency triangles (EURJPY vs EURUSD x USDJPY, ...).
    str_k     currency-strength gap (base minus quote) from the *other*
              pairs' last k-bar move, in volatility units.
    """
    pairs = g["pairs"]
    names = [p.replace("_OTC", "") for p in pairs]
    cur = sorted({n[:3] for n in names} | {n[3:6] for n in names})
    ci = {c: i for i, c in enumerate(cur)}
    T, P = g["c"].shape
    logc = np.log(g["c"])
    L = np.full((len(cur), len(cur), T), np.nan)  # L[a, b] = log price of a/b
    for j, n in enumerate(names):
        a, b = ci[n[:3]], ci[n[3:6]]
        L[a, b] = logc[:, j]
        L[b, a] = -logc[:, j]
    tri = np.full((T, P), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for j, n in enumerate(names):
            a, b = ci[n[:3]], ci[n[3:6]]
            implied = [L[a, k] + L[k, b] for k in range(len(cur)) if k not in (a, b)]
            if implied:
                tri[:, j] = logc[:, j] - np.nanmean(np.stack(implied), axis=0)
    out = {"tri_dev": tri}
    for k in (1, 5):
        ret = np.full((T, P), np.nan)
        ret[k:] = logc[k:] - logc[:-k]
        vol = pd.DataFrame(ret).rolling(240, min_periods=60).std().to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            rn = np.where(vol > 0, ret / vol, 0.0)
        rn = np.nan_to_num(rn)
        ssum = np.zeros((len(cur), T))
        scnt = np.zeros(len(cur))
        for j, n in enumerate(names):
            a, b = ci[n[:3]], ci[n[3:6]]
            ssum[a] += rn[:, j]
            ssum[b] -= rn[:, j]
            scnt[a] += 1
            scnt[b] += 1
        gap = np.zeros((T, P))
        for j, n in enumerate(names):
            a, b = ci[n[:3]], ci[n[3:6]]
            sa = (ssum[a] - rn[:, j]) / max(scnt[a] - 1, 1)
            sb = (ssum[b] + rn[:, j]) / max(scnt[b] - 1, 1)
            gap[:, j] = sa - sb
        out[f"str_{k}"] = gap
    return out


# ── indicators (all causal: bar i uses data up to bar i's close) ──────────
def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def _rsi(c: pd.Series, n: int) -> pd.Series:
    d = c.diff()
    up = _wilder(d.clip(lower=0), n)
    dn = _wilder(-d.clip(upper=0), n)
    rs = up / dn.where(dn > 0)
    out = 100 - 100 / (1 + rs)
    out = out.where(dn > 0, 100.0)
    return out.where((up + dn) > 0, 50.0)


def _sig(up, dn) -> np.ndarray:
    u = np.asarray(up, dtype=bool)
    d = np.asarray(dn, dtype=bool)
    return (u & ~d).astype(np.int8) - (d & ~u).astype(np.int8)


def _xup(a: pd.Series, b) -> pd.Series:
    bb = b.shift(1) if isinstance(b, pd.Series) else b
    return (a > b) & (a.shift(1) <= bb)


def _xdn(a: pd.Series, b) -> pd.Series:
    bb = b.shift(1) if isinstance(b, pd.Series) else b
    return (a < b) & (a.shift(1) >= bb)


def pair_indicators(j: int) -> dict:
    g = _G
    o, h, l, c = (pd.Series(g[k][:, j]) for k in "ohlc")
    ind: dict = {"o": o, "h": h, "l": l, "c": c}
    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    ind["atr"] = _wilder(tr, 14)
    for n in (5, 9, 20, 21, 50, 100, 200):
        ind[f"ema{n}"] = _ema(c, n)
    for n in (2, 5, 7, 14, 28):
        ind[f"rsi{n}"] = _rsi(c, n)
    ind["sma20"] = c.rolling(20).mean()
    ind["sd20"] = c.rolling(20).std()
    for n in (20, 60, 120, 240):
        m, s = c.rolling(n).mean(), c.rolling(n).std()
        ind[f"z{n}"] = (c - m) / s.where(s > 0)
    lo14, hi14 = l.rolling(14).min(), h.rolling(14).max()
    kraw = 100 * (c - lo14) / (hi14 - lo14).where((hi14 - lo14) > 0)
    ind["stk"] = kraw.rolling(3).mean()
    ind["std"] = ind["stk"].rolling(3).mean()
    macd = _ema(c, 12) - _ema(c, 26)
    ind["macd"] = macd
    ind["macd_hist"] = macd - _ema(macd, 9)
    for n in (20, 60, 240):
        ind[f"dhi{n}"] = h.rolling(n).max().shift(1)
        ind[f"dlo{n}"] = l.rolling(n).min().shift(1)
    up, dn = h.diff(), -l.diff()
    pdm = up.where((up > dn) & (up > 0), 0.0)
    mdm = dn.where((dn > up) & (dn > 0), 0.0)
    atr = ind["atr"].where(ind["atr"] > 0)
    pdi, mdi = 100 * _wilder(pdm, 14) / atr, 100 * _wilder(mdm, 14) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).where((pdi + mdi) > 0)
    ind["pdi"], ind["mdi"], ind["adx"] = pdi, mdi, _wilder(dx.fillna(0), 14)
    tp = (h + l + c) / 3
    md = (tp - tp.rolling(20).mean()).abs().rolling(20).mean()
    ind["cci"] = (tp - tp.rolling(20).mean()) / (0.015 * md.where(md > 0))
    ind["tenkan"] = (h.rolling(9).max() + l.rolling(9).min()) / 2
    ind["kijun"] = (h.rolling(26).max() + l.rolling(26).min()) / 2
    body = c - o
    rng = h - l
    ind["body"], ind["rng"] = body, rng
    ind["upw"] = h - np.maximum(o, c)
    ind["loww"] = np.minimum(o, c) - l
    col = np.sign(body.to_numpy())
    chg = np.r_[True, col[1:] != col[:-1]]
    idx = np.arange(len(col))
    start = np.maximum.accumulate(np.where(chg, idx, 0))
    ind["streak"] = pd.Series((idx - start + 1) * col)
    ind["atr_rel"] = ind["atr"] / ind["atr"].rolling(240, min_periods=60).median()
    dev = pd.Series(g["xfeat"]["tri_dev"][:, j])
    for n in (60, 240):
        m, sd = dev.rolling(n).mean(), dev.rolling(n).std()
        ind[f"tri_z{n}"] = (dev - m) / sd.where(sd > 0)
    return ind


def pair_signals(j: int, ind: dict) -> dict[str, np.ndarray]:
    """Named rule → direction per bar (+1 UP, -1 DOWN, 0 none). Inverses are scored automatically."""
    g = _G
    o, h, l, c = ind["o"], ind["h"], ind["l"], ind["c"]
    atr, body, rng = ind["atr"], ind["body"], ind["rng"]
    S: dict[str, np.ndarray] = {}

    for k in (1, 2, 3, 5, 10, 15, 30, 60, 120, 240):  # momentum
        d = c - c.shift(k)
        S[f"mom_{k}"] = _sig(d > 0, d < 0)
    st = ind["streak"]
    for n in (2, 3, 4, 5, 6):  # n-th candle of a run
        S[f"streak_{n}"] = _sig(st == n, st == -n)
    S["streak_7plus"] = _sig(st >= 7, st <= -7)
    for n in (2, 5, 7, 14, 28):  # oscillator extremes (stated as reversal)
        r = ind[f"rsi{n}"]
        for lo in (10, 20, 30):
            S[f"rsi{n}_ext{lo}"] = _sig(r < lo, r > 100 - lo)
    for n in (5, 14):
        r = ind[f"rsi{n}"]
        for lo in (20, 30):
            S[f"rsi{n}_xback{lo}"] = _sig(_xup(r, lo), _xdn(r, 100 - lo))
    S["rsi14_x50"] = _sig(_xup(ind["rsi14"], 50), _xdn(ind["rsi14"], 50))
    for k in (2.0, 2.5, 3.0):  # Bollinger (stated as reversal)
        up_b, lo_b = ind["sma20"] + k * ind["sd20"], ind["sma20"] - k * ind["sd20"]
        S[f"bb_out_{k}"] = _sig(c < lo_b, c > up_b)
        if k == 2.0:
            was_lo, was_hi = (c < lo_b).shift(1, fill_value=False), (c > up_b).shift(1, fill_value=False)
            S["bb_reenter_2"] = _sig(was_lo & (c >= lo_b), was_hi & (c <= up_b))
            width = (up_b - lo_b) / ind["sma20"]
            squeeze = width <= width.rolling(240, min_periods=120).quantile(0.10)
            sq = squeeze.shift(1, fill_value=False)
            S["squeeze_break"] = _sig(sq & (c > up_b), sq & (c < lo_b))
    for n, ks in ((60, (2.0, 3.0)), (120, (2.0, 3.0)), (240, (2.0,))):  # stretch snap-back
        zz = ind[f"z{n}"]
        for k in ks:
            S[f"z{n}_snap{k}"] = _sig(zz < -k, zz > k)
    for a, b in ((5, 20), (9, 21), (20, 50)):
        ea, eb = ind[f"ema{a}"], ind[f"ema{b}"]
        S[f"ema_x_{a}_{b}"] = _sig(_xup(ea, eb), _xdn(ea, eb))
    for n in (50, 200):
        S[f"ema_side_{n}"] = _sig(c > ind[f"ema{n}"], c < ind[f"ema{n}"])
    e20, e50, e100 = ind["ema20"], ind["ema50"], ind["ema100"]
    S["trend_pullback"] = _sig(
        (e20 > e50) & (e50 > e100) & (l <= e20) & (c > e20) & (body > 0),
        (e20 < e50) & (e50 < e100) & (h >= e20) & (c < e20) & (body < 0),
    )
    mh = ind["macd_hist"]
    S["macd_hist_x0"] = _sig(_xup(mh, 0.0), _xdn(mh, 0.0))
    S["macd_line_x0"] = _sig(_xup(ind["macd"], 0.0), _xdn(ind["macd"], 0.0))
    k_, d_ = ind["stk"], ind["std"]
    S["stoch_x_2080"] = _sig(_xup(k_, d_) & (k_ < 20), _xdn(k_, d_) & (k_ > 80))
    S["stoch_ext10"] = _sig(k_ < 10, k_ > 90)
    S["cci_xback100"] = _sig(_xup(ind["cci"], -100.0), _xdn(ind["cci"], 100.0))
    S["ichi_tk_x"] = _sig(_xup(ind["tenkan"], ind["kijun"]), _xdn(ind["tenkan"], ind["kijun"]))
    S["adx_di_trend"] = _sig(
        (ind["adx"] > 30) & (ind["pdi"] > ind["mdi"]), (ind["adx"] > 30) & (ind["pdi"] < ind["mdi"])
    )
    for n in (20, 60, 240):  # channel breakout (stated as follow)
        S[f"donch_break_{n}"] = _sig(c > ind[f"dhi{n}"], c < ind[f"dlo{n}"])
    for n in (20, 60):  # breakout failure (stated as fade)
        hi_prev, lo_prev = ind[f"dhi{n}"].shift(1), ind[f"dlo{n}"].shift(1)
        S[f"break_fail_{n}"] = _sig(
            (l.shift(1) < lo_prev) & (c > lo_prev) & (body > 0),
            (h.shift(1) > hi_prev) & (c < hi_prev) & (body < 0),
        )
    pb, po, pcl = body.shift(1), o.shift(1), c.shift(1)  # candle patterns
    S["engulfing"] = _sig(
        (pb < 0) & (body > 0) & (c >= po) & (o <= pcl) & (body.abs() > pb.abs()),
        (pb > 0) & (body < 0) & (c <= po) & (o >= pcl) & (body.abs() > pb.abs()),
    )
    ab = body.abs()
    hammer = (ind["loww"] >= 2 * ab) & (ind["loww"] >= 0.6 * rng) & (rng > 0.5 * atr)
    star = (ind["upw"] >= 2 * ab) & (ind["upw"] >= 0.6 * rng) & (rng > 0.5 * atr)
    S["pin_bar"] = _sig(hammer, star)
    S["pin_at_extreme"] = _sig(hammer & (l <= ind["dlo20"]), star & (h >= ind["dhi20"]))
    big = ab > 0.5 * atr
    S["three_soldiers"] = _sig(
        (st >= 3) & big & big.shift(1, fill_value=False) & big.shift(2, fill_value=False),
        (st <= -3) & big & big.shift(1, fill_value=False) & big.shift(2, fill_value=False),
    )
    inside = (h.shift(1) <= h.shift(2)) & (l.shift(1) >= l.shift(2))
    S["inside_break"] = _sig(inside & (c > h.shift(2)), inside & (c < l.shift(2)))
    doji = ab <= 0.1 * rng
    S["doji_after_run"] = _sig(doji & (st.shift(1) <= -3), doji & (st.shift(1) >= 3))
    for k in (1.5, 2.5, 4.0):  # outsized candle (stated as follow)
        S[f"big_bar_{k}"] = _sig((body > k * atr.shift(1)), (body < -k * atr.shift(1)))
    m60 = c.shift(1) - c.shift(61)
    spike_up, spike_dn = body > 2.5 * atr.shift(1), body < -2.5 * atr.shift(1)
    S["climax_fade"] = _sig(spike_dn & (m60 < 0), spike_up & (m60 > 0))
    S["spike_vs_trend"] = _sig(spike_up & (m60 < 0), spike_dn & (m60 > 0))
    clv = (c - l) / rng.where(rng > 0)
    S["close_at_edge"] = _sig((clv > 0.9) & (rng > 0.5 * atr), (clv < 0.1) & (rng > 0.5 * atr))
    S["wick_reject"] = _sig(ind["loww"] > 0.6 * rng, ind["upw"] > 0.6 * rng)
    gap = o - c.shift(1)
    S["open_gap"] = _sig(gap > 0, gap < 0)
    pip10 = 0.1 if "JPY" in g["pairs"][j] else 0.001
    lvl = np.floor(c / pip10)
    S["round_cross"] = _sig(lvl > lvl.shift(1), lvl < lvl.shift(1))

    xp = g["xfeat"]
    for k in (1, 5):  # other pairs already moved → this one follows
        s_ = xp[f"str_{k}"][:, j]
        S[f"cur_strength_{k}"] = _sig(s_ > 1.0, s_ < -1.0)
    for n in (60, 240):
        zt = ind[f"tri_z{n}"]
        for k in (2.0, 3.0):
            S[f"tri_z{n}_{k}"] = _sig(zt < -k, zt > k)  # cheap vs triangle → UP

    # Clock effects, fitted on discovery days only.
    T = len(c)
    nxt = np.zeros(T)
    nxt[:-1] = np.sign(c.to_numpy()[1:] - o.to_numpy()[1:])
    disc = (g["day"] < g["d1"]) & g["present"][:, j]
    disc[-1] = False
    size = g["size"]
    cells = [
        ("clock_hour", (g["ts"] % 86400) // 3600, 24),
        ("clock_minute", (g["ts"] % 3600) // 60, 60),
    ]
    if size < 60:
        cells.append(("clock_second", (g["ts"] % 60) // size, 60 // size))
    for name, cell, ncell in cells:
        tot = np.bincount(cell[disc], weights=nxt[disc], minlength=ncell)
        cnt = np.bincount(cell[disc], minlength=ncell)
        zc = tot / np.sqrt(np.maximum(cnt, 1))
        cell_dir = np.where(zc > 2.5, 1, np.where(zc < -2.5, -1, 0)).astype(np.int8)
        S[name] = cell_dir[cell]

    # Machine-learned scores (fitted on discovery days in the parent process).
    for name, score in g.get("ml_scores", {}).items():
        sc = score[:, j]
        for _q, label in ML_QUANTILES:
            thr = g["ml_thr"][name][label]
            S[f"{name}_{label}"] = _sig(sc > thr, sc < -thr)
    return S


def pair_filters(ind: dict) -> np.ndarray:
    g = _G
    dow = ((g["ts"] // 86400) + 3) % 7  # 0 = Monday (1970-01-01 was a Thursday)
    wk = dow >= 5  # Saturday, Sunday (UTC)
    adx, rel = ind["adx"].to_numpy(), ind["atr_rel"].to_numpy()
    with np.errstate(invalid="ignore"):
        return np.stack(
            [np.ones(len(adx), bool), adx < 18, adx > 30, rel < 0.8, rel > 1.25, wk, ~wk]
        )


def _thin(idx: np.ndarray, hold: int) -> np.ndarray:
    """One ticket at a time: drop signals that fire while a trade is open."""
    if hold <= 1 or len(idx) < 2:
        return idx
    nxt = np.searchsorted(idx, idx + hold, side="left").tolist()
    keep, k, n = [], 0, len(idx)
    while k < n:
        keep.append(k)
        k = nxt[k]
    return idx[keep]


def trade_frames(j: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per expiry: tradable mask and (settle − entry) for a signal on bar i."""
    g = _G
    o, c, present = g["o"][:, j], g["c"][:, j], g["present"][:, j]
    T = len(c)
    cs = np.concatenate([[0], np.cumsum(present)])
    oks, diffs = [], []
    for hold in g["horizons"]:
        ok = np.zeros(T, bool)
        diff = np.zeros(T)
        lo, hi = LOOKBACK, T - hold
        if hi > lo:
            i = np.arange(lo, hi)
            ok[i] = (cs[i + hold + 1] - cs[i - LOOKBACK]) == (LOOKBACK + hold + 1)
            diff[i] = c[i + hold] - o[i + 1]
        oks.append(ok)
        diffs.append(diff)
    return oks, diffs


def score_signals(sigs: list[np.ndarray], filters: np.ndarray, oks, diffs, day, D: int):
    """Count trades, wins and ties per (rule, filter, expiry, day)."""
    C, F, Hn = len(sigs), len(filters), len(oks)
    n = np.zeros((C, F, Hn, D), np.int32)
    w = np.zeros((C, F, Hn, D), np.int32)
    t = np.zeros((C, F, Hn, D), np.int32)
    horizons = _G["horizons"]
    for ci, sig in enumerate(sigs):
        for fi in range(F):
            s = sig if fi == 0 else np.where(filters[fi], sig, 0)
            base = np.flatnonzero(s)
            if len(base) == 0:
                continue
            for hi in range(Hn):
                idx = _thin(base[oks[hi][base]], horizons[hi])
                if len(idx) == 0:
                    continue
                move = diffs[hi][idx] * s[idx]
                dd = day[idx]
                n[ci, fi, hi] = np.bincount(dd, minlength=D)
                w[ci, fi, hi] = np.bincount(dd, weights=move > 0, minlength=D)
                t[ci, fi, hi] = np.bincount(dd, weights=move == 0, minlength=D)
    return n, w, t


def _worker(j: int):
    ind = pair_indicators(j)
    S = pair_signals(j, ind)
    oks, diffs = trade_frames(j)
    n, w, t = score_signals(list(S.values()), pair_filters(ind), oks, diffs, _G["day"], _G["D"])
    return j, list(S), n, w, t


# ── machine-learned rules ────────────────────────────────────────────────
def _feature_worker(j: int):
    """Feature matrix (T × F) and per-expiry labels for one pair."""
    g = _G
    ind = pair_indicators(j)
    c, atr = ind["c"], ind["atr"].where(ind["atr"] > 0)
    rng = ind["rng"].where(ind["rng"] > 0)
    f: dict[str, pd.Series | np.ndarray] = {}
    for k in range(1, 6):
        f[f"r{k}"] = (c.shift(k - 1) - c.shift(k)) / atr
    for k in (10, 30, 60, 120, 240):
        f[f"m{k}"] = (c - c.shift(k)) / (atr * math.sqrt(k))
    for n in (2, 5, 14, 28):
        f[f"rsi{n}"] = (ind[f"rsi{n}"] - 50) / 50
    for n in (20, 60, 120, 240):
        f[f"z{n}"] = ind[f"z{n}"] / 3
    f["stk"] = (ind["stk"] - 50) / 50
    f["stkd"] = (ind["stk"] - ind["std"]) / 50
    f["macdh"] = ind["macd_hist"] / atr
    f["adx"] = ind["adx"] / 50
    f["di"] = (ind["pdi"] - ind["mdi"]) / 50
    f["cci"] = ind["cci"] / 200
    f["body"] = ind["body"] / atr
    f["rng"] = ind["rng"] / atr - 1
    f["upw"] = ind["upw"] / rng
    f["loww"] = ind["loww"] / rng
    f["clv"] = (c - ind["l"]) / rng - 0.5
    f["streak"] = ind["streak"] / 5
    for n in (20, 60, 240):
        f[f"dhi{n}"] = (c - ind[f"dhi{n}"]) / (atr * math.sqrt(n))
        f[f"dlo{n}"] = (c - ind[f"dlo{n}"]) / (atr * math.sqrt(n))
    f["atr_rel"] = ind["atr_rel"] - 1
    f["gap"] = (ind["o"] - c.shift(1)) / atr
    f["tri60"] = ind["tri_z60"] / 3
    f["tri240"] = ind["tri_z240"] / 3
    f["str1"] = g["xfeat"]["str_1"][:, j]
    f["str5"] = g["xfeat"]["str_5"][:, j]
    hour = (g["ts"] % 86400) / 86400 * 2 * math.pi
    f["hsin"], f["hcos"] = np.sin(hour), np.cos(hour)
    wk = ((((g["ts"] // 86400) + 3) % 7) >= 5).astype(float)
    f["wk"] = wk - 0.3
    # Weekend and weekday tapes lean opposite ways, so let the model split them.
    for k in ("m30", "m60", "rsi14", "z60", "z240"):
        f[f"wk_{k}"] = np.nan_to_num(np.asarray(f[k], dtype=float)) * wk
    X = np.column_stack([np.asarray(v, dtype=float) for v in f.values()])
    X = np.clip(np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), -5, 5).astype(np.float32)
    oks, diffs = trade_frames(j)
    Y = np.zeros((X.shape[0], len(g["ml_h"])), np.int8)
    for a, hi in enumerate(g["ml_h"]):
        Y[:, a] = np.where(oks[hi], np.sign(diffs[hi]), 0)
    return j, list(f), X, Y


def _fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 5.0, iters: int = 8) -> np.ndarray:
    Xb = np.column_stack([X, np.ones(len(X))]).astype(np.float64)
    w = np.zeros(Xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xb @ w)))
        grad = Xb.T @ (p - y) + l2 * w
        hess = (Xb.T * (p * (1 - p))) @ Xb + l2 * np.eye(Xb.shape[1])
        w -= np.linalg.solve(hess, grad)
    return w


def _fit_mlp(X: np.ndarray, y: np.ndarray, hidden: int = 24, epochs: int = 4, seed: int = 7):
    """Tiny one-hidden-layer net (numpy Adam) — catches interactions the linear model can't."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    params = [
        rng.normal(0, 1 / math.sqrt(d), (d, hidden)),
        np.zeros(hidden),
        rng.normal(0, 1 / math.sqrt(hidden), hidden),
        np.zeros(1),
    ]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    lr, b1, b2, wd, step = 2e-3, 0.9, 0.999, 1e-4, 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, 8192):
            ix = order[s : s + 8192]
            xb, yb = X[ix].astype(np.float64), y[ix]
            hdn = np.tanh(xb @ params[0] + params[1])
            p = 1 / (1 + np.exp(-(hdn @ params[2] + params[3])))
            dz = (p - yb) / len(ix)
            dh = np.outer(dz, params[2]) * (1 - hdn * hdn)
            grads = [xb.T @ dh + wd * params[0], dh.sum(0), hdn.T @ dz + wd * params[2], np.array([dz.sum()])]
            step += 1
            for k in range(4):
                m[k] = b1 * m[k] + (1 - b1) * grads[k]
                v[k] = b2 * v[k] + (1 - b2) * grads[k] ** 2
                params[k] -= lr * (m[k] / (1 - b1**step)) / (np.sqrt(v[k] / (1 - b2**step)) + 1e-8)
    return params


def _mlp_score(params, X: np.ndarray) -> np.ndarray:
    out = np.empty(len(X), np.float32)
    for s in range(0, len(X), 500_000):
        hdn = np.tanh(X[s : s + 500_000].astype(np.float64) @ params[0] + params[1])
        out[s : s + 500_000] = hdn @ params[2] + params[3]
    return out


def _fit_bins(X: np.ndarray, y: np.ndarray, bins: int = 10, prior: float = 200.0):
    """Additive log-odds per feature decile (naive-Bayes style, non-linear per feature)."""
    base = y.mean()
    edges, tables = [], []
    for k in range(X.shape[1]):
        e = np.unique(np.quantile(X[:, k], np.linspace(0, 1, bins + 1)[1:-1]))
        b = np.searchsorted(e, X[:, k])
        cnt = np.bincount(b, minlength=len(e) + 1)
        win = np.bincount(b, weights=y, minlength=len(e) + 1)
        p = (win + prior * base) / (cnt + prior)
        edges.append(e)
        tables.append(np.log(p / (1 - p)) - math.log(base / (1 - base)))
    return edges, tables


def _bins_score(model, X: np.ndarray) -> np.ndarray:
    edges, tables = model
    out = np.zeros(len(X), np.float32)
    for k in range(X.shape[1]):
        out += tables[k][np.searchsorted(edges[k], X[:, k])].astype(np.float32)
    return out


def build_ml_scores(g: dict, procs: int, frozen: dict | None = None) -> None:
    """
    Signed scores for every bar from three models per target expiry.

    Without `frozen`, models are fitted on discovery rows and kept in
    g["ml_models"] (so they can be frozen). With `frozen`, nothing is fitted:
    the saved weights and thresholds are applied as-is (forward testing).
    """
    hz = g["horizons"]
    g["ml_h"] = sorted({0, min(3, len(hz) - 1), min(4, len(hz) - 1), min(6, len(hz) - 1)})
    _G.clear()
    _G.update(g)
    P = len(g["pairs"])
    if procs <= 1:
        # In-process: the live runner has other threads, and forking them is unsafe.
        parts = [_feature_worker(j) for j in range(P)]
    else:
        with mp.get_context("fork").Pool(min(procs, P)) as pool:
            parts = sorted(pool.map(_feature_worker, range(P)), key=lambda r: r[0])
    T = len(g["ts"])
    X = np.concatenate([p[2] for p in parts])  # pair-major order: (P·T, F)
    feature_names = parts[0][1]
    models: dict[str, dict] = {}
    if frozen is None:
        Y = np.concatenate([p[3] for p in parts])
        disc = np.tile(g["day"] < g["d1"], P)
        rng = np.random.default_rng(11)
        for a, hi in enumerate(g["ml_h"]):
            rows = np.flatnonzero(disc & (Y[:, a] != 0))
            if len(rows) > 1_200_000:
                rows = np.sort(rng.choice(rows, 1_200_000, replace=False))
            xa, ya = X[rows], (Y[rows, a] > 0).astype(np.float64)
            label = horizon_label(hz[hi], g["size"])
            fits = {
                f"ml_logit_{label}": ("logit", _fit_logit(xa, ya)),
                f"ml_bins_{label}": ("bins", _fit_bins(xa, ya)),
                f"ml_net_{label}": ("net", _fit_mlp(xa, ya)),
            }
            for name, (kind, params) in fits.items():
                sc = _ml_raw_score(kind, params, xa)
                med = float(np.median(sc))  # no built-in UP/DOWN lean
                thr = {lab: float(np.quantile(np.abs(sc - med), q)) for q, lab in ML_QUANTILES}
                models[name] = {"kind": kind, "params": params, "median": med, "thr": thr}
    else:
        if frozen["features"] != feature_names:
            raise SystemExit("Frozen model was built with a different feature list.")
        models = frozen["models"]
    scores, thr = {}, {}
    for name, m in models.items():
        sc = _ml_raw_score(m["kind"], m["params"], X) - np.float32(m["median"])
        scores[name] = sc.reshape(P, T).T.astype(np.float32)
        thr[name] = m["thr"]
    g["ml_scores"], g["ml_thr"] = scores, thr
    g["ml_models"], g["ml_features"] = models, feature_names


def _ml_raw_score(kind: str, params, X: np.ndarray) -> np.ndarray:
    if kind == "logit":
        return (X @ params[:-1].astype(np.float32) + np.float32(params[-1])).astype(np.float32)
    if kind == "bins":
        return _bins_score(params, X)
    return _mlp_score(params, X)


# ── protocol ─────────────────────────────────────────────────────────────
def horizon_label(hold: int, size: int) -> str:
    s = hold * size
    return f"{s}s" if s < 60 else f"{s // 60}m" if s % 60 == 0 else f"{s / 60:.1f}m"


def frozen_path(market: str, size: int) -> Path:
    return DATA_DIR / f"frozen_{market}_{size}s.pkl"


def run_lab(
    size: int,
    payout_pct: float,
    last_days: float | None,
    procs: int,
    ml: bool,
    market: str = "otc",
    freeze: bool = False,
) -> dict:
    t_start = time.time()
    g = load_grid(size, last_days, block_s=86400 if size >= 60 else 21600, market=market)
    horizons = HORIZONS_BY_SIZE.get(size, HORIZONS_BY_SIZE[60])
    D = int(g["day"].max()) + 1
    d1, d2 = int(round(D * SPLIT[0])), int(round(D * SPLIT[1]))
    g.update({"D": D, "d1": d1, "d2": d2, "horizons": horizons})
    g["xfeat"] = cross_pair_features(g)
    if ml:
        build_ml_scores(g, procs)
        if freeze:
            # Everything a later forward test needs to re-create today's rules
            # exactly, without refitting on newer bars.
            with frozen_path(market, size).open("wb") as fh:
                pickle.dump(
                    {
                        "market": market,
                        "size": size,
                        "models": g["ml_models"],
                        "features": g["ml_features"],
                        "data_start_ts": int(g["ts"][0]),
                        "discovery_end_ts": int(g["ts"][np.searchsorted(g["day"], d1)]),
                        "freeze_ts": int(g["ts"][-1]),
                        "frozen_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    fh,
                )
    _G.clear()
    _G.update(g)
    P = len(g["pairs"])
    with mp.get_context("fork").Pool(min(procs, P)) as pool:
        parts = sorted(pool.map(_worker, range(P)), key=lambda r: r[0])
    names = parts[0][1]
    N = np.stack([p[2] for p in parts])  # (P, C, F, H, D) int32
    W = np.stack([p[3] for p in parts])
    Tt = np.stack([p[4] for p in parts])
    short = [p.replace("_OTC", "") for p in g["pairs"]]
    maj = [i for i, s in enumerate(short) if s in MAJORS]
    # group axis: every pair, then the 7 independent majors pooled, then all pairs pooled
    N = np.concatenate([N, N[maj].sum(0, keepdims=True), N.sum(0, keepdims=True)])
    W = np.concatenate([W, W[maj].sum(0, keepdims=True), W.sum(0, keepdims=True)])
    Tt = np.concatenate([Tt, Tt[maj].sum(0, keepdims=True), Tt.sum(0, keepdims=True)])
    groups = short + ["MAJORS", "ALL"]
    # inverse axis: 0 = as stated, 1 = opposite direction
    Wd = np.stack([W, N - W - Tt])  # (2, G, C, F, H, D)
    Nd = np.broadcast_to(N - Tt, Wd.shape)  # decided trades
    Nall = np.broadcast_to(N, Wd.shape)

    be = breakeven(payout_pct)
    sl_d, sl_v, sl_h = slice(0, d1), slice(d1, d2), slice(d2, D)
    nd, wd = Nd[..., sl_d].sum(-1), Wd[..., sl_d].sum(-1)
    nv, wv = Nd[..., sl_v].sum(-1), Wd[..., sl_v].sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wr_d = np.where(nd > 0, wd / nd, 0.0)
        wr_v = np.where(nv > 0, wv / nv, 0.0)
    _, zd = robust_z(Wd[..., sl_d], Nd[..., sl_d])
    _, zv = robust_z(Wd[..., sl_v], Nd[..., sl_v])

    tested = int((nd >= MIN_N_DISC).sum())
    alpha1 = min(1e-3, 20.0 / max(tested, 1))  # ≤ ~20 chance candidates
    z1 = NormalDist().inv_cdf(1 - alpha1)
    g1 = (nd >= MIN_N_DISC) & (wr_d >= be) & (zd >= z1)
    g1_any = (nd >= MIN_N_DISC) & (zd >= z1)  # structure, even if below breakeven
    g2 = g1 & (nv >= MIN_N_VAL) & (wr_v >= be) & (zv >= Z_VAL)

    def hyp_id(ix) -> str:
        inv, gi, ci, fi, hi = (int(x) for x in ix)
        return (
            f"{names[ci]}{'~inv' if inv else ''}|{FILTERS[fi]}|"
            f"{horizon_label(horizons[hi], size)}|{groups[gi]}"
        )

    def row(ix, with_holdout: bool) -> dict:
        r = {
            "id": hyp_id(ix),
            "disc_n": int(nd[ix]),
            "disc_wr": round(100 * float(wr_d[ix]), 2),
            "disc_z": round(float(zd[ix]), 2),
            "val_n": int(nv[ix]),
            "val_wr": round(100 * float(wr_v[ix]), 2),
            "val_z": round(float(zv[ix]), 2),
        }
        if with_holdout:
            n_days, w_days = Nd[ix][sl_h].astype(float), Wd[ix][sl_h].astype(float)
            n_h, w_h = float(n_days.sum()), float(w_days.sum())
            z_iid, z_rob = (float(x) for x in robust_z(w_days, n_days))
            # Shrink the sample when tickets inside a day move together.
            deff = max(1.0, (z_iid / z_rob) ** 2) if z_rob > 0 else 1.0
            traded = n_days > 0
            r.update(
                {
                    "hold_n": int(n_h),
                    "hold_wins": int(w_h),
                    "hold_wr": round(100 * w_h / n_h, 2) if n_h else 0.0,
                    "hold_wr_tie_is_loss": round(100 * w_h / max(float(Nall[ix][sl_h].sum()), 1), 2),
                    "hold_z": round(z_rob, 2),
                    "hold_n_effective": int(n_h / deff),
                    "hold_days_above_be": int((w_days[traded] / n_days[traded] >= be).sum()),
                    "hold_days": int(traded.sum()),
                }
            )
        return r

    # Survivors — the only hypotheses whose holdout numbers are ever read.
    surv_ix = [tuple(ix) for ix in np.argwhere(g2)]
    data_tag = f"{market}:{size}s:{int(g['ts'][-1]) // 86400}"
    prior_looks: set[str] = set()
    if LEDGER_PATH.is_file():
        for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("bar_seconds") == size and rec.get("market", "otc") == market:
                prior_looks.update(rec.get("looks", []))
    looks = {hyp_id(ix) for ix in surv_ix}
    k_looks = max(1, len(prior_looks | looks))
    z_hold = NormalDist().inv_cdf(1 - 0.05 / k_looks)
    survivors = []
    for ix in surv_ix:
        r = row(ix, with_holdout=True)
        n_eff = max(r["hold_n_effective"], 1)
        lb = wilson_lower(r["hold_wr"] / 100 * n_eff, n_eff, z_hold)
        r["hold_lower_adj"] = round(100 * lb, 2)
        r["hold_ev_per_1"] = round(
            (r["hold_wr"] / 100) * (payout_pct / 100) - (1 - r["hold_wr"] / 100), 4
        )
        r["pass"] = bool(r["hold_n"] >= MIN_N_HOLD and lb > be)
        r["promising"] = bool(
            r["hold_n"] >= MIN_N_HOLD and r["hold_wr"] / 100 >= be and r["hold_z"] >= 1.645
        )
        survivors.append(r)
    survivors.sort(key=lambda r: (-int(r["pass"]), -int(r["promising"]), -r["hold_lower_adj"]))
    # One summary test of the whole selection procedure: how did everything that
    # cleared discovery + validation do, taken together, on the holdout?
    portfolio = None
    if surv_ix:
        sel = tuple(np.array(surv_ix).T)
        n_days = Nd[sel][:, sl_h].sum(0).astype(float)
        w_days = Wd[sel][:, sl_h].sum(0).astype(float)
        _, z_port = robust_z(w_days, n_days)
        hw = np.array([r["hold_wr"] for r in survivors if r["hold_n"] >= 50])
        portfolio = {
            "rules": len(survivors),
            "disc_wr_mean": round(float(np.mean([r["disc_wr"] for r in survivors])), 2),
            "val_wr_mean": round(float(np.mean([r["val_wr"] for r in survivors])), 2),
            "hold_wr_mean": round(float(hw.mean()), 2) if len(hw) else None,
            "hold_wr_median": round(float(np.median(hw)), 2) if len(hw) else None,
            "hold_share_above_50": round(float((hw > 50).mean()), 3) if len(hw) else None,
            "hold_share_above_breakeven": round(float((hw >= 100 * be).mean()), 3) if len(hw) else None,
            "hold_pooled_wr": round(100 * float(w_days.sum() / max(n_days.sum(), 1)), 2),
            "hold_pooled_z_clustered": round(float(z_port), 2),
        }

    # Leaderboards from discovery/validation only (no holdout).
    gi_all = len(groups) - 1
    pooled = [
        (inv, gi_all, ci, 0, hi)
        for inv in (0, 1)
        for ci in range(len(names))
        for hi in range(len(horizons))
        if nd[inv, gi_all, ci, 0, hi] >= MIN_N_DISC
    ]
    pooled.sort(key=lambda ix: -zd[ix])
    top_pooled = [row(ix, False) for ix in pooled[:25]]
    cand = [tuple(ix) for ix in np.argwhere(g1 & (nv >= MIN_N_VAL))]
    cand.sort(key=lambda ix: -zv[ix])
    top_candidates = [row(ix, False) for ix in cand[:25]]
    # Does a discovery signal persist at all? (even if below breakeven)
    persist = None
    sel = tuple(np.argwhere(g1_any).T)
    if len(sel[0]):
        ok = nv[sel] >= MIN_N_VAL
        if ok.any():
            persist = {
                "n": int(ok.sum()),
                "disc_wr_mean": round(100 * float(np.mean(wr_d[sel][ok])), 2),
                "val_wr_mean": round(100 * float(np.mean(wr_v[sel][ok])), 2),
                "val_above_50_share": round(float(np.mean(wr_v[sel][ok] > 0.5)), 3),
            }

    ties = {
        horizon_label(horizons[hi], size): round(
            float(Tt[gi_all, 0, 0, hi, :d2].sum() / max(N[gi_all, 0, 0, hi, :d2].sum(), 1)), 4
        )
        for hi in range(len(horizons))
    }
    f = lambda t: datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M")
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "market": market,
        "bar_seconds": size,
        "payout_pct": payout_pct,
        "breakeven_pct": round(100 * be, 2),
        "data": {
            "pairs": P,
            "independent_feeds": len(maj) if market == "otc" else None,
            "bars": int(g["present"].sum()),
            "from_utc": f(g["ts"][0]),
            "to_utc": f(g["ts"][-1]),
            "block_hours": g["block_s"] // 3600,
            "days": D,
            "discovery_days": d1,
            "validation_days": d2 - d1,
            "holdout_days": D - d2,
        },
        "tie_rate_by_expiry": ties,
        "rules": len(names),
        "ml_rules": sum(1 for n in names if n.startswith("ml_")),
        "hypotheses_tested": tested,
        "discovery_z_required": round(z1, 2),
        "chance_candidates_expected": round(tested * alpha1, 1),
        "discovery_significant_any_wr": int(g1_any.sum()),
        "discovery_candidates": int(g1.sum()),
        "validation_survivors": len(survivors),
        "persistence_of_discovery_signals": persist,
        "holdout_looks_total": k_looks,
        "holdout_z_adjusted": round(z_hold, 2),
        "passes": [r for r in survivors if r["pass"]],
        "promising": [r for r in survivors if r["promising"] and not r["pass"]],
        "survivor_portfolio": portfolio,
        "survivors": survivors[:400],
        "top_pooled_by_discovery": top_pooled,
        "top_candidates_by_validation": top_candidates,
        "runtime_s": round(time.time() - t_start, 1),
    }
    with LEDGER_PATH.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "utc": report["generated_utc"],
                    "bar_seconds": size,
                    "market": market,
                    "data": data_tag,
                    "tested": tested,
                    "looks": sorted(looks),
                    "passes": [r["id"] for r in survivors if r["pass"]],
                }
            )
            + "\n"
        )
    return report


def print_report(rep: dict) -> None:
    d = rep["data"]
    feeds = f" ({d['independent_feeds']} independent feeds)" if d["independent_feeds"] else ""
    print(
        f"\nData   {rep['market'].upper()} · {d['pairs']} pairs{feeds} · {d['bars']:,} bars of "
        f"{rep['bar_seconds']}s · {d['from_utc']} → {d['to_utc']} UTC"
    )
    print(
        f"Split  discovery {d['discovery_days']} | validation {d['validation_days']} | "
        f"holdout {d['holdout_days']} blocks of {d['block_hours']}h   ·   "
        f"breakeven {rep['breakeven_pct']}% at {rep['payout_pct']}%"
    )
    print(f"Ties   {rep['tie_rate_by_expiry']}")
    print(
        f"Search {rep['rules']} rules ({rep['ml_rules']} machine-learned) → "
        f"{rep['hypotheses_tested']:,} hypotheses with enough trades. "
        f"Discovery bar z ≥ {rep['discovery_z_required']} "
        f"(≈{rep['chance_candidates_expected']} expected by luck)"
    )
    print(
        f"       significant vs coin flip: {rep['discovery_significant_any_wr']:,} · "
        f"of those ≥ breakeven: {rep['discovery_candidates']:,} · "
        f"survived validation: {rep['validation_survivors']}"
    )
    if rep["persistence_of_discovery_signals"]:
        p = rep["persistence_of_discovery_signals"]
        print(
            f"       discovery-significant rules averaged {p['disc_wr_mean']}% on discovery → "
            f"{p['val_wr_mean']}% on validation ({p['val_above_50_share']:.0%} stayed above 50%)"
        )

    def table(title: str, rows: list[dict], holdout: bool) -> None:
        print(f"\n{title}")
        if not rows:
            print("  (none)")
            return
        head = f"  {'rule | filter | expiry | pairs':<46}{'disc':>14}{'valid':>14}"
        if holdout:
            head += f"{'HOLDOUT':>15}{'adj.low':>9}{'tie=loss':>9}{'blocks≥BE':>10}"
        print(head)
        for r in rows:
            line = (
                f"  {r['id']:<46}"
                f"{r['disc_wr']:>7.2f}%/{r['disc_n']:<6}"
                f"{r['val_wr']:>7.2f}%/{r['val_n']:<6}"
            )
            if holdout:
                flag = "PASS" if r["pass"] else ("near" if r["promising"] else "")
                line += (
                    f"{r['hold_wr']:>7.2f}%/{r['hold_n']:<6}{r['hold_lower_adj']:>8.2f}%"
                    f"{r['hold_wr_tie_is_loss']:>8.2f}%"
                    f"{r['hold_days_above_be']:>5}/{r['hold_days']:<3} {flag}"
                )
            print(line)

    table("Top pooled rules by discovery strength (all pairs, no filter)", rep["top_pooled_by_discovery"][:15], False)
    table("Best discovery candidates, ranked by validation", rep["top_candidates_by_validation"][:15], False)
    table(
        f"Survivors on the untouched holdout (bound adjusted for {rep['holdout_looks_total']} looks)",
        rep["survivors"][:30],
        True,
    )
    if rep.get("survivor_portfolio"):
        sp = rep["survivor_portfolio"]
        print(
            f"\nAll {sp['rules']} survivors together: discovery {sp['disc_wr_mean']}% → validation "
            f"{sp['val_wr_mean']}% → HOLDOUT mean {sp['hold_wr_mean']}% (median {sp['hold_wr_median']}%), "
            f"{sp['hold_share_above_50']:.0%} above 50%, {sp['hold_share_above_breakeven']:.0%} above breakeven, "
            f"pooled z {sp['hold_pooled_z_clustered']}"
        )
    print(
        f"\nVERDICT  passes: {len(rep['passes'])} · promising (above breakeven, bound not clear): "
        f"{len(rep['promising'])} · runtime {rep['runtime_s']}s"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Fixed Time multi-strategy lab")
    ap.add_argument("--size", type=int, default=60, help="bar seconds of the dataset")
    ap.add_argument("--payout", type=float, default=85.0)
    ap.add_argument("--last-days", type=float, default=None)
    ap.add_argument("--ml", action="store_true", help="add machine-learned rules")
    ap.add_argument("--freeze", action="store_true",
                    help="save the fitted models so ft_forward_test.py can score unseen bars")
    ap.add_argument("--market", default="otc",
                    help="otc = synthetic OTC pairs; real-market groups: spot (FX), stock, crypto, macro")
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--out", default="", help="report path (default ft_strategy_lab[_<size>s].json)")
    args = ap.parse_args()
    rep = run_lab(args.size, args.payout, args.last_days, args.procs, args.ml, args.market,
                  freeze=args.freeze and args.ml)
    tag = ("" if args.size == 60 else f"_{args.size}s") + ("" if args.market == "otc" else f"_{args.market}")
    out = Path(args.out) if args.out else OUT_PATH.with_name(f"ft_strategy_lab{tag}.json")
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print_report(rep)
    print(f"report → {out}")


if __name__ == "__main__":
    main()
