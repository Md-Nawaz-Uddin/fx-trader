# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Sandbox trial of indicators the crypto lab does not already score.

Already covered, so not retested: EMA, RSI, MACD, Bollinger, Stochastic,
CCI, ADX, Ichimoku, Donchian, z-score, candle patterns, and the ML models.
The files have no volume, so VWAP, OBV and money-flow cannot be built.

Tried here, because they are widely used and were missing:
  Supertrend (ATR 10, 3x), parabolic SAR, prior-day floor pivot,
  prior-day high/low break and failed break, Keltner break,
  Hull slope, and a 30-minute UTC opening-range break.

A rule is chosen on the 2026 discovery and validation windows. Bars before
8 Oct 2025 are scored once, and only after that. Does not place trades and
does not edit the locked list.

  .venv/bin/python ft_sandbox_indicators.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import ft_sandbox as sb
import ft_sandbox_finetune as ft
import ft_strategy_lab as lab

OUT = sb.ROOT / "ft_sandbox_indicators.json"
CUTOFF = sb.ROOT / "ft_sandbox_fresh_cutoff.json"
FILTERS = ("all", "adx_hi", "vol_hi")
EXPIRIES = (5, 10, 15)


def _wma(x: np.ndarray, n: int) -> np.ndarray:
    w = np.arange(1, n + 1, dtype=float)
    w /= w.sum()
    out = np.full(len(x), np.nan)
    if len(x) >= n:
        out[n - 1:] = np.convolve(np.nan_to_num(x, nan=0.0), w[::-1], mode="valid")
    return out


def _hma(x: np.ndarray, n: int) -> np.ndarray:
    return _wma(2 * _wma(x, max(n // 2, 1)) - _wma(x, n), max(int(round(n ** 0.5)), 1))


def _wilder_atr(h, l, c, n: int) -> np.ndarray:
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy().copy()
    atr[:n] = np.nan
    return atr


def _supertrend(h, l, c, atr, mult=3.0):
    n = len(c)
    hl2 = (h + l) / 2.0
    bu, bl = hl2 + mult * atr, hl2 - mult * atr
    fu, fl = np.copy(bu), np.copy(bl)
    trend = np.zeros(n, np.int8)
    for i in range(1, n):
        if not np.isfinite(atr[i]) or not np.isfinite(fu[i - 1]):
            fu[i], fl[i] = bu[i], bl[i]
            continue
        fu[i] = bu[i] if (bu[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = bl[i] if (bl[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        prev = trend[i - 1] if trend[i - 1] != 0 else 1
        trend[i] = (-1 if c[i] < fl[i] else 1) if prev == 1 else (1 if c[i] > fu[i] else -1)
    flip = np.zeros(n, np.int8)
    changed = (trend[1:] != 0) & (trend[:-1] != 0) & (trend[1:] != trend[:-1])
    flip[1:][changed] = trend[1:][changed]
    return trend, flip


def _psar(h, l, step=0.02, mx=0.2) -> np.ndarray:
    n = len(h)
    trend = np.ones(n, np.int8)
    up, af, ep, sar_prev = True, step, float(h[0]), float(l[0])
    for i in range(1, n):
        sar = sar_prev + af * (ep - sar_prev)
        if up:
            sar = min(sar, l[i - 1], l[max(i - 2, 0)])
            if l[i] < sar:
                up, sar, ep, af = False, ep, float(l[i]), step
            elif h[i] > ep:
                ep, af = float(h[i]), min(af + step, mx)
        else:
            sar = max(sar, h[i - 1], h[max(i - 2, 0)])
            if h[i] > sar:
                up, sar, ep, af = True, ep, float(h[i]), step
            elif l[i] < ep:
                ep, af = float(l[i]), min(af + step, mx)
        sar_prev = sar
        trend[i] = 1 if up else -1
    return trend


def _prior_day(h, l, c, ts):
    day = ts // 86400
    chg = np.flatnonzero(np.diff(day)) + 1
    starts, ends = np.r_[0, chg], np.r_[chg, len(day)]
    hh = np.array([np.nanmax(h[a:b]) for a, b in zip(starts, ends)])
    ll = np.array([np.nanmin(l[a:b]) for a, b in zip(starts, ends)])
    cc = np.array([c[b - 1] for a, b in zip(starts, ends)])
    ph, pl, pc = (np.full(len(ts), np.nan) for _ in range(3))
    for i in range(1, len(starts)):
        ph[starts[i]:ends[i]] = hh[i - 1]
        pl[starts[i]:ends[i]] = ll[i - 1]
        pc[starts[i]:ends[i]] = cc[i - 1]
    return ph, pl, (ph + pl + pc) / 3.0


def _cross(c, level) -> np.ndarray:
    prev_c = np.r_[np.nan, c[:-1]]
    prev_l = np.r_[np.nan, level[:-1]]
    return lab._sig((c > level) & (prev_c <= prev_l), (c < level) & (prev_c >= prev_l))


def _cross_hl(c, hi, lo) -> np.ndarray:
    prev = np.r_[np.nan, c[:-1]]
    return lab._sig((c > hi) & (prev <= np.r_[np.nan, hi[:-1]]), (c < lo) & (prev >= np.r_[np.nan, lo[:-1]]))


def _orb(h, l, c, ts, minutes=30) -> np.ndarray:
    day = ts // 86400
    minute = (ts % 86400) // 60
    chg = np.flatnonzero(np.diff(day)) + 1
    starts, ends = np.r_[0, chg], np.r_[chg, len(day)]
    hi = np.full(len(ts), np.nan)
    lo = np.full(len(ts), np.nan)
    for a, b in zip(starts, ends):
        win = np.flatnonzero(minute[a:b] < minutes)
        if len(win) < minutes // 2:
            continue
        last = a + win[-1]
        after = slice(last + 1, b)
        hi[after] = np.nanmax(h[a + win])
        lo[after] = np.nanmin(l[a + win])
    return _cross_hl(c, hi, lo)


def _bundle(h, l, c, ts) -> dict[str, np.ndarray]:
    atr10 = _wilder_atr(h, l, c, 10)
    trend, flip = _supertrend(h, l, c, atr10, 3.0)
    ph, pl, pp = _prior_day(h, l, c, ts)
    ema = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
    atr14 = _wilder_atr(h, l, c, 14)
    hull = _hma(c, 16)
    slope = hull - np.r_[np.nan, hull[:-1]]
    return {
        "supertrend": trend,
        "supertrend_flip": flip,
        "psar": _psar(h, l),
        "pivot_cross": _cross(c, pp),
        "above_pivot": (c > pp).astype(np.int8),
        "pdh_break": _cross_hl(c, ph, pl),
        "pdh_fail": lab._sig((l < pl) & (c > pl), (h > ph) & (c < ph)),
        "keltner_break": _cross_hl(c, ema + 2 * atr14, ema - 2 * atr14),
        "hull_slope": lab._sig(slope > 0, slope < 0),
        "orb30": _orb(h, l, c, ts, 30),
    }


def _fresh(sigs, hold, idxs, ts, cuts) -> dict:
    won = []
    for j in idxs:
        ok, diff = sb._labels(j, hold)
        base = np.flatnonzero(sigs[j])
        if len(base) == 0:
            continue
        base = base[ok[base]]
        if len(base) == 0:
            continue
        idx = lab._thin(base, hold)
        move = diff[idx] * sigs[j][idx]
        keep = (move != 0) & (ts[idx] < cuts[j])
        if np.any(keep):
            won.append(move[keep] > 0)
    if not won:
        return {"n": 0, "wr": 0.0, "lo": 0.0, "hi": 0.0}
    w = np.concatenate(won)
    n, wins = len(w), float(w.sum())
    lo = 100 * lab.wilson_lower(wins, n, 1.96)
    hi = 100 * (1 - lab.wilson_lower(n - wins, n, 1.96))
    return {"n": n, "wr": round(100 * wins / n, 2), "lo": round(lo, 2), "hi": round(hi, 2)}


def main() -> None:
    stamp = json.loads(CUTOFF.read_text(encoding="utf-8"))
    ctx = ft._prep()
    g, pairs = ctx["g"], ctx["pairs"]
    cuts = {i: int(stamp["first_ts"][name]) for i, name in enumerate(pairs)}
    d_start, d1, d2 = ctx["d_start"], ctx["d1"], ctx["d2"]
    hour = ((g["ts"] % 86400) // 3600).astype(np.int16)
    ny = (hour >= 16) & (hour < 24)
    raw = {}
    for j, name in enumerate(pairs):
        ind = lab.pair_indicators(j)
        h, l, c = (ind[k].to_numpy(dtype=float) for k in ("h", "l", "c"))
        bundle = _bundle(h, l, c, g["ts"])
        sigs = lab.pair_signals(j, ind)
        filt = lab.pair_filters(ind)
        raw[j] = {
            "new": bundle,
            "z": np.where(ny, ft._parent_signal(sigs["z120_snap3.0"], False, filt[lab.FILTERS.index("vol_hi")]), 0).astype(np.int8),
            "filt": filt,
        }
        sb._say(f"  {name} ready")

    names = ["supertrend", "supertrend_flip", "psar", "pivot_cross", "pdh_break", "pdh_fail", "keltner_break", "hull_slope", "orb30"]
    groups = [("Bitcoin", (0,)), ("ETHUSD", (1,)), ("LTCUSD", (2,)), ("ALL", (0, 1, 2))]

    def measure(sigs, hold, idxs):
        day, win = ft._outcomes(sigs, hold, idxs, g["day"])
        return ft._stats(day, win, d_start, d1, 100), ft._stats(day, win, d1, d2, 51)

    kept = []
    sb._say("\nNew indicators. Kept only when discovery and validation both clear 55.56%.")
    for name in names:
        best = None
        n_kept = 0
        for inv in (0, 1):
            for filt in FILTERS:
                fi = lab.FILTERS.index(filt)
                for expiry in EXPIRIES:
                    for group, idxs in groups:
                        sigs = {}
                        for j in idxs:
                            sig = raw[j]["new"][name]
                            if inv:
                                sig = (-sig).astype(np.int8)
                            sigs[j] = np.where(raw[j]["filt"][fi], sig, 0).astype(np.int8)
                        disc, val = measure(sigs, expiry, idxs)
                        ok = (
                            disc["n"] >= 300 and disc["wr"] >= sb.BE_PCT and disc["z"] >= 2.5
                            and val["n"] >= 100 and val["wr"] >= sb.BE_PCT and val["z"] >= 1.645
                        )
                        row = {"name": name, "inv": inv, "filt": filt, "expiry": expiry, "group": group,
                               "sigs": sigs, "idxs": idxs, "disc": disc, "val": val}
                        if best is None or val["wr"] > best["val"]["wr"]:
                            best = row
                        if ok:
                            kept.append(row)
                            n_kept += 1
        sb._say(
            f"  {name:<18} best val {best['val']['wr']:.1f}%/{best['val']['n']}  "
            f"disc {best['disc']['wr']:.1f}%/{best['disc']['n']}  cleared {n_kept}"
        )

    sb._say(f"\n{len(kept)} cleared both windows. Fresh bars before 8 Oct 2025:")
    fresh_rows = []
    for row in sorted(kept, key=lambda r: -r["val"]["wr"])[:25]:
        fr = _fresh(row["sigs"], row["expiry"], row["idxs"], g["ts"], cuts)
        label = f"{row['name']}{'~inv' if row['inv'] else ''}|{row['filt']}|{row['expiry']}m|{row['group']}"
        sb._say(f"  {label:<44} val {row['val']['wr']:.1f}%  fresh {fr['wr']:.1f}%/{fr['n']} [{fr['lo']:.1f}–{fr['hi']:.1f}]")
        fresh_rows.append({"id": label, "disc": row["disc"]["wr"], "val": row["val"]["wr"], "fresh": fr})

    sb._say("\nAttributes on the New York z-score. A keeper must beat it by 0.5pp on both windows.")
    parent = {j: raw[j]["z"] for j in (0, 1, 2)}
    pdisc, pval = measure(parent, 5, (0, 1, 2))
    sb._say(f"  parent   disc {pdisc['wr']:.1f}%/{pdisc['n']}  val {pval['wr']:.1f}%/{pval['n']}")
    ideas = {
        "supertrend agrees": lambda j: raw[j]["new"]["supertrend"] == np.sign(parent[j]),
        "above the prior-day pivot": lambda j: raw[j]["new"]["above_pivot"] == 1,
        "Hull slope agrees": lambda j: raw[j]["new"]["hull_slope"] == np.sign(parent[j]),
        "weekday only": lambda j: raw[j]["filt"][6],
    }
    attr_rows = []
    for label, pred in ideas.items():
        sigs = {j: np.where((parent[j] != 0) & pred(j), parent[j], 0).astype(np.int8) for j in (0, 1, 2)}
        disc, val = measure(sigs, 5, (0, 1, 2))
        beat = (
            disc["n"] >= 150 and val["n"] >= 60
            and disc["wr"] >= pdisc["wr"] + 0.5 and val["wr"] >= pval["wr"] + 0.5
        )
        fr = _fresh(sigs, 5, (0, 1, 2), g["ts"], cuts) if beat else None
        sb._say(
            f"  {'KEEP' if beat else 'drop'} {label:<28} disc {disc['wr']:.1f}%/{disc['n']}  val {val['wr']:.1f}%/{val['n']}"
            + (f"  fresh {fr['wr']:.1f}%/{fr['n']} [{fr['lo']:.1f}–{fr['hi']:.1f}]" if fr else "")
        )
        attr_rows.append({"id": label, "disc": round(disc["wr"], 2), "val": round(val["wr"], 2), "kept": beat, "fresh": fr})

    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Missing widely used price indicators. Fresh window opened only after the 2026 gates. Production was not modified.",
        "ny_parent": {"disc": round(pdisc["wr"], 2), "val": round(pval["wr"], 2)},
        "cleared": fresh_rows,
        "attributes": attr_rows,
    }, indent=1), encoding="utf-8")
    sb._say(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
