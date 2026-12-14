# AI-Generated Code - 2026-12-09 - Claude Fable 5.2
"""
What is in the OTC price feed? Sandbox only: reads stored bars, writes one
JSON, places no order, touches no live file.

The rule searches on OTC (2 Dec lab, ft_sandbox_otc_book, ft_sandbox_otc_search)
all ended with nothing. This measures the feed itself, so the answer does not
depend on which rules were tried:

  A  how many feeds: are crosses the product of two majors, and do the
     majors move together the way real ones do
  B  memory in 1-minute returns: autocorrelation, variance ratio,
     volatility clustering, beside the same numbers for the real pairs
  C  the two bets every rule reduces to, as plain win rates on both halves:
     follow or fade the last k minutes, and fade a stretched price by z band
  D  not tried before: does the real pair lead its OTC twin
  E  the same memory check on 5-second bars

Ticket as in the lab: signal on closed bar i, entry at the open of i+1,
settle at the close of i+h, ties dropped, no gap anywhere in the window.
Tickets here overlap (every bar counts), so ranges use the UTC day as the unit.

  nice -n 15 .venv/bin/python -u ft_sandbox_otc_feed.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".ot_lab_data"
OUT = ROOT / "ft_sandbox_otc_feed.json"
MAJORS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD")
CROSSES = (
    "AUDCAD AUDCHF AUDJPY AUDNZD CADCHF CADJPY CHFJPY EURAUD EURCAD EURCHF EURGBP "
    "EURJPY EURNZD GBPAUD GBPCAD GBPCHF GBPJPY GBPNZD NZDCAD NZDCHF NZDJPY"
).split()
LIVE2 = ("EURUSD", "EURGBP")
PAST = (1, 2, 5, 10, 30, 60, 120)
HOLD = (1, 2, 5, 10, 15, 30)
Z_N = (60, 120, 240)
Z_BANDS = ((2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 99.0))
BE85, BE80 = 54.05, 55.56


def say(msg: str = "") -> None:
    print(msg, flush=True)


def grid(folder: Path, names, suffix: str, size: int = 60):
    raw = {n: np.load(folder / f"{n}{suffix}.npz") for n in names}
    t0 = min(int(z["ts"][0]) for z in raw.values())
    t0 -= t0 % 86400
    t1 = max(int(z["ts"][-1]) for z in raw.values())
    T = (t1 - t0) // size + 1
    O = np.full((T, len(names)), np.nan)
    C = np.full((T, len(names)), np.nan)
    for j, n in enumerate(names):
        z = raw[n]
        idx = (z["ts"].astype(np.int64) - t0) // size
        O[idx, j] = z["o"]
        C[idx, j] = z["c"]
    return t0, O, C


def acf(r: np.ndarray, lag: int) -> tuple[float, int]:
    a, b = r[lag:], r[:-lag]
    ok = ~np.isnan(a) & ~np.isnan(b)
    n = int(ok.sum())
    if n < 1000:
        return float("nan"), n
    return float(np.corrcoef(a[ok], b[ok])[0, 1]), n


def k_ret(lc: np.ndarray, k: int) -> np.ndarray:
    """k-bar log return, NaN unless all k+1 bars are present."""
    pres = ~np.isnan(lc)
    cs = np.concatenate([[0], np.cumsum(pres)])
    out = np.full(len(lc), np.nan)
    i = np.arange(k, len(lc))
    full = (cs[i + 1] - cs[i - k]) == k + 1
    out[i[full]] = lc[i[full]] - lc[i[full] - k]
    return out


def memory(C: np.ndarray, lags=(1, 2, 3, 5, 10, 30, 60), vr=(2, 5, 10, 30, 60)) -> dict:
    """Pooled over the columns of C: return acf, |return| acf, variance ratio."""
    out = {"acf": {}, "abs_acf": {}, "vr": {}}
    lc = np.log(C)
    rs = [k_ret(lc[:, j], 1) for j in range(C.shape[1])]
    for lag in lags:
        vals, ns = zip(*(acf(r, lag) for r in rs))
        n = int(sum(ns))
        out["acf"][str(lag)] = {"r": round(float(np.nanmean(vals)), 4), "se": round(1 / np.sqrt(max(n, 1)), 4)}
    for lag in (1, 10, 60):
        vals, _ns = zip(*(acf(np.abs(r), lag) for r in rs))
        out["abs_acf"][str(lag)] = round(float(np.nanmean(vals)), 3)
    for k in vr:
        ratios = []
        for j in range(C.shape[1]):
            r1 = rs[j]
            rk = k_ret(lc[:, j], k)
            ratios.append(np.nanvar(rk) / (k * np.nanvar(r1)))
        out["vr"][str(k)] = round(float(np.mean(ratios)), 3)
    return out


def ticket_ok(pres: np.ndarray, back: int, hold: int) -> np.ndarray:
    """Bar i is usable: bars i-back … i+hold are all present."""
    T = len(pres)
    cs = np.concatenate([[0], np.cumsum(pres)])
    ok = np.zeros(T, bool)
    i = np.arange(back, T - hold)
    ok[i] = (cs[i + hold + 1] - cs[i - back]) == back + hold + 1
    return ok


def future(O: np.ndarray, C: np.ndarray, hold: int) -> np.ndarray:
    T = len(C)
    out = np.full(T, np.nan)
    i = np.arange(0, T - hold)
    out[i] = C[i + hold] - O[i + 1]
    return out


def rate_cell(day, sig, fut, ok, half_mask):
    m = ok & half_mask & (sig != 0) & ~np.isnan(fut) & (fut != 0)
    if not m.any():
        return {"n": 0, "wr": None}
    win = (np.sign(fut[m]) * sig[m]) > 0
    st = rv.rate(day[m], win)
    return {k: st.get(k) for k in ("n", "wr", "lo", "hi")}


def follow_table(O, C, day, halves, sig_C=None):
    """Follow the last k bars (of sig_C if given, else the series itself) for h bars."""
    P = C.shape[1]
    src = C if sig_C is None else sig_C
    cells = {}
    for k in PAST:
        for h in HOLD:
            acc = {name: ([], []) for name in halves}
            for j in range(P):
                pres = ~np.isnan(C[:, j]) & ~np.isnan(src[:, j])
                ok = ticket_ok(pres, k, h)
                sig = np.zeros(len(C), np.int8)
                d = src[k:, j] - src[:-k, j]
                sig[k:] = np.sign(np.nan_to_num(d)).astype(np.int8)
                fut = future(O[:, j], C[:, j], h)
                for name, mask in halves.items():
                    m = ok & mask & (sig != 0) & ~np.isnan(fut) & (fut != 0)
                    acc[name][0].append(day[m])
                    acc[name][1].append((np.sign(fut[m]) * sig[m]) > 0)
            cell = {}
            for name in halves:
                d_, w_ = np.concatenate(acc[name][0]), np.concatenate(acc[name][1])
                st = rv.rate(d_, w_) if len(w_) else {"n": 0, "wr": None}
                cell[name] = {q: st.get(q) for q in ("n", "wr", "lo", "hi")}
            cells[f"past{k}m_hold{h}m"] = cell
    return cells


def z_table(O, C, day, halves):
    """Fade a stretched price: win rate by z band, look-back and hold."""
    P = C.shape[1]
    cells = {}
    for n in Z_N:
        zs = []
        for j in range(P):
            c = pd.Series(C[:, j])
            m, s = c.rolling(n).mean(), c.rolling(n).std()
            zs.append(((c - m) / s.where(s > 0)).to_numpy())
        for h in (5, 10):
            futs = [future(O[:, j], C[:, j], h) for j in range(P)]
            oks = [ticket_ok(~np.isnan(C[:, j]), n, h) for j in range(P)]
            for lo, hi in Z_BANDS:
                cell = {}
                for name, mask in halves.items():
                    ds, ws = [], []
                    for j in range(P):
                        z = zs[j]
                        with np.errstate(invalid="ignore"):
                            band = (np.abs(z) >= lo) & (np.abs(z) < hi)
                        m = band & oks[j] & mask & ~np.isnan(futs[j]) & (futs[j] != 0)
                        ds.append(day[m])
                        ws.append((np.sign(futs[j][m]) * -np.sign(z[m])) > 0)
                    d_, w_ = np.concatenate(ds), np.concatenate(ws)
                    st = rv.rate(d_, w_) if len(w_) else {"n": 0, "wr": None}
                    cell[name] = {q: st.get(q) for q in ("n", "wr", "lo", "hi")}
                cells[f"z{n}_{lo}-{hi if hi < 99 else 'up'}_hold{h}m"] = cell
    return cells


def halves_of(day: np.ndarray, pres_any: np.ndarray) -> dict:
    days = np.unique(day[pres_any])
    mid = int(days[len(days) // 2])
    return {"first": day < mid, "second": day >= mid}


def extreme(cells: dict, key: str = "first") -> list:
    """Cells furthest from 50% on one half, with the other half beside them."""
    rows = [(abs((c[key]["wr"] or 50) - 50), name, c) for name, c in cells.items() if c[key].get("n")]
    rows.sort(reverse=True)
    return [{"cell": name, **c} for _d, name, c in rows[:5]]


def fmt(c: dict) -> str:
    if not c.get("n"):
        return "—"
    return f"{c['wr']:.2f}% [{c['lo']:.2f}–{c['hi']:.2f}] /{c['n']}"


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t_start = time.time()
    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}

    names = list(MAJORS) + CROSSES
    t0, O, C = grid(DATA / "60s", names, "_OTC")
    T = len(C)
    ts = t0 + np.arange(T, dtype=np.int64) * 60
    day = ((ts - t0) // 86400).astype(np.int64)
    M = len(MAJORS)
    f = lambda t: datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M")
    res["otc_window"] = [f(ts[0]), f(ts[-1])]
    say(f"OTC 1m bars {f(ts[0])} → {f(ts[-1])} · {T} minutes")

    # ── A: how many feeds ────────────────────────────────────────────────
    lc = np.log(C)
    r1 = np.column_stack([k_ret(lc[:, j], 1) for j in range(len(names))])
    usd = {}  # log USD value of one unit of each currency
    for j, n in enumerate(MAJORS):
        if n.endswith("USD"):
            usd[n[:3]] = lc[:, j]
        else:
            usd[n[3:]] = -lc[:, j]
    cross_rows = []
    for n in CROSSES:
        j = names.index(n)
        synth = usd[n[:3]] - usd[n[3:]]
        rs = np.full(T, np.nan)
        rs[1:] = synth[1:] - synth[:-1]
        ok = ~np.isnan(r1[:, j]) & ~np.isnan(rs)
        r2 = float(np.corrcoef(r1[ok, j], rs[ok])[0, 1] ** 2)
        gap = np.abs(np.exp(lc[:, j]) - np.exp(synth))
        pip = 0.01 if n.endswith("JPY") else 0.0001
        cross_rows.append({"pair": n, "r2": round(r2, 4), "median_gap_pips": round(float(np.nanmedian(gap) / pip), 2)})
    r2s = [c["r2"] for c in cross_rows]
    gaps = [c["median_gap_pips"] for c in cross_rows]
    say(f"A  21 crosses against the product of two majors: R² {min(r2s):.4f}–{max(r2s):.4f}, "
        f"median gap {min(gaps):.2f}–{max(gaps):.2f} pips")
    okm = ~np.isnan(r1[:, :M]).any(1)
    cm = np.corrcoef(r1[okm, :M].T)
    off = cm[np.triu_indices(M, 1)]
    say(f"   OTC majors with each other: correlation {off.min():+.3f} to {off.max():+.3f} (mean {off.mean():+.3f})")
    res["A_feeds"] = {"crosses": cross_rows, "otc_major_corr": {"min": round(float(off.min()), 3),
                      "max": round(float(off.max()), 3), "mean": round(float(off.mean()), 3)}}

    # Real pairs for reference (same seven majors, plus EURGBP for the live book).
    real_names = list(MAJORS) + ["EURGBP"]
    rt0, RO, RC = grid(DATA / "60s_spot", real_names, "")
    RT = len(RC)
    rts = rt0 + np.arange(RT, dtype=np.int64) * 60
    rday = ((rts - rt0) // 86400).astype(np.int64)
    rl = np.log(RC)
    rr1 = np.column_stack([k_ret(rl[:, j], 1) for j in range(len(real_names))])
    okr = ~np.isnan(rr1[:, :M]).any(1)
    rcm = np.corrcoef(rr1[okr, :M].T)
    roff = rcm[np.triu_indices(M, 1)]
    say(f"   real majors with each other: correlation {roff.min():+.3f} to {roff.max():+.3f} (mean |r| {np.abs(roff).mean():.3f})")
    res["A_feeds"]["real_major_corr"] = {"min": round(float(roff.min()), 3), "max": round(float(roff.max()), 3),
                                         "mean_abs": round(float(np.abs(roff).mean()), 3)}

    # ── B: memory ────────────────────────────────────────────────────────
    mem_otc = memory(C[:, :M])
    mem_real = memory(RC[:, :M])
    res["B_memory"] = {"otc": mem_otc, "real": mem_real}
    say("B  1-minute return autocorrelation (OTC | real), lag: "
        + "  ".join(f"{k}: {mem_otc['acf'][k]['r']:+.4f}|{mem_real['acf'][k]['r']:+.4f}" for k in mem_otc["acf"]))
    say(f"   standard error OTC ±{mem_otc['acf']['1']['se']}, real ±{mem_real['acf']['1']['se']}")
    say("   variance ratio (1.000 = random walk), k: "
        + "  ".join(f"{k}: {mem_otc['vr'][k]}|{mem_real['vr'][k]}" for k in mem_otc["vr"]))
    say("   |return| autocorrelation (volatility clustering), lag: "
        + "  ".join(f"{k}: {mem_otc['abs_acf'][k]}|{mem_real['abs_acf'][k]}" for k in mem_otc["abs_acf"]))

    # ── C: the two bets, both halves ─────────────────────────────────────
    halves = halves_of(day, ~np.isnan(C[:, :M]).all(1))
    fol = follow_table(O[:, :M], C[:, :M], day, halves)
    res["C_follow_otc"] = fol
    say("C  follow the last k minutes, OTC majors pooled. Furthest from 50% on the first half:")
    for row in extreme(fol):
        say(f"   {row['cell']:<22} first {fmt(row['first'])}   second {fmt(row['second'])}")
    allw = [c[h]["wr"] for c in fol.values() for h in ("first", "second") if c[h].get("n")]
    say(f"   all {len(fol)} cells, both halves: {min(allw):.2f}%–{max(allw):.2f}%")
    zt = z_table(O[:, :M], C[:, :M], day, halves)
    res["C_zfade_otc"] = zt
    # Real reference for the z curve: the two live pairs, days before the seal.
    seal = int(datetime(2026, 6, 22, tzinfo=timezone.utc).timestamp())
    lj = [real_names.index(n) for n in LIVE2]
    r_pres = ~np.isnan(RC[:, lj]).all(1) & (rts < seal)
    r_days = np.unique(rday[r_pres])
    r_mid = int(r_days[len(r_days) // 2])
    r_halves = {"first": (rday < r_mid) & (rts < seal), "second": (rday >= r_mid) & (rts < seal)}
    zr = z_table(RO[:, lj], RC[:, lj], rday, r_halves)
    res["C_zfade_real_live2"] = zr
    say("   fade a stretched price, 10-minute hold, z over 120 minutes (OTC majors | real EURUSD+EURGBP):")
    for lo, hi in Z_BANDS:
        key = f"z120_{lo}-{hi if hi < 99 else 'up'}_hold10m"
        a, b = zt[key], zr[key]
        say(f"   |z| {lo}-{hi if hi < 99 else 'up':<4} OTC first {fmt(a['first'])} second {fmt(a['second'])}"
            f"   real first {fmt(b['first'])} second {fmt(b['second'])}")
    zw = [c[h]["wr"] for c in zt.values() for h in ("first", "second") if (c[h].get("n") or 0) >= 300]
    say(f"   all OTC z cells with 300+ tickets: {min(zw):.2f}%–{max(zw):.2f}%")

    # ── D: does the real pair lead its OTC twin ──────────────────────────
    shift = (t0 - rt0) // 60
    idx = np.arange(T) + shift
    inside = (idx >= 0) & (idx < RT)
    RCa = np.full((T, M), np.nan)
    RCa[inside] = RC[idx[inside], :M]
    rra = np.column_stack([k_ret(np.log(RCa[:, j]), 1) for j in range(M)])
    both = ~np.isnan(rra) & ~np.isnan(r1[:, :M])
    say(f"D  minutes with both a real and an OTC bar, per major: {int(both.sum(0).min())}–{int(both.sum(0).max())}")
    ll = {}
    for k in (-10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10, 30):
        vals, n_tot = [], 0
        for j in range(M):
            a = r1[:, j]  # OTC at t
            b = np.roll(rra[:, j], k)  # real at t-k
            if k > 0:
                b[:k] = np.nan
            elif k < 0:
                b[k:] = np.nan
            ok = ~np.isnan(a) & ~np.isnan(b)
            if ok.sum() > 1000:
                vals.append(np.corrcoef(a[ok], b[ok])[0, 1])
                n_tot += int(ok.sum())
        ll[str(k)] = {"r": round(float(np.mean(vals)), 4), "se": round(1 / np.sqrt(max(n_tot, 1)), 4),
                      "per_major": [round(float(v), 4) for v in vals]}
    res["D_lead_lag"] = {"corr_otc_t_with_real_t_minus_k": ll}
    say("   correlation of the OTC minute with the real minute k earlier (k>0: real leads):")
    say("   " + "  ".join(f"{k}: {v['r']:+.4f}" for k, v in ll.items()) + f"   (±{ll['0']['se']})")
    say("   lag 0 per major: " + "  ".join(f"{n} {v:+.3f}" for n, v in zip(MAJORS, ll["0"]["per_major"])))
    d_halves = halves_of(day, both.any(1))
    fol_real = follow_table(O[:, :M], C[:, :M], day, d_halves, sig_C=RCa)
    res["D_follow_real_on_otc"] = fol_real
    say("   bet the OTC pair in the direction the real pair just moved. Furthest from 50% on the first half:")
    for row in extreme(fol_real):
        say(f"   {row['cell']:<22} first {fmt(row['first'])}   second {fmt(row['second'])}")
    allr = [c[h]["wr"] for c in fol_real.values() for h in ("first", "second") if c[h].get("n")]
    say(f"   all {len(fol_real)} cells, both halves: {min(allr):.2f}%–{max(allr):.2f}%")

    # ── E: 5-second bars ─────────────────────────────────────────────────
    s0, SO, SC = grid(DATA / "5s", MAJORS, "_OTC", size=5)
    sts = s0 + np.arange(len(SC), dtype=np.int64) * 5
    mem5 = memory(SC, lags=(1, 2, 3, 6, 12), vr=(2, 6, 12))
    res["E_5s"] = {"window": [f(sts[0]), f(sts[-1])], "memory": mem5}
    say(f"E  5-second bars {f(sts[0])} → {f(sts[-1])}: return autocorrelation, lag: "
        + "  ".join(f"{k}: {v['r']:+.4f}" for k, v in mem5["acf"].items())
        + f"   (±{mem5['acf']['1']['se']})")
    say("   variance ratio, k: " + "  ".join(f"{k}: {v}" for k, v in mem5["vr"].items()))

    # ── F: does a cross snap back to the product of its two majors ───────
    # Thresholds come from the first half only and are then held fixed.
    first_m, second_m = halves["first"], halves["second"]
    gap_cells = {}
    for q in (0.90, 0.99):
        for h in (1, 2, 5):
            acc = {"first": ([], []), "second": ([], [])}
            for n in CROSSES:
                j = names.index(n)
                dev = lc[:, j] - (usd[n[:3]] - usd[n[3:]])
                ok = ticket_ok(~np.isnan(dev), 0, h)
                thr = np.nanquantile(np.abs(dev[first_m]), q)
                fut = future(O[:, j], C[:, j], h)
                with np.errstate(invalid="ignore"):
                    hit = np.abs(dev) >= thr
                for name, mask in (("first", first_m), ("second", second_m)):
                    m = hit & ok & mask & ~np.isnan(fut) & (fut != 0)
                    acc[name][0].append(day[m])
                    acc[name][1].append((np.sign(fut[m]) * -np.sign(dev[m])) > 0)
            cell = {}
            for name in acc:
                d_, w_ = np.concatenate(acc[name][0]), np.concatenate(acc[name][1])
                st = rv.rate(d_, w_) if len(w_) else {"n": 0, "wr": None}
                cell[name] = {k_: st.get(k_) for k_ in ("n", "wr", "lo", "hi")}
            gap_cells[f"gap_top{round(100 * (1 - q))}pct_hold{h}m"] = cell
    res["F_cross_gap_fade"] = gap_cells
    say("F  bet a cross back toward the product of its two majors when the gap is large:")
    for name, cell in gap_cells.items():
        say(f"   {name:<24} first {fmt(cell['first'])}   second {fmt(cell['second'])}")

    res["breakeven"] = {"85": BE85, "80": BE80}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
