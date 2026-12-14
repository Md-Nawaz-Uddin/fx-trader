# AI-Generated Code - 2026-12-07 - Grok 4.7
"""
Re-pick the non-OTC currency rules at an 80% payout.

Sandbox only. Reads .ot_lab_data/60s_spot and the frozen spot models.
Does not refit those models, does not touch the crypto runner or its files,
and places no orders.

The 9 rules in ft_forward_rules_spot_60s.json were picked on the lab window
that starts 2026-02-05. This picks again on the bars before that window,
holding out the most recent quarter of those older days, and scores the
list once on that held-out quarter. Same keep-rule as ft_sandbox_rescan.py:
250 decided tickets and a win rate at or above breakeven in every block the
rule is picked on, and a day-clustered z of 3 against breakeven. Rank by the
worst block after taking one standard error off. At most 12 rules, at most
one per signal, group and expiry, at most 3 from one signal.

Expiries are the lab's 1m–60m set. A currency ticket can be 60 seconds, so
the crypto list's 5-minute floor does not apply. Clock rules are left out,
as in the crypto rescan. No per-pair model is fitted.

  nice -n 15 .venv/bin/python -u ft_sandbox_spot_rescan.py coverage
  nice -n 15 .venv/bin/python -u ft_sandbox_spot_rescan.py pick
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import json
import math
import multiprocessing as mp
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
SPOT = ROOT / ".ot_lab_data" / "60s_spot"
FROZEN_PATH = ROOT / ".ot_lab_data" / "frozen_spot_60s.pkl"
OUT = ROOT / "ft_sandbox_spot_rescan.json"
# The frozen file's own data_start_ts: the lab window the old list was picked on.
LAB_START = 1770249600  # 2026-02-05 00:00 UTC
PAY = 80.0
BE = 1.0 / (1.0 + PAY / 100.0)  # 0.555... ; 55.56% when rounded to 2 decimals
BE_PCT = 55.56
EXPIRIES = lab.HORIZONS_BY_SIZE[60]  # 1, 2, 3, 5, 10, 15, 30, 60 minutes
FILTERS = lab.FILTERS
MIN_N_BLOCK, Z_MIN, LIST_SIZE, PER_SIGNAL = 250, 3.0, 12, 3
MAJORS = lab.MAJORS

_MODELS: dict = {}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def utc(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d %H:%M")


def coverage() -> dict:
    """Bars, first date, and the share of weekday minutes present, by hour UTC."""
    rows = []
    say(f"{'pair':8} {'bars':>8}  first              last               weekday minutes present, by hour UTC")
    for path in sorted(SPOT.glob("*.npz")):
        if path.name.endswith(".tmp.npz") or ".tmp." in path.name:
            continue
        ts = np.load(path)["ts"].astype(np.int64)
        grid = np.arange(int(ts[0]), int(ts[-1]) + 60, 60, dtype=np.int64)
        dow = ((grid // 86400) + 3) % 7  # 0 = Monday
        hour = (grid % 86400) // 3600
        wd = dow < 5
        pos = np.clip(np.searchsorted(ts, grid), 0, len(ts) - 1)
        present = ts[pos] == grid
        shares = []
        for h in range(24):
            m = wd & (hour == h)
            shares.append(round(100.0 * float(present[m].mean()) if m.any() else 0.0, 1))
        rec = {
            "pair": path.stem,
            "bars": int(len(ts)),
            "first_utc": utc(int(ts[0])),
            "last_utc": utc(int(ts[-1])),
            "weekday_pct_by_hour": shares,
        }
        rows.append(rec)
        hour_s = " ".join(f"{h:02d}:{shares[h]:4.0f}" for h in range(24))
        say(f"{path.stem:8} {len(ts):8,}  {rec['first_utc']}  {rec['last_utc']}  {hour_s}")
    return {"pairs": rows}


def _features(j: int, ind: dict) -> tuple[list[str], np.ndarray]:
    """Same columns, in the same order, as the frozen model's feature list."""
    g = lab._G
    c, atr = ind["c"], ind["atr"].where(ind["atr"] > 0)
    rng = ind["rng"].where(ind["rng"] > 0)
    f: dict = {}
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
    for k in ("m30", "m60", "rsi14", "z60", "z240"):
        f[f"wk_{k}"] = np.nan_to_num(np.asarray(f[k], dtype=float)) * wk
    names = list(f)
    x = np.column_stack([np.asarray(v, dtype=float) for v in f.values()])
    x = np.clip(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), -5, 5).astype(np.float32)
    return names, x


def _scan_worker(j: int):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    ind = lab.pair_indicators(j)
    S = {k: v for k, v in lab.pair_signals(j, ind).items() if not k.startswith("clock_")}
    names, x = _features(j, ind)
    if names != _MODELS["features"]:
        raise RuntimeError("feature list does not match the frozen model")
    for name, m in _MODELS["models"].items():
        sc = lab._ml_raw_score(m["kind"], m["params"], x) - np.float32(m["median"])
        for _q, label in lab.ML_QUANTILES:
            thr = m["thr"][label]
            S[f"{name}_{label}"] = lab._sig(sc > thr, sc < -thr)
    keys = list(S)
    sigs = list(S.values())
    filt = lab.pair_filters(ind)
    del ind, x, S
    oks, diffs = lab.trade_frames(j)
    n, w, t = lab.score_signals(sigs, filt, oks, diffs, lab._G["day"], lab._G["D"])
    del sigs, filt, oks, diffs
    say(f"  {lab._G['pairs'][j]:8} {len(keys)} signals · {time.time() - t0:.0f}s")
    # A day holds at most one ticket a minute, so the counts fit in int16.
    return j, keys, n.astype(np.int16), w.astype(np.int16), t.astype(np.int16)


def _overlaps(a: str, b: str) -> bool:
    if a == b or "ALL" in (a, b):
        return True
    majors = set(MAJORS)
    if a == "MAJORS" and b in majors:
        return True
    if b == "MAJORS" and a in majors:
        return True
    return False


def _group_counts(n, w, t, group: str, maj: np.ndarray):
    # Sum in int64. An int16 sum across 28 pairs would wrap.
    if group == "ALL":
        return n.sum(0, dtype=np.int64), w.sum(0, dtype=np.int64), t.sum(0, dtype=np.int64)
    if group == "MAJORS":
        return n[maj].sum(0, dtype=np.int64), w[maj].sum(0, dtype=np.int64), t[maj].sum(0, dtype=np.int64)
    return n[group].astype(np.int64), w[group].astype(np.int64), t[group].astype(np.int64)


def _blocks(day: np.ndarray, ts: np.ndarray) -> dict[str, tuple[int, int]]:
    lab_day = int(day[min(int(np.searchsorted(ts, LAB_START)), len(ts) - 1)])
    if ts[min(int(np.searchsorted(ts, LAB_START)), len(ts) - 1)] < LAB_START:
        lab_day += 1
    # Four equal slices of the days before the old list's lab window.
    # The last slice is the one neither list is picked on.
    q = lab_day // 4
    return {
        "A1": (0, q),
        "A2": (q, 2 * q),
        "B1": (2 * q, 3 * q),
        "B2": (3 * q, lab_day),
    }, lab_day


def _select(n, w, t, names: list[str], groups: list[str], maj: np.ndarray, blk: dict) -> list[dict]:
    pick = ("A1", "A2", "B1")
    rows = []
    _select.near = []
    for gi, group in enumerate(groups):
        nn, ww, tt = _group_counts(n, w, t, group if group in ("ALL", "MAJORS") else gi, maj)
        dec = (nn - tt).astype(np.float64)
        wins = ww.astype(np.float64)
        for inv in (0, 1):
            wi = dec - wins if inv else wins
            ok = np.ones(dec.shape[:-1], bool)
            worst = np.full(dec.shape[:-1], np.inf)
            for b in pick:
                lo, hi = blk[b]
                nb = dec[..., lo:hi].sum(-1)
                wb = wi[..., lo:hi].sum(-1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    p = np.where(nb > 0, wb / nb, 0.0)
                    se = np.sqrt(np.where(nb > 0, p * (1 - p) / nb, 1.0))
                ok &= (nb >= MIN_N_BLOCK) & (p >= BE)
                worst = np.minimum(worst, p - se)
            sl = np.zeros(dec.shape[-1], bool)
            for b in pick:
                sl[blk[b][0]:blk[b][1]] = True
            e = wi[..., sl] - BE * dec[..., sl]
            tot, nn_ = e.sum(-1), dec[..., sl].sum(-1)
            q = np.sqrt((e * e).sum(-1))
            with np.errstate(divide="ignore", invalid="ignore"):
                z_cl = np.where(q > 0, tot / q, 0.0)
                z_iid = np.where(nn_ > 0, tot / np.sqrt(BE * (1 - BE) * nn_), 0.0)
            zz = np.minimum(z_cl, z_iid)
            # Near misses, recorded before the z cut so a bug cannot hide a real edge.
            enough = np.ones(dec.shape[:-1], bool)
            worst_p = np.full(dec.shape[:-1], np.inf)
            for b in pick:
                lo, hi = blk[b]
                nb = dec[..., lo:hi].sum(-1)
                wb = wi[..., lo:hi].sum(-1)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pb = np.where(nb > 0, wb / nb, 0.0)
                enough &= nb >= MIN_N_BLOCK
                worst_p = np.minimum(worst_p, pb)
            if not hasattr(_select, "near"):
                _select.near = []
            flat = np.flatnonzero(enough)
            if len(flat):
                b2lo, b2hi = blk["B2"]
                order = np.argsort(worst_p.ravel()[flat])[-5:]
                for k in order:
                    ci, fi, hx = np.unravel_index(int(flat[k]), worst_p.shape)
                    nb = float(dec[ci, fi, hx, b2lo:b2hi].sum())
                    wb = float(wi[ci, fi, hx, b2lo:b2hi].sum())
                    _select.near.append({
                        "id": f"{names[ci]}{'~inv' if inv else ''}|{FILTERS[fi]}|{EXPIRIES[hx]}m|{group}",
                        "min_block_wr": round(100 * float(worst_p[ci, fi, hx]), 2),
                        "z": round(float(zz[ci, fi, hx]), 2),
                        "cleared_breakeven_blocks": bool((worst_p[ci, fi, hx] >= BE)),
                        "b2_n": int(nb),
                        "b2_wr": round(100 * wb / nb, 2) if nb else None,
                    })
            ok &= zz >= Z_MIN
            for ci, fi, hi in zip(*np.nonzero(ok)):
                rows.append({
                    "signal": names[ci], "inv": inv, "filter": FILTERS[fi],
                    "expiry": EXPIRIES[hi], "group": group,
                    "rank": float(worst[ci, fi, hi]), "z": float(zz[ci, fi, hi]),
                    "ci": int(ci), "fi": int(fi), "hi": int(hi),
                })
    rows.sort(key=lambda r: r["rank"], reverse=True)
    chosen: list[dict] = []
    per_signal: dict[str, int] = {}
    for r in rows:
        key = f"{r['signal']}{'~inv' if r['inv'] else ''}"
        if per_signal.get(key, 0) >= PER_SIGNAL:
            continue
        if any(
            c["signal"] == r["signal"] and c["inv"] == r["inv"] and c["expiry"] == r["expiry"]
            and _overlaps(c["group"], r["group"])
            for c in chosen
        ):
            continue
        r["id"] = f"{key}|{r['filter']}|{r['expiry']}m|{r['group']}"
        chosen.append(r)
        per_signal[key] = per_signal.get(key, 0) + 1
        if len(chosen) == LIST_SIZE:
            break
    return chosen


def _book_days(n, w, t, rules: list[dict], maj: np.ndarray, lo: int, hi: int):
    """Decided tickets and wins per day, ties excluded, for one day slice."""
    D = n.shape[-1]
    dec = np.zeros(D, np.float64)
    wins = np.zeros(D, np.float64)
    ties = np.zeros(D, np.float64)
    for r in rules:
        nn, ww, tt = _group_counts(n, w, t, r["group"] if r["group"] in ("ALL", "MAJORS") else r["gi_pair"], maj)
        # gi_pair is the pair index, or the group name for pools. Set by caller via group field.
        nn = nn[r["ci"], r["fi"], r["hi"]].astype(np.float64)
        ww = ww[r["ci"], r["fi"], r["hi"]].astype(np.float64)
        tt = tt[r["ci"], r["fi"], r["hi"]].astype(np.float64)
        d = nn - tt
        wi = d - ww if r["inv"] else ww
        dec += d
        wins += wi
        ties += tt
    return dec[lo:hi], wins[lo:hi], ties[lo:hi]


def _rate_from_days(dec: np.ndarray, wins: np.ndarray, day0: int) -> dict:
    parts_d, parts_w = [], []
    for i, (nd, nw) in enumerate(zip(dec, wins)):
        k = int(nd)
        if k <= 0:
            continue
        parts_d.append(np.full(k, day0 + i, np.int32))
        ww = int(nw)
        parts_w.append(np.concatenate([np.ones(ww, np.int8), np.zeros(k - ww, np.int8)]))
    if not parts_d:
        return {"n": 0, "wr": None, "lo": None, "hi": None, "days": 0}
    return rv.rate(np.concatenate(parts_d), np.concatenate(parts_w).astype(bool))


def _half_wr(dec: np.ndarray, wins: np.ndarray) -> float | None:
    n = float(dec.sum())
    if n <= 0:
        return None
    return 100.0 * float(wins.sum()) / n


def pick() -> None:
    t0 = time.time()
    say("coverage")
    cov = coverage()
    say("\nloading the grid and the frozen models…")
    with FROZEN_PATH.open("rb") as fh:
        frozen = pickle.load(fh)
    _MODELS["models"] = frozen["models"]
    _MODELS["features"] = list(frozen["features"])
    g = lab.load_grid(60, None, market="spot")
    g["horizons"] = EXPIRIES
    g["D"] = int(g["day"].max()) + 1
    g["d1"] = 0  # clock rules are dropped; this keeps their setup from reading the lab window
    g["size"] = 60
    say(f"grid {len(g['ts']):,} minutes × {len(g['pairs'])} pairs · cross-pair features…")
    g["xfeat"] = lab.cross_pair_features(g)
    lab._G.clear()
    lab._G.update(g)
    blk, lab_day = _blocks(g["day"], g["ts"])
    say("blocks (days before 2026-02-05, four equal slices; pick on A1 A2 B1, score on B2):")
    for name, (lo, hi) in blk.items():
        if hi <= lo:
            say(f"  {name} empty")
            continue
        say(f"  {name} {utc(int(g['ts'][g['day'] == lo][0]))} → {utc(int(g['ts'][g['day'] == hi - 1][-1]))}  ({hi - lo} days)")
    P = len(g["pairs"])
    say(f"scoring with 2 workers · breakeven {BE_PCT}% at a {PAY:.0f}% payout")
    with mp.get_context("fork").Pool(2) as pool:
        got = list(pool.imap_unordered(_scan_worker, range(P)))
    got.sort(key=lambda r: r[0])
    names = got[0][1]
    for j, keys, *_rest in got:
        if keys != names:
            raise SystemExit(f"{g['pairs'][j]} produced a different signal list")
    n = np.stack([r[2] for r in got])
    w = np.stack([r[3] for r in got])
    t = np.stack([r[4] for r in got])
    del got
    pairs = list(g["pairs"])
    maj = np.array([i for i, p in enumerate(pairs) if p in MAJORS], dtype=int)
    groups = pairs + ["MAJORS", "ALL"]
    rules = _select(n, w, t, names, groups, maj, blk)
    say(f"\n{len(rules)} rules kept")
    for r in rules:
        say(f"  {r['id']}  rank {r['rank']:.4f}  z {r['z']:.2f}")
    near = sorted(getattr(_select, "near", []), key=lambda r: r["min_block_wr"], reverse=True)[:12]
    say("\nclosest rules with 250 tickets in each pick block (not a selected list):")
    for r in near:
        say(f"  {r['id']}  worst pick block {r['min_block_wr']}%  z {r['z']}  "
            f"unseen {r['b2_wr']}% on {r['b2_n']}")

    lo, hi = blk["B2"]
    # Stamp the pair index onto single-pair rules so the book sum can find them.
    for r in rules:
        if r["group"] not in ("ALL", "MAJORS"):
            r["gi_pair"] = pairs.index(r["group"])
    dec, wins, ties = _book_days(n, w, t, rules, maj, 0, n.shape[-1])
    b_dec, b_wins, b_ties = dec[lo:hi], wins[lo:hi], ties[lo:hi]
    st = _rate_from_days(b_dec, b_wins, lo)
    mid = (lo + hi) // 2
    h1 = _half_wr(dec[lo:mid], wins[lo:mid])
    h2 = _half_wr(dec[mid:hi], wins[mid:hi])
    wr = st.get("wr")
    if not st.get("n") or not wr:
        need = None
    else:
        need = (1.0 - wr / 100.0) / (wr / 100.0)
    passed = bool(
        st.get("n", 0) >= 1500
        and st.get("lo") is not None and st["lo"] > BE_PCT
        and h1 is not None and h1 > BE_PCT
        and h2 is not None and h2 > BE_PCT
    )
    say("\nunseen block B2")
    say(f"  tickets {st.get('n')}  ties {int(b_ties.sum())}  win rate {wr}  "
        f"day-clustered 95% {st.get('lo')}–{st.get('hi')}  days {st.get('days')}")
    say(f"  first half {None if h1 is None else round(h1, 2)}% on {int(dec[lo:mid].sum())} tickets")
    say(f"  second half {None if h2 is None else round(h2, 2)}% on {int(dec[mid:hi].sum())} tickets")
    say(f"  payout that win rate needs to break even, (1-wr)/wr = {None if need is None else round(need, 4)}")
    say(f"  pass {passed}")
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "payout_pct": PAY,
        "breakeven_pct": BE_PCT,
        "frozen_fit": {
            "data_start_utc": utc(frozen["data_start_ts"]),
            "discovery_end_utc": utc(frozen["discovery_end_ts"]),
            "freeze_utc": utc(frozen["freeze_ts"]),
            "note": "Weights were fit on the lab discovery window and applied unchanged. The rule list was not picked on B2.",
        },
        "blocks": {k: {"day_lo": a, "day_hi": b} for k, (a, b) in blk.items()},
        "coverage": cov,
        "rules": [{k: r[k] for k in ("id", "rank", "z", "signal", "inv", "filter", "expiry", "group")} for r in rules],
        "closest_not_selected": near,
        "unseen": {
            "tickets": st.get("n"),
            "ties": int(b_ties.sum()),
            "wr": wr,
            "lo": st.get("lo"),
            "hi": st.get("hi"),
            "days": st.get("days"),
            "half1_wr": None if h1 is None else round(h1, 4),
            "half1_n": int(dec[lo:mid].sum()),
            "half2_wr": None if h2 is None else round(h2, 4),
            "half2_n": int(dec[mid:hi].sum()),
            "breakeven_payout": None if need is None else round(need, 4),
            "pass": passed,
        },
        "seconds": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name}")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pick"
    if cmd == "coverage":
        coverage()
    elif cmd == "pick":
        pick()
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
