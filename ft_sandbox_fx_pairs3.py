# AI-Generated Code - 2026-12-08 - Claude Fable 5.2
"""
Which currency pairs are really the best, and can rules made for them beat crypto?

1. Every pair in three separate periods (first half, second half, sealed days), the nine
   fade families pooled. "Top 3" is then picked on each period in turn and read on the
   other two, which is what picking the top 3 delivers on days that did not pick them.
2. Book limits exactly as the live runner applies them (rules agreeing, tickets stacked)
   on two sets: the three best of the first year (EURGBP, EURNZD, EURCHF) and the two
   that held up (EURGBP, EURUSD). The setting is chosen on the days before 22 Jun 2026
   only, then read on the sealed days.
3. A model fitted for each pair on its own earlier years and scored only on later days.

Read-only for the live trader: no orders, no token. Writes ft_sandbox_fx_pairs3.json.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_pairs3.py
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_fx_check as fx
import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_fx_pairs3.json"
BE = fx.BE
SETS = {"first-year top 3": ("EURGBP", "EURNZD", "EURCHF"), "held in every period": ("EURGBP", "EURUSD")}
SHORT = tuple(dict.fromkeys(p for s in SETS.values() for p in s))
QS = (0.95, 0.98, 0.99, 0.995)
SLICES = ("top 5%", "top 2%", "top 1%", "top 0.5%")
MIN_PER_DAY = 3.0  # a book setting must give at least this many tickets a day on the build days
say = fx.say


def _work(j: int):
    warnings.filterwarnings("ignore")
    ind = lab.pair_indicators(j)
    S = lab.pair_signals(j, ind)
    Fm = lab.pair_filters(ind)
    fam = {}
    for name, filt, _h in fx.FAMILIES:
        key = f"{name}|{filt}"
        if key not in fam:
            s = np.where(Fm[lab.FILTERS.index(filt)], S[name.removesuffix("~inv")], 0).astype(np.int8)
            fam[key] = -s if name.endswith("~inv") else s
    del S, Fm, ind
    X = lab._feature_worker(j)[2] if lab._G["pairs"][j] in SHORT else None
    return j, fam, X


def book(g: dict, j: int, fam: dict, n_agree: int, max_stack: int):
    """
    The live runner's book on one pair: a rule is taken only when `n_agree` rules of the list
    fire on that pair in that direction on the same bar; with `max_stack` tickets already open
    in that direction the rule is locked for its expiry instead. One ticket per rule at a time.
    """
    rules = [(fam[f"{n}|{f}"], h) for n, f, h in fx.FAMILIES]
    up = np.zeros(len(g["ts"]), np.int8)
    dn = np.zeros_like(up)
    for s, _h in rules:
        up += s == 1
        dn += s == -1
    labs = [rv.labels(g, j, h) for _s, h in rules]
    day = g["day"]
    next_ok = [0] * len(rules)
    open_: list = []
    days, wins = [], []
    for i in np.flatnonzero((up >= n_agree) | (dn >= n_agree)).tolist():
        if open_:
            open_ = [t for t in open_ if t[0] > i]
        for r, (s, hold) in enumerate(rules):
            sg = int(s[i])
            if sg == 0 or next_ok[r] > i or not labs[r][0][i]:
                continue
            if (up[i] if sg > 0 else dn[i]) < n_agree:
                continue  # short of agreement: not a ticket, the rule may look again
            next_ok[r] = i + hold
            if max_stack and sum(1 for _u, d in open_ if d == sg) >= max_stack:
                continue  # enough open that way: the rule is locked for its expiry
            open_.append((i + hold, sg))
            mv = labs[r][1][i] * sg
            if mv != 0:
                days.append(int(day[i]))
                wins.append(mv > 0)
    return np.array(days, np.int32), np.array(wins, bool)


def pair_model(g: dict, j: int, X: np.ndarray, hold: int, blocks: list, everything: np.ndarray) -> dict:
    """Logistic model on this pair's own rows before each block, scored on the block. Cut-offs from the training rows."""
    ok, diff = rv.labels(g, j, hold)
    y = np.sign(diff)
    rowday = g["day"]
    res = {s: {} for s in SLICES}
    for name, d_lo, d_hi in blocks:
        tr = ok & (y != 0) & (rowday < d_lo)
        w = lab._fit_logit(X[tr], (y[tr] > 0).astype(np.float64))
        wf, b = w[:-1].astype(np.float32), np.float32(w[-1])
        sc_tr = X[tr] @ wf + b
        med = np.float32(np.median(sc_tr))
        cuts = np.quantile(np.abs(sc_tr - med), QS)
        te = (rowday >= d_lo) & (rowday < d_hi)
        sc = X @ wf + b - med
        for label, cutv in zip(SLICES, cuts):
            res[label][name] = fx.take(g, np.where((np.abs(sc) >= cutv) & te, np.sign(sc), 0), j, hold, everything)
    return res


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    g = lab.load_grid(60, None, 86400, "spot")
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({"D": int(g["day"].max()) + 1, "d1": 0, "d2": 0, "horizons": lab.HORIZONS_BY_SIZE[60]})
    g["xfeat"] = lab.cross_pair_features(g)
    g["ml_h"] = [0, 3, 4, 6]
    g["_lab"] = {}
    pairs, ts, day = list(g["pairs"]), g["ts"], g["day"]
    P, T = len(pairs), len(ts)
    everything = np.ones(T, bool)
    open_day = g["present"].any(axis=1)
    days = np.unique(day[open_day])
    d_sealed = int(day[np.searchsorted(ts, fx.SEALED_FROM["spot"])])
    pre = days[days < d_sealed]
    mid, mid2 = int(pre[len(pre) // 2]), int(pre[(3 * len(pre)) // 4])
    n_days = [int((pre < mid).sum()), int((pre >= mid).sum()), int((days >= d_sealed).sum())]
    names = ("first half", "second half", "sealed days")
    say(f"28 pairs · trading days: {n_days[0]} first half, {n_days[1]} second half, {n_days[2]} sealed")

    fams, feats = {}, {}
    with mp.get_context("fork").Pool(2) as pool:
        for j, fam, X in pool.imap_unordered(_work, range(P)):
            fams[j] = fam
            if X is not None:
                feats[j] = X
    say(f"signals ready ({time.time() - t0:.0f}s)")
    report: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "breakeven_pct": round(BE, 2), "trading_days": dict(zip(names, n_days))}

    def period(d: np.ndarray) -> np.ndarray:
        return np.where(d < mid, 0, np.where(d < d_sealed, 1, 2))

    # 1 ── every pair in three periods
    per = {}
    for j in range(P):
        d, w = [], []
        for name, filt, hold in fx.FAMILIES:
            dd, ww = fx.take(g, fams[j][f"{name}|{filt}"], j, hold, everything)
            d.append(dd)
            w.append(ww)
        g["_lab"].clear()
        per[j] = (np.concatenate(d), np.concatenate(w))
    cut = lambda j, k: (per[j][0][period(per[j][0]) == k], per[j][1][period(per[j][0]) == k])
    rows = []
    for j in range(P):
        st = [rv.rate(*cut(j, k)) for k in range(3)]
        rows.append({"asset": pairs[j], "periods": st, "worst": min(s["wr"] for s in st),
                     "above_breakeven_in": sum(s["wr"] >= BE for s in st)})
    rows.sort(key=lambda r: -r["worst"])
    say("\n1. Nine fade families pooled, each pair in three separate periods (sorted by its worst period)")
    say(f"   {'pair':<8}{'first half':>16}{'second half':>16}{'sealed days':>16}   worst   periods above 55.56%")
    for r in rows:
        a, b, c = r["periods"]
        say(f"   {r['asset']:<8}{a['wr']:>8.1f}% /{a['n']:<5}{b['wr']:>8.1f}% /{b['n']:<5}{c['wr']:>8.1f}% /{c['n']:<5}"
            f"  {r['worst']:>5.1f}   {r['above_breakeven_in']}")
    report["pairs_three_periods"] = rows
    picks = []
    say("\n   Picking the top 3 on one period and reading them on the other two:")
    for k in range(3):
        order = sorted(range(P), key=lambda j: -rv.rate(*cut(j, k))["wr"])[:3]
        rec = {"picked_on": names[k], "top3": [pairs[j] for j in order], "on_pick_period": fx.pooled([cut(j, k) for j in order])}
        txt = f"   picked on {names[k]:<11}: {', '.join(rec['top3']):<24} there {rec['on_pick_period']['wr']:.1f}%"
        for m in range(3):
            if m != k:
                rec[names[m]] = fx.pooled([cut(j, m) for j in order])
                txt += f"   {names[m]} {rec[names[m]]['wr']:.1f}% /{rec[names[m]]['n']}"
        picks.append(rec)
        say(txt)
    report["top3_picks"] = picks

    # 2 ── book limits, chosen on the build days, read on the sealed days
    say(f"\n2. Book limits as the live runner applies them. Chosen on the build days ({n_days[0] + n_days[1]} days): "
        f"best win rate with at least {MIN_PER_DAY:g} tickets a day.")
    books = {}
    for label, members in SETS.items():
        idx = [pairs.index(p) for p in members]
        grid = []
        for n_agree in (1, 2, 3, 4, 5):
            for max_stack in (0, 2):
                parts = []
                for j in idx:
                    parts.append(book(g, j, fams[j], n_agree, max_stack))
                    g["_lab"].clear()
                d, w = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
                build, sealed = rv.rate(d[d < d_sealed], w[d < d_sealed]), rv.rate(d[d >= d_sealed], w[d >= d_sealed])
                grid.append({"agree": n_agree, "stack": max_stack, "build": build, "sealed": sealed,
                             "build_per_day": round(build["n"] / (n_days[0] + n_days[1]), 1),
                             "sealed_per_day": round(sealed["n"] / n_days[2], 1) if sealed.get("n") else 0.0})
        ok = [c for c in grid if c["build_per_day"] >= MIN_PER_DAY]
        chosen = max(ok, key=lambda c: c["build"]["wr"]) if ok else None
        books[label] = {"pairs": members, "grid": grid, "chosen": chosen}
        say(f"   {label} ({', '.join(members)})")
        for c in grid:
            mark = "  <- chosen on build" if c is chosen else ""
            say(f"      agree {c['agree']} stack {c['stack']}: build {rv.fmt(c['build'])} {c['build_per_day']}/day"
                f"   sealed {rv.fmt(c['sealed'])} {c['sealed_per_day']}/day{mark}")
    report["books"] = books

    # 3 ── a model per pair, trained on its own earlier years
    blocks = [("second half a", mid, mid2), ("second half b", mid2, d_sealed), ("sealed days", d_sealed, int(days[-1]) + 1)]
    say("\n3. Model fitted on each pair's own earlier days, scored on later days only")
    models: dict = {}
    raw = {}
    for j, X in feats.items():
        for hold in (5, 10):
            raw[(j, hold)] = pair_model(g, j, X, hold, blocks, everything)
            g["_lab"].clear()
    del feats

    def gather(members: tuple, hold: int, label: str, which: tuple):
        return fx.pooled([raw[(pairs.index(p), hold)][label][b] for p in members for b in which])

    oos_days = n_days[1] + n_days[2]
    for label, members in list(SETS.items()) + [(p, (p,)) for p in SHORT]:
        models[label] = []
        for hold in (5, 10):
            for sl in SLICES:
                second = gather(members, hold, sl, ("second half a", "second half b"))
                sealed = gather(members, hold, sl, ("sealed days",))
                both = gather(members, hold, sl, ("second half a", "second half b", "sealed days"))
                models[label].append({"expiry_m": hold, "slice": sl, "second_half": second, "sealed": sealed, "later_days": both,
                                      "per_day": round(both["n"] / oos_days, 1) if both.get("n") else 0.0})
                if label in SETS or sl == "top 1%":
                    say(f"   {label:<22}{hold:>3}m {sl:<9} second half {rv.fmt(second)}   sealed {rv.fmt(sealed)}"
                        f"   all later days {rv.fmt(both)} {models[label][-1]['per_day']}/day")
    report["pair_models"] = models

    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    say(f"\nwrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
