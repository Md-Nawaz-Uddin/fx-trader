# AI-Generated Code - 2026-12-09 - Grok 4.7
"""
Sandbox only. Does not read or write the live rule files or the runner.

Two pre-set changes to the live currency book, judged on days before
22 Jun 2026. The later days are read once, for the single change that
wins that build-day comparison.

  one_per_bar   when 5 rules agree, place one ticket (the longest expiry
                among the rules that agree) and lock the others for their
                own expiry
  stack1        the live book, but at most one ticket open per pair and
                direction

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_onetime.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_fx_beat as beat
import ft_sandbox_fx_check as fx
import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_fx_onetime.json"
PAIRS = beat.PAIRS
PROD = beat.PROD


def book(g, j, signals, n_agree: int, max_stack: int, one_per_bar: bool):
    """Live book, with an optional single ticket when several rules agree."""
    up = np.zeros(len(g["ts"]), np.int16)
    dn = np.zeros_like(up)
    for s, _h in signals:
        up += s == 1
        dn += s == -1
    labs = [rv.labels(g, j, h) for _s, h in signals]
    day = g["day"]
    next_ok = [0] * len(signals)
    open_: list = []
    days, wins = [], []
    for i in np.flatnonzero((up >= n_agree) | (dn >= n_agree)).tolist():
        if open_:
            open_ = [t for t in open_ if t[0] > i]
        eligible = []
        for r, (s, hold) in enumerate(signals):
            sg = int(s[i])
            if sg == 0 or next_ok[r] > i or not labs[r][0][i]:
                continue
            if (up[i] if sg > 0 else dn[i]) < n_agree:
                continue
            eligible.append((r, sg, hold))
        for r, _sg, hold in eligible:
            next_ok[r] = i + hold
        by_dir: dict[int, list] = {1: [], -1: []}
        for item in eligible:
            by_dir[item[1]].append(item)
        for sg, group in by_dir.items():
            if not group:
                continue
            if one_per_bar:
                group = [max(group, key=lambda e: (e[2], -e[0]))]
            for _r, sg, hold in group:
                if max_stack and sum(1 for _u, d in open_ if d == sg) >= max_stack:
                    continue
                open_.append((i + hold, sg))
                mv = labs[_r][1][i] * sg
                if mv != 0:
                    days.append(int(day[i]))
                    wins.append(mv > 0)
    return np.array(days, np.int32), np.array(wins, bool)


def run_set(g, by_pair, n_agree, max_stack, one_per_bar, day_lo, day_hi, n_days):
    parts = []
    for pair, (fam, filters) in by_pair.items():
        j = g["pairs"].index(pair)
        signals = [beat.prepare(fam, filters, spec) for spec in PROD]
        d, w = book(g, j, signals, n_agree, max_stack, one_per_bar)
        m = (d >= day_lo) & (d < day_hi)
        parts.append((d[m], w[m]))
    st = fx.pooled(parts)
    st["per_day"] = round((st.get("n") or 0) / max(n_days, 1), 2)
    if st.get("ev_per_1") is not None and st.get("n"):
        st["ev_day"] = round(st["ev_per_1"] * st["per_day"], 4)
    return st


def _work(j: int):
    return beat._work(j)


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    g = lab.load_grid(60, None, 86400, "spot")
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({
        "D": int(g["day"].max()) + 1, "d1": 0, "d2": 0,
        "horizons": lab.HORIZONS_BY_SIZE[60],
        "xfeat": lab.cross_pair_features(g), "_lab": {},
    })
    pairs = list(g["pairs"])
    wanted = {pairs.index(p) for p in PAIRS}
    fx.say("signals for the two live pairs…")
    with mp.get_context("fork").Pool(2) as pool:
        got = [row for row in pool.imap_unordered(_work, range(len(pairs))) if row[0] in wanted]
    by_pair = {pairs[j]: (fam, filters) for j, fam, filters in got}
    ts, day = g["ts"], g["day"]
    d_sealed = int(day[min(np.searchsorted(ts, fx.SEALED_FROM["spot"]), len(ts) - 1)])
    open_day = g["present"].any(1)
    n_build = int(np.unique(day[open_day & (day < d_sealed)]).size)
    n_later = int(np.unique(day[open_day & (day >= d_sealed)]).size)
    fx.say(f"build days {n_build} · later days {n_later}")

    def score(stack, one, lo, hi, n_days):
        return run_set(g, by_pair, 5, stack, one, lo, hi, n_days)

    prod = score(2, False, 0, d_sealed, n_build)
    fx.say(f"PROD stack2 build {prod.get('wr')}% [{prod.get('lo')}–{prod.get('hi')}] "
           f"/{prod.get('n')} {prod.get('per_day')}/day  ${prod.get('ev_day')}/day")
    cands = [
        ("one ticket per agreement", 2, True),
        ("stack 1", 1, False),
    ]
    best = None
    rows = []
    for name, stack, one in cands:
        st = score(stack, one, 0, d_sealed, n_build)
        rows.append({"name": name, "stack": stack, "one_per_bar": one, "build": st})
        ok = st.get("wr") and st["wr"] > prod["wr"] and st.get("lo") and st["lo"] > 55.56 and st["per_day"] >= 2
        fx.say(f"  {'BETTER ON BUILD' if ok else '              '} {name:<28} "
               f"{st.get('wr')}% [{st.get('lo')}–{st.get('hi')}] /{st.get('n')} "
               f"{st.get('per_day')}/day  ${st.get('ev_day')}/day")
        if ok and (best is None or st["wr"] > best[1]["wr"]):
            best = ((name, stack, one), st)
    result = {"prod_build": prod, "tried": rows, "beats_on_build": best is not None}
    if best is None:
        fx.say("Neither change beat the live book on the build days. Later days were not read.")
        result["chosen"] = None
    else:
        (name, stack, one), build_st = best
        later = score(stack, one, d_sealed, int(day.max()) + 1, n_later)
        prod_later = score(2, False, d_sealed, int(day.max()) + 1, n_later)
        fx.say(f"CHOSEN {name}")
        fx.say(f"  later {later.get('wr')}% [{later.get('lo')}–{later.get('hi')}] "
               f"/{later.get('n')} {later.get('per_day')}/day  ${later.get('ev_day')}/day")
        fx.say(f"  prod  {prod_later.get('wr')}% /{prod_later.get('n')} {prod_later.get('per_day')}/day")
        result["prod_later"] = prod_later
        result["chosen"] = {
            "name": name, "build": build_st, "later": later,
            "beats_prod_later": bool(later.get("wr") and later["wr"] > prod_later.get("wr")),
        }
        fx.say(f"BEATS PROD ON THE LATER DAYS: {result['chosen']['beats_prod_later']}")
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        **result,
    }, indent=1), encoding="utf-8")
    fx.say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
