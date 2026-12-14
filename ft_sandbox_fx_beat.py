# AI-Generated Code - 2026-12-08 - Grok 4.7
"""
Sandbox copy of the live currency book, then changes that try to beat it.

The live book is not read from the runner and is not edited. It is the nine
fade rules on EURGBP and EURUSD, taken only when 5 agree, at most 2 open
per pair and direction. A change is chosen on the days before 22 Jun 2026.
Only that one change is then read on the later days.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_beat.py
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

import ft_sandbox_fx_check as fx
import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_fx_beat.json"
PAIRS = ("EURGBP", "EURUSD")
PROD = list(fx.FAMILIES)  # the nine rules now live
EXTRAS = (
    ("z240_snap2.0", "vol_hi", 10),
    ("z120_snap2.0", "vol_hi", 10),
    ("z60_snap2.0", "vol_hi", 5),
    ("bb_out_2.5", "vol_hi", 10),
    ("stoch_ext10", "vol_hi", 10),
)
say = fx.say


def _work(j: int):
    warnings.filterwarnings("ignore")
    ind = lab.pair_indicators(j)
    S = lab.pair_signals(j, ind)
    Fm = lab.pair_filters(ind)
    names = sorted({n.removesuffix("~inv") for n, _f, _h in tuple(PROD) + EXTRAS})
    fam = {}
    for raw in names:
        if raw not in S:
            continue
        fam[raw] = S[raw].astype(np.int8)
    filters = {lab.FILTERS[i]: Fm[i] for i in range(len(lab.FILTERS))}
    return j, fam, filters


def book(g, j, signals, n_agree: int, max_stack: int, hour_ok: np.ndarray | None):
    """Same book as the live runner: agree on the bar, one ticket per rule, stack cap."""
    rules = signals
    up = np.zeros(len(g["ts"]), np.int16)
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
        if hour_ok is not None and not hour_ok[i]:
            continue
        if open_:
            open_ = [t for t in open_ if t[0] > i]
        for r, (s, hold) in enumerate(rules):
            sg = int(s[i])
            if sg == 0 or next_ok[r] > i or not labs[r][0][i]:
                continue
            if (up[i] if sg > 0 else dn[i]) < n_agree:
                continue
            next_ok[r] = i + hold
            if max_stack and sum(1 for _u, d in open_ if d == sg) >= max_stack:
                continue
            open_.append((i + hold, sg))
            mv = labs[r][1][i] * sg
            if mv != 0:
                days.append(int(day[i]))
                wins.append(mv > 0)
    return np.array(days, np.int32), np.array(wins, bool)


def prepare(fam, filters, spec):
    name, filt, hold = spec
    s = fam[name.removesuffix("~inv")]
    if name.endswith("~inv"):
        s = -s
    if filt != "all":
        s = np.where(filters[filt], s, 0).astype(np.int8)
    return s, hold


def run_set(g, by_pair, specs, n_agree, max_stack, hour_ok, day_lo, day_hi, n_days):
    parts = []
    for pair, (fam, filters) in by_pair.items():
        j = g["pairs"].index(pair)
        signals = [prepare(fam, filters, spec) for spec in specs]
        d, w = book(g, j, signals, n_agree, max_stack, hour_ok)
        m = (d >= day_lo) & (d < day_hi)
        parts.append((d[m], w[m]))
    st = fx.pooled(parts)
    st["per_day"] = round((st.get("n") or 0) / max(n_days, 1), 2)
    return st


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    g = lab.load_grid(60, None, 86400, "spot")
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({"D": int(g["day"].max()) + 1, "d1": 0, "d2": 0, "horizons": lab.HORIZONS_BY_SIZE[60],
              "xfeat": lab.cross_pair_features(g), "_lab": {}})
    pairs = list(g["pairs"])
    say("signals for the two live pairs…")
    wanted = {pairs.index(p) for p in PAIRS}
    with mp.get_context("fork").Pool(2) as pool:
        got = [row for row in pool.imap_unordered(_work, range(len(pairs))) if row[0] in wanted]
    by_pair = {}
    for j, fam, filters in got:
        by_pair[pairs[j]] = (fam, filters)
    ts, day = g["ts"], g["day"]
    d_sealed = int(day[min(np.searchsorted(ts, fx.SEALED_FROM["spot"]), len(ts) - 1)])
    open_day = g["present"].any(1)
    n_build = int(np.unique(day[open_day & (day < d_sealed)]).size)
    n_sealed = int(np.unique(day[open_day & (day >= d_sealed)]).size)
    hour = (ts % 86400) // 3600
    say(f"build days {n_build} · later days {n_sealed}")

    def score(specs, agree, stack, hours, lo, hi, n_days):
        return run_set(g, by_pair, specs, agree, stack, hours, lo, hi, n_days)

    prod_build = score(PROD, 5, 2, None, 0, d_sealed, n_build)
    prod_later = score(PROD, 5, 2, None, d_sealed, int(day.max()) + 1, n_sealed)
    say(f"PROD 5 agree, 2 stacked  build {prod_build['wr']}% [{prod_build['lo']}–{prod_build['hi']}] "
        f"/{prod_build['n']} {prod_build['per_day']}/day")
    say(f"PROD 5 agree, 2 stacked  later {prod_later['wr']}% [{prod_later['lo']}–{prod_later['hi']}] "
        f"/{prod_later['n']} {prod_later['per_day']}/day")

    # Changes are judged on the build days only.
    cands = [("prod", PROD, 5, 2, None)]
    for i in range(len(PROD)):
        cands.append((f"drop {PROD[i][0]}|{PROD[i][1]}|{PROD[i][2]}m", PROD[:i] + PROD[i + 1:], 5, 2, None))
    for extra in EXTRAS:
        cands.append((f"add {extra[0]}|{extra[1]}|{extra[2]}m", PROD + [extra], 5, 2, None))
        cands.append((f"add {extra[0]}|{extra[1]}|{extra[2]}m agree6", PROD + [extra], 6, 2, None))
    for agree in (4, 5):
        cands.append((f"agree{agree} no stack cap", PROD, agree, 0, None))
    # Session: the feed's busy hours, still decided on the build days.
    busy = (hour >= 8) & (hour <= 16)
    cands.append(("hours 08-16", PROD, 5, 2, busy))

    tried = []
    best = None
    for name, specs, agree, stack, hours in cands:
        st = score(specs, agree, stack, hours, 0, d_sealed, n_build)
        row = {"name": name, "agree": agree, "stack": stack, "build": st}
        tried.append(row)
        beat = (
            st.get("wr") and prod_build.get("wr") and st["wr"] > prod_build["wr"]
            and st["per_day"] >= 3 and st.get("lo") and st["lo"] > 55.56
        )
        if beat and (best is None or st["wr"] > best[1]["wr"]):
            best = ((name, specs, agree, stack, hours), st)
        mark = "BETTER ON BUILD" if beat else "              "
        say(f"  {mark} {name:<42} {st.get('wr')}% [{st.get('lo')}–{st.get('hi')}] /{st.get('n')} {st['per_day']}/day")

    result = {"prod_build": prod_build, "prod_later": prod_later, "beats_on_build": best is not None}
    if best is None:
        say("No sandbox change beat the live book on the build days. Later days were not used to pick one.")
        result["chosen"] = None
    else:
        (name, specs, agree, stack, hours), build_st = best
        later = score(specs, agree, stack, hours, d_sealed, int(day.max()) + 1, n_sealed)
        say(f"CHOSEN {name}")
        say(f"  build {build_st['wr']}% /{build_st['n']}   later {later.get('wr')}% [{later.get('lo')}–{later.get('hi')}] /{later.get('n')}")
        result["chosen"] = {"name": name, "agree": agree, "stack": stack, "build": build_st, "later": later,
                            "beats_prod_later": bool(later.get("wr") and later["wr"] > prod_later["wr"])}
        say(f"BEATS PROD ON THE LATER DAYS: {result['chosen']['beats_prod_later']}")
    OUT.write_text(json.dumps({"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                               "tried": tried, **result}, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
