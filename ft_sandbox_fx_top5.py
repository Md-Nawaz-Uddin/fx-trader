# AI-Generated Code - 2026-12-08 - Grok 4.7
"""
Rule search on the five currency pairs that fit the fade rules best.

The five are chosen on the first half of the days before 22 Jun 2026 only,
by the pooled crypto fade families (already measured in
ft_sandbox_fx_check_spot_pairs.json): EURGBP, EURNZD, EURCHF, GBPNZD, EURUSD.

Every rule below is then tried only on those five. It has to clear the crypto
bar on that first half (57.14%, low end of the day range above 55.56%) and
again on the second half, which did not choose the pairs or the rule.
The sealed days from 22 Jun 2026 are not read.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_top5.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import multiprocessing as mp
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / ("ft_sandbox_fx_top5.json" if len(sys.argv) <= 1 else "ft_sandbox_fx_" + "_".join(sys.argv[1:]).lower() + ".json")
SEALED = int(datetime(2026, 6, 22, tzinfo=timezone.utc).timestamp())
TOP5 = tuple(sys.argv[1:]) if len(sys.argv) > 1 else ("EURGBP", "EURNZD", "EURCHF", "GBPNZD", "EURUSD")
CRYPTO_WR = 57.14
BE = 55.56
SIGNALS = (
    "z60_snap2.0", "z60_snap3.0", "z120_snap2.0", "z120_snap3.0", "z240_snap2.0",
    "rsi5_ext10", "rsi7_ext10", "rsi14_ext20", "donch_break_240", "bb_out_2.5", "stoch_ext10",
)
AGREE = (
    ("z120_snap3.0", "all", False),
    ("z60_snap3.0", "vol_hi", False),
    ("rsi14_ext20", "vol_hi", False),
    ("rsi5_ext10", "vol_hi", False),
    ("rsi7_ext10", "adx_hi", False),
    ("donch_break_240", "vol_hi", True),
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def _work(j: int):
    warnings.filterwarnings("ignore")
    ind = lab.pair_indicators(j)
    S = lab.pair_signals(j, ind)
    F = lab.pair_filters(ind)
    out = {name: S[name].astype(np.int8) for name in SIGNALS}
    out["_vol"] = F[lab.FILTERS.index("vol_hi")]
    out["_adx"] = F[lab.FILTERS.index("adx_hi")]
    return j, out


def pooled(parts):
    parts = [p for p in parts if len(p[1])]
    if not parts:
        return {"n": 0, "wr": None, "lo": None, "hi": None, "days": 0}
    return rv.rate(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))


def ok_bar(st, n_min: int) -> bool:
    return bool(st.get("n", 0) >= n_min and st.get("wr") and st["wr"] >= CRYPTO_WR and st.get("lo") and st["lo"] > BE)


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    g = lab.load_grid(60, None, 86400, "spot")
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({
        "D": int(g["day"].max()) + 1, "d1": 0, "d2": 0,
        "horizons": lab.HORIZONS_BY_SIZE[60], "xfeat": lab.cross_pair_features(g), "_lab": {},
    })
    pairs, ts = list(g["pairs"]), g["ts"]
    say("signals…")
    with mp.get_context("fork").Pool(2) as pool:
        sigs = {j: s for j, s in pool.imap_unordered(_work, range(len(pairs)))}
    use = ts < SEALED
    days = np.unique(g["day"][use & g["present"].any(1)])
    mid = int(days[len(days) // 2])
    first, second = use & (g["day"] < mid), use & (g["day"] >= mid)
    n1 = int(np.unique(g["day"][first]).size)
    n2 = int(np.unique(g["day"][second]).size)
    top = [pairs.index(n) for n in TOP5]
    say(f"top 5 locked from the first half: {', '.join(TOP5)}")
    say(f"first half {n1} days · second half {n2} days · seal not read")

    def shaped(name, filt, j, invert=False):
        s = sigs[j][name]
        if invert:
            s = -s
        if filt == "vol_hi":
            s = np.where(sigs[j]["_vol"], s, 0)
        elif filt == "adx_hi":
            s = np.where(sigs[j]["_adx"], s, 0)
        return s.astype(np.int8)

    agree = []
    for j in top:
        acc = np.zeros(len(ts), np.int16)
        for name, filt, inv in AGREE:
            acc += shaped(name, filt, j, inv)
        agree.append((j, acc))

    def tickets(sig, j, hold, mask):
        return rv.tickets(g, np.where(mask, sig, 0).astype(np.int8), j, hold)

    rows = []

    def run(label, builder, hold):
        a = pooled([tickets(builder(j), j, hold, first) for j in top])
        b = pooled([tickets(builder(j), j, hold, second) for j in top])
        row = {
            "id": label,
            "first": {k: a.get(k) for k in ("n", "wr", "lo", "hi", "days")},
            "second": {k: b.get(k) for k in ("n", "wr", "lo", "hi", "days")},
            "first_per_day": round((a.get("n") or 0) / max(n1, 1), 2),
            "second_per_day": round((b.get("n") or 0) / max(n2, 1), 2),
            "cleared_first": ok_bar(a, 400),
            "cleared_second": ok_bar(b, 400),
        }
        rows.append(row)
        if row["cleared_first"]:
            say(f"  FIRST {label}  {a['wr']}% [{a['lo']}–{a['hi']}] /{a['n']} ({row['first_per_day']}/day)"
                f"  → second {b.get('wr')}% [{b.get('lo')}–{b.get('hi')}] /{b.get('n')} ({row['second_per_day']}/day)")
        return row

    say("single rules on the five")
    for name in SIGNALS:
        for filt in ("all", "vol_hi"):
            for hold in (5, 10, 15):
                run(f"{name}|{filt}|{hold}m", lambda j, name=name, filt=filt: shaped(name, filt, j), hold)
        if name == "donch_break_240":
            for hold in (5, 10, 15):
                run(f"{name}~inv|vol_hi|{hold}m", lambda j, name=name: shaped(name, "vol_hi", j, True), hold)

    say("agreement on the five")
    for k in (2, 3, 4):
        for hold in (5, 10, 15):
            def build(j, k=k):
                acc = dict(agree)[j]
                return np.where(acc >= k, 1, np.where(acc <= -k, -1, 0)).astype(np.int8)
            run(f"agree{k}|{hold}m", build, hold)

    confirmed = [r for r in rows if r["cleared_first"] and r["cleared_second"]]
    ranked = sorted(rows, key=lambda r: -(r["second"]["wr"] or 0))
    say(f"\n{len(rows)} variants on the five · {sum(r['cleared_first'] for r in rows)} cleared the first half · {len(confirmed)} also cleared the second")
    say("best second-half results on these five:")
    for r in ranked[:10]:
        b, a = r["second"], r["first"]
        say(f"  {r['id']:<36} second {b['wr']}% [{b['lo']}–{b['hi']}] /{b['n']} {r['second_per_day']}/day"
            f"   first {a['wr']}% /{a['n']}")
    say(f"BEATS CRYPTO 57.14% ON THE SECOND HALF: {bool(confirmed)}")
    if not confirmed:
        say("sealed days from 22 Jun 2026 were not read")
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "top5": list(TOP5),
        "chosen_on": "first half of days before 22 Jun 2026, pooled crypto fade families",
        "crypto_bar": {"wr": CRYPTO_WR, "lo_above": BE},
        "n_variants": len(rows),
        "confirmed": confirmed,
        "top_second": ranked[:15],
        "beats_crypto": bool(confirmed),
    }, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
