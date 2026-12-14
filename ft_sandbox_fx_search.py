# AI-Generated Code - 2026-12-08 - Grok 4.7
"""
Search for a currency rule that beats the same crypto rule, without opening
the sealed days.

Crypto's z120 snap-back, on every crypto bar, wins 57.14% and the low end of
its day-clustered range is 56.35% (ft_sandbox_fx_check_crypto.json). A
currency candidate is kept only when the first half of the days before
22 Jun 2026 clears 57% with that low end above 55.56%, and the second half,
which did not choose it, does the same. The sealed days are not read.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_search.py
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
OUT = ROOT / "ft_sandbox_fx_search.json"
SEALED = int(datetime(2026, 6, 22, tzinfo=timezone.utc).timestamp())
CRYPTO_WR, CRYPTO_LO = 57.14, 56.35  # measured, same family, all crypto bars
BE = 55.56
SIGNALS = (
    "z60_snap2.0", "z60_snap3.0", "z120_snap2.0", "z120_snap3.0", "z240_snap2.0",
    "rsi14_ext20", "rsi5_ext10", "rsi7_ext10", "donch_break_240",
)
FAMILIES = (
    ("z120_snap3.0", "all", False), ("z120_snap3.0", "vol_hi", False), ("z60_snap3.0", "vol_hi", False),
    ("rsi14_ext20", "vol_hi", False), ("rsi5_ext10", "vol_hi", False), ("rsi7_ext10", "adx_hi", False),
    ("donch_break_240", "vol_hi", True),
)
HOLDS = (5, 10)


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


def score_one(g, sig, j, hold, mask):
    d, w = rv.tickets(g, np.where(mask, sig, 0).astype(np.int8), j, hold)
    return d, w


def pooled(parts):
    parts = [p for p in parts if len(p[1])]
    if not parts:
        return {"n": 0, "wr": None, "lo": None, "hi": None}
    return rv.rate(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))


def clears(st) -> bool:
    return bool(st.get("n", 0) >= 800 and st.get("wr") and st["wr"] >= CRYPTO_WR and st.get("lo") and st["lo"] > BE)


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    g = lab.load_grid(60, None, 86400, "spot")
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({"D": int(g["day"].max()) + 1, "d1": 0, "d2": 0, "horizons": lab.HORIZONS_BY_SIZE[60],
              "xfeat": lab.cross_pair_features(g), "_lab": {}})
    pairs, ts = list(g["pairs"]), g["ts"]
    P = len(pairs)
    say(f"scoring {P} pairs, days before 22 Jun 2026 only")
    with mp.get_context("fork").Pool(2) as pool:
        got = list(pool.imap_unordered(_work, range(P)))
    sigs = {j: s for j, s in got}
    use = ts < SEALED
    days = np.unique(g["day"][use & g["present"].any(1)])
    mid = int(days[len(days) // 2])
    first = use & (g["day"] < mid)
    second = use & (g["day"] >= mid)
    say(f"first half ends day-index {mid} · {len(days)} trading days before the seal")

    def apply(name, filt, j, invert=False):
        s = sigs[j][name]
        if invert:
            s = -s
        if filt == "vol_hi":
            s = np.where(sigs[j]["_vol"], s, 0)
        elif filt == "adx_hi":
            s = np.where(sigs[j]["_adx"], s, 0)
        return s.astype(np.int8)

    # Agreement of the seven family signals, per pair.
    agree = []
    for j in range(P):
        acc = np.zeros(len(ts), np.int16)
        for name, filt, invert in FAMILIES:
            acc += apply(name, filt, j, invert)
        agree.append(acc)

    rows = []

    def consider(label, parts_first, parts_second):
        a, b = pooled(parts_first), pooled(parts_second)
        row = {"id": label, "first": a, "second": b, "kept": clears(a)}
        rows.append(row)
        if clears(a):
            say(f"  KEEP {label}  first {a['wr']}% [{a['lo']}–{a['hi']}] /{a['n']}  "
                f"second {b.get('wr')}% [{b.get('lo')}–{b.get('hi')}] /{b.get('n')}")
        return row

    # 1. Each snap, all pairs, both filters, both expiries. Screen is the first half.
    say("single signals, all 28 pairs")
    for name in ("z60_snap2.0", "z60_snap3.0", "z120_snap2.0", "z120_snap3.0", "z240_snap2.0"):
        for filt in ("all", "vol_hi"):
            for hold in HOLDS:
                fparts, sparts = [], []
                for j in range(P):
                    s = apply(name, filt, j)
                    fparts.append(score_one(g, s, j, hold, first))
                    sparts.append(score_one(g, s, j, hold, second))
                consider(f"{name}|{filt}|{hold}m|ALL", fparts, sparts)

    # 2. Agreement: 2 or 3 families pointing the same way.
    say("agreement")
    for k in (2, 3):
        for hold in HOLDS:
            fparts, sparts = [], []
            for j in range(P):
                s = np.where(agree[j] >= k, 1, np.where(agree[j] <= -k, -1, 0)).astype(np.int8)
                fparts.append(score_one(g, s, j, hold, first))
                sparts.append(score_one(g, s, j, hold, second))
            consider(f"agree{k}|{hold}m|ALL", fparts, sparts)

    # 3. Pairs chosen on the first half only: z120_snap3.0|all|10m above 56% with 400 tickets.
    say("pairs chosen on the first half, read on the second")
    chosen = []
    base_name, base_filt, base_hold = "z120_snap3.0", "all", 10
    for j, name in enumerate(pairs):
        d, w = score_one(g, apply(base_name, base_filt, j), j, base_hold, first)
        st = rv.rate(d, w) if len(w) else {"n": 0, "wr": None}
        if st.get("n", 0) >= 400 and st.get("wr") and st["wr"] >= 56:
            chosen.append(j)
            say(f"   {name} first {st['wr']}% /{st['n']}")
    if chosen:
        for hold in HOLDS:
            for k in (1, 2, 3):
                fparts, sparts = [], []
                for j in chosen:
                    s = agree[j] if k > 1 else apply(base_name, base_filt, j)
                    if k > 1:
                        s = np.where(agree[j] >= k, 1, np.where(agree[j] <= -k, -1, 0)).astype(np.int8)
                    fparts.append(score_one(g, s, j, hold, first))
                    sparts.append(score_one(g, s, j, hold, second))
                consider(f"{'snap' if k == 1 else 'agree'+str(k)}|{hold}m|" + "+".join(pairs[j] for j in chosen), fparts, sparts)

    kept = [r for r in rows if r["kept"]]
    confirmed = [r for r in kept if clears(r["second"]) and r["second"].get("n", 0) >= 500]
    # Best second-half result among everything, for the report, even if the first half did not clear.
    ranked = sorted((r for r in rows if r["second"].get("n")), key=lambda r: -(r["second"]["wr"] or 0))
    say(f"\nsearched {len(rows)} variants · {len(kept)} cleared the first half · {len(confirmed)} also cleared the second")
    say("highest second-half win rates (these did not have to pass the first half):")
    for r in ranked[:8]:
        b = r["second"]
        say(f"  {r['id']:<42} second {b['wr']}% [{b['lo']}–{b['hi']}] /{b['n']}  first {r['first'].get('wr')}%")
    beat = bool(confirmed)
    say(f"BEATS CRYPTO'S 57.14% [56.35–57.94] ON UNSEEN BUILD DAYS: {beat}")
    if not beat:
        say("sealed days from 22 Jun 2026 were not read")
    # Compact json: drop nothing important, but rate dicts are small.
    def slim(st):
        return {k: st.get(k) for k in ("n", "wr", "lo", "hi", "days")}
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "crypto_benchmark": {"wr": CRYPTO_WR, "lo": CRYPTO_LO, "source": "z120_snap3.0|all|10m on all crypto bars"},
        "sealed": "2026-06-22 onward, not read",
        "n_variants": len(rows),
        "n_cleared_first": len(kept),
        "n_confirmed": len(confirmed),
        "beats_crypto": beat,
        "chosen_pairs_first_half": [pairs[j] for j in chosen],
        "top_second": [{"id": r["id"], "first": slim(r["first"]), "second": slim(r["second"])} for r in ranked[:12]],
        "confirmed": [{"id": r["id"], "first": slim(r["first"]), "second": slim(r["second"])} for r in confirmed],
    }, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
