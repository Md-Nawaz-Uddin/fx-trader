# AI-Generated Code - 2026-12-09 - Grok 4.7
"""
Trial-and-error on the OTC feeds, sandbox only.

The rating to beat is the one the currency search used: 57.14%, with the
day-clustered lower end above the payout that name actually pays
(54.05% at 85%, 55.56% at 80%). Rules are tried on the first half of
3 Sep–2 Dec 2026. The second half is read only for a rule that cleared
the first half, plus the single best first-half rule so the closest
miss is on record. No live file is touched.

  nice -n 15 .venv/bin/python -u ft_sandbox_otc_search.py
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

import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_otc_search.json"
TARGET = 57.14
BE = {"85": 54.05, "80": 55.56}
PAY85 = ("EURUSD", "GBPUSD", "USDCHF", "USDCAD", "NZDUSD")
PAY80 = ("USDJPY", "AUDUSD")
SIGNALS = (
    "z60_snap2.0", "z60_snap3.0", "z120_snap2.0", "z120_snap3.0", "z240_snap2.0",
    "rsi2_ext10", "rsi5_ext10", "rsi5_ext20", "rsi7_ext10", "rsi14_ext20", "rsi14_ext30",
    "donch_break_20", "donch_break_60", "donch_break_240",
    "bb_out_2.0", "bb_out_2.5", "bb_out_3.0", "stoch_ext10",
    "mom_1", "mom_5", "mom_30", "mom_60",
    "ema_x_5_20", "ema_x_9_21", "macd_hist_x0", "streak_3",
)
FILTERS = ("all", "vol_hi", "vol_lo", "adx_hi", "adx_lo", "weekend", "weekday")
HOLDS = (1, 2, 5, 10, 15)
FADE = (
    ("z120_snap3.0", "all", False),
    ("z120_snap3.0", "vol_hi", False),
    ("z60_snap3.0", "vol_hi", False),
    ("z240_snap2.0", "vol_hi", False),
    ("rsi14_ext20", "vol_hi", False),
    ("rsi5_ext10", "vol_hi", False),
    ("rsi7_ext10", "adx_hi", False),
    ("bb_out_2.5", "vol_hi", False),
    ("stoch_ext10", "vol_hi", False),
    ("donch_break_240", "vol_hi", True),
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def _work(j: int):
    warnings.filterwarnings("ignore")
    ind = lab.pair_indicators(j)
    S = lab.pair_signals(j, ind)
    F = lab.pair_filters(ind)
    sig = {name: S[name].astype(np.int8) for name in SIGNALS if name in S}
    filt = {lab.FILTERS[i]: F[i] for i in range(len(lab.FILTERS))}
    return j, sig, filt


def shape(sig, filt, name, fname, invert):
    s = sig[name]
    if invert:
        s = -s
    if fname != "all":
        s = np.where(filt[fname], s, 0)
    return s.astype(np.int8)


def pooled(parts):
    parts = [p for p in parts if len(p[1])]
    if not parts:
        return {"n": 0, "wr": None, "lo": None, "hi": None, "days": 0, "wins": 0}
    return rv.rate(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))


def pack(st, n_days, be):
    n = st.get("n") or 0
    out = {k: st.get(k) for k in ("n", "wins", "wr", "lo", "hi", "days")}
    out["per_day"] = round(n / max(n_days, 1), 2)
    if n and st.get("wins") is not None:
        p = st["wins"] / n
        out["ev_per_1"] = round(p * (0.85 if be == BE["85"] else 0.80) - (1 - p), 4)
    out["clears"] = bool(n >= 100 and st.get("wr") and st["wr"] >= TARGET and st.get("lo") and st["lo"] > be)
    return out


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    g = lab.load_grid(60, None, 86400, "otc")
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({
        "D": int(g["day"].max()) + 1, "d1": 0, "d2": 0,
        "horizons": lab.HORIZONS_BY_SIZE[60],
        "xfeat": lab.cross_pair_features(g), "_lab": {},
    })
    pairs = list(g["pairs"])
    wanted = [pairs.index(f"{n}_OTC") for n in PAY85 + PAY80]
    say("signals for the 7 majors…")
    with mp.get_context("fork").Pool(2) as pool:
        got = [row for row in pool.imap_unordered(_work, wanted)]
    sigs = {j: (s, f) for j, s, f in got}
    days = np.unique(g["day"][g["present"].any(1)])
    mid = int(days[len(days) // 2])
    first = g["day"] < mid
    second = g["day"] > mid
    n1 = int(np.unique(g["day"][first & g["present"].any(1)]).size)
    n2 = int(np.unique(g["day"][second & g["present"].any(1)]).size)
    say(f"first half {n1} days · second half {n2} days")

    def one(j, s, hold, mask):
        idx, win = rv.tickets(g, np.where(mask, s, 0).astype(np.int8), j, hold)
        if len(idx) == 0:
            return np.array([], np.int32), np.array([], bool)
        return g["day"][idx], win

    def score_set(members, hold, mask):
        parts = []
        for j in members:
            parts.append(one(j, None, hold, mask) if False else (np.array([], np.int32), np.array([], bool)))
        return parts

    # Rank the 85% majors on the fade families, first half only.
    fade_rank = []
    for name in PAY85:
        j = pairs.index(f"{name}_OTC")
        sig, filt = sigs[j]
        parts = []
        for nm, fn, inv in FADE:
            s = shape(sig, filt, nm, fn, inv)
            parts.append(one(j, s, 10, first))
        st = pooled(parts)
        fade_rank.append((st.get("wr") or 0, name, st))
    fade_rank.sort(reverse=True)
    top3 = [name for _w, name, _st in fade_rank[:3]]
    say("top 3 of the 85% majors by the first half, fade families: " + ", ".join(
        f"{n} {st.get('wr')}%" for _w, n, st in fade_rank[:3]))

    groups = {
        "five85": ([pairs.index(f"{n}_OTC") for n in PAY85], BE["85"], 250),
        "top3": ([pairs.index(f"{n}_OTC") for n in top3], BE["85"], 150),
        "two80": ([pairs.index(f"{n}_OTC") for n in PAY80], BE["80"], 150),
    }
    for name in PAY85:
        groups[name] = ([pairs.index(f"{name}_OTC")], BE["85"], 100)

    tried = 0
    cleared = []
    best = None  # highest first-half win rate with enough tickets

    def consider(label, members, hold, be, n_need, builder):
        nonlocal tried, best
        tried += 1
        a = pooled([one(j, builder(j), hold, first) for j in members])
        pa = pack(a, n1, be)
        if pa["n"] >= n_need and (best is None or (pa["wr"] or 0) > (best["first"]["wr"] or 0)):
            best = {"id": label, "hold": hold, "be": be, "members": len(members), "builder": builder, "first": pa}
        if not pa["clears"] or pa["n"] < n_need:
            return
        b = pooled([one(j, builder(j), hold, second) for j in members])
        pb = pack(b, n2, be)
        row = {"id": label, "first": pa, "second": pb, "both": pa["clears"] and pb["clears"]}
        cleared.append(row)
        say(f"  FIRST {label}  {pa['wr']}% [{pa['lo']}–{pa['hi']}] /{pa['n']}  "
            f"→ second {pb.get('wr')}% [{pb.get('lo')}–{pb.get('hi')}] /{pb.get('n')}"
            f"{'  BOTH' if row['both'] else ''}")

    say("single rules")
    for gname, (members, be, n_need) in groups.items():
        for name in SIGNALS:
            for fname in FILTERS:
                for invert in (False, True):
                    for hold in HOLDS:
                        label = f"{gname}|{name}{'~inv' if invert else ''}|{fname}|{hold}m"
                        consider(
                            label, members, hold, be, n_need,
                            lambda j, name=name, fname=fname, invert=invert: shape(*sigs[j], name, fname, invert),
                        )

    say("agreement")
    for gname, (members, be, n_need) in groups.items():
        acc = {}
        follow = {}
        for j in members:
            sig, filt = sigs[j]
            acc[j] = sum(shape(sig, filt, nm, fn, inv).astype(np.int16) for nm, fn, inv in FADE)
            follow[j] = -acc[j]
        for kind, table in (("fade", acc), ("follow", follow)):
            for k in (2, 3, 4, 5):
                for hold in HOLDS:
                    def build(j, table=table, k=k):
                        a = table[j]
                        return np.where(a >= k, 1, np.where(a <= -k, -1, 0)).astype(np.int8)
                    consider(f"{gname}|{kind}-agree{k}|{hold}m", members, hold, be, n_need, build)

    both = [r for r in cleared if r["both"]]
    say(f"{tried} variants · {len(cleared)} cleared the first half · {len(both)} also cleared the second")
    closest = None
    if best is not None:
        key = best["id"].split("|")[0]
        members, be, _n = groups[key]
        b = pooled([one(j, best["builder"](j), best["hold"], second) for j in members])
        closest = {"id": best["id"], "first": best["first"], "second": pack(b, n2, be)}
        s = closest["second"]
        a = closest["first"]
        say(f"closest on the first half: {closest['id']}")
        say(f"  first {a['wr']}% [{a['lo']}–{a['hi']}] /{a['n']} {a['per_day']}/day")
        say(f"  second {s.get('wr')}% [{s.get('lo')}–{s.get('hi')}] /{s.get('n')} {s.get('per_day')}/day")

    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "target_wr": TARGET,
        "breakeven": {"85": BE["85"], "80": BE["80"]},
        "top3_85_by_first_half_fades": top3,
        "tried": tried,
        "cleared_first": len(cleared),
        "cleared_both": both,
        "closest_first_half": {k: v for k, v in (closest or {}).items()},
        "achieved": bool(both),
    }, indent=1), encoding="utf-8")
    say(f"ACHIEVED {TARGET}% ON BOTH HALVES: {bool(both)}")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
