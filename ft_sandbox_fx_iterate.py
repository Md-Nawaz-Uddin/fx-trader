# AI-Generated Code - 2026-12-09 - Grok 4.7
"""
Wide rule search on the long real-currency history. Sandbox only.

Target, fixed before the run: 57.14% on both halves of the days before
22 Jun 2026, with the day-clustered lower end above 55.56%, and enough
tickets (400 on the two pairs, 200 on one pair, 600 on the seven majors).
The second half is read only after a rule clears the first half. The days
from 22 Jun 2026 on are not read. No live file is changed.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_iterate.py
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
OUT = ROOT / "ft_sandbox_fx_iterate.json"
SEALED = int(datetime(2026, 6, 22, tzinfo=timezone.utc).timestamp())
TARGET = 57.14
BE = 55.56
MAJORS = ("EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD")
PAIR2 = ("EURUSD", "EURGBP")
SIGNALS = (
    "z60_snap2.0", "z60_snap3.0", "z120_snap2.0", "z120_snap3.0", "z240_snap2.0",
    "rsi2_ext10", "rsi5_ext10", "rsi5_ext20", "rsi7_ext10", "rsi14_ext20", "rsi14_ext30",
    "donch_break_20", "donch_break_60", "donch_break_240",
    "bb_out_2.0", "bb_out_2.5", "bb_out_3.0", "stoch_ext10",
    "mom_1", "mom_5", "mom_30", "mom_60",
    "ema_x_5_20", "ema_x_9_21", "macd_hist_x0", "streak_3",
)
FILTERS = ("all", "vol_hi", "vol_lo", "adx_hi", "adx_lo")
HOLDS = (1, 5, 10, 15)
HOURS = (None, (8, 12), (12, 17))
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


def shape(sig, filt, name, fname, invert, hour_ok):
    s = sig[name]
    if invert:
        s = -s
    if fname != "all":
        s = np.where(filt[fname], s, 0)
    if hour_ok is not None:
        s = np.where(hour_ok, s, 0)
    return s.astype(np.int8)


def pooled(parts):
    parts = [p for p in parts if len(p[1])]
    if not parts:
        return {"n": 0, "wr": None, "lo": None, "hi": None, "days": 0, "wins": 0}
    return rv.rate(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))


def pack(st, n_days, n_need):
    n = st.get("n") or 0
    out = {k: st.get(k) for k in ("n", "wins", "wr", "lo", "hi", "days")}
    out["per_day"] = round(n / max(n_days, 1), 2)
    if n and st.get("wins") is not None:
        p = st["wins"] / n
        out["ev_per_1"] = round(p * 0.80 - (1 - p), 4)
    out["clears"] = bool(
        n >= n_need and st.get("wr") and st["wr"] >= TARGET and st.get("lo") and st["lo"] > BE
    )
    return out


def tickets(g, s, j, hold, use):
    idx, win = rv.tickets(g, np.where(use, s, 0).astype(np.int8), j, hold)
    if len(idx) == 0:
        return np.array([], np.int32), np.array([], bool)
    return g["day"][idx], win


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
    names = list(dict.fromkeys(PAIR2 + MAJORS))
    wanted = [pairs.index(n) for n in names]
    say(f"signals for {', '.join(names)}…")
    with mp.get_context("fork").Pool(2) as pool:
        sigs = {j: (s, f) for j, s, f in pool.imap_unordered(_work, wanted)}
    ts = g["ts"]
    use = ts < SEALED
    days = np.unique(g["day"][use & g["present"].any(1)])
    mid = int(days[len(days) // 2])
    n1 = int((days < mid).sum())
    n2 = int((days > mid).sum())
    say(f"days before 22 Jun 2026: {len(days)} · first {n1} · second {n2} · seal not read")
    hour = (ts % 86400) // 3600
    hour_ok = {None: None}
    for band in HOURS:
        if band is None:
            continue
        lo, hi = band
        hour_ok[band] = (hour >= lo) & (hour < hi)

    groups = {
        "EURUSD+EURGBP": ([pairs.index(n) for n in PAIR2], 400),
        "majors": ([pairs.index(n) for n in MAJORS], 600),
    }
    for n in PAIR2:
        groups[n] = ([pairs.index(n)], 200)

    tried = 0
    cleared = []
    best = None

    def take(members, builder, hold, mask):
        return pooled([tickets(g, builder(j), j, hold, use & mask) for j in members])

    def consider(label, members, hold, n_need, builder):
        nonlocal tried, best
        tried += 1
        first = pack(take(members, builder, hold, g["day"] < mid), n1, n_need)
        if first["n"] >= n_need and (best is None or (first["wr"] or 0) > (best["first"]["wr"] or 0)):
            best = {"id": label, "first": first, "hold": hold, "members": members, "builder": builder, "n_need": n_need}
        if not first["clears"]:
            return
        second = pack(take(members, builder, hold, g["day"] > mid), n2, n_need)
        row = {"id": label, "first": first, "second": second, "both": bool(second["clears"])}
        cleared.append(row)
        mark = "  BOTH" if row["both"] else ""
        say(f"  FIRST {label}  {first['wr']}% [{first['lo']}–{first['hi']}] /{first['n']}  "
            f"→ second {second.get('wr')}% [{second.get('lo')}–{second.get('hi')}] /{second.get('n')}{mark}")

    say("single rules")
    for gname, (members, n_need) in groups.items():
        for name in SIGNALS:
            if name not in sigs[members[0]][0]:
                continue
            for fname in FILTERS:
                for invert in (False, True):
                    hours = HOURS if gname == "EURUSD+EURGBP" and fname in ("all", "vol_hi") and not invert else (None,)
                    for band in hours:
                        for hold in HOLDS if band is None else (5, 10):
                            tag = f"{gname}|{name}{'~inv' if invert else ''}|{fname}|{hold}m"
                            if band is not None:
                                tag += f"|h{band[0]}-{band[1]}"
                            consider(
                                tag, members, hold, n_need,
                                lambda j, name=name, fname=fname, invert=invert, band=band: shape(
                                    *sigs[j], name, fname, invert, hour_ok[band]
                                ),
                            )

    say("agreement")
    for gname, (members, n_need) in groups.items():
        acc = {}
        for j in members:
            sig, filt = sigs[j]
            acc[j] = sum(shape(sig, filt, nm, fn, inv, None).astype(np.int16) for nm, fn, inv in FADE)
        for kind, sign in (("fade", 1), ("follow", -1)):
            for k in (2, 3, 4, 5):
                for hold in (5, 10, 15):
                    def build(j, acc=acc, k=k, sign=sign):
                        a = acc[j] * sign
                        return np.where(a >= k, 1, np.where(a <= -k, -1, 0)).astype(np.int8)
                    consider(f"{gname}|{kind}-agree{k}|{hold}m", members, hold, n_need, build)

    both = [r for r in cleared if r["both"]]
    say(f"{tried} variants · {len(cleared)} cleared the first half · {len(both)} also cleared the second")
    closest = None
    if best is not None:
        second = pack(take(best["members"], best["builder"], best["hold"], g["day"] > mid), n2, best["n_need"])
        closest = {"id": best["id"], "first": best["first"], "second": second}
        a, s = closest["first"], closest["second"]
        say(f"closest on the first half: {closest['id']}")
        say(f"  first {a['wr']}% [{a['lo']}–{a['hi']}] /{a['n']} {a['per_day']}/day")
        say(f"  second {s.get('wr')}% [{s.get('lo')}–{s.get('hi')}] /{s.get('n')} {s.get('per_day')}/day")
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "target_wr": TARGET,
        "breakeven_lo": BE,
        "window": "days before 22 Jun 2026, split in half. Later days not read.",
        "tried": tried,
        "cleared_first": [{"id": r["id"], "first": r["first"], "second": r["second"]} for r in cleared],
        "cleared_both": both,
        "closest_first_half": closest,
        "achieved": bool(both),
    }, indent=1), encoding="utf-8")
    say(f"ACHIEVED {TARGET}% ON BOTH HALVES: {bool(both)}")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
