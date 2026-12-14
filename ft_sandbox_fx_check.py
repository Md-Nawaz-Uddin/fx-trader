# AI-Generated Code - 2026-12-08 - Claude Fable 5.2
"""
Independent check of the currency pairs, with crypto as the control.

The same code runs on both markets, so a difference is the market, not the test.

  A. The rule families of the crypto book, using the lab's own signals.
     Nothing is picked: every family is scored on every asset.
  B. Win rate against how stretched the price is (2-hour z-score, 5-minute fade).
  C. The lab's frozen models on days they were never fitted on, by how extreme
     the score is. Cut-offs come from the model's own fitting period.
  D. Currencies only: the minutes the 250-bar look-back kept out of every
     earlier test (mostly the first four hours after the feed opens).
  E. With "pairs" as the second argument: do the assets that fade best in the
     first half of the days still do so in the second half?

For currencies, days from 22 Jun 2026 are left out, so the sealed exam block of
the earlier run stays sealed.

Read-only for the live trader: no orders, no token, and nothing written except
ft_sandbox_fx_check_<market>.json.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_check.py crypto
  nice -n 15 .venv/bin/python -u ft_sandbox_fx_check.py spot
  nice -n 15 .venv/bin/python -u ft_sandbox_fx_check.py spot pairs
"""

from __future__ import annotations

import json
import multiprocessing as mp
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
BE = 100 / 1.8  # win rate that breaks even at an 80% payout
FAMILIES = (  # signal, filter, expiry in minutes: taken from the two crypto rule lists
    ("z120_snap3.0", "all", 10),
    ("z120_snap3.0", "vol_hi", 5),
    ("z60_snap3.0", "vol_hi", 10),
    ("rsi14_ext20", "vol_hi", 10),
    ("rsi5_ext10", "vol_hi", 10),
    ("rsi5_ext10", "vol_hi", 5),
    ("rsi7_ext10", "adx_hi", 10),
    ("donch_break_240~inv", "vol_hi", 5),
    ("donch_break_240~inv", "vol_hi", 15),
)
MODELS = (("ml_logit_5m", 5), ("ml_logit_10m", 10), ("ml_bins_5m", 5), ("ml_logit_1m", 1))
QS = (0.80, 0.95, 0.99, 0.998, 0.9995)
BUCKETS = ("top 20-5%", "top 5-1%", "top 1-0.2%", "top 0.2-0.05%", "top 0.05%")
CUMUL = (("top 5%", 1), ("top 1%", 2), ("top 0.2%", 3), ("top 0.05%", 4))
Z_BANDS = ((2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.0), (4.0, 5.0), (5.0, 99.0))
MAJORS = {"EURUSD", "GBPUSD", "USDJPY", "USDCHF", "USDCAD", "AUDUSD", "NZDUSD"}
SEALED_FROM = {"spot": int(datetime(2026, 6, 22, tzinfo=timezone.utc).timestamp())}
EARLY_RULES = ("z20 fade 2.5", "z60 fade 2.5", "spike fade 3x", "mom5 follow", "mom30 follow")
EARLY_HOLDS = (1, 2, 5, 10, 15)
FROZEN: dict = {}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def pooled(parts: list) -> dict:
    parts = [p for p in parts if len(p[1])]
    if not parts:
        return {"n": 0, "wr": None}
    return rv.rate(np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))


def halves(parts: list) -> tuple[dict, dict]:
    parts = [p for p in parts if len(p[1])]
    d = np.concatenate([p[0] for p in parts])
    w = np.concatenate([p[1] for p in parts])
    mid = np.median(d)
    return rv.rate(d[d <= mid], w[d <= mid]), rv.rate(d[d > mid], w[d > mid])


def take(g: dict, sig: np.ndarray, j: int, hold: int, use: np.ndarray):
    """Lab ticket: signal on a closed bar, entry at the next open, settle `hold` bars later."""
    idx, win = rv.tickets(g, np.where(use, sig, 0).astype(np.int8), j, hold)
    return g["day"][idx], win


def _work(j: int):
    """One asset: the lab's signals for the fixed families, the z-score, and the frozen-model scores."""
    warnings.filterwarnings("ignore")
    ind = lab.pair_indicators(j)
    S = lab.pair_signals(j, ind)
    Fm = lab.pair_filters(ind)
    fam = {}
    for name, filt, _hold in FAMILIES:
        key = f"{name}|{filt}"
        if key in fam:
            continue
        s = np.where(Fm[lab.FILTERS.index(filt)], S[name.removesuffix("~inv")], 0).astype(np.int8)
        fam[key] = -s if name.endswith("~inv") else s
    z = np.nan_to_num(ind["z120"].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    del S, Fm, ind
    if FROZEN.get("_pairs_only"):
        return j, list(FROZEN["features"]), fam, z, {}
    _j, names, X, _Y = lab._feature_worker(j)
    sc = {}
    for m, _hold in MODELS:
        mm = FROZEN["models"][m]
        sc[m] = (lab._ml_raw_score(mm["kind"], mm["params"], X) - np.float32(mm["median"])).astype(np.float32)
    return j, list(names), fam, z, sc


def early_hours(g: dict, use: np.ndarray) -> dict:
    """Short-window rules on each asset's own bars, split by whether the 250-bar rule would have allowed the minute."""
    ts_all = g["ts"]
    base_day = int(ts_all[0] // 86400)
    acc: dict = {}
    for j in range(len(g["pairs"])):
        m = g["present"][:, j] & use
        ts, o, c = ts_all[m], g["o"][m, j], g["c"][m, j]
        n = len(ts)
        if n < 1000:
            continue
        ar = np.arange(n)
        brk = np.r_[True, np.diff(ts) != 60]
        run = ar - np.maximum.accumulate(np.where(brk, ar, 0)) + 1  # bars in a row up to this one
        cs = pd.Series(c)
        z20 = ((cs - cs.rolling(20).mean()) / cs.rolling(20).std()).to_numpy()
        z60 = ((cs - cs.rolling(60).mean()) / cs.rolling(60).std()).to_numpy()
        r1 = cs.diff()
        usual = r1.abs().rolling(30).mean().shift(1)
        spike = (r1 / usual.where(usual > 0)).to_numpy()
        d5, d30 = (cs - cs.shift(5)).to_numpy(), (cs - cs.shift(30)).to_numpy()
        with np.errstate(invalid="ignore"):
            sigs = {
                "z20 fade 2.5": (np.where(z20 <= -2.5, 1, np.where(z20 >= 2.5, -1, 0)), 20),
                "z60 fade 2.5": (np.where(z60 <= -2.5, 1, np.where(z60 >= 2.5, -1, 0)), 60),
                "spike fade 3x": (np.where(spike <= -3, 1, np.where(spike >= 3, -1, 0)), 32),
                "mom5 follow": (np.sign(np.nan_to_num(d5)).astype(np.int8), 6),
                "mom30 follow": (np.sign(np.nan_to_num(d30)).astype(np.int8), 31),
            }
        day = (ts // 86400 - base_day).astype(np.int32)
        hour = (ts % 86400) // 3600
        for hold in EARLY_HOLDS:
            fut = np.zeros(n, bool)
            fut[: n - hold] = (ts[hold:] - ts[: n - hold]) == 60 * hold
            for name, (s, need) in sigs.items():
                idx = rv.thin(np.flatnonzero((s != 0) & (run > need) & fut), hold)
                move = (c[idx + hold] - o[idx + 1]) * s[idx]
                keep = move != 0
                idx, win = idx[keep], move[keep] > 0
                early = run[idx] <= lab.LOOKBACK
                acc.setdefault((name, hold, "early"), []).append((day[idx][early], win[early]))
                acc.setdefault((name, hold, "late"), []).append((day[idx][~early], win[~early]))
                if hold == 5:
                    for hr in np.unique(hour[idx]):
                        hm = hour[idx] == hr
                        acc.setdefault((name, "hour", int(hr)), []).append((day[idx][hm], win[hm]))
    zones, hours = [], []
    for name in EARLY_RULES:
        for hold in EARLY_HOLDS:
            e, l = pooled(acc.get((name, hold, "early"), [])), pooled(acc.get((name, hold, "late"), []))
            row = {"rule": name, "expiry_m": hold, "kept_out": e, "allowed": l}
            if e.get("n") and (e["wr"] >= BE or e["wr"] <= 100 - BE):
                h1, h2 = halves(acc[(name, hold, "early")])
                row["kept_out_halves"] = [h1, h2]
            zones.append(row)
        for hr in range(24):
            st = pooled(acc.get((name, "hour", hr), []))
            if st.get("n"):
                hours.append({"rule": name, "hour_utc": hr, **st})
    return {"zones": zones, "hours_5m": hours}


def pair_persistence(g: dict, pairs: list, res: dict, use_all: np.ndarray, open_day: np.ndarray) -> dict:
    """
    Do the assets that fade best in the first half of the days still do so in the second half?
    Per asset, the tickets of all the fixed families are pooled. The five best assets of the
    first half are then read on the second half, which played no part in choosing them.
    """
    days = np.unique(g["day"][use_all & open_day])
    mid = int(days[len(days) // 2])
    rows, split = [], {}
    for j in range(len(pairs)):
        d, w = [], []
        for name, filt, hold in FAMILIES:
            dd, ww = take(g, res[j][0][f"{name}|{filt}"], j, hold, use_all)
            d.append(dd)
            w.append(ww)
        g["_lab"].clear()
        d, w = np.concatenate(d), np.concatenate(w)
        split[j] = ((d[d < mid], w[d < mid]), (d[d >= mid], w[d >= mid]))
        rows.append({"asset": pairs[j], "first": rv.rate(*split[j][0]), "second": rv.rate(*split[j][1])})
    ok = [j for j in split if rows[j]["first"]["n"] >= 1000 and rows[j]["second"]["n"] >= 500]
    order = sorted(ok, key=lambda j: -rows[j]["first"]["wr"])
    top, rest = order[:5], order[5:]
    x = np.array([rows[j]["first"]["wr"] for j in ok])
    y = np.array([rows[j]["second"]["wr"] for j in ok])
    rank = lambda v: np.argsort(np.argsort(v))
    out = {
        "split_day_index": mid, "assets": rows, "top5": [pairs[j] for j in top],
        "top5_first_half": pooled([split[j][0] for j in top]),
        "top5_second_half": pooled([split[j][1] for j in top]),
        "rest_second_half": pooled([split[j][1] for j in rest]),
        "rank_correlation": round(float(np.corrcoef(rank(x), rank(y))[0, 1]), 3),
    }
    say("\nE. Per asset, all nine families pooled: first half of the days against the second half")
    for j in order:
        a, b = rows[j]["first"], rows[j]["second"]
        say(f"   {pairs[j]:<8} first {a['wr']:.1f}% /{a['n']:<6} second {b['wr']:.1f}% /{b['n']:<6}[{b['lo']:.1f}–{b['hi']:.1f}]")
    say(f"   five best of the first half: {', '.join(out['top5'])}")
    say(f"   those five, first half  {rv.fmt(out['top5_first_half'])}")
    say(f"   those five, second half {rv.fmt(out['top5_second_half'])}")
    say(f"   the other pairs, second half {rv.fmt(out['rest_second_half'])}")
    say(f"   rank correlation between the halves across pairs: {out['rank_correlation']:+.2f}")
    return out


# The one candidate taken to the sealed days (22 Jun 2026 onward), fixed before they were read:
# the nine families above on the two pairs that held up in both earlier halves.
# It passes only if all three lines hold. EURUSD pays 82%, so its own breakeven is 54.95%.
EXAM_PAIRS = ("EURUSD", "EURGBP")
EXAM_PASS = {"pooled_at_least": 56.5, "EURUSD_at_least": round(100 / 1.82, 2), "EURGBP_at_least": round(BE, 2),
             "each_half_at_least": round(BE, 2)}


def exam(g: dict, pairs: list, res: dict, sealed: int, open_day: np.ndarray) -> dict:
    use = g["ts"] >= sealed
    parts, by_family = {}, {}
    for name in EXAM_PAIRS:
        j = pairs.index(name)
        d, w = [], []
        for fn, filt, hold in FAMILIES:
            dd, ww = take(g, res[j][0][f"{fn}|{filt}"], j, hold, use)
            d.append(dd)
            w.append(ww)
            by_family.setdefault(f"{fn}|{filt}|{hold}m", []).append((dd, ww))
        g["_lab"].clear()
        parts[name] = (np.concatenate(d), np.concatenate(w))
    per = {n: rv.rate(*parts[n]) for n in EXAM_PAIRS}
    both = pooled(list(parts.values()))
    h1, h2 = halves(list(parts.values()))
    passed = (
        both["wr"] >= EXAM_PASS["pooled_at_least"]
        and per["EURUSD"]["wr"] >= EXAM_PASS["EURUSD_at_least"]
        and per["EURGBP"]["wr"] >= EXAM_PASS["EURGBP_at_least"]
        and min(h1["wr"], h2["wr"]) >= EXAM_PASS["each_half_at_least"]
    )
    days = int(np.unique(g["day"][use & open_day]).size)
    say(f"\nEXAM on {days} sealed trading days, candidate and pass rule fixed beforehand: {EXAM_PASS}")
    for n in EXAM_PAIRS:
        say(f"   {n:<8} {rv.fmt(per[n])}")
    say(f"   both     {both['wr']:.2f}% /{both['n']} [{both['lo']:.1f}–{both['hi']:.1f}]"
        f"   halves {h1['wr']:.1f}% /{h1['n']} and {h2['wr']:.1f}% /{h2['n']}")
    for key, items in by_family.items():
        say(f"      {key:<30} {rv.fmt(pooled(items))}")
    say(f"   RESULT: {'PASS' if passed else 'FAIL'}")

    # Not part of the pass rule: the same tickets on every day in the store, entered on time
    # and entered one full minute late (the live trader fills a few seconds after the minute).
    everything = np.ones(len(g["ts"]), bool)
    timing = {}
    say("\n   Entry timing, all days in the store:")
    for name in EXAM_PAIRS:
        j = pairs.index(name)
        on, late = [], []
        for fn, filt, hold in FAMILIES:
            s = res[j][0][f"{fn}|{filt}"]
            on.append(take(g, s, j, hold, everything))
            late.append(take(g, np.r_[np.int8(0), s[:-1]], j, hold, everything))
        g["_lab"].clear()
        timing[name] = {"on_time": pooled(on), "one_minute_late": pooled(late)}
        say(f"   {name:<8} on time {rv.fmt(timing[name]['on_time'])}   one minute late {rv.fmt(timing[name]['one_minute_late'])}")
    return {"pass_rule": EXAM_PASS, "sealed_days": days, "per_pair": per, "both": both, "halves": [h1, h2],
            "by_family": {k: pooled(v) for k, v in by_family.items()}, "passed": bool(passed), "entry_timing": timing}


def main(market: str, procs: int = 2, pairs_only: bool = False, exam_only: bool = False) -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    pairs_only = pairs_only or exam_only
    g = lab.load_grid(60, None, 86400, market)
    with lab.frozen_path(market, 60).open("rb") as fh:
        frozen = pickle.load(fh)
    FROZEN.update(frozen)
    FROZEN["_pairs_only"] = pairs_only
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({"D": int(g["day"].max()) + 1, "d1": 0, "d2": 0, "horizons": lab.HORIZONS_BY_SIZE[60]})
    g["xfeat"] = lab.cross_pair_features(g)
    g["ml_h"] = [0, 3, 4, 6]
    g["_lab"] = {}
    pairs, ts = list(g["pairs"]), g["ts"]
    P, T = len(pairs), len(ts)
    sealed = SEALED_FROM.get(market)
    use_all = np.ones(T, bool) if sealed is None else ts < sealed
    unseen = (ts < frozen["data_start_ts"]) & use_all
    disc = (ts >= frozen["data_start_ts"]) & (ts < frozen["discovery_end_ts"])
    stamp = lambda t: datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d")
    open_day = g["present"].any(axis=1)
    days_all = int(np.unique(g["day"][use_all & open_day]).size)
    days_unseen = int(np.unique(g["day"][unseen & open_day]).size)
    say(f"{market}: {P} assets · bars {stamp(ts[0])} to {stamp(ts[use_all][-1])} ({days_all} trading days)")
    say(f"  frozen models were fitted on {stamp(frozen['data_start_ts'])} to {stamp(frozen['discovery_end_ts'])};"
        f" never-seen days before that: {days_unseen}")

    res: dict = {}
    todo = [pairs.index(n) for n in EXAM_PAIRS] if exam_only else range(P)
    with mp.get_context("fork").Pool(procs) as pool:
        for j, names, fam, z, sc in pool.imap_unordered(_work, todo):
            if names != list(frozen["features"]):
                raise SystemExit("feature list differs from the frozen models")
            res[j] = (fam, z, sc)
    say(f"  signals and model scores ready ({time.time() - t0:.0f}s)")
    if exam_only:
        out = exam(g, pairs, res, sealed, open_day)
        path = ROOT / f"ft_sandbox_fx_check_{market}_exam.json"
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        say(f"\nwrote {path.name} · {time.time() - t0:.0f}s")
        return
    if pairs_only:
        out = pair_persistence(g, pairs, res, use_all, open_day)
        path = ROOT / f"ft_sandbox_fx_check_{market}_pairs.json"
        path.write_text(json.dumps(out, indent=1), encoding="utf-8")
        say(f"\nwrote {path.name} · {time.time() - t0:.0f}s")
        return

    edges = {}
    for m, hold in MODELS:
        vals = []
        for j in range(P):
            ok, _ = rv.labels(g, j, hold)
            vals.append(np.abs(res[j][2][m][disc & ok]))
            g["_lab"].clear()
        edges[m] = [float(x) for x in np.quantile(np.concatenate(vals), QS)] + [np.inf]

    fam_parts = {f"{n}|{f}|{h}m": {} for n, f, h in FAMILIES}
    band_parts = {b: [] for b in Z_BANDS}
    buck = {(m, b): {} for m, _h in MODELS for b in range(len(QS))}
    cum = {(m, lab_): {} for m, _h in MODELS for lab_, _b in CUMUL}
    for j in range(P):
        fam, z, sc = res[j]
        for name, filt, hold in FAMILIES:
            fam_parts[f"{name}|{filt}|{hold}m"][j] = take(g, fam[f"{name}|{filt}"], j, hold, use_all)
        az = np.abs(z)
        for lo, hi in Z_BANDS:
            band_parts[(lo, hi)].append(take(g, np.where((az >= lo) & (az < hi), -np.sign(z), 0), j, 5, use_all))
        for m, hold in MODELS:
            a, sg, e = np.abs(sc[m]), np.sign(sc[m]), edges[m]
            for b in range(len(QS)):
                buck[(m, b)][j] = take(g, np.where((a >= e[b]) & (a < e[b + 1]), sg, 0), j, hold, unseen)
            for lab_, b in CUMUL:
                cum[(m, lab_)][j] = take(g, np.where(a >= e[b], sg, 0), j, hold, unseen)
        g["_lab"].clear()
    del res

    maj = [j for j, p in enumerate(pairs) if p in MAJORS]
    cro = [j for j, p in enumerate(pairs) if p not in MAJORS]
    report: dict = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "market": market, "assets": pairs, "breakeven_pct": round(BE, 2),
        "bars_from": stamp(ts[0]), "bars_to": stamp(ts[use_all][-1]),
        "trading_days": days_all, "never_seen_days": days_unseen,
    }

    say(f"\nA. Crypto-book rule families on {market}, lab signals as they are, nothing picked (breakeven {BE:.2f}%)")
    rows_a = []
    for name, filt, hold in FAMILIES:
        key = f"{name}|{filt}|{hold}m"
        per = fam_parts[key]
        row = {"family": key, "all": pooled(list(per.values()))}
        line = f"   {key:<30} all {rv.fmt(row['all'])}"
        if market == "spot":
            row["majors"], row["crosses"] = pooled([per[j] for j in maj]), pooled([per[j] for j in cro])
            line += f"   majors {row['majors']['wr']:.1f}%   crosses {row['crosses']['wr']:.1f}%"
        each = {pairs[j]: rv.rate(*per[j]) for j in per if len(per[j][1]) >= 300}
        if each:
            best, worst = max(each, key=lambda k: each[k]["wr"]), min(each, key=lambda k: each[k]["wr"])
            row["best"], row["worst"] = {"asset": best, **each[best]}, {"asset": worst, **each[worst]}
            row["assets_above_breakeven"] = sum(v["wr"] >= BE for v in each.values())
            row["assets_scored"] = len(each)
            line += (f"   best {best} {each[best]['wr']:.1f}%/{each[best]['n']}   worst {worst} {each[worst]['wr']:.1f}%"
                     f"   above breakeven {row['assets_above_breakeven']}/{len(each)}")
        rows_a.append(row)
        say(line)
    report["families"] = rows_a

    say("\nB. 2-hour stretch, 5-minute fade, each band traded alone")
    rows_b = []
    for lo, hi in Z_BANDS:
        st = pooled(band_parts[(lo, hi)])
        rows_b.append({"z_from": lo, "z_to": hi, **st})
        say(f"   |z| {lo:g}-{hi:g}: {rv.fmt(st)}")
    report["stretch"] = rows_b

    say(f"\nC. Frozen models on the {days_unseen} never-seen days, by how extreme the score is")
    rows_c = []
    for m, hold in MODELS:
        rec = {"model": m, "expiry_m": hold, "buckets": [], "cumulative": []}
        line = f"   {m} → {hold}m:"
        for b, label in enumerate(BUCKETS):
            st = pooled(list(buck[(m, b)].values()))
            rec["buckets"].append({"bucket": label, **st})
            line += f"  {label} {st['wr']:.1f}%/{st['n']}" if st.get("n") else f"  {label} —"
        say(line)
        for label, _b in CUMUL:
            per = cum[(m, label)]
            st = pooled(list(per.values()))
            item = {"slice": label, **st}
            if st.get("n"):
                item["per_day"] = round(st["n"] / max(days_unseen, 1), 1)
                item["payout_needed"] = round((100 - st["wr"]) / st["wr"], 3)
                extra = ""
                if market == "spot":
                    item["majors"], item["crosses"] = pooled([per[j] for j in maj]), pooled([per[j] for j in cro])
                    extra = f"   majors {item['majors'].get('wr')}  crosses {item['crosses'].get('wr')}"
                say(f"      {label:<9} {rv.fmt(st)}  {item['per_day']}/day  payout needed {item['payout_needed']:.3f}{extra}")
            rec["cumulative"].append(item)
        rows_c.append(rec)
    report["frozen_models"] = rows_c

    if market == "spot":
        say("\nD. Minutes the 250-bar look-back kept out of earlier tests (win rate / tickets), against the minutes it allowed")
        d = early_hours(g, use_all)
        for row in d["zones"]:
            e, l = row["kept_out"], row["allowed"]
            if not e.get("n"):
                continue
            flag = ""
            if "kept_out_halves" in row:
                h1, h2 = row["kept_out_halves"]
                flag = f"   <- halves {h1['wr']:.1f}% and {h2['wr']:.1f}%"
            say(f"   {row['rule']:<14}{row['expiry_m']:>3}m   kept out {rv.fmt(e)}   allowed {rv.fmt(l)}{flag}")
        say("   by hour UTC, 5-minute expiry:")
        for name in EARLY_RULES:
            cells = [h for h in d["hours_5m"] if h["rule"] == name]
            say(f"   {name:<14} " + "  ".join(f"{h['hour_utc']:02d}h {h['wr']:.1f}" for h in cells))
        report["session_start"] = d

    out = ROOT / f"ft_sandbox_fx_check_{market}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    say(f"\nwrote {out.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    mode = sys.argv[2] if len(sys.argv) > 2 else ""
    main(sys.argv[1] if len(sys.argv) > 1 else "spot", pairs_only=mode == "pairs", exam_only=mode == "exam")
