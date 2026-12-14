# AI-Generated Code - 2026-12-09 - Claude Fable 5.2
"""
Improvement phase for the live currency book. Sandbox only: reads stored bars,
writes one JSON, places no order, reads no token, edits no live file.

Replica   The nine fade rules on EURUSD and EURGBP, 5 agreeing, at most 2 open
          per pair and direction, with the runner's own order of checks
          (ft_rule_runner.cycle): agreement, then the runner's open-ticket
          limit, then the stack limit. It must reproduce the recorded numbers
          (1,844 build tickets, 413 later) before anything else is believed.

Earlier attempts changed the rule list and lost on held-out days. This tests
two things they never touched:

  carry   The live book waits for 250 gap-free minutes, so it never trades the
          first 4 hours of the 12-hour session. Here the indicators run on the
          session bars joined end to end (yesterday's close feeds today's
          open), and trading starts N minutes after the open. Tickets in those
          first 250 minutes have never been scored by any script, on any day,
          so the days from 22 Jun 2026 are still a clean test for them. N is
          chosen on the earlier days only; the later days are read once, for
          that N, and only if the early tickets pass the gate below.

  stack   2, 3 or 4 open per pair and direction inside the runner's limit of
          4 open tickets. One knob, no rule shopping. The later days have been
          read before for 2 and for no limit, so 3 and 4 are not new evidence.

Gate for reading the later days on a carry setting (fixed before the run):
  early tickets on the build days: at least 300, win rate 57.14% or more,
  and above 55.56% in each half of the build days.

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_phase2.py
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

import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_fx_phase2.json"
SPOT = ROOT / ".ot_lab_data" / "60s_spot"
SEALED = int(datetime(2026, 6, 22, tzinfo=timezone.utc).timestamp())
PAIRS = ("EURUSD", "EURGBP")  # the order the runner places in (rule-file order)
RULES = (  # signal, filter, expiry in minutes: the live list, per pair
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
HOLDS = sorted({h for _n, _f, h in RULES})
LOOKBACK = lab.LOOKBACK
PAYOUT = 0.80
BE = 55.56
TARGET = 57.14
CARRY_N = (0, 15, 30, 60, 120, 180)
RECORDED = {"build": (1844, 1093), "later": (413, 249)}  # ft_sandbox_fx_beat.json, prod
# Frozen 9 Dec 2026. The stored bars ended 2026-12-08 06:01 UTC when the challenger
# was chosen, so every bar from here on is one that no script was fitted or picked on.
# The bar store grows each time the live runner starts; rerun this file to update.
FREEZE = int(datetime(2026, 12, 8, 6, 2, tzinfo=timezone.utc).timestamp())
CHALLENGER_START = 180  # minutes after the open; chosen on the build days by the gate


def say(msg: str = "") -> None:
    print(msg, flush=True)


def lab_rule_signals(name: str, ts, o, h, l, c) -> list[np.ndarray]:
    """The nine live rules on one price series, from the lab's own functions."""
    T = len(c)
    lab._G.clear()
    lab._G.update({
        "size": 60, "pairs": [name], "ts": ts,
        "o": o[:, None], "h": h[:, None], "l": l[:, None], "c": c[:, None],
        "present": np.ones((T, 1), bool), "day": np.zeros(T, np.int32), "d1": 0, "d2": 0,
        "block_s": 86400,
        # Cross-pair inputs are not used by any of the nine rules.
        "xfeat": {"tri_dev": np.full((T, 1), np.nan), "str_1": np.zeros((T, 1)), "str_5": np.zeros((T, 1))},
    })
    ind = lab.pair_indicators(0)
    S = lab.pair_signals(0, ind)
    Fm = lab.pair_filters(ind)
    out = []
    for rule, filt, _hold in RULES:
        s = S[rule.removesuffix("~inv")].astype(np.int8)
        if rule.endswith("~inv"):
            s = -s
        if filt != "all":
            s = np.where(Fm[lab.FILTERS.index(filt)], s, 0).astype(np.int8)
        out.append(s)
    lab._G.clear()
    return out


def build_pair(g: dict, j: int) -> dict:
    """Signals both ways, readiness and ticket outcomes for one pair on the shared minute grid."""
    name = g["pairs"][j]
    ts, pres = g["ts"], g["present"][:, j]
    T = len(ts)
    o, h, l, c = (g[k][:, j] for k in "ohlc")
    cs = np.concatenate([[0], np.cumsum(pres)])
    idx_all = np.arange(T)

    # Minutes of unbroken bars behind bar i (0 on the first bar after any gap).
    joined = np.zeros(T, bool)
    joined[1:] = pres[1:] & pres[:-1]
    last_reset = np.maximum.accumulate(np.where(~joined, idx_all, 0))
    since_open = idx_all - last_reset

    fwd_ok, diff = {}, {}
    for hold in HOLDS:
        ok = np.zeros(T, bool)
        d = np.zeros(T)
        i = np.arange(0, T - hold)
        ok[i] = (cs[i + hold + 1] - cs[i]) == hold + 1  # bars i … i+hold all there
        d[i] = c[i + hold] - o[i + 1]
        fwd_ok[hold], diff[hold] = ok & pres, d

    # Live way: indicators on the grid with gaps filled flat, 250 unbroken minutes required.
    sig_prod = lab_rule_signals(name, ts, o, h, l, c)
    ready_prod = pres & (since_open >= LOOKBACK)

    # Carry: indicators on the bars joined end to end, so the look-back crosses the night.
    pi = np.flatnonzero(pres)
    ts_c = ts[pi]
    sig_c = lab_rule_signals(name, ts_c, o[pi], h[pi], l[pi], c[pi])
    sig_carry = []
    for s in sig_c:
        full = np.zeros(T, np.int8)
        full[pi] = s
        sig_carry.append(full)
    step = np.diff(ts_c, prepend=ts_c[0] - 60)
    small_gap = (step > 60) & (step < 3 * 3600)  # a hole inside a session, not the night
    csg = np.concatenate([[0], np.cumsum(small_gap)])
    m = np.arange(len(pi))
    back_ok_c = (m >= LOOKBACK) & ((csg[m + 1] - csg[np.maximum(m - LOOKBACK + 1, 0)]) == 0)
    ready_carry = np.zeros(T, bool)
    ready_carry[pi] = back_ok_c

    return {"name": name, "pres": pres, "since_open": since_open, "fwd_ok": fwd_ok, "diff": diff,
            "sig_prod": sig_prod, "ready_prod": ready_prod, "sig_carry": sig_carry, "ready_carry": ready_carry}


def simulate(books: list[dict], n_agree: int, max_stack: int, max_open: int | None) -> dict:
    """
    The runner's cycle on stored bars. books: per pair, in placing order,
    {"sigs": nine arrays, "usable": bool per bar, "fwd_ok", "diff", "since_open"}.
    """
    holds = [hold for _n, _f, hold in RULES]
    counts, cand = [], None
    for b in books:
        up = np.zeros(len(b["usable"]), np.int16)
        dn = np.zeros_like(up)
        for s in b["sigs"]:
            up += s == 1
            dn += s == -1
        up[~b["usable"]] = 0
        dn[~b["usable"]] = 0
        counts.append((up, dn))
        hit = (up >= n_agree) | (dn >= n_agree)
        cand = hit if cand is None else (cand | hit)
    next_ok = [[0] * len(RULES) for _ in books]
    open_: list[tuple[int, int, int]] = []  # (bar it settles on, pair, direction)
    t_bar, t_pair, t_move, t_early = [], [], [], []
    refused_open = refused_stack = 0
    for i in np.flatnonzero(cand).tolist():
        if open_:
            open_ = [t for t in open_ if t[0] > i]
        for p, b in enumerate(books):
            up, dn = counts[p]
            if up[i] < n_agree and dn[i] < n_agree:
                continue
            for r, s in enumerate(b["sigs"]):
                sg = int(s[i])
                hold = holds[r]
                if sg == 0 or next_ok[p][r] > i or not b["fwd_ok"][hold][i]:
                    continue
                if (up[i] if sg > 0 else dn[i]) < n_agree:
                    continue  # not a ticket; the rule may look again next bar
                next_ok[p][r] = i + hold  # from here on the rule is locked for its expiry
                if max_open and len(open_) >= max_open:
                    refused_open += 1
                    continue
                if max_stack and sum(1 for _u, q, d in open_ if q == p and d == sg) >= max_stack:
                    refused_stack += 1
                    continue
                open_.append((i + hold, p, sg))
                t_bar.append(i)
                t_pair.append(p)
                t_move.append(b["diff"][hold][i] * sg)
                t_early.append(b["since_open"][i] < LOOKBACK)
    return {"bar": np.array(t_bar, np.int64), "pair": np.array(t_pair, np.int8),
            "move": np.array(t_move), "early": np.array(t_early, bool),
            "refused_open": refused_open, "refused_stack": refused_stack}


def stats(tk: dict, day: np.ndarray, mask_bar: np.ndarray, n_days: int, extra: np.ndarray | None = None) -> dict:
    """Win rate with the day-clustered range, tickets and dollars a day at a $1 stake, worst day, deepest drawdown."""
    if len(tk["bar"]) == 0:
        return {"n": 0, "wr": None, "per_day": 0.0}
    m = mask_bar[tk["bar"]] & (tk["move"] != 0)
    if extra is not None:
        m &= extra
    if not m.any():
        return {"n": 0, "wr": None, "per_day": 0.0}
    d = day[tk["bar"][m]].astype(np.int64)
    win = tk["move"][m] > 0
    st = rv.rate(d, win)
    pnl = np.where(win, PAYOUT, -1.0)
    by_day = np.bincount(d, weights=pnl, minlength=int(d.max()) + 1)
    used = np.bincount(d, minlength=len(by_day)) > 0
    seq = by_day[used]
    eq = np.cumsum(seq)
    dd = float((np.maximum.accumulate(np.maximum(eq, 0)) - eq).max())
    return {
        "n": st["n"], "wins": st["wins"], "wr": st["wr"], "lo": st["lo"], "hi": st["hi"],
        "per_day": round(st["n"] / max(n_days, 1), 2),
        "usd_day": round(float(pnl.sum()) / max(n_days, 1), 3),
        "worst_day": round(float(seq.min()), 2),
        "drawdown": round(dd, 2),
    }


def line(st: dict) -> str:
    if not st.get("n"):
        return "no tickets"
    return (f"{st['wr']:.2f}% [{st['lo']:.2f}–{st['hi']:.2f}] /{st['n']:<5} {st['per_day']:>5.2f}/day "
            f"${st['usd_day']:+.3f}/day  worst day ${st['worst_day']:+.2f}  drawdown ${st['drawdown']:.2f}")


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    raw = {n: dict(np.load(SPOT / f"{n}.npz")) for n in PAIRS}
    g = lab.grid_from_raw(raw, 60)
    ts, day = g["ts"], g["day"].astype(np.int64)
    f = lambda t: datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M")
    say(f"bars {f(ts[0])} → {f(ts[-1])} · signals for {', '.join(PAIRS)}…")
    data = [build_pair(g, g["pairs"].index(n)) for n in PAIRS]

    open_bar = g["present"].any(1)
    build_m, later_m, fwd_m = ts < SEALED, (ts >= SEALED) & (ts < FREEZE), ts >= FREEZE
    b_days = np.unique(day[open_bar & build_m])
    mid = int(b_days[len(b_days) // 2])
    first_m, second_m = build_m & (day < mid), build_m & (day >= mid)
    nd = {"build": len(b_days), "later": int(np.unique(day[open_bar & later_m]).size),
          "first": int((b_days < mid).sum()), "second": int((b_days >= mid).sum()),
          "forward": int(np.unique(day[open_bar & fwd_m]).size)}
    masks = {"build": build_m, "later": later_m, "first": first_m, "second": second_m}
    say(f"build days {nd['build']} (halves {nd['first']} + {nd['second']}) · later days {nd['later']}")

    def books(mode: str, start_after: int = LOOKBACK) -> list[dict]:
        out = []
        for d in data:
            if mode == "prod":
                sigs, usable = d["sig_prod"], d["ready_prod"]
            else:
                sigs, usable = d["sig_carry"], d["ready_carry"] & (d["since_open"] >= start_after)
            out.append({"sigs": sigs, "usable": usable, "fwd_ok": d["fwd_ok"], "diff": d["diff"],
                        "since_open": d["since_open"]})
        return out

    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                 "bars_to_utc": f(ts[-1]), "days": nd}

    # ── 1. replica ───────────────────────────────────────────────────────
    rep = simulate(books("prod"), 5, 2, None)
    rb, rl = stats(rep, day, build_m, nd["build"]), stats(rep, day, later_m, nd["later"])
    match = (rb["n"], rb["wins"]) == RECORDED["build"] and (rl["n"], rl["wins"]) == RECORDED["later"]
    say(f"1  REPLICA, no runner limit: build {rb['wins']}/{rb['n']} later {rl['wins']}/{rl['n']} "
        f"· recorded {RECORDED['build'][1]}/{RECORDED['build'][0]} and {RECORDED['later'][1]}/{RECORDED['later'][0]} "
        f"· {'MATCH' if match else 'DOES NOT MATCH'}")
    res["replica_matches_recorded"] = bool(match)
    if not match:
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        raise SystemExit("The replica does not reproduce the recorded production numbers. Stopping.")
    prod = simulate(books("prod"), 5, 2, 4)
    P = {k: stats(prod, day, masks[k], nd[k]) for k in masks}
    say(f"   PROD as it runs (limit of 4 open in this runner; refused by it: {prod['refused_open']})")
    say(f"   build  {line(P['build'])}")
    say(f"   later  {line(P['later'])}")
    res["prod"] = P

    # ── 2. stack limit ───────────────────────────────────────────────────
    say("2  STACK LIMIT inside the runner's 4 open tickets (later days: 3 and 4 are re-reads, not new evidence)")
    res["stack"] = {}
    for label, stack, cap in (("2 (live)", 2, 4), ("3", 3, 4), ("4", 4, 4), ("no limit, no runner limit", 0, None)):
        tk = simulate(books("prod"), 5, stack, cap)
        row = {k: stats(tk, day, masks[k], nd[k]) for k in ("build", "later")}
        res["stack"][label] = row
        say(f"   stack {label}")
        say(f"     build  {line(row['build'])}")
        say(f"     later  {line(row['later'])}")

    # ── 3. carry: trade the first hours of the session ───────────────────
    say("3  CARRY, build days only (5 agree, stack 2, 4 open). 'early' = tickets in the first 250 minutes")
    same = simulate(books("carry", LOOKBACK), 5, 2, 4)
    sb = stats(same, day, build_m, nd["build"])
    say(f"   check, carry started at 250 min (should be close to PROD build): {line(sb)}")
    res["carry_check_250"] = sb
    res["carry"] = {}
    best = None
    for n_start in CARRY_N:
        tk = simulate(books("carry", n_start), 5, 2, 4)
        early = tk["early"]
        row = {
            "build": stats(tk, day, build_m, nd["build"]),
            "early_build": stats(tk, day, build_m, nd["build"], early),
            "early_first": stats(tk, day, first_m, nd["first"], early),
            "early_second": stats(tk, day, second_m, nd["second"], early),
            "late_build": stats(tk, day, build_m, nd["build"], ~early),
        }
        e, e1, e2 = row["early_build"], row["early_first"], row["early_second"]
        gate = bool(
            (e.get("n") or 0) >= 300 and e["wr"] >= TARGET
            and e1.get("wr") and e1["wr"] > BE and e2.get("wr") and e2["wr"] > BE
        )
        row["gate"] = gate
        res["carry"][str(n_start)] = row
        say(f"   start {n_start:>3} min after the open{'   GATE PASSED' if gate else ''}")
        say(f"     whole book   {line(row['build'])}")
        say(f"     early only   {line(e)}")
        say(f"     early halves {e1.get('wr')}% /{e1.get('n')}  ·  {e2.get('wr')}% /{e2.get('n')}")
        if gate and (best is None or row["build"]["usd_day"] > best[1]["build"]["usd_day"]):
            best = (n_start, row, tk)

    if best is None:
        say("   No carry setting passed the gate. The later days were not read for the early tickets.")
        res["carry_chosen"] = None
    else:
        n_start, row, tk = best
        later = stats(tk, day, later_m, nd["later"])
        early_later = stats(tk, day, later_m, nd["later"], tk["early"])
        beats = bool(early_later.get("wr") and early_later["wr"] > BE and later["usd_day"] > P["later"]["usd_day"])
        say(f"   CHOSEN on the build days: start {n_start} min after the open. Later days, read once:")
        say(f"     whole book   {line(later)}")
        say(f"     early only   {line(early_later)}")
        say(f"     PROD later   {line(P['later'])}")
        say(f"   BEATS PROD ON THE LATER DAYS (early tickets above {BE}% and more dollars a day): {beats}")
        res["carry_chosen"] = {"start_after_min": n_start, "later": later, "early_later": early_later,
                               "beats_prod_later": beats}

    # ── 4. forward: bars stored after the freeze ─────────────────────────
    chal = simulate(books("carry", CHALLENGER_START), 5, 2, 4)
    fwd = {
        "prod": stats(prod, day, fwd_m, nd["forward"]),
        "challenger": stats(chal, day, fwd_m, nd["forward"]),
        "challenger_early": stats(chal, day, fwd_m, nd["forward"], chal["early"]),
    }
    res["forward"] = {"from_utc": f(FREEZE), "days": nd["forward"],
                      "challenger": f"same nine rules, 5 agree, stack 2, bars joined across the night, "
                                    f"start {CHALLENGER_START} minutes after the open", **fwd}
    say(f"4  FORWARD, bars from {f(FREEZE)} UTC on ({nd['forward']} day(s) stored so far)")
    say(f"   PROD        {line(fwd['prod'])}")
    say(f"   challenger  {line(fwd['challenger'])}")
    say(f"   its early   {line(fwd['challenger_early'])}")

    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
