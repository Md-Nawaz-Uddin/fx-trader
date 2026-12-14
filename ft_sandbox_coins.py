# AI-Generated Code - 2026-12-10 - Claude Fable 5.2
"""
Rule lists for Bitcoin and Litecoin, so all three coins can trade. Sandbox only:
reads the sandbox cache and the frozen models, reads the live rule file without
changing it, places no order, restarts nothing.

Why the live list is ETH only: ft_sandbox_rescan.py kept a rule only if it had
250 tickets and breakeven in every picking block AND a z of 3 over those blocks.
ETHUSD had 52 such rules, Bitcoin 4, Litecoin none.

Fixed before any test day was read
  Pick      A1, A2, B1 (18 Jun 2024 to early Jan 2026), per coin.
  Rules     only what the runner already understands (lab signals, the frozen
            models, lab filters), expiry 5 / 10 / 15 minutes, on that coin alone.
  Bar       250 decided tickets and a win rate at or above breakeven in each of
            the three blocks. The z of 3 is dropped: that is the looser part, and
            the reason these lists must pass the test below before they count.
  Rank      worst block less one standard error (as in the ETH pick).
  List      best 12, at most one rule per signal and expiry, at most 3 per signal.
            Fewer than 5 qualifying rules = no list for that coin.
  Book      the live limits, not re-tuned: 3 rules agreeing, at most 2 open per
            coin and direction, the crash guard, 10 open.
  Test      B2 (134 days) and the last 101 days of the lab window (after the
            frozen models' fitting days). 235 days, never used to pick these
            lists, read once.
  Pass      per coin: 235+ tickets, win rate 57.5%+, low end of the day-clustered
            range above 55.56%, and each of the two test windows above 55.56%.

  nice -n 15 .venv/bin/python -u ft_sandbox_coins.py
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
import pandas as pd

import ft_sandbox_book as sbk
import ft_sandbox_rescan as rs

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_coins.json"
RULES_OUT = ROOT / "ft_sandbox_rules_crypto_eth_btc.json"  # written only for a coin that passes; the runner does not load it
PICK_ON = ("A1", "A2", "B1")
COINS = ("Bitcoin", "LTCUSD")
LIMITS = {"min_agree": 3, "max_stack": 2}
BE_PCT = 55.56
say = rs.say


def coin_candidates(blk: dict, coin: str) -> pd.DataFrame:
    """Native rules on one coin that clear the looser bar on the picking blocks, best first."""
    z = np.load(rs.COUNTS)
    names, n, w, t = list(z["names"]), z["n"], z["w"], z["t"]
    gi = rs.GROUPS.index(coin)
    d = (n[gi] - t[gi]).astype(np.float64)
    ww = w[gi].astype(np.float64)
    rows = []
    for inv in (0, 1):
        wi = d - ww if inv else ww
        ok = np.ones(d.shape[:-1], bool)
        worst = np.full(d.shape[:-1], np.inf)
        for b in PICK_ON:
            lo, hi = blk[b]
            nb, wb = d[..., lo:hi].sum(-1), wi[..., lo:hi].sum(-1)
            with np.errstate(divide="ignore", invalid="ignore"):
                p = np.where(nb > 0, wb / nb, 0.0)
                se = np.sqrt(np.where(nb > 0, p * (1 - p) / nb, 1.0))
            ok &= (nb >= rs.MIN_N_BLOCK) & (p >= rs.BE)
            worst = np.minimum(worst, p - se)
        sl = np.zeros(d.shape[-1], bool)
        for b in PICK_ON:
            sl[blk[b][0]:blk[b][1]] = True
        e = wi[..., sl] - rs.BE * d[..., sl]
        tot, nn = e.sum(-1), d[..., sl].sum(-1)
        q = np.sqrt((e * e).sum(-1))
        with np.errstate(divide="ignore", invalid="ignore"):
            zz = np.minimum(np.where(q > 0, tot / q, 0.0), np.where(nn > 0, tot / np.sqrt(rs.BE * (1 - rs.BE) * nn), 0.0))
            wr = np.where(nn > 0, wi[..., sl].sum(-1) / nn, 0.0)
        for ci, fi, hi in zip(*np.nonzero(ok)):
            name = names[ci]
            native = rs.FILTERS[fi] not in rs.EXTRA_FILTERS and not name.startswith("pc_")
            if not native:
                continue
            rows.append({
                "id": f"{name}{'~inv' if inv else ''}|{rs.FILTERS[fi]}|{rs.EXPIRIES[hi]}m|{coin}",
                "signal": name, "inv": inv, "filter": rs.FILTERS[fi], "expiry": rs.EXPIRIES[hi], "group": coin,
                "rank": float(worst[ci, fi, hi]), "z": float(zz[ci, fi, hi]), "native": True,
                "pick_wr": round(100 * float(wr[ci, fi, hi]), 2), "pick_n": int(nn[ci, fi, hi]),
                "ci": int(ci), "fi": int(fi), "hi": int(hi), "gi": gi,
            })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("rank", ascending=False).reset_index(drop=True)


def window(t: pd.DataFrame, spans: list[tuple[int, int]]) -> tuple[pd.DataFrame, int, int]:
    """Tickets of several day ranges laid end to end, so sbk.stats can take them as one stretch."""
    parts, at = [], 0
    for lo, hi in spans:
        x = t[(t.day >= lo) & (t.day < hi)].copy()
        x["day"] = x["day"] - lo + at
        parts.append(x)
        at += hi - lo
    return pd.concat(parts, ignore_index=True), 0, at


def main() -> None:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    g = rs.lab_grid()
    G = sbk.load()
    blk = rs.blocks(G)
    pick_span = [(blk["A1"][0], blk["B1"][1])]
    test_spans = {"B2": [blk["B2"]], "late lab window": [blk["C_val_hold"]], "both test windows": [blk["B2"], blk["C_val_hold"]]}
    say("days: picking " + str(pick_span[0][1] - pick_span[0][0]) + " · test "
        + " + ".join(str(v[0][1] - v[0][0]) for k, v in list(test_spans.items())[:2]))

    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                 "limits": LIMITS, "coins": {}}
    lists: dict[str, list[str]] = {"ETH (live list)": rs.ids_of(rs.LIVE_RULES)}
    for coin in COINS:
        cands = coin_candidates(blk, coin)
        chosen = rs.pick(cands, native_only=True) if len(cands) else []
        say(f"\n{coin}: {len(cands)} rules clear the looser bar · list of {len(chosen)}")
        for r in chosen:
            say(f"   {r['id']:<46} picking days {r['pick_wr']:.2f}% /{r['pick_n']}  worst block less 1 se {100 * r['rank']:.2f}%  z {r['z']:.1f}")
        res["coins"][coin] = {"candidates": int(len(cands)),
                              "list": [{k: r[k] for k in ("id", "pick_wr", "pick_n", "rank", "z")} for r in chosen]}
        if len(chosen) >= 5:
            lists[coin] = [r["id"] for r in chosen]
    if len(lists) == 1:
        say("No coin has 5 qualifying rules. Test days not read.")
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
        return

    say("\nsignals of every listed rule (2 workers)…")
    g["horizons"] = rs.EXPIRIES
    rs._NEED["ids"] = sorted({rid for ids in lists.values() for rid in ids})
    with mp.get_context("fork").Pool(2) as pool:
        sig = dict(pool.map(rs._signal_worker, range(3)))
    ev = rs.events_for(G, sig, lists)
    books = {name: rs.book(ev[name], LIMITS) for name in lists}

    passed = []
    for name in lists:
        say(f"\n{name}  (3 agree, 2 open, crash guard)")
        rec = {}
        tp, lo, hi = window(books[name], pick_span)
        rec["picking days"] = sbk.stats(tp, lo, hi)
        say(sbk.line("picking days", rec["picking days"]))
        for label, spans in test_spans.items():
            tt, lo, hi = window(books[name], spans)
            rec[label] = sbk.stats(tt, lo, hi)
            say(sbk.line(label, rec[label]))
        rec["down_20_within_30_days_pct"] = {k: sbk.floor_risk(books[name], *blk[v], rs.FLOOR_BUFFER)
                                             for k, v in (("B2", "B2"), ("late lab window", "C_val_hold"))}
        say(f"   $20 down at some point inside 30 days: {rec['down_20_within_30_days_pct']} % of stretches")
        if name in COINS:
            both, b2, late = rec["both test windows"], rec["B2"], rec["late lab window"]
            ok = bool(
                both.get("n", 0) >= 235 and both["wr"] >= 57.5 and both["wr_lo"] > BE_PCT
                and b2.get("n") and b2["wr"] > BE_PCT and late.get("n") and late["wr"] > BE_PCT
            )
            rec["passed"] = ok
            say(f"   PASSED THE TEST: {ok}")
            if ok:
                passed.append(name)
            res["coins"][name]["book"] = rec
        else:
            res["eth_live_list"] = rec

    if passed:
        live_ids = lists["ETH (live list)"]  # already holds one Bitcoin rule; it is not added twice
        ids = live_ids + [rid for c in passed for rid in lists[c] if rid not in live_ids]
        ev3 = rs.events_for(G, sig, {"three": ids})
        b3 = rs.book(ev3["three"], LIMITS)
        say("\nLIVE LIST PLUS THE COINS THAT PASSED, one book, 10 open")
        rec = {}
        for label, spans in test_spans.items():
            tt, lo, hi = window(b3, spans)
            rec[label] = sbk.stats(tt, lo, hi)
            say(sbk.line(label, rec[label]))
        rec["down_20_within_30_days_pct"] = {k: sbk.floor_risk(b3, *blk[v], rs.FLOOR_BUFFER)
                                             for k, v in (("B2", "B2"), ("late lab window", "C_val_hold"))}
        say(f"   $20 down at some point inside 30 days: {rec['down_20_within_30_days_pct']} % of stretches")
        res["combined"] = rec
        RULES_OUT.write_text(json.dumps({
            "market": "crypto", "bar_seconds": 60, "sandbox": True,
            "note": "Candidate list. The runner does not load this file. Live ETH rules unchanged, plus the coins that "
                    "passed ft_sandbox_coins.py. Going live is the owner's step.",
            "payout_pct": 80.0, "book": LIMITS, "added_coins": passed,
            "rules": [{"id": rid} for rid in ids],
        }, indent=1), encoding="utf-8")
        say(f"wrote {RULES_OUT.name} (not loaded by the runner)")
    else:
        say("\nNo coin passed. No candidate list written.")
    res["passed"] = passed
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name} · {time.time() - t0:.0f}s")


def check() -> None:
    """
    Does the live runner's own signal code, on its 3-day window, fire the candidate
    list on the same bars as the long history scored here? Imports the runner's
    functions only; starts nothing and sends nothing.
    """
    import pickle

    import ft_data_backfill as bf
    import ft_rule_runner as rr
    import ft_strategy_lab as lab

    warnings.filterwarnings("ignore")
    ids = [r["id"] for r in json.loads(RULES_OUT.read_text(encoding="utf-8"))["rules"]]
    g = rs.lab_grid()
    G = sbk.load()
    g["horizons"] = rs.EXPIRIES
    rs._NEED["ids"] = sorted(set(ids))
    with mp.get_context("fork").Pool(2) as pool:
        long_sig = dict(pool.map(rs._signal_worker, range(3)))
    end = int(G["ts"][-1])  # the cache stops here; the runner's window is cut to the same minute
    bars = {}
    for pair in rr.market_pairs("crypto", 60):
        z = np.load(bf.store_path(pair, 60, "crypto"))
        keep = (z["ts"] > end - int((rr.WARM_DAYS + 2) * 86400)) & (z["ts"] <= end)
        bars[pair] = {int(t): (float(o), float(h), float(l), float(c))
                      for t, o, h, l, c in zip(z["ts"][keep], z["o"][keep], z["h"][keep], z["l"][keep], z["c"][keep])}
    with lab.frozen_path("crypto", 60).open("rb") as fh:
        frozen = pickle.load(fh)
    ts_s, sig_s, ready = rr.rule_signals(rr.window(bars, rr.WARM_DAYS), [{"id": x} for x in ids], frozen, 60)
    last = 1440
    pos = np.searchsorted(G["ts"], ts_s[-last:])
    if not np.array_equal(G["ts"][pos], ts_s[-last:]):
        raise SystemExit("the runner's window and the cache do not line up")
    say(f"{RULES_OUT.name} · last {last} bars to {sbk.stamp(ts_s[-1])} UTC · runner's code against the long history")
    total = bad = 0
    for (rid, pair), sgn in sig_s.items():
        j = G["pairs"].index(pair)
        a_ = np.where(ready[pair], sgn, 0)[-last:]
        b_ = long_sig[j][rid][pos]
        fired, diff = int((b_ != 0).sum()), int((a_ != b_).sum())
        total, bad = total + fired, bad + diff
        if not rid.endswith("ETHUSD"):
            say(f"  {rid + ' · ' + pair:<60}{fired:>6} signals{diff:>6} differ")
    say(f"  {'ALL ' + str(len(sig_s)) + ' rule-coin pairs':<60}{total:>6} signals{bad:>6} differ → "
        + ("the runner fires this list as scored" if bad == 0 else "NOT the same signals"))


if __name__ == "__main__":
    import sys

    check() if len(sys.argv) > 1 and sys.argv[1] == "check" else main()
