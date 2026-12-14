# AI-Generated Code - 2026-12-02 - Claude Fable 5.2
"""
Delay stress — does a rule survive a slow click?

The lab enters at the open of the next 1-minute bar. A real order reaches the
broker a second or more after the signal bar closes, and a pattern that only
lives in the first tick would vanish by then. This replays the locked rules of
a market on 1-second history and enters the same tickets 0, 1, 2 ... seconds
late; each ticket settles a full expiry after its own entry, as the platform
does.

  1. 1-second bars   .venv/bin/python ft_data_backfill.py --market crypto --size 1 --days 10
  2. Stress          .venv/bin/python ft_delay_stress.py --market crypto

Read-only. Places no trades.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_data_backfill as bf
import ft_forward_test as fwd
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
STALE_S = 5  # a quote older than this is not a price we could have traded
# Plain textbook rules scored next to the locked ones, only to add tickets.
EXTRA = ("z60_snap2.0|all|5m|ALL", "z60_snap2.0|all|10m|ALL", "z120_snap3.0|all|15m|ALL")


def quote_at(ts1: np.ndarray, o1: np.ndarray, c1: np.ndarray, when: np.ndarray) -> np.ndarray:
    """Price on screen at each second in `when` (NaN if the feed was silent)."""
    k = np.searchsorted(ts1, when)
    kk = np.clip(k, 0, len(ts1) - 1)
    exact = ts1[kk] == when
    prev = np.clip(k - 1, 0, len(ts1) - 1)
    fresh = (k > 0) & (when - ts1[prev] <= STALE_S)
    return np.where(exact, o1[kk], np.where(fresh, c1[prev], np.nan))


def run(market: str, size: int, delays: list[int], procs: int, payout: float | None) -> dict:
    reg = json.loads(fwd.rules_path(market, size).read_text(encoding="utf-8"))
    with lab.frozen_path(market, size).open("rb") as fh:
        frozen = pickle.load(fh)
    be = lab.breakeven(payout or reg["payout_pct"])
    g = lab.load_grid(size, None, market=market)
    horizons = lab.HORIZONS_BY_SIZE[size]
    D = int(g["day"].max()) + 1
    d1 = int(g["day"][np.searchsorted(g["ts"], frozen["discovery_end_ts"])])
    g.update({"D": D, "d1": d1, "d2": D, "horizons": horizons})
    g["xfeat"] = lab.cross_pair_features(g)
    lab.build_ml_scores(g, procs, frozen=frozen)
    lab._G.clear()
    lab._G.update(g)
    labels = [lab.horizon_label(h, size) for h in horizons]
    ts, pairs = g["ts"], g["pairs"]

    fine, per_pair = {}, {}
    for j, p in enumerate(pairs):
        path = bf.store_path(p, 1, market)
        if not path.is_file():
            continue
        z = dict(np.load(path))
        fine[j] = (z["ts"].astype(np.int64), z["o"], z["c"])
        ind = lab.pair_indicators(j)
        per_pair[j] = (lab.pair_signals(j, ind), lab.pair_filters(ind), lab.trade_frames(j))
    if not fine:
        raise SystemExit(f"No 1-second bars for {market} — run ft_data_backfill.py --market {market} --size 1 first.")
    t_lo = max(v[0][0] for v in fine.values())
    t_hi = min(v[0][-1] for v in fine.values())

    rows = []
    pooled = {d: [0, 0] for d in delays}
    pooled_bar = [0, 0]
    ids = [(r["id"], True) for r in reg["rules"]] + [(i, False) for i in EXTRA]
    for rid, locked in ids:
        rule, filt, expiry, group = rid.split("|")
        inv = rule.endswith("~inv")
        name = rule.removesuffix("~inv")
        fi, hi = lab.FILTERS.index(filt), labels.index(expiry)
        hold = horizons[hi]
        sel = list(fine) if group == "ALL" else [j for j in fine if pairs[j] == group]
        wins = {d: 0 for d in delays}
        ns = {d: 0 for d in delays}
        bar_w = bar_n = 0
        for j in sel:
            S, F, (oks, diffs) = per_pair[j]
            if name not in S:
                continue
            s = np.where(F[fi], S[name], 0) * (-1 if inv else 1)
            base = np.flatnonzero(s)
            base = base[oks[hi][base]]
            close_t = ts[base] + size  # the second the signal bar closes
            base = base[(close_t >= t_lo) & (close_t + max(delays) + hold * size <= t_hi)]
            idx = lab._thin(base, hold + 1)  # room for the latest entry to finish
            if len(idx) == 0:
                continue
            ts1, o1, c1 = fine[j]
            sgn = s[idx]
            move_bar = diffs[hi][idx] * sgn
            bar_w += int((move_bar > 0).sum())
            bar_n += int((move_bar != 0).sum())
            for d in delays:
                t_in = ts[idx] + size + d
                move = (quote_at(ts1, o1, c1, t_in + hold * size) - quote_at(ts1, o1, c1, t_in)) * sgn
                ok = ~np.isnan(move) & (move != 0)
                wins[d] += int((move[ok] > 0).sum())
                ns[d] += int(ok.sum())
        row = {
            "id": rid,
            "locked": locked,
            "tickets": bar_n,
            "bar_model_wr": round(100 * bar_w / bar_n, 2) if bar_n else None,
            "wr_by_delay_s": {str(d): round(100 * wins[d] / ns[d], 2) if ns[d] else None for d in delays},
        }
        rows.append(row)
        if locked:
            pooled_bar[0] += bar_w
            pooled_bar[1] += bar_n
            for d in delays:
                pooled[d][0] += wins[d]
                pooled[d][1] += ns[d]
    f = lambda t: datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M")
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "market": market,
        "window_utc": [f(t_lo), f(t_hi)],
        "breakeven_pct": round(100 * be, 2),
        "delays_s": delays,
        "locked_rules_pooled": {
            "tickets": pooled_bar[1],
            "bar_model_wr": round(100 * pooled_bar[0] / max(pooled_bar[1], 1), 2),
            "wr_by_delay_s": {str(d): round(100 * w / max(n, 1), 2) for d, (w, n) in pooled.items()},
        },
        "rules": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Entry-delay stress test on 1-second history")
    ap.add_argument("--market", default="crypto")
    ap.add_argument("--size", type=int, default=60)
    ap.add_argument("--delays", default="0,1,2,3,5,10,20,30")
    ap.add_argument("--payout", type=float, default=None)
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 1))
    args = ap.parse_args()
    delays = [int(x) for x in args.delays.split(",")]
    rep = run(args.market, args.size, delays, args.procs, args.payout)
    out = ROOT / f"ft_delay_stress_{args.market}_{args.size}s.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(
        f"\nDelay stress · {rep['market'].upper()} · {rep['window_utc'][0]} → {rep['window_utc'][1]} UTC · "
        f"breakeven {rep['breakeven_pct']}%"
    )
    head = "".join(f"{f'+{d}s':>8}" for d in delays)
    print(f"  {'rule | filter | expiry | pairs':<44}{'tickets':>8}{'bar':>8}{head}")
    for r in rep["rules"]:
        cells = "".join(f"{(v if v is not None else float('nan')):>7.1f}%" for v in r["wr_by_delay_s"].values())
        bar = r["bar_model_wr"] if r["bar_model_wr"] is not None else float("nan")
        print(f"  {r['id'] + ('' if r['locked'] else '  (extra)'):<44}{r['tickets']:>8}{bar:>7.1f}%{cells}")
    p = rep["locked_rules_pooled"]
    cells = "".join(f"{v:>7.1f}%" for v in p["wr_by_delay_s"].values())
    print(f"  {'ALL LOCKED RULES':<44}{p['tickets']:>8}{p['bar_model_wr']:>7.1f}%{cells}")
    print(f"report → {out.name}")


if __name__ == "__main__":
    main()
