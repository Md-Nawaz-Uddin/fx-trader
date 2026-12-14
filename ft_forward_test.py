# AI-Generated Code - 2026-12-02 - Claude Fable 5.2
"""
Forward test — the only result that counts.

The strategy lab's holdout has now been looked at, so a rule that looked good
there still has to prove itself on bars that did not exist when it was chosen.

  1. Freeze    .venv/bin/python ft_strategy_lab.py --market spot --ml --freeze
  2. Register  .venv/bin/python ft_forward_test.py --market spot --register
               (locks the short list of rules; no changes after this)
  3. Score     .venv/bin/python ft_forward_test.py --market spot --update
               (any day after: fetch new bars, score only bars after the freeze)

A rule passes when it has >= 200 decided forward trades and the lower bound of
its win rate (widened for the number of registered rules, and for tickets that
move together) is above breakeven. Until then it is "collecting".

Read-only. Places no trades.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import multiprocessing as mp
import pickle
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np

import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
MIN_FORWARD_N = 200
# Shortest Fixed Time expiry (seconds) the platform takes per asset, read from
# its asset table on 2026-12-04. A rule with a shorter expiry can never be
# placed, so it must not take a place in a locked list (one 3-minute ETH rule
# did: crypto was amended on 2026-12-04). Markets not listed are not limited.
EXPIRY_FLOOR_S = {"crypto": {"Bitcoin": 300, "ETHUSD": 300, "LTCUSD": 60}}


def rules_path(market: str, size: int) -> Path:
    return ROOT / f"ft_forward_rules_{market}_{size}s.json"


def report_path(market: str, size: int) -> Path:
    tag = ("" if size == 60 else f"_{size}s") + ("" if market == "otc" else f"_{market}")
    return ROOT / f"ft_strategy_lab{tag}.json"


def register(market: str, size: int, max_rules: int) -> None:
    """
    Lock the rules: survivors at/above breakeven in all three lab periods.

    FX keeps to pooled rules (one pair alone trades too rarely to conclude).
    Other markets have few assets, so single-asset rules are allowed; the list
    is then cut to the `max_rules` with the best *worst* period, at most two
    per asset-and-expiry, so the test stays strict and is not one rule ten times.
    """
    path = rules_path(market, size)
    if path.is_file():
        raise SystemExit(f"{path.name} already exists — rules are locked. Delete it only to start over.")
    frozen_file = lab.frozen_path(market, size)
    if not frozen_file.is_file():
        raise SystemExit("No frozen models — run ft_strategy_lab.py --ml --freeze first.")
    with frozen_file.open("rb") as fh:
        frozen = pickle.load(fh)
    rep = json.loads(report_path(market, size).read_text(encoding="utf-8"))
    be = rep["breakeven_pct"]
    pooled_only = market in ("spot", "otc")
    weekdays_only = market in ("spot", "stock")
    floors = EXPIRY_FLOOR_S.get(market, {})
    expiry_s = {lab.horizon_label(h, size): h * size for h in lab.HORIZONS_BY_SIZE[size]}
    chosen, seen, per_slot = [], set(), {}
    ranked = rep["survivors"] if pooled_only else sorted(
        rep["survivors"], key=lambda r: -min(r["disc_wr"], r["val_wr"], r["hold_wr"])
    )
    for r in ranked:
        rule, filt, expiry, group = r["id"].split("|")
        if pooled_only and group not in ("ALL", "MAJORS"):
            continue  # pooled rules only: enough trades per week to conclude
        if weekdays_only and filt == "weekday":
            continue  # these assets only trade on weekdays → same rule as "all"
        if min(r["disc_wr"], r["val_wr"], r["hold_wr"]) < be or r["hold_z"] < 2.0:
            continue
        if floors:
            # A pooled rule was tested on every asset together, so every asset must take its expiry.
            floor = max(floors.values()) if group in ("ALL", "MAJORS") else floors.get(group, 0)
            if expiry_s[expiry] < floor:
                continue  # the platform would refuse every ticket of this rule
        if not pooled_only:
            if rule.startswith("clock_"):
                continue  # clock rules are refitted from the data, so they cannot be frozen
            key = (rule, expiry, group)  # same rule under another filter is not a new idea
            slot = (group, expiry)
            if key in seen or per_slot.get(slot, 0) >= 2 or len(chosen) >= max_rules:
                continue
            seen.add(key)
            per_slot[slot] = per_slot.get(slot, 0) + 1
        elif r["id"] in seen:
            continue
        seen.add(r["id"])
        chosen.append({k: r[k] for k in ("id", "disc_wr", "disc_n", "val_wr", "val_n", "hold_wr", "hold_n", "hold_z")})
    if not chosen:
        raise SystemExit("Nothing qualifies for a forward test.")
    path.write_text(
        json.dumps(
            {
                "market": market,
                "bar_seconds": size,
                "registered_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "freeze_ts": frozen["freeze_ts"],
                "criterion": "pooled survivor, win rate >= breakeven on discovery, validation and holdout, holdout z >= 2",
                "payout_pct": rep["payout_pct"],
                "rules": chosen,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"registered {len(chosen)} rules → {path.name}")
    for r in chosen:
        print(f"  {r['id']:<44} lab: {r['disc_wr']:.1f}% → {r['val_wr']:.1f}% → {r['hold_wr']:.1f}% (n={r['hold_n']})")


def update_data(market: str, size: int) -> None:
    import ft_data_backfill as bf

    pairs = [f"{t}_OTC" for t in bf.FX_TICKERS] if market == "otc" else bf.market_ids(market)
    # Ids the socket never served have no file; asking again only costs minutes.
    pairs = [p for p in pairs if bf.store_path(p, size, market).is_file()] or pairs
    # days=1 keeps the stored start untouched; only bars newer than the store are fetched.
    asyncio.run(bf.backfill(pairs, size, days=1.0, workers=4, market=market))


def forward(market: str, size: int, procs: int, payout_override: float | None, back: bool = False) -> dict:
    """
    Score the locked rules on bars they have never seen.

    Forward: whole blocks after the freeze. Back (`back=True`): whole blocks
    *older* than the first bar the lab had when the rules were chosen — fetch
    them after registering with `ft_data_backfill.py --days <more>`.
    """
    reg = json.loads(rules_path(market, size).read_text(encoding="utf-8"))
    with lab.frozen_path(market, size).open("rb") as fh:
        frozen = pickle.load(fh)
    payout = payout_override or reg["payout_pct"]
    be = lab.breakeven(payout)
    g = lab.load_grid(size, None, block_s=86400 if size >= 60 else 21600, market=market)
    horizons = lab.HORIZONS_BY_SIZE.get(size, lab.HORIZONS_BY_SIZE[60])
    D = int(g["day"].max()) + 1
    d1 = int(g["day"][np.searchsorted(g["ts"], frozen["discovery_end_ts"])])
    g.update({"D": D, "d1": d1, "d2": D, "horizons": horizons})
    g["xfeat"] = lab.cross_pair_features(g)
    lab.build_ml_scores(g, procs, frozen=frozen)
    lab._G.clear()
    lab._G.update(g)
    P = len(g["pairs"])
    with mp.get_context("fork").Pool(min(procs, P)) as pool:
        parts = sorted(pool.map(lab._worker, range(P)), key=lambda r: r[0])
    names = parts[0][1]
    N = np.stack([p[2] for p in parts]).astype(np.int64)
    W = np.stack([p[3] for p in parts]).astype(np.int64)
    Tt = np.stack([p[4] for p in parts]).astype(np.int64)
    short = [p.replace("_OTC", "") for p in g["pairs"]]
    maj = [i for i, s in enumerate(short) if s in lab.MAJORS]
    labels = [lab.horizon_label(h, size) for h in horizons]
    if back:
        if "data_start_ts" not in frozen:
            raise SystemExit("These frozen models predate the back test — it needs a fresh --freeze.")
        # Only whole blocks that end before the lab's first bar count as unseen.
        win = slice(0, int(g["day"][np.searchsorted(g["ts"], frozen["data_start_ts"])]))
    else:
        # Only whole blocks that start after the freeze count as forward.
        win = slice(int(g["day"][np.searchsorted(g["ts"], frozen["freeze_ts"])]) + 1, D)
    n_blocks = len(range(*win.indices(D)))
    z_adj = NormalDist().inv_cdf(1 - 0.05 / max(len(reg["rules"]), 1))
    rows = []
    # Calendar month of every block in the window, to show whether the edge is steady.
    day_ts = g["ts"][np.searchsorted(g["day"], np.arange(D))][win]
    months = [datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m") for t in day_ts]
    by_month: dict[str, list[float]] = {}
    day_w, day_n = np.zeros(n_blocks), np.zeros(n_blocks)  # all rules together, per block
    for r in reg["rules"]:
        rule, filt, expiry, group = r["id"].split("|")
        inv = rule.endswith("~inv")
        ci = names.index(rule.removesuffix("~inv"))
        fi, hi = lab.FILTERS.index(filt), labels.index(expiry)
        sel = maj if group == "MAJORS" else list(range(P)) if group == "ALL" else [short.index(group)]
        n_all = N[sel, ci, fi, hi, win].sum(0).astype(float)
        ties = Tt[sel, ci, fi, hi, win].sum(0).astype(float)
        wins = W[sel, ci, fi, hi, win].sum(0).astype(float)
        n_dec = n_all - ties
        if inv:
            wins = n_dec - wins
        n, w = float(n_dec.sum()), float(wins.sum())
        day_w += wins
        day_n += n_dec
        for m, a_, b_ in zip(months, wins, n_dec):
            acc = by_month.setdefault(m, [0.0, 0.0])
            acc[0] += a_
            acc[1] += b_
        z_iid, z_rob = (float(x) for x in lab.robust_z(wins, n_dec))
        deff = max(1.0, (z_iid / z_rob) ** 2) if z_rob > 0 else 1.0
        n_eff = max(n / deff, 1.0)
        wr = w / n if n else 0.0
        low = lab.wilson_lower(wr * n_eff, n_eff, z_adj) if n else 0.0
        status = (
            "collecting" if n < MIN_FORWARD_N
            else "PASS" if low > be
            else "FAIL" if wr < be and lab.wilson_lower((1 - wr) * n_eff, n_eff, 1.645) > 1 - be
            else "undecided"
        )
        rows.append(
            {
                "id": r["id"],
                "lab": f"{r['disc_wr']:.1f} / {r['val_wr']:.1f} / {r['hold_wr']:.1f}",
                "forward_n": int(n),
                "forward_wins": int(w),
                "forward_wr": round(100 * wr, 2),
                "forward_wr_tie_is_loss": round(100 * w / max(float(n_all.sum()), 1), 2),
                "forward_lower_adj": round(100 * low, 2),
                "forward_z": round(z_rob, 2),
                "forward_days": int((n_dec > 0).sum()),
                "ev_per_1": round(wr * payout / 100 - (1 - wr), 4) if n else None,
                "status": status,
            }
        )
    f = lambda t: datetime.fromtimestamp(int(t), timezone.utc).strftime("%Y-%m-%d %H:%M")
    busy = day_n >= 30  # days with too few tickets say nothing on their own
    day_wr = 100 * day_w[busy] / day_n[busy]
    by_day = {
        "days": int(busy.sum()),
        "tickets_per_day_median": int(np.median(day_n[busy])) if busy.any() else 0,
        "wr_p10_median_p90": [round(float(x), 1) for x in np.percentile(day_wr, [10, 50, 90])] if busy.any() else None,
        "share_days_below_50": round(float((day_wr < 50).mean()), 3) if busy.any() else None,
        "share_days_below_breakeven": round(float((day_wr < 100 * be).mean()), 3) if busy.any() else None,
        "each_day": (
            {f(t)[:10]: f"{100 * a_ / b_:.1f}%/{int(b_)}" for t, a_, b_ in zip(day_ts, day_w, day_n) if b_}
            if n_blocks <= 31 else None
        ),
    }
    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "market": market,
        "bar_seconds": size,
        "payout_pct": payout,
        "breakeven_pct": round(100 * be, 2),
        "frozen_at_utc": f(frozen["freeze_ts"]),
        "data_to_utc": f(g["ts"][-1]),
        "window": "back (older than the lab data)" if back else "forward (after the freeze)",
        "data_from_utc": f(g["ts"][0]),
        "lab_data_from_utc": f(frozen["data_start_ts"]) if "data_start_ts" in frozen else None,
        "forward_blocks": n_blocks,
        "all_rules_by_month": {
            m: {"trades": int(v[1]), "wr": round(100 * v[0] / v[1], 2)} for m, v in sorted(by_month.items()) if v[1]
        },
        "all_rules_by_day": by_day,
        "rules": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Forward test of frozen lab rules")
    ap.add_argument("--market", default="spot", help="otc | spot | stock | crypto | macro")
    ap.add_argument("--size", type=int, default=60)
    ap.add_argument("--register", action="store_true", help="lock the rule list (once)")
    ap.add_argument("--update", action="store_true", help="fetch bars newer than the store first")
    ap.add_argument("--back", action="store_true", help="score blocks older than the lab data instead")
    ap.add_argument("--max-rules", type=int, default=12, help="cap when registering (non-FX markets)")
    ap.add_argument("--payout", type=float, default=None)
    ap.add_argument("--procs", type=int, default=max(1, mp.cpu_count() - 1))
    args = ap.parse_args()
    if args.register:
        register(args.market, args.size, args.max_rules)
        return
    if not rules_path(args.market, args.size).is_file():
        raise SystemExit("No registered rules — run with --register first.")
    if args.update:
        update_data(args.market, args.size)
    rep = forward(args.market, args.size, args.procs, args.payout, back=args.back)
    out = ROOT / f"ft_{'back' if args.back else 'forward'}_test_{args.market}_{args.size}s.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(
        f"\n{'Back' if args.back else 'Forward'} test · {rep['market'].upper()} · frozen {rep['frozen_at_utc']} UTC · data "
        f"{rep['data_from_utc']} → {rep['data_to_utc']} UTC · {rep['forward_blocks']} unseen blocks · "
        f"breakeven {rep['breakeven_pct']}% at {rep['payout_pct']}%"
    )
    print(f"  {'rule | filter | expiry | pairs':<44}{'lab d/v/h %':>20}{'UNSEEN':>16}{'adj.low':>9}{'days':>6}  status")
    for r in rep["rules"]:
        print(
            f"  {r['id']:<44}{r['lab']:>20}{r['forward_wr']:>8.2f}%/{r['forward_n']:<6}"
            f"{r['forward_lower_adj']:>8.2f}%{r['forward_days']:>6}  {r['status']}"
        )
    if rep["all_rules_by_month"]:
        print("  all rules by month: " + " · ".join(f"{m} {v['wr']:.1f}%/{v['trades']}" for m, v in rep["all_rules_by_month"].items()))
    bd = rep["all_rules_by_day"]
    if bd["days"] >= 10:  # a spread over a handful of days would mean nothing
        lo, mid, hi = bd["wr_p10_median_p90"]
        print(
            f"  all rules by day:   {bd['days']} days of 30+ tickets (median {bd['tickets_per_day_median']}/day) · "
            f"typical day {mid}% · 1 day in 10 below {lo}% · 1 in 10 above {hi}% · "
            f"{100 * bd['share_days_below_50']:.0f}% of days under 50%, {100 * bd['share_days_below_breakeven']:.0f}% under breakeven"
        )
    if bd["each_day"]:
        print("  each day: " + " · ".join(f"{k} {v}" for k, v in bd["each_day"].items()))
    print(f"report → {out.name}")


if __name__ == "__main__":
    main()
