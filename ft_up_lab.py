# AI-Generated Code - 2026-08-09 - Cursor Grok 4.5
"""
UP-only Fixed Time lab — find an edge comparable to DOWN.

Walks OTC 1m history, keeps every trend_pullback UP candidate (EMA stack up),
settles vs next bar close, then sweeps UP-specific filters offline.

  .venv/bin/python ft_up_lab.py
  .venv/bin/python ft_up_lab.py --force-fetch
  .venv/bin/python ft_up_lab.py --min-n 25

Writes ft_up_lab_report.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ft_backtest import EVAL_WINDOW, MIN_WARM, fetch_histories
from ft_eval import MIN_FT_1M_BARS, evaluate_ft_setups

console = Console()
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_up_lab_report.json"
PAYOUT_BE = 54.0  # ~85% payout breakeven


@dataclass
class UpBar:
    ticker: str
    i: int
    win: bool
    quality: float
    failed: frozenset[str]
    ind: dict[str, Any]


FilterFn = Callable[[UpBar], bool]


def _f(name: str, fn: FilterFn) -> tuple[str, FilterFn]:
    return name, fn


FILTERS: list[tuple[str, FilterFn]] = [
    _f("baseline_all_checks", lambda b: len(b.failed) == 0),
    _f("rsi_ge_52", lambda b: float(b.ind.get("rsi14") or 0) >= 52),
    _f("rsi_ge_55", lambda b: float(b.ind.get("rsi14") or 0) >= 55),
    _f("rsi_ge_58", lambda b: float(b.ind.get("rsi14") or 0) >= 58),
    _f("rsi_le_70", lambda b: float(b.ind.get("rsi14") or 100) <= 70),
    _f("rsi_52_68", lambda b: 52 <= float(b.ind.get("rsi14") or 0) <= 68),
    _f("macd_pos", lambda b: float(b.ind.get("macd_hist") or 0) > 0),
    _f(
        "macd_accel",
        lambda b: float(b.ind.get("macd_hist") or 0)
        > float(b.ind.get("macd_hist_prev") or 0),
    ),
    _f(
        "macd_pos_accel",
        lambda b: float(b.ind.get("macd_hist") or 0) > 0
        and float(b.ind.get("macd_hist") or 0) > float(b.ind.get("macd_hist_prev") or 0),
    ),
    _f("reject", lambda b: bool(b.ind.get("rejection"))),
    _f("stoch_turn", lambda b: bool(b.ind.get("stoch_turn"))),
    _f(
        "reject_only",
        lambda b: bool(b.ind.get("rejection")) and not bool(b.ind.get("stoch_turn")),
    ),
    _f("swing_le_0.85", lambda b: float(b.ind.get("swing_pos") or 1) <= 0.85),
    _f("swing_le_0.75", lambda b: float(b.ind.get("swing_pos") or 1) <= 0.75),
    _f("swing_le_0.65", lambda b: float(b.ind.get("swing_pos") or 1) <= 0.65),
    _f("swing_0.35_0.80", lambda b: 0.35 <= float(b.ind.get("swing_pos") or -1) <= 0.80),
    _f("ema_atr_le_1.0", lambda b: float(b.ind.get("ema_atr") or 99) <= 1.0),
    _f("ema_atr_le_0.8", lambda b: float(b.ind.get("ema_atr") or 99) <= 0.8),
    _f("room_ge_0.8", lambda b: float(b.ind.get("headroom_up_atr") or 0) >= 0.8),
    _f("room_ge_1.0", lambda b: float(b.ind.get("headroom_up_atr") or 0) >= 1.0),
    _f("room_ge_1.2", lambda b: float(b.ind.get("headroom_up_atr") or 0) >= 1.2),
    _f("not_inside_sr", lambda b: not bool(b.ind.get("inside_sr_zone"))),
    _f("adx_30_45", lambda b: 30 <= float(b.ind.get("adx") or 0) <= 45),
    _f("adx_30_50", lambda b: 30 <= float(b.ind.get("adx") or 0) <= 50),
    _f("adx_ge_32", lambda b: float(b.ind.get("adx") or 0) >= 32),
    _f("chg_ge_0.004", lambda b: float(b.ind.get("change_pct") or 0) >= 0.004),
    _f("chg_0.003_0.015", lambda b: 0.003 <= float(b.ind.get("change_pct") or 0) <= 0.015),
    _f("htf5_up", lambda b: str(b.ind.get("htf5") or "") == "up"),
    _f("htf15_up", lambda b: str(b.ind.get("htf15") or "") == "up"),
    _f(
        "htf_both_up",
        lambda b: str(b.ind.get("htf5") or "") == "up"
        and str(b.ind.get("htf15") or "") == "up",
    ),
    _f(
        "htf5_up_or_flat",
        lambda b: str(b.ind.get("htf5") or "") in {"up", "unavailable", "sideways", ""},
    ),
]


def collect_up_bars(*, force: bool, step: int) -> tuple[list[UpBar], float]:
    hist = fetch_histories(force=force, max_age_s=48 * 3600)
    bars: list[UpBar] = []
    pair_hours = 0.0
    for ticker, df in hist.items():
        n = len(df)
        for i in range(MIN_WARM, n - 1, step):
            pair_hours += step / 60.0
            w = df.iloc[max(0, i + 1 - EVAL_WINDOW) : i + 1]
            if len(w) < MIN_FT_1M_BARS:
                continue
            r = evaluate_ft_setups(
                w, shortlist_rank=True, enabled_setups={"trend_pullback"}
            )
            if r.setup_id != "trend_pullback" or r.trend != "up":
                continue
            entry = float(df["Close"].iloc[i])
            nxt = float(df["Close"].iloc[i + 1])
            ind = dict(r.indicators or {})
            # Ensure room fields present (sr_context embeds into indicators)
            bars.append(
                UpBar(
                    ticker=ticker,
                    i=i,
                    win=nxt > entry,
                    quality=float(r.quality or 0),
                    failed=frozenset(r.block_tags or []),
                    ind=ind,
                )
            )
    return bars, pair_hours


def score(bars: list[UpBar], pred: FilterFn) -> dict[str, Any]:
    hits = [b for b in bars if pred(b)]
    n = len(hits)
    w = sum(1 for b in hits if b.win)
    wr = (100.0 * w / n) if n else None
    return {
        "n": n,
        "wins": w,
        "wr_pct": round(wr, 1) if wr is not None else None,
        "edge_vs_be": round(wr - PAYOUT_BE, 1) if wr is not None else None,
    }


def combine(*fns: FilterFn) -> FilterFn:
    def _all(b: UpBar) -> bool:
        return all(fn(b) for fn in fns)

    return _all


def run_lab(*, force: bool, step: int, min_n: int) -> dict[str, Any]:
    console.print(
        Panel(
            "[bold]UP-only lab[/]\n"
            "Collect trend UP bars → sweep filters → rank by WR (n≥min)",
            border_style="cyan",
        )
    )
    bars, pair_hours = collect_up_bars(force=force, step=step)
    console.print(
        f"UP stacked-EMA bars: [cyan]{len(bars)}[/] · pair-hours≈{pair_hours:.0f}"
    )

    # Universe for "tighten from baseline qualify"
    baseline = [b for b in bars if len(b.failed) == 0]
    # Broader: pass structural core (ema already true) ignoring soft fails —
    # use bars that fail at most room / edge / rsi / macd so filters can recover
    soft = {
        "sr_room_0.6atr",
        "sr_room_1.0atr",
        "not_edge_chase",
        "directional_rsi",
        "directional_macd",
        "signed_move",
        "rejection_or_stoch_turn",
        "matching_candle",
    }
    near = [b for b in bars if b.failed <= soft]

    fmap = dict(FILTERS)
    singles: list[dict[str, Any]] = []

    # Baseline qualify
    base_sc = score(bars, fmap["baseline_all_checks"])
    singles.append({"name": "baseline_qualify", "on": "all_up_bars", **base_sc})

    # Each extra filter applied ON TOP of baseline qualify
    for name, fn in FILTERS:
        if name == "baseline_all_checks":
            continue
        sc = score(baseline, fn)
        singles.append({"name": f"base+{name}", "on": "baseline", **sc})

    # Each filter alone on near-miss pool (failed ⊆ soft) requiring also core
    # structural checks already encoded in failed set emptiness for hard ones
    hard_ok = [
        b
        for b in near
        if not (
            b.failed
            & {
                "ema_stack",
                "adx_30_60",
                "pullback_tight",
                "htf_not_opposing",
            }
        )
    ]
    for name, fn in FILTERS:
        if name == "baseline_all_checks":
            continue
        sc = score(hard_ok, fn)
        singles.append({"name": f"hard+{name}", "on": "hard_ok", **sc})

    # Hand-picked combo packs (asymmetric UP recipes)
    recipes: list[tuple[str, FilterFn]] = [
        (
            "up_v1_reject_rsi55_swing75_room1",
            combine(
                fmap["baseline_all_checks"],
                fmap["reject"],
                fmap["rsi_ge_55"],
                fmap["swing_le_0.75"],
                fmap["room_ge_1.0"],
            ),
        ),
        (
            "up_v2_reject_rsi55_htf5_swing85",
            combine(
                fmap["baseline_all_checks"],
                fmap["reject"],
                fmap["rsi_ge_55"],
                fmap["htf5_up"],
                fmap["swing_le_0.85"],
            ),
        ),
        (
            "up_v3_macd_accel_rsi52_swing75_room08",
            combine(
                fmap["baseline_all_checks"],
                fmap["macd_pos_accel"],
                fmap["rsi_ge_52"],
                fmap["swing_le_0.75"],
                fmap["room_ge_0.8"],
            ),
        ),
        (
            "up_v4_reject_htf_both_swing75",
            combine(
                fmap["baseline_all_checks"],
                fmap["reject"],
                fmap["htf_both_up"],
                fmap["swing_le_0.75"],
            ),
        ),
        (
            "up_v5_reject_rsi55_ema1_adx45",
            combine(
                fmap["baseline_all_checks"],
                fmap["reject"],
                fmap["rsi_ge_55"],
                fmap["ema_atr_le_1.0"],
                fmap["adx_30_45"],
            ),
        ),
        (
            "up_v6_reject_rsi52_68_swing65_room1_macd",
            combine(
                fmap["baseline_all_checks"],
                fmap["reject"],
                fmap["rsi_52_68"],
                fmap["swing_le_0.65"],
                fmap["room_ge_1.0"],
                fmap["macd_pos"],
            ),
        ),
        (
            "up_v7_hard_reject_rsi55_htf5_swing75_room1",
            combine(
                lambda b: not (
                    b.failed
                    & {
                        "ema_stack",
                        "adx_30_60",
                        "pullback_tight",
                        "htf_not_opposing",
                        "matching_candle",
                    }
                ),
                fmap["reject"],
                fmap["rsi_ge_55"],
                fmap["htf5_up"],
                fmap["swing_le_0.75"],
                fmap["room_ge_1.0"],
                fmap["macd_pos"],
                fmap["chg_0.003_0.015"],
            ),
        ),
        (
            "up_v8_hard_reject_rsi55_swing75_not_inside",
            combine(
                lambda b: not (
                    b.failed
                    & {
                        "ema_stack",
                        "adx_30_60",
                        "pullback_tight",
                        "htf_not_opposing",
                    }
                ),
                fmap["reject"],
                fmap["rsi_ge_55"],
                fmap["swing_le_0.75"],
                fmap["not_inside_sr"],
                fmap["room_ge_0.8"],
            ),
        ),
    ]

    # Pair combos of top single lifts on baseline
    base_lifts = sorted(
        [s for s in singles if s["on"] == "baseline" and (s["n"] or 0) >= min_n],
        key=lambda s: (s["wr_pct"] or 0, s["n"]),
        reverse=True,
    )[:8]
    top_names = [s["name"].replace("base+", "") for s in base_lifts]
    for a, b in combinations(top_names, 2):
        if a not in fmap or b not in fmap:
            continue
        recipes.append(
            (
                f"base+{a}+{b}",
                combine(fmap["baseline_all_checks"], fmap[a], fmap[b]),
            )
        )
    for a, b, c in combinations(top_names[:6], 3):
        recipes.append(
            (
                f"base+{a}+{b}+{c}",
                combine(fmap["baseline_all_checks"], fmap[a], fmap[b], fmap[c]),
            )
        )

    recipe_rows = []
    for name, fn in recipes:
        sc = score(bars, fn)
        recipe_rows.append({"name": name, **sc})

    def rank_key(r: dict[str, Any]) -> tuple:
        n = r["n"] or 0
        wr = r["wr_pct"] or 0
        # Prefer clearing BE with usable n; then WR; then n
        clears = 1 if n >= min_n and wr >= PAYOUT_BE else 0
        return (clears, wr, n)

    viable = sorted(
        [r for r in recipe_rows + singles if (r["n"] or 0) >= min_n],
        key=rank_key,
        reverse=True,
    )
    starved = sorted(
        [r for r in recipe_rows if 5 <= (r["n"] or 0) < min_n and (r["wr_pct"] or 0) >= 60],
        key=lambda r: (r["wr_pct"] or 0, r["n"] or 0),
        reverse=True,
    )[:10]

    report = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "pair_hours": round(pair_hours, 1),
        "up_bars": len(bars),
        "baseline_qualify_n": len(baseline),
        "baseline": base_sc,
        "payout_be_pct": PAYOUT_BE,
        "min_n": min_n,
        "step": step,
        "top_viable": viable[:25],
        "high_wr_low_n": starved,
        "singles_on_baseline": sorted(
            [s for s in singles if s["on"] == "baseline"],
            key=lambda s: (s["wr_pct"] or 0, s["n"] or 0),
            reverse=True,
        )[:20],
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print(report)
    return report


def _print(report: dict[str, Any]) -> None:
    console.print(
        f"Baseline UP qualify: n={report['baseline']['n']} "
        f"WR={report['baseline']['wr_pct']}% "
        f"(edge {report['baseline']['edge_vs_be']:+} vs {PAYOUT_BE}% BE)"
    )
    t = Table(title=f"Top UP configs (n≥{report['min_n']})")
    t.add_column("Config")
    t.add_column("n", justify="right")
    t.add_column("WR%", justify="right")
    t.add_column("vs BE", justify="right")
    for r in report["top_viable"][:15]:
        edge = r.get("edge_vs_be")
        t.add_row(
            r["name"][:56],
            str(r["n"]),
            "—" if r["wr_pct"] is None else f"{r['wr_pct']:.1f}",
            "—" if edge is None else f"{edge:+.1f}",
        )
    console.print(t)
    if report["high_wr_low_n"]:
        t2 = Table(title="High WR but thin n (watch, don't trust yet)")
        t2.add_column("Config")
        t2.add_column("n", justify="right")
        t2.add_column("WR%", justify="right")
        for r in report["high_wr_low_n"][:8]:
            t2.add_row(r["name"][:56], str(r["n"]), f"{r['wr_pct']:.1f}")
        console.print(t2)
    console.print(f"[dim]Wrote {OUT.name}[/]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force-fetch", action="store_true")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--min-n", type=int, default=25)
    args = ap.parse_args()
    run_lab(force=args.force_fetch, step=max(1, args.step), min_n=args.min_n)


if __name__ == "__main__":
    main()
