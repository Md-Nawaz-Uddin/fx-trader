# AI-Generated Code - 2026-09-14 - Claude Opus 4.6
"""
Is there an edge here at all?

Three questions that must be answered before tuning any filter:

  1. Is our settled DEMO record distinguishable from a coin flip?
  2. Are the "patterns" we mine stronger than patterns mined from
     shuffled (signal-free) copies of the same data?
  3. Does the underlying 1m tape carry any directional memory?

Question 2 is the one that kills most trading research. If you test
hundreds of indicator buckets, some will show 65%+ by luck alone. The
shuffle control measures exactly how much luck to expect, so a mined
rule only counts if it beats its own noise floor.

  .venv/bin/python ft_edge_test.py
  .venv/bin/python ft_edge_test.py --shuffles 500
"""

from __future__ import annotations

import argparse
import json
import random
import warnings
from datetime import datetime, timezone
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ft_sim_accuracy import load_demo_trades
from ft_validation import breakeven_wr, expectancy_per_1, wilson_lower

warnings.filterwarnings("ignore", category=RuntimeWarning)

console = Console()
ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "ft_edge_test.json"
OTC_CACHE = ROOT / ".ot_bt_cache"
FX_CACHE = ROOT / "forex" / ".ot_fx_cache"
PAYOUT_PCT = 85.0

# Indicator fields mined from the place-time snapshot.
MINE_FIELDS = (
    "adx",
    "rsi14",
    "rsi5",
    "rsi4",
    "stoch_k",
    "ema_atr",
    "macd_sign",
    "abs_chg",
    "entry_second",
    "sr_zone_count",
)
MIN_BUCKET_N = 10


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def binomial_two_sided(wins: int, n: int) -> float:
    """Probability of a result this lopsided from a fair coin."""
    if n <= 0:
        return 1.0
    k = min(wins, n - wins)
    tail = sum(comb(n, i) for i in range(0, k + 1))
    return min(1.0, 2.0 * tail / (2.0**n))


def coin_flip_test(trades: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trades)
    wins = sum(1 for t in trades if t["ot_result"] == "win")
    be = breakeven_wr(PAYOUT_PCT)
    return {
        "n": n,
        "wins": wins,
        "wr_pct": round(100.0 * wins / n, 2) if n else 0.0,
        "wilson90_lower_pct": round(wilson_lower(wins, n), 2),
        "breakeven_wr_pct": round(be, 2),
        "expectancy_per_1": round(expectancy_per_1(wins, n, PAYOUT_PCT), 4),
        "p_vs_coin_flip": round(binomial_two_sided(wins, n), 4),
        "beats_breakeven": bool(n and wilson_lower(wins, n) > be),
    }


def _feature_rows(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten place-time indicators into numeric mining rows."""
    rows: list[dict[str, Any]] = []
    for t in trades:
        ind = t.get("indicators") or {}
        if not ind:
            continue
        rows.append(
            {
                "win": t["ot_result"] == "win",
                "adx": float(t.get("adx") or ind.get("adx") or 0.0),
                "rsi14": float(ind.get("rsi14", 50.0)),
                "rsi5": float(ind.get("rsi5", 50.0)),
                "rsi4": float(ind.get("rsi4", 50.0)),
                "stoch_k": float(ind.get("stoch_k", 50.0)),
                "ema_atr": float(ind.get("ema_atr", 0.0)),
                "macd_sign": 1.0 if float(ind.get("macd_hist") or 0.0) > 0 else 0.0,
                "abs_chg": abs(float(t.get("signed_chg") or 0.0)),
                "entry_second": float(t.get("entry_second") or 0.0),
                "sr_zone_count": float(ind.get("sr_zone_count", 0.0)),
            }
        )
    return rows


def _best_bucket(rows: list[dict[str, Any]]) -> tuple[float, dict[str, Any] | None]:
    """Highest win rate over every quantile bucket of every field."""
    best = 0.0
    best_desc: dict[str, Any] | None = None
    for field in MINE_FIELDS:
        series = [r[field] for r in rows]
        if len(set(series)) < 3:
            continue
        cuts = [float(np.percentile(series, q)) for q in (20, 35, 50, 65, 80)]
        for lo in [-np.inf, *cuts]:
            for hi in [*cuts, np.inf]:
                if hi <= lo:
                    continue
                sub = [r for r in rows if lo <= r[field] < hi]
                if len(sub) < MIN_BUCKET_N:
                    continue
                rate = sum(r["win"] for r in sub) / len(sub)
                if rate > best:
                    best = rate
                    best_desc = {
                        "field": field,
                        "low": None if lo == -np.inf else round(lo, 4),
                        "high": None if hi == np.inf else round(hi, 4),
                        "n": len(sub),
                        "wr_pct": round(100.0 * rate, 2),
                    }
    return best, best_desc


def shuffle_control(
    trades: list[dict[str, Any]],
    *,
    shuffles: int = 200,
    seed: int = 7,
) -> dict[str, Any]:
    """Compare our best mined bucket against the same mining on noise."""
    rows = _feature_rows(trades)
    if len(rows) < 3 * MIN_BUCKET_N:
        return {"usable": False, "n": len(rows)}
    real, desc = _best_bucket(rows)
    rng = random.Random(seed)
    sims: list[float] = []
    labels = [r["win"] for r in rows]
    for _ in range(shuffles):
        rng.shuffle(labels)
        shuffled = [{**r, "win": lab} for r, lab in zip(rows, labels)]
        sims.append(_best_bucket(shuffled)[0])
    arr = np.array(sims)
    p_value = float((arr >= real).mean())
    return {
        "usable": True,
        "n": len(rows),
        "shuffles": shuffles,
        "best_real_wr_pct": round(100.0 * real, 2),
        "best_real_bucket": desc,
        "noise_mean_wr_pct": round(100.0 * float(arr.mean()), 2),
        "noise_p95_wr_pct": round(100.0 * float(np.percentile(arr, 95)), 2),
        "noise_max_wr_pct": round(100.0 * float(arr.max()), 2),
        "p_value": round(p_value, 4),
        "signal_found": bool(p_value < 0.05),
    }


def _load_bars(cache_dir: Path) -> dict[str, pd.Series]:
    out: dict[str, pd.Series] = {}
    if not cache_dir.is_dir():
        return out
    for path in cache_dir.glob("*.json"):
        if path.name.startswith("_"):
            continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not rows:
            continue
        df = pd.DataFrame(rows)
        col = "Close" if "Close" in df.columns else "close"
        if col not in df.columns or "ts" not in df.columns:
            continue
        df.index = pd.to_datetime(df["ts"], unit="s", utc=True)
        out[path.stem] = df.sort_index()[col].astype(float)
    return out


def tape_memory(cache_dir: Path, label: str) -> dict[str, Any]:
    """Does the 1m tape repeat its own direction more often than chance?"""
    series = _load_bars(cache_dir)
    autocorrs: list[float] = []
    pooled: list[int] = []
    for close in series.values():
        ret = close.pct_change().dropna()
        if len(ret) < 200:
            continue
        ac = ret.autocorr(1)
        if ac is not None and np.isfinite(ac):
            autocorrs.append(float(ac))
        direction = np.sign(ret.to_numpy())
        direction = direction[direction != 0]
        if len(direction) > 2:
            pooled.extend((direction[1:] == direction[:-1]).astype(int).tolist())
    if not pooled:
        return {"label": label, "usable": False, "pairs": len(series)}
    arr = np.array(pooled)
    p = float(arr.mean())
    ci = 1.96 * float(np.sqrt(p * (1 - p) / len(arr)))
    best = max(p, 1 - p)
    be = breakeven_wr(PAYOUT_PCT)
    return {
        "label": label,
        "usable": True,
        "pairs": len(series),
        "bars": int(len(arr)),
        "lag1_autocorr": round(float(np.mean(autocorrs)), 5) if autocorrs else None,
        "p_next_same_dir": round(p, 4),
        "ci95": round(ci, 4),
        "best_naive_wr_pct": round(100.0 * best, 2),
        "breakeven_wr_pct": round(be, 2),
        "beats_breakeven": bool(100.0 * (best - ci) > be),
    }


def run(*, shuffles: int = 200) -> dict[str, Any]:
    trades = load_demo_trades()
    new_engine = [
        t for t in trades if t.get("setup_id") in {"ot_rsi_law", "ot_jp_trend"}
    ]
    report = {
        "generated_at": _now(),
        "payout_pct": PAYOUT_PCT,
        "all_demo": coin_flip_test(trades),
        "new_engine": coin_flip_test(new_engine),
        "by_setup": {},
        "shuffle_control": shuffle_control(new_engine, shuffles=shuffles),
        "tape": [
            tape_memory(OTC_CACHE, "OTC Fixed Time"),
            tape_memory(FX_CACHE, "Spot Forex/CFD"),
        ],
    }
    by_setup: dict[str, list[dict[str, Any]]] = {}
    for t in trades:
        by_setup.setdefault(t.get("setup_id") or "legacy", []).append(t)
    report["by_setup"] = {
        name: coin_flip_test(xs) for name, xs in sorted(by_setup.items())
    }

    edge = (
        report["all_demo"]["beats_breakeven"]
        or report["shuffle_control"].get("signal_found", False)
        or any(t.get("beats_breakeven") for t in report["tape"])
    )
    report["edge_found"] = bool(edge)
    report["verdict"] = (
        "An edge cleared its noise floor — worth tuning further."
        if edge
        else (
            "No edge at any level. Mined patterns are weaker than the noise "
            "floor, and the 1m tape has no directional memory. No filter can "
            "reach breakeven here; more sessions will not change this."
        )
    )
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print(report: dict[str, Any]) -> None:
    a = report["all_demo"]
    console.print(
        Panel(
            f"Settled DEMO {a['wins']}/{a['n']} = {a['wr_pct']:.2f}% · "
            f"need {a['breakeven_wr_pct']:.2f}% to break even\n"
            f"Chance of this from a coin flip: p = {a['p_vs_coin_flip']:.3f}\n"
            f"{report['verdict']}",
            title="Edge test",
            border_style="cyan" if report["edge_found"] else "red",
        )
    )

    t1 = Table(title="Win rate by setup lane", box=None)
    t1.add_column("Setup")
    t1.add_column("WR", justify="right")
    t1.add_column("n", justify="right")
    t1.add_column("Wilson90 low", justify="right")
    t1.add_column("EV/$1", justify="right")
    for name, row in report["by_setup"].items():
        t1.add_row(
            name,
            f"{row['wr_pct']:.1f}%",
            str(row["n"]),
            f"{row['wilson90_lower_pct']:.1f}%",
            f"{row['expectancy_per_1']:+.3f}",
        )
    console.print(t1)

    s = report["shuffle_control"]
    if s.get("usable"):
        console.print(
            Panel(
                f"Best pattern mined from REAL results: "
                f"{s['best_real_wr_pct']:.1f}%\n"
                f"Same mining on {s['shuffles']} SHUFFLED copies: "
                f"mean {s['noise_mean_wr_pct']:.1f}% · "
                f"p95 {s['noise_p95_wr_pct']:.1f}% · "
                f"max {s['noise_max_wr_pct']:.1f}%\n"
                f"p = {s['p_value']:.3f} — "
                + (
                    "beats the noise floor."
                    if s["signal_found"]
                    else "does NOT beat the noise floor. Any rule fitted here is luck."
                ),
                title="Multiple-comparison control",
                border_style="yellow",
            )
        )

    t2 = Table(title="Does the 1m tape repeat its own direction?", box=None)
    t2.add_column("Tape")
    t2.add_column("Bars", justify="right")
    t2.add_column("Lag-1 autocorr", justify="right")
    t2.add_column("P(next same dir)", justify="right")
    t2.add_column("Best naive WR", justify="right")
    for row in report["tape"]:
        if not row.get("usable"):
            continue
        ac = row["lag1_autocorr"]
        t2.add_row(
            row["label"],
            f"{row['bars']:,}",
            f"{ac:+.4f}" if ac is not None else "—",
            f"{row['p_next_same_dir']:.4f} ±{row['ci95']:.4f}",
            f"{row['best_naive_wr_pct']:.2f}%",
        )
    console.print(t2)
    console.print(
        f"[dim]0.5000 means no memory. Fixed Time needs "
        f"{report['all_demo']['breakeven_wr_pct']:.2f}% just to break even.[/]"
    )
    console.print(f"[dim]Wrote {OUT_PATH}[/]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Edge test for 1m Fixed Time")
    ap.add_argument("--shuffles", type=int, default=200)
    args = ap.parse_args()
    _print(run(shuffles=args.shuffles))
