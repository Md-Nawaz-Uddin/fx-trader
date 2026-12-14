# AI-Generated Code - 2026-09-14 - Cursor Grok 4.6
"""
Compare 1m Fixed Time simulations to settled DEMO tickets.

Three questions, in order:

  1. Do we understand Olymp settlement?  (curs_open / curs_close vs result)
  2. Does the bar-close backtest settle the same way as those tickets?
  3. Which DEMO slices hold on a chronological split?  (not the sim)

The labeled set is ft_auto_trade.jsonl (DEMO only). Candle overlap uses
.ot_bt_cache when the place time falls inside a cached pair.

  .venv/bin/python ft_sim_accuracy.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ft_validation import breakeven_wr, expectancy_per_1

console = Console()
ROOT = Path(__file__).resolve().parent
AUTO_LOG = ROOT / "ft_auto_trade.jsonl"
CACHE_DIR = ROOT / ".ot_bt_cache"
OUT_PATH = ROOT / "ft_sim_accuracy.json"
PAYOUT_PCT = 85.0


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _ticker(pair: str) -> str:
    return (pair or "").replace("_OTC", "").replace("/", "")


def _settle(action: str, entry: float, exit_: float) -> str:
    if exit_ == entry:
        return "loss"
    went_up = exit_ > entry
    act = action.upper()
    if (act == "UP" and went_up) or (act == "DOWN" and not went_up):
        return "win"
    return "loss"


def _wr(outcomes: list[str]) -> dict[str, Any]:
    n = len(outcomes)
    wins = sum(1 for x in outcomes if x == "win")
    return {
        "n": n,
        "wins": wins,
        "losses": n - wins,
        "wr_pct": round(100.0 * wins / n, 2) if n else 0.0,
        "expectancy_per_1": round(expectancy_per_1(wins, n, PAYOUT_PCT), 4) if n else 0.0,
    }


def load_demo_trades() -> list[dict[str, Any]]:
    if not AUTO_LOG.is_file():
        return []
    rows = [
        json.loads(line)
        for line in AUTO_LOG.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    places = {
        str(r["trade_id"]): r
        for r in rows
        if r.get("event") == "place_ok" and r.get("trade_id")
    }
    out: list[dict[str, Any]] = []
    for r in rows:
        if r.get("event") != "result" or r.get("group") not in (None, "demo"):
            continue
        place = places.get(str(r.get("trade_id")))
        if not place:
            continue
        o, c = r.get("curs_open"), r.get("curs_close")
        if o is None or c is None:
            continue
        reason = (place.get("reason") or "").lower()
        pair = str(r.get("pair") or place.get("pair") or "")
        ticker = _ticker(pair)
        signed = float(place.get("change_pct") or 0.0)
        adx_raw = place.get("adx")
        try:
            adx = float(adx_raw) if adx_raw is not None and str(adx_raw) != "" else None
        except (TypeError, ValueError):
            adx = None
        out.append(
            {
                "trade_id": str(r.get("trade_id")),
                "journal_id": place.get("journal_id"),
                "place_ts": place["ts_utc"],
                "result_ts": r.get("ts_utc"),
                "pair": pair,
                "ticker": ticker,
                "base": ticker[:3],
                "action": str(r.get("action") or place.get("action") or "").upper(),
                "ot_result": str(r.get("result") or "").lower(),
                "curs_open": float(o),
                "curs_close": float(c),
                "live_price": (
                    float(place["live_price"])
                    if place.get("live_price") is not None
                    else None
                ),
                "score": float(place["score"]) if place.get("score") is not None else None,
                "signed_chg": signed,
                "change_pct": abs(signed),
                "abs_chg": abs(signed),
                "adx": adx,
                "setup_id": place.get("setup_id") or "",
                "policy": place.get("policy") or "",
                "indicators": place.get("indicators") or {},
                "entry_second": place.get("entry_second"),
                "hour": int(place["ts_utc"][11:13]),
                "duration": int(r.get("duration") or 60),
                "ema_stack": "ema stack" in reason,
                "reason": reason,
            }
        )
    return out


def load_cache() -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if not CACHE_DIR.is_dir():
        return out
    for path in CACHE_DIR.glob("*.json"):
        if path.name.startswith("_"):
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.index = pd.to_datetime(df["ts"], unit="s", utc=True)
        df = df.sort_index()
        out[path.stem] = df
    return out


def _bar_close(df: pd.DataFrame, ts: pd.Timestamp) -> float | None:
    if ts not in df.index:
        return None
    return float(df.loc[ts, "Close"])


def settlement_audit(trades: list[dict[str, Any]]) -> dict[str, Any]:
    ok = bad = ties = 0
    for t in trades:
        pred = _settle(t["action"], t["curs_open"], t["curs_close"])
        if t["curs_open"] == t["curs_close"]:
            ties += 1
        if pred == t["ot_result"]:
            ok += 1
        else:
            bad += 1
    n = ok + bad
    live_px_ok = live_px_bad = 0
    slips: list[float] = []
    for t in trades:
        lp = t.get("live_price")
        if lp is None:
            continue
        slips.append(abs(lp - t["curs_open"]))
        pred = _settle(t["action"], lp, t["curs_close"])
        if pred == t["ot_result"]:
            live_px_ok += 1
        else:
            live_px_bad += 1
    return {
        "ot_tick_model": {
            "n": n,
            "match": ok,
            "disagree": bad,
            "ties": ties,
            "match_pct": round(100.0 * ok / n, 2) if n else 0.0,
        },
        "place_live_price_vs_curs_close": {
            "n": live_px_ok + live_px_bad,
            "match": live_px_ok,
            "disagree": live_px_bad,
            "match_pct": (
                round(100.0 * live_px_ok / (live_px_ok + live_px_bad), 2)
                if (live_px_ok + live_px_bad)
                else 0.0
            ),
        },
        "slip_live_vs_curs_open": {
            "n": len(slips),
            "exact": sum(1 for x in slips if x == 0.0),
            "mean_abs": round(float(sum(slips) / len(slips)), 8) if slips else 0.0,
        },
    }


def bar_close_audit(
    trades: list[dict[str, Any]],
    cache: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    models = {
        "backtest_place_bar_vs_next": [0, 0, 0],
        "last_closed_vs_place_bar": [0, 0, 0],
        "ot_open_vs_expiry_bar_close": [0, 0, 0],
    }
    if cache:
        cmin = min(df.index.min() for df in cache.values())
        cmax = max(df.index.max() for df in cache.values())
        cache_span = {"from": str(cmin), "to": str(cmax), "pairs": len(cache)}
    else:
        cache_span = {"from": None, "to": None, "pairs": 0}

    inside = 0
    for t in trades:
        place_ts = pd.Timestamp(t["place_ts"], tz="UTC")
        df = cache.get(t["ticker"])
        if df is not None and not df.empty and df.index.min() <= place_ts <= df.index.max():
            inside += 1
        place_min = place_ts.floor("min")
        exp_min = (place_ts + pd.Timedelta(seconds=t["duration"])).floor("min")
        last_closed = place_min - pd.Timedelta(minutes=1)

        checks = {
            "backtest_place_bar_vs_next": (
                _bar_close(df, place_min) if df is not None else None,
                _bar_close(df, place_min + pd.Timedelta(minutes=1)) if df is not None else None,
            ),
            "last_closed_vs_place_bar": (
                _bar_close(df, last_closed) if df is not None else None,
                _bar_close(df, place_min) if df is not None else None,
            ),
            "ot_open_vs_expiry_bar_close": (
                t["curs_open"],
                _bar_close(df, exp_min) if df is not None else None,
            ),
        }
        for name, (entry, exit_) in checks.items():
            if entry is None or exit_ is None:
                models[name][2] += 1
                continue
            pred = _settle(t["action"], entry, exit_)
            if pred == t["ot_result"]:
                models[name][0] += 1
            else:
                models[name][1] += 1

    out_models = {}
    for name, (match, disagree, skip) in models.items():
        n = match + disagree
        out_models[name] = {
            "n": n,
            "match": match,
            "disagree": disagree,
            "skip": skip,
            "match_pct": round(100.0 * match / n, 2) if n else 0.0,
        }
    return {
        "cache": cache_span,
        "demo_in_cache_window": inside,
        "demo_total": len(trades),
        "models": out_models,
    }


def daily_wr(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_day: dict[str, list[str]] = defaultdict(list)
    for t in trades:
        by_day[t["place_ts"][:10]].append(t["ot_result"])
    return [{"day": day, **_wr(xs)} for day, xs in sorted(by_day.items())]


def walk_forward(trades: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(trades, key=lambda t: t["place_ts"])
    if len(ordered) < 20:
        return []
    cut = len(ordered) // 2
    train, test = ordered[:cut], ordered[cut:]
    rules = {
        "all": lambda t: True,
        "DOWN only": lambda t: t["action"] == "DOWN",
        "block UP score>=95": lambda t: not (
            t["action"] == "UP" and (t.get("score") or 0) >= 95
        ),
        "chg 0.0035-0.008": lambda t: 0.0035 <= t["change_pct"] < 0.008,
        "block GBP+AUD base": lambda t: t["ticker"][:3] not in {"GBP", "AUD"},
        "block GBP/AUD + high-score UP": lambda t: t["ticker"][:3] not in {"GBP", "AUD"}
        and not (t["action"] == "UP" and (t.get("score") or 0) >= 95),
        "DOWN + chg 0.0035-0.008": lambda t: t["action"] == "DOWN"
        and 0.0035 <= t["change_pct"] < 0.008,
    }

    def pack(name: str, fn):
        tr = [t["ot_result"] for t in train if fn(t)]
        te = [t["ot_result"] for t in test if fn(t)]
        return {
            "rule": name,
            "train": _wr(tr),
            "test": _wr(te),
        }

    return [pack(name, fn) for name, fn in rules.items()]


def run() -> dict[str, Any]:
    trades = load_demo_trades()
    cache = load_cache()
    live = _wr([t["ot_result"] for t in trades])
    report = {
        "generated_at": _now(),
        "payout_pct": PAYOUT_PCT,
        "breakeven_wr_pct": round(breakeven_wr(PAYOUT_PCT), 2),
        "live_demo": {
            **live,
            "first_place": trades[0]["place_ts"] if trades else None,
            "last_place": trades[-1]["place_ts"] if trades else None,
        },
        "settlement": settlement_audit(trades),
        "bar_close_vs_demo": bar_close_audit(trades, cache),
        "daily": daily_wr(trades),
        "walk_forward": walk_forward(trades),
        "verdict": "",
    }
    tick_pct = report["settlement"]["ot_tick_model"]["match_pct"]
    bar_n = report["bar_close_vs_demo"]["models"]["backtest_place_bar_vs_next"]["n"]
    bar_pct = report["bar_close_vs_demo"]["models"]["backtest_place_bar_vs_next"][
        "match_pct"
    ]
    if tick_pct == 100.0 and bar_n < 40:
        report["verdict"] = (
            "OT tick settlement is exact. Bar-close backtest overlap is too "
            "small to treat sim WR as a substitute for DEMO tickets. "
            "Research on the settled DEMO log, not on 75% sim targets."
        )
    elif tick_pct == 100.0 and bar_pct >= 90:
        report["verdict"] = (
            "OT tick settlement is exact and bar-close usually agrees. "
            "Sims can expand volume; still confirm filters on DEMO OOS."
        )
    else:
        report["verdict"] = (
            "Do not chase a high sim WR until bar-close match is measured "
            "on a larger overlap. Use settled DEMO tickets as ground truth."
        )
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _print(report: dict[str, Any]) -> None:
    live = report["live_demo"]
    be = report["breakeven_wr_pct"]
    console.print(
        Panel(
            f"Settled DEMO {live['wins']}W / {live['losses']}L · "
            f"WR {live['wr_pct']:.1f}% · EV {live['expectancy_per_1']:+.3f}R\n"
            f"Breakeven at {report['payout_pct']:.0f}% payout is {be:.1f}%.\n"
            f"{report['verdict']}",
            title="1m sim vs DEMO accuracy",
            border_style="cyan",
        )
    )
    st = report["settlement"]
    t = Table(title="Settlement model vs Olymp result", box=None)
    t.add_column("Model")
    t.add_column("Match", justify="right")
    t.add_column("n", justify="right")
    t.add_column("Disagree", justify="right")
    t.add_row(
        "OT curs_open → curs_close (true settle)",
        f"{st['ot_tick_model']['match_pct']:.1f}%",
        str(st["ot_tick_model"]["n"]),
        str(st["ot_tick_model"]["disagree"]),
    )
    t.add_row(
        "place live_price → curs_close",
        f"{st['place_live_price_vs_curs_close']['match_pct']:.1f}%",
        str(st["place_live_price_vs_curs_close"]["n"]),
        str(st["place_live_price_vs_curs_close"]["disagree"]),
    )
    console.print(t)

    b = report["bar_close_vs_demo"]
    t2 = Table(
        title=f"Bar-close sim vs DEMO (cache {b['cache'].get('from')} → {b['cache'].get('to')})",
        box=None,
    )
    t2.add_column("Model")
    t2.add_column("Match", justify="right")
    t2.add_column("n", justify="right")
    t2.add_column("Skip", justify="right")
    for name, row in b["models"].items():
        t2.add_row(name, f"{row['match_pct']:.1f}%", str(row["n"]), str(row["skip"]))
    console.print(t2)
    console.print(
        f"[dim]DEMO tickets inside cache window: "
        f"{b['demo_in_cache_window']}/{b['demo_total']}[/]"
    )

    t3 = Table(title="Walk-forward on DEMO tickets (first half → second half)", box=None)
    t3.add_column("Rule")
    t3.add_column("Train WR", justify="right")
    t3.add_column("Train n", justify="right")
    t3.add_column("Test WR", justify="right")
    t3.add_column("Test n", justify="right")
    t3.add_column("Test EV", justify="right")
    for row in report["walk_forward"]:
        t3.add_row(
            row["rule"],
            f"{row['train']['wr_pct']:.1f}%",
            str(row["train"]["n"]),
            f"{row['test']['wr_pct']:.1f}%",
            str(row["test"]["n"]),
            f"{row['test']['expectancy_per_1']:+.3f}",
        )
    console.print(t3)
    console.print(f"[dim]Wrote {OUT_PATH}[/]")


if __name__ == "__main__":
    _print(run())
