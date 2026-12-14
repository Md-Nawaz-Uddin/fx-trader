# AI-Generated Code - 2026-11-24 - Claude Fable 5.2
"""One change at a time, judged on bars the idea was not read from.

  python -m forex.trial                          # the book as it stands
  python -m forex.trial --max-cost 0.10          # one change
  python -m forex.trial --tf 1h --classes metal
  python -m forex.trial --sl-atr 2.0 --rr 1.5
  python -m forex.trial --setups ema_pullback,macd_trend

The official tape is cut in two. The newest ``--fit-days`` (120) are where
ideas come from: every table the lab prints is read from them. Everything
older is the check. A change is kept only when it also holds there, with the
whole 90% interval of its expectancy on the right side.

Each trial is a real walk with the runner's decision (``forex.walk``), so a
tighter cost cap or a different stop frees and fills the seat the way live
would. Every run is appended to ``data/fx_trials.jsonl`` and the number of
runs that have read the check bars is printed: twenty looks at the same bars
will find one that "holds" by luck.

Read-only. It places nothing and talks to no broker.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table

from forex import tape
from forex.config import (
    HUNT_MIN_EV_R,
    HUNT_SETUP_IDS,
    HUNT_TF_RULES,
    MAX_COST_R,
    SETUP_IDS,
    TIMEFRAMES,
    TRIALS_PATH,
)
from forex.risk import BASE_PROFILE, StopProfile, is_toxic
from forex.universe import asset_class_for
from forex.walk import prepare_frame, prepare_tape, walk_frame

console = Console()
MIN_CHECK_TRADES = 200
BOOTSTRAPS = 2000


@dataclass(frozen=True)
class Variant:
    """One book: which bars, which setups, what a trade may cost, what stop."""

    name: str
    tf: str = HUNT_TF_RULES[0]
    max_cost_r: float = MAX_COST_R
    setups: tuple[str, ...] = tuple(HUNT_SETUP_IDS)
    classes: tuple[str, ...] = ()
    sl_atr: float | None = None
    rr: float | None = None

    def profile(self) -> StopProfile:
        if self.sl_atr is None and self.rr is None:
            return BASE_PROFILE
        sl = float(self.sl_atr or BASE_PROFILE.sl_atr)
        scale = sl / float(BASE_PROFILE.sl_atr)
        return replace(
            BASE_PROFILE,
            name="trial",
            sl_atr=sl,
            rr=float(self.rr or BASE_PROFILE.rr),
            min_atr_mult=BASE_PROFILE.min_atr_mult * scale,
            max_atr_mult=BASE_PROFILE.max_atr_mult * scale,
        )


def _job(job: tuple) -> dict[str, list[tuple]]:
    ticker, df, variants = job
    tp = prepare_tape(ticker, df)
    frames: dict[str, Any] = {}
    klass = asset_class_for(ticker)
    out: dict[str, list[tuple]] = {}
    for v in variants:
        if v.classes and klass not in v.classes:
            continue
        if v.tf not in frames:
            spec = next(s for s in TIMEFRAMES if s["rule"] == v.tf)
            frames[v.tf] = prepare_frame(df, spec)
        frame = frames[v.tf]
        if frame is None:
            continue
        rows: list[tuple] = []
        for setup_id in v.setups:
            for t in walk_frame(
                tp, frame, setup_id, max_cost_r=v.max_cost_r, profile=v.profile()
            ):
                rows.append((t["entry_ts"], t["r"], t["cost_r"], t["result"], klass))
        out[v.name] = rows
    return out


def walk_variants(
    histories: dict[str, pd.DataFrame],
    variants: list[Variant],
    *,
    workers: int | None = None,
) -> dict[str, pd.DataFrame]:
    """Every variant's trades on the whole tape, one frame per variant."""
    jobs = [
        (ticker, df, variants)
        for ticker, df in sorted(histories.items(), key=lambda kv: -len(kv[1]))
        if not is_toxic(ticker) and df is not None and len(df) > 0
    ]
    parts: dict[str, list[tuple]] = {v.name: [] for v in variants}
    n_workers = workers if workers is not None else min(6, max(1, (os.cpu_count() or 2) - 2))
    if n_workers <= 1 or len(jobs) < 2:
        for part in map(_job, jobs):
            for name, rows in part.items():
                parts[name].extend(rows)
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for part in pool.map(_job, jobs):
                for name, rows in part.items():
                    parts[name].extend(rows)
    out: dict[str, pd.DataFrame] = {}
    for name, rows in parts.items():
        d = pd.DataFrame(rows, columns=["entry_ts", "r", "cost_r", "result", "klass"])
        d["ts"] = (
            pd.to_datetime(d["entry_ts"], utc=True).dt.as_unit("s").astype("int64")
            if len(d)
            else pd.Series(dtype="int64")
        )
        out[name] = d.drop(columns=["entry_ts"])
    return out


def score(d: pd.DataFrame, *, seed: int = 7) -> dict[str, Any]:
    """Expectancy of a set of trades with a 90% interval.

    The interval resamples whole days, because trades of one day rise and
    fall together; resampling single trades would make it look tighter than
    it is.
    """
    n = int(len(d))
    if n == 0:
        return {"n": 0}
    r = d["r"].to_numpy(dtype=float)
    cost = d["cost_r"].to_numpy(dtype=float)
    day = d["ts"].to_numpy(dtype="int64") // 86400
    _, inv = np.unique(day, return_inverse=True)
    sums = np.bincount(inv, weights=r)
    counts = np.bincount(inv).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(sums), size=(BOOTSTRAPS, len(sums)))
    means = sums[pick].sum(axis=1) / np.maximum(1.0, counts[pick].sum(axis=1))
    lo, hi = np.percentile(means, [5, 95])
    return {
        "n": n,
        "days": int(len(sums)),
        "ev_r": round(float(r.mean()), 4),
        "lo_r": round(float(lo), 4),
        "hi_r": round(float(hi), 4),
        "before_costs_r": round(float((r + cost).mean()), 4),
        "cost_r": round(float(cost.mean()), 4),
        "win_pct": round(float((r > 0.005).mean() * 100.0), 1),
    }


def verdict(check: dict, fit: dict, book_check: dict | None) -> tuple[str, bool]:
    """(what the check bars say, does the change earn a place in the gate)."""
    n = int(check.get("n") or 0)
    if n < MIN_CHECK_TRADES:
        return f"too few trades on the check bars to judge (n={n})", False
    if check["lo_r"] > 0 and check["ev_r"] >= HUNT_MIN_EV_R:
        if (fit.get("ev_r") or 0) > 0:
            return "HOLDS: positive on the check bars with the whole interval above zero", True
        return "positive on the check bars, negative on the newest bars: left out", False
    if book_check and book_check.get("n"):
        if check["lo_r"] > book_check["hi_r"]:
            return "loses less than the book on the check bars, and still loses", False
        if check["hi_r"] < book_check["lo_r"]:
            return "worse than the book on the check bars", False
        return "no measurable difference from the book on the check bars", False
    return "negative on the check bars", False


def split(d: pd.DataFrame, cut_ts: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(check: older than the cut, fit: the newest bars)."""
    older = d["ts"] < cut_ts
    return d[older], d[~older]


def trials_read(path=None) -> int:
    """How many trials have already read the check bars."""
    path = TRIALS_PATH if path is None else path
    try:
        with path.open(encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip())
    except OSError:
        return 0


def run_trial(
    histories: dict[str, pd.DataFrame],
    trial: Variant | None,
    *,
    fit_days: float = 120.0,
    workers: int | None = None,
) -> dict[str, Any]:
    book = Variant(name="book")
    variants = [book] + ([trial] if trial is not None else [])
    taps = walk_variants(histories, variants, workers=workers)
    newest = max(float(df.index[-1].timestamp()) for df in histories.values())
    oldest = min(float(df.index[0].timestamp()) for df in histories.values())
    cut = newest - float(fit_days) * 86400.0
    rows: list[dict[str, Any]] = []

    def add(label: str, d: pd.DataFrame) -> dict[str, Any]:
        chk, fit = split(d, cut)
        row = {"label": label, "check": score(chk), "fit": score(fit)}
        rows.append(row)
        return row

    base = add("book as it stands", taps["book"])
    out: dict[str, Any] = {
        "cut_ts": cut,
        "oldest_ts": oldest,
        "newest_ts": newest,
        "fit_days": fit_days,
        "rows": rows,
    }
    if trial is not None:
        only_classes = replace(trial, name="book", classes=()) == book
        if trial.classes and not only_classes:
            # What the markets alone do, so the other change is read on its own.
            same = taps["book"][taps["book"]["klass"].isin(trial.classes)]
            add(f"book, {'/'.join(trial.classes)} only", same)
        mine = add(trial.name, taps[trial.name])
        text, keep = verdict(mine["check"], mine["fit"], base["check"])
        out.update({"verdict": text, "holds": keep, "trial": asdict(trial)})
    return out


def _cell(s: dict) -> tuple[str, str, str, str]:
    if not s.get("n"):
        return "0", "—", "—", "—"
    return (
        f"{s['n']:,}",
        f"{s['ev_r']:+.3f}  ({s['lo_r']:+.3f} … {s['hi_r']:+.3f})",
        f"{s['before_costs_r']:+.3f}",
        f"{s['cost_r']:.3f}",
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Test one change on bars it was not read from")
    ap.add_argument("--name", default="", help="Label for this trial")
    ap.add_argument("--tf", default="", help="Timeframe: 5min, 15min or 1h")
    ap.add_argument("--max-cost", type=float, default=None, help="Cost cap in R")
    ap.add_argument("--setups", default="", help="Comma list of setups")
    ap.add_argument("--classes", default="", help="Comma list: fx,metal,index,stock,crypto,commodity")
    ap.add_argument("--sl-atr", type=float, default=None, help="Stop distance in ATR")
    ap.add_argument("--rr", type=float, default=None, help="Target in R")
    ap.add_argument("--fit-days", type=float, default=120.0, help="Newest days ideas are read from")
    args = ap.parse_args()

    setups = tuple(s.strip() for s in args.setups.split(",") if s.strip())
    bad = [s for s in setups if s not in SETUP_IDS]
    if bad:
        console.print(f"[red]Unknown setup:[/] {', '.join(bad)} · known: {', '.join(SETUP_IDS)}")
        return
    if args.tf and args.tf not in {s["rule"] for s in TIMEFRAMES}:
        console.print(f"[red]Unknown timeframe:[/] {args.tf}")
        return
    changed = {
        k: v
        for k, v in {
            "tf": args.tf or None,
            "max_cost_r": args.max_cost,
            "setups": setups or None,
            "classes": tuple(c.strip().lower() for c in args.classes.split(",") if c.strip()) or None,
            "sl_atr": args.sl_atr,
            "rr": args.rr,
        }.items()
        if v is not None
    }
    trial = None
    if changed:
        label = args.name or ", ".join(
            f"{k}={'/'.join(v) if isinstance(v, tuple) else v}" for k, v in changed.items()
        )
        trial = Variant(name=label, **changed)

    histories, source = tape.load_lab_histories()
    if not histories:
        console.print("[red]No tape.[/] Run: python -m forex.backfill --days 365")
        return
    t0 = time.time()
    rep = run_trial(histories, trial, fit_days=args.fit_days)
    day = lambda ts: time.strftime("%d %b %Y", time.gmtime(ts))  # noqa: E731
    looks = trials_read()
    console.print(
        f"[cyan]Trial[/] · {source} · {len(histories)} pairs · "
        f"check bars {day(rep['oldest_ts'])} → {day(rep['cut_ts'])} · "
        f"fit bars {day(rep['cut_ts'])} → {day(rep['newest_ts'])} · {time.time() - t0:.0f}s"
    )
    table = Table(box=None)
    for col in ("book", "bars", "trades", "EV in R (90% interval)", "before costs", "cost"):
        table.add_column(col, no_wrap=col != "book")
    for row in rep["rows"]:
        table.add_row(row["label"], "check", *_cell(row["check"]))
        table.add_row("", "fit", *_cell(row["fit"]))
    console.print(table)
    if trial is None:
        console.print(
            "[dim]No change given, so this is the book alone. "
            "Try: python -m forex.trial --max-cost 0.10[/]"
        )
        return
    color = "green" if rep["holds"] else "yellow"
    console.print(f"[{color}]{rep['verdict']}[/]")
    console.print(
        f"[dim]{looks} earlier trial(s) have read these check bars. "
        "A pass here goes to the gate only after a lab rebuild also passes "
        "its own check (python -m forex.test).[/]"
    )
    try:
        TRIALS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TRIALS_PATH.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": int(time.time()),
                        "trial": rep["trial"],
                        "cut_ts": int(rep["cut_ts"]),
                        "verdict": rep["verdict"],
                        "holds": rep["holds"],
                        "rows": rep["rows"],
                    }
                )
                + "\n"
            )
    except OSError:
        pass


if __name__ == "__main__":
    main()
