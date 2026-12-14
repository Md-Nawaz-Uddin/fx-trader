# AI-Generated Code - 2026-08-08 - GPT-5.4
"""
OTC Fixed Time backtester — large-sample filter lab.

Uses Olymp Trade 1m history (same OTC feed), walks bar-by-bar,
simulates 1m UP/DOWN expiry vs next close, ranks variants + slices.

  .venv/bin/python ft_backtest.py --deep --force-fetch
  .venv/bin/python ft_backtest.py --loop 20

Writes:
  ft_backtest_leaderboard.jsonl
  ft_backtest_trades.jsonl       (--deep: every sim tap)
  .ot_bt_cache/
"""

from __future__ import annotations

import argparse
import json
import math
import time
import warnings
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ft_validation import (
    breakeven_wr,
    calendar_split,
    dedupe_episodes,
    summarize,
)

warnings.filterwarnings("ignore", category=FutureWarning)

console = Console()
ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".ot_bt_cache"
LEADERBOARD = ROOT / "ft_backtest_leaderboard.jsonl"
TRADES_PATH = ROOT / "ft_backtest_trades.jsonl"
SETUP_REPLAY_PATH = ROOT / "ft_setup_replay.json"
MIN_WARM = 130  # ≥ ~2h so 15m HTF EMA can resolve (was 28 — HTF15 always None)
GAP_BARS = 2
EVAL_WINDOW = 180  # 3h lookback; 90 bars left HTF15 permanently unavailable
WALK_STEP = 2
WALK_STEP_DEEP = 1  # denser sample for --deep


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _hist_rows_to_df(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["ts"], unit="s", utc=True)
    df = df.drop(columns=["ts"], errors="ignore")
    df.index.name = "Datetime"
    return df.sort_index()


def _load_token() -> str | None:
    from ot_ws_feed import load_token, is_token_expired

    tok = load_token()
    if not tok:
        console.print("[red]No .ot_access_token — same file live DEMO uses.[/]")
        return None
    if is_token_expired(tok):
        console.print("[red]access_token expired — refresh before backtest.[/]")
        return None
    return tok


def _fx_jobs() -> list[tuple[str, list[str]]]:
    from ot_ws_feed import pair_aliases
    from trade_planner import active_watchlist

    jobs = []
    for _name, ticker, _pair, ot_name in active_watchlist():
        jobs.append((ticker, pair_aliases(ticker, ot_name)))
    return jobs


def fetch_histories(
    *,
    force: bool = False,
    max_age_s: float = 900.0,
    history_pages: int = 1,
) -> dict[str, pd.DataFrame]:
    """Fetch OT 1m history; cache to disk so --loop is gentle on WS."""
    CACHE_DIR.mkdir(exist_ok=True)
    meta_path = CACHE_DIR / "_meta.json"
    if not force and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            age = time.time() - float(meta.get("fetched_at", 0))
            if age < max_age_s:
                out: dict[str, pd.DataFrame] = {}
                for p in CACHE_DIR.glob("*.json"):
                    if p.name.startswith("_"):
                        continue
                    ticker = p.stem
                    rows = json.loads(p.read_text(encoding="utf-8"))
                    df = _hist_rows_to_df(rows)
                    if len(df) >= MIN_WARM + 2:
                        out[ticker] = df
                if out:
                    bars = sum(len(d) for d in out.values())
                    console.print(
                        f"[dim]Using cached OT history ({len(out)} pairs, "
                        f"{bars} bars, age {age / 60:.0f}m)[/]"
                    )
                    return out
        except Exception:  # noqa: BLE001
            pass

    tok = _load_token()
    if not tok:
        return {}

    from ot_ws_feed import fetch_watchlist_histories

    jobs = _fx_jobs()
    console.print(
        Panel(
            f"Fetching Olymp [cyan]1m OTC history[/] for {len(jobs)} FX pairs…\n"
            f"[dim]Read-only · safe beside live DEMO[/]",
            title="OT backtest fetch",
            border_style="cyan",
        )
    )
    raw = fetch_watchlist_histories(
        tok,
        jobs,
        per_pair_timeout_s=3.5,
        history_pages=max(1, history_pages),
        on_status=lambda m: console.print(f"[dim]{m}[/]"),
    )
    out = {}
    for ticker, rows in raw.items():
        cache_path = CACHE_DIR / f"{ticker}.json"
        merged = {
            int(row["ts"]): row for row in rows if row.get("ts") is not None
        }
        if cache_path.is_file():
            try:
                old_rows = json.loads(cache_path.read_text(encoding="utf-8"))
                for row in old_rows:
                    if row.get("ts") is not None:
                        merged[int(row["ts"])] = row
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                pass
        merged_rows = [merged[ts] for ts in sorted(merged)]
        if len(merged_rows) < MIN_WARM + 2:
            continue
        cache_path.write_text(json.dumps(merged_rows), encoding="utf-8")
        out[ticker] = _hist_rows_to_df(merged_rows)
    bars = sum(len(d) for d in out.values())
    meta_path.write_text(
        json.dumps({"fetched_at": time.time(), "pairs": len(out), "bars": bars}),
        encoding="utf-8",
    )
    console.print(
        f"[green]History ready[/] · {len(out)} pairs · {bars} total 1m bars "
        f"(~{bars / 60:.0f} pair-hours)"
    )
    return out


@contextmanager
def _profile_override(profile):
    import ft_balance as fb

    real = fb.get_profile

    def _get(_name: str | None = None):
        return profile

    fb.get_profile = _get  # type: ignore[assignment]
    try:
        yield
    finally:
        fb.get_profile = real  # type: ignore[assignment]


@contextmanager
def _memory_disabled():
    """Backtest must not inherit live DEMO pair cool-offs / journal avoids."""
    try:
        from ft_memory import MEMORY
    except Exception:  # noqa: BLE001
        yield
        return

    real_avoid = MEMORY.is_avoided
    real_nudge = MEMORY.score_nudge
    MEMORY.is_avoided = lambda _ticker="": None  # type: ignore[assignment]
    MEMORY.score_nudge = lambda _ticker="": 0  # type: ignore[assignment]
    try:
        yield
    finally:
        MEMORY.is_avoided = real_avoid  # type: ignore[assignment]
        MEMORY.score_nudge = real_nudge  # type: ignore[assignment]


def build_variants():
    """Named filter recipes — include balanced candidates from live lessons."""
    from ft_balance import get_profile

    base = get_profile("PHASE_A")
    return {
        "v3_3_live": base,
        "v3_2_gates": replace(base, name="v3_2_gates"),  # same profile nums; eval has v3.3 gate
        "adx30": replace(base, name="adx30", min_adx=30.0),
        "adx30_chg45": replace(
            base, name="adx30_chg45", min_adx=30.0, max_abs_chg=0.0045
        ),
        "sweet_chg": replace(base, name="sweet_chg", max_abs_chg=0.0045),
        "score75": replace(base, name="score75", min_score=75, pace_floor=70),
        "score78": replace(base, name="score78", min_score=78, pace_floor=74),
        "no_5m": replace(base, name="no_5m", use_5m_bias=False),
        "loose": replace(
            base,
            name="loose",
            min_adx=24.0,
            min_score=68,
            max_abs_chg=0.006,
            pace_floor=62,
        ),
        "balanced": replace(
            base,
            name="balanced",
            min_adx=30.0,
            max_abs_chg=0.0048,
            min_score=74,
            pace_floor=68,
        ),
    }


def walk_pair(
    df: pd.DataFrame,
    profile,
    *,
    ticker: str,
    step: int = WALK_STEP,
) -> list[dict[str, Any]]:
    """Simulate FT taps on one pair; settle vs next 1m close."""
    from ft_eval import evaluate_ft_1m

    trades: list[dict[str, Any]] = []
    last_i = -999
    n = len(df)
    with _profile_override(profile), _memory_disabled():
        for i in range(MIN_WARM, n - 1, step):
            if i - last_i < GAP_BARS:
                continue
            start = max(0, i + 1 - EVAL_WINDOW)
            window = df.iloc[start : i + 1]
            px = float(window["Close"].iloc[-1])
            r = evaluate_ft_1m(
                window,
                live_price=px,
                min_adx=profile.min_adx,
                min_abs_chg=profile.min_abs_chg,
                max_abs_chg=profile.max_abs_chg,
                min_score=profile.min_score,
                ticker=ticker,
                require_stoch=profile.require_stoch_cross,
            )
            if not r.qualifies or r.action not in {"UP", "DOWN"}:
                continue
            nxt = float(df["Close"].iloc[i + 1])
            went_up = nxt > px
            win = (r.action == "UP" and went_up) or (r.action == "DOWN" and not went_up)
            if nxt == px:
                win = False
            reason = (r.reason or "").lower()
            trades.append(
                {
                    "ticker": ticker,
                    "action": r.action,
                    "score": r.score,
                    "adx": round(r.adx, 1),
                    "chg": round(abs(r.change_pct), 5),
                    "result": "win" if win else "loss",
                    "move_pct": round(abs((nxt - px) / px * 100.0) if px else 0.0, 5),
                    "tight": "tight pullback" in reason,
                    "zone": "pullback zone" in reason,
                    "htf": "5m bias" in reason,
                }
            )
            last_i = i
    return trades


def _wl(trades: list[dict]) -> tuple[int, int, float | None]:
    w = sum(1 for t in trades if t["result"] == "win")
    l = len(trades) - w
    wr = round(100.0 * w / len(trades), 1) if trades else None
    return w, l, wr


def _wilson_lower(wins: int, n: int, z: float = 1.645) -> float:
    """One-sided 90% Wilson lower confidence bound."""
    if n <= 0:
        return 0.0
    p = wins / n
    den = 1.0 + z * z / n
    center = p + z * z / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    return 100.0 * (center - margin) / den


def run_setup_replay(
    histories: dict[str, pd.DataFrame],
    *,
    payout_pct: float = 85.0,
) -> dict[str, Any]:
    """Chronological train/validation/test replay for independent setup lanes."""
    from ft_eval import evaluate_ft_setups

    setup_ids = (
        "trend_pullback",
        "up_pullback_reclaim_v1",
        "up_pullback_reclaim_v2",
        "momentum_breakout",
        "range_reversal",
    )
    all_timestamps = sorted(
        {ts for df in histories.values() for ts in df.index}
    )
    # Indicators only consume past bars and the label is one bar ahead. A
    # five-bar boundary embargo removes overlapping outcomes without erasing
    # entire validation/test slices on the currently available ~12h tape.
    split = calendar_split(all_timestamps, embargo_bars=5)
    trades: list[dict[str, Any]] = []
    funnel: dict[str, dict[str, int]] = {s: {} for s in setup_ids}
    for ticker, df in histories.items():
        n = len(df)
        if n < MIN_WARM + 10:
            continue
        last_trade: dict[str, int] = {s: -999 for s in setup_ids}
        for i in range(MIN_WARM, n - 1, 2):
            phase = split.phase(df.index[i])
            if phase is None:
                continue
            window = df.iloc[max(0, i + 1 - EVAL_WINDOW) : i + 1]
            for setup_id in setup_ids:
                r = evaluate_ft_setups(window, enabled_setups={setup_id})
                for tag in r.block_tags:
                    funnel[setup_id][tag] = funnel[setup_id].get(tag, 0) + 1
                if (
                    not r.qualifies
                    or r.action not in {"UP", "DOWN"}
                    or i - last_trade[setup_id] < 5
                ):
                    continue
                entry = float(df["Close"].iloc[i])
                close = float(df["Close"].iloc[i + 1])
                win = (
                    (r.action == "UP" and close > entry)
                    or (r.action == "DOWN" and close < entry)
                )
                trades.append(
                    {
                        "ticker": ticker,
                        "bar_ts": str(df.index[i]),
                        "phase": phase,
                        "setup_id": setup_id,
                        "regime": r.regime,
                        "action": r.action,
                        "quality": round(r.quality, 4),
                        "result": "win" if win else "loss",
                        "adx": round(r.adx, 3),
                        "change_pct": round(r.change_pct, 6),
                        "indicators": r.indicators,
                    }
                )
                last_trade[setup_id] = i

    trades = dedupe_episodes(trades, min_gap_bars=5)

    summaries: list[dict[str, Any]] = []
    breakeven = breakeven_wr(payout_pct)
    for setup_id in setup_ids:
        for phase in ("train", "validation", "test"):
            subset = [
                t for t in trades if t["setup_id"] == setup_id and t["phase"] == phase
            ]
            summaries.append(
                {"setup_id": setup_id, "phase": phase, **summarize(
                    subset, payout_pct=payout_pct
                )}
            )
    approvals = []
    for setup_id in setup_ids:
        val = next(s for s in summaries if s["setup_id"] == setup_id and s["phase"] == "validation")
        test = next(s for s in summaries if s["setup_id"] == setup_id and s["phase"] == "test")
        approved = (
            test["n"] >= 40
            and test["wr_pct"] > breakeven
            and val["expectancy_per_1"] > 0
            and test["expectancy_per_1"] > 0
            and abs(val["wr_pct"] - test["wr_pct"]) <= 12.0
            and test["max_pair_share_pct"] <= 40.0
        )
        approvals.append(
            {
                "setup_id": setup_id,
                "approved": approved,
                "oos_n": test["n"],
                "oos_wr_pct": test["wr_pct"],
                "oos_wilson90_lower_pct": test["wilson90_lower_pct"],
                "reason": "clears OOS profitability margin"
                if approved
                else "shadow only: insufficient robust OOS edge",
            }
        )
    payload = {
        "generated_at": _ts(),
        "payout_pct": payout_pct,
        "breakeven_wr_pct": round(breakeven, 2),
        "summaries": summaries,
        "approvals": approvals,
        "gate_funnel": funnel,
        "trades": trades,
    }
    SETUP_REPLAY_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def analyze_slices(trades: list[dict[str, Any]], title: str) -> None:
    """Print WR slices for one variant's full trade list."""
    if not trades:
        console.print(f"[yellow]{title}: no trades[/]")
        return
    w, l, wr = _wl(trades)
    console.print(
        Panel(
            f"[bold]{title}[/] · {w}W/{l}L · WR [cyan]{wr}%[/] · n={len(trades)}",
            border_style="cyan",
        )
    )

    def show(name: str, pred) -> None:
        sub = [t for t in trades if pred(t)]
        if len(sub) < 8:
            return
        ww, ll, wrp = _wl(sub)
        console.print(f"  {name:28} {ww}W/{ll}L n={len(sub):4} WR={wrp}%")

    console.print("[bold]Direction / structure[/]")
    show("UP", lambda t: t["action"] == "UP")
    show("DOWN", lambda t: t["action"] == "DOWN")
    show("tight EMA", lambda t: t.get("tight"))
    show("zone EMA", lambda t: t.get("zone"))
    show("5m bias tagged", lambda t: t.get("htf"))

    console.print("[bold]|chg| bands[/]")
    show("|chg| <0.0035", lambda t: t["chg"] < 0.0035)
    show("|chg| 0.0035–0.0045", lambda t: 0.0035 <= t["chg"] < 0.0045)
    show("|chg| 0.0045–0.005", lambda t: 0.0045 <= t["chg"] < 0.005)
    show("|chg| ≥0.005", lambda t: t["chg"] >= 0.005)
    show(
        "DOWN + mid |chg|",
        lambda t: t["action"] == "DOWN" and 0.0035 <= t["chg"] < 0.0045,
    )

    console.print("[bold]ADX bands[/]")
    show("ADX <28", lambda t: t["adx"] < 28)
    show("ADX 28–35", lambda t: 28 <= t["adx"] < 35)
    show("ADX 35–45", lambda t: 35 <= t["adx"] < 45)
    show("ADX ≥45", lambda t: t["adx"] >= 45)

    console.print("[bold]Score bands[/]")
    show("score 72–79", lambda t: 72 <= t["score"] < 80)
    show("score 80–89", lambda t: 80 <= t["score"] < 90)
    show("score ≥90", lambda t: t["score"] >= 90)
    show("score ≥95", lambda t: t["score"] >= 95)

    console.print("[bold]Families[/]")
    show("AUD*", lambda t: "AUD" in t["ticker"])
    show("JPY*", lambda t: "JPY" in t["ticker"])
    show("GBP*", lambda t: "GBP" in t["ticker"])
    show("CHF*", lambda t: "CHF" in t["ticker"])

    # Top / cold pairs (min 6)
    by: dict[str, list] = {}
    for t in trades:
        by.setdefault(t["ticker"], []).append(t)
    rows = []
    for pair, rs in by.items():
        if len(rs) < 6:
            continue
        ww, ll, wrp = _wl(rs)
        rows.append((pair, ww, ll, wrp, len(rs)))
    rows.sort(key=lambda x: (-(x[3] or 0), -x[4]))
    t = Table(title="Pairs (min 6 sim taps)", box=None)
    t.add_column("Pair")
    t.add_column("W/L")
    t.add_column("WR%")
    t.add_column("n")
    for pair, ww, ll, wrp, n in rows[:12]:
        t.add_row(pair, f"{ww}/{ll}", f"{wrp}", str(n))
    if rows:
        console.print(t)
    cold = [r for r in rows if (r[3] or 0) < 45][-8:]
    if cold:
        console.print(
            "[yellow]Cold pairs:[/] "
            + ", ".join(f"{p} {wr}%" for p, _w, _l, wr, _n in cold)
        )


def run_variants(
    histories: dict[str, pd.DataFrame],
    *,
    deep: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, list[dict]]]:
    variants = build_variants()
    summaries: list[dict[str, Any]] = []
    trade_bags: dict[str, list[dict]] = {}
    tickers = list(histories.items())
    step = WALK_STEP_DEEP if deep else WALK_STEP
    total_bars = sum(len(d) for _, d in tickers)

    console.print(
        f"[bold]Walk[/] {len(tickers)} pairs · {total_bars} bars · "
        f"step={step} · {len(variants)} variants"
    )

    if deep and TRADES_PATH.is_file():
        TRADES_PATH.unlink()

    for name, profile in variants.items():
        console.print(f"[dim]Walking [cyan]{name}[/]…[/]")
        all_t: list[dict[str, Any]] = []
        for ticker, df in tickers:
            all_t.extend(walk_pair(df, profile, ticker=ticker, step=step))

        w, l, wr = _wl(all_t)
        by_pair: dict[str, int] = {}
        for t in all_t:
            by_pair[t["ticker"]] = by_pair.get(t["ticker"], 0) + 1
        # Rough taps/hr: total bars across pairs / 60 = pair-hours of tape
        pair_hours = max(1.0, total_bars / 60.0)
        taps_per_hr = round(len(all_t) / pair_hours, 2)
        row = {
            "ts_utc": _ts(),
            "variant": name,
            "wins": w,
            "losses": l,
            "n": len(all_t),
            "wr_pct": wr,
            "pairs_used": len(by_pair),
            "taps_per_pair": round(len(all_t) / max(1, len(by_pair)), 2),
            "taps_per_hr_est": taps_per_hr,
            "min_score": profile.min_score,
            "min_adx": profile.min_adx,
            "max_abs_chg": profile.max_abs_chg,
            "use_5m_bias": profile.use_5m_bias,
        }
        summaries.append(row)
        trade_bags[name] = all_t
        with LEADERBOARD.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if deep:
            with TRADES_PATH.open("a", encoding="utf-8") as f:
                for tr in all_t:
                    f.write(json.dumps({"variant": name, **tr}) + "\n")
        wr_s = f"{wr:.1f}%" if wr is not None else "—"
        console.print(
            f"  → {name}: {w}W/{l}L n={len(all_t)} WR={wr_s} · "
            f"~{taps_per_hr}/hr est"
        )
    return summaries, trade_bags


def print_leaderboard(summaries: list[dict[str, Any]]) -> None:
    if not summaries:
        console.print("[yellow]No backtest results.[/]")
        return
    # Prefer high WR with enough sample and not starved
    def rank_key(r: dict) -> tuple:
        wr = r["wr_pct"] if r["wr_pct"] is not None else -1
        n = r["n"]
        starve_penalty = 0 if n >= 40 else (40 - n)
        return (-wr, starve_penalty, -n)

    ranked = sorted(summaries, key=rank_key)
    t = Table(title="OT deep backtest — variant leaderboard", box=None)
    t.add_column("Rank")
    t.add_column("Variant")
    t.add_column("W/L")
    t.add_column("WR%")
    t.add_column("n")
    t.add_column("~/hr")
    t.add_column("gates")
    for i, r in enumerate(ranked, 1):
        note = (
            f"sc≥{r['min_score']} ADX≥{r['min_adx']:.0f} "
            f"|chg|≤{r['max_abs_chg']}"
        )
        t.add_row(
            str(i),
            str(r["variant"]),
            f"{r['wins']}/{r['losses']}",
            f"{r['wr_pct']:.1f}" if r["wr_pct"] is not None else "—",
            str(r["n"]),
            str(r.get("taps_per_hr_est", "—")),
            note,
        )
    console.print(t)
    best = ranked[0]
    # Balanced pick: best WR among variants with n >= median and ~/hr >= 2
    eligible = [
        r
        for r in summaries
        if r["n"] >= 40 and float(r.get("taps_per_hr_est") or 0) >= 1.5
    ]
    bal = sorted(eligible, key=lambda r: (-(r["wr_pct"] or 0), -r["n"]))[:1]
    bal_txt = ""
    if bal:
        b = bal[0]
        bal_txt = (
            f"\n[bold]Best balanced (≥40 taps, not starved):[/] {b['variant']} · "
            f"WR {b['wr_pct']}% · n={b['n']} · ~{b['taps_per_hr_est']}/hr"
        )
    console.print(
        Panel(
            f"[bold]Top WR:[/] {best['variant']} · "
            f"WR {best['wr_pct']}% on {best['n']} sim taps"
            f"{bal_txt}\n"
            f"[dim]OT history backtest — ranks ideas; live DEMO confirms.[/]",
            border_style="green",
            title="Deep filter lab",
        )
    )


def recommend_from_baseline(trades: list[dict]) -> list[str]:
    """Actionable, non-starving tips from baseline trade slices."""
    tips: list[str] = []
    if len(trades) < 30:
        return ["Sample still small — collect more before hard changes."]

    def wr_of(pred) -> tuple[float | None, int]:
        sub = [t for t in trades if pred(t)]
        if len(sub) < 12:
            return None, len(sub)
        w = sum(1 for t in sub if t["result"] == "win")
        return 100.0 * w / len(sub), len(sub)

    base_wr = 100.0 * sum(1 for t in trades if t["result"] == "win") / len(trades)

    for label, pred in [
        ("|chg|≥0.0045", lambda t: t["chg"] >= 0.0045),
        ("|chg|≥0.005", lambda t: t["chg"] >= 0.005),
        ("|chg| mid 0.0035–0.0045", lambda t: 0.0035 <= t["chg"] < 0.0045),
        ("DOWN + mid |chg|", lambda t: t["action"] == "DOWN" and 0.0035 <= t["chg"] < 0.0045),
        ("ADX<30", lambda t: t["adx"] < 30),
        ("ADX≥45", lambda t: t["adx"] >= 45),
        ("score<80", lambda t: t["score"] < 80),
        ("AUD*", lambda t: "AUD" in t["ticker"]),
        ("GBP*", lambda t: t["ticker"].startswith("GBP")),
        ("DOWN", lambda t: t["action"] == "DOWN"),
        ("zone EMA", lambda t: t.get("zone")),
    ]:
        wr, n = wr_of(pred)
        if wr is not None and wr <= base_wr - 5:
            tips.append(f"{label}: {wr:.0f}% on {n} (base {base_wr:.0f}%) — consider tighter")

    for label, pred in [
        ("|chg| <0.0035", lambda t: t["chg"] < 0.0035),
        ("ADX ≥45", lambda t: t["adx"] >= 45),
        ("JPY*", lambda t: "JPY" in t["ticker"]),
        ("tight EMA", lambda t: t.get("tight")),
    ]:
        wr, n = wr_of(pred)
        if wr is not None and wr >= base_wr + 4:
            tips.append(f"{label}: {wr:.0f}% on {n} — keep / prefer")

    return tips or ["No strong slice gap vs base — hold current gates."]


def main() -> None:
    ap = argparse.ArgumentParser(description="OT FT backtest / continuous filter lab")
    ap.add_argument("--loop", type=float, default=0)
    ap.add_argument("--force-fetch", action="store_true")
    ap.add_argument("--cache-max-age", type=float, default=15.0)
    ap.add_argument(
        "--deep",
        action="store_true",
        help="Denser walk + trade dump + slice analysis on baseline",
    )
    ap.add_argument(
        "--setups",
        action="store_true",
        help="Run chronological regime/setup replay with OOS approval gates",
    )
    ap.add_argument(
        "--setups-only",
        action="store_true",
        help="Run setup replay without the legacy additive-score variants",
    )
    args = ap.parse_args()
    args.setups = args.setups or args.setups_only

    console.print(
        Panel(
            "[bold]OT deep backtester[/] · FX OTC 1m history\n"
            "Does not place trades · ranks filter variants at scale",
            border_style="cyan",
        )
    )

    while True:
        hist = fetch_histories(
            force=args.force_fetch,
            max_age_s=max(60.0, args.cache_max_age * 60.0),
        )
        args.force_fetch = False
        if not hist:
            console.print("[red]No history — check token / network.[/]")
        else:
            if args.setups:
                replay = run_setup_replay(hist)
                t = Table(title="Setup replay · chronological OOS", box=None)
                t.add_column("Setup")
                t.add_column("Phase")
                t.add_column("W/L")
                t.add_column("WR%")
                t.add_column("Wilson90 low")
                t.add_column("EV/$1")
                for row in replay["summaries"]:
                    t.add_row(
                        row["setup_id"],
                        row["phase"],
                        f"{row['wins']}/{row['losses']}",
                        str(row["wr_pct"]),
                        str(row["wilson90_lower_pct"]),
                        str(row["expectancy_per_1"]),
                    )
                console.print(t)
                for approval in replay["approvals"]:
                    state = "[green]AUTO[/]" if approval["approved"] else "[yellow]SHADOW[/]"
                    console.print(
                        f"{state} {approval['setup_id']} · OOS n={approval['oos_n']} "
                        f"WR={approval['oos_wr_pct']}% · "
                        f"lower={approval['oos_wilson90_lower_pct']}%"
                    )
                if args.setups_only:
                    console.print(f"[dim]Replay → {SETUP_REPLAY_PATH.name}[/]")
                    if not args.loop or args.loop <= 0:
                        break
                    time.sleep(float(args.loop) * 60.0)
                    continue
            summaries, bags = run_variants(hist, deep=args.deep)
            print_leaderboard(summaries)
            baseline = (
                bags.get("v3_3_live")
                or bags.get("v3_2_live")
                or bags.get("v3_current")
                or []
            )
            if args.deep and baseline:
                analyze_slices(baseline, "Baseline v3.3 live profile")
                tips = recommend_from_baseline(baseline)
                console.print(
                    Panel(
                        "\n".join(f"• {t}" for t in tips),
                        title="Evidence tips (anti-starvation)",
                        border_style="yellow",
                    )
                )
            console.print(
                f"[dim]Leaderboard → {LEADERBOARD.name}"
                + (f" · trades → {TRADES_PATH.name}" if args.deep else "")
                + "[/]"
            )

        if not args.loop or args.loop <= 0:
            break
        console.print(f"[dim]Sleeping {args.loop:.0f}m…[/]")
        try:
            time.sleep(float(args.loop) * 60.0)
        except KeyboardInterrupt:
            console.print("\n[yellow]Stopped.[/]")
            break


if __name__ == "__main__":
    main()
