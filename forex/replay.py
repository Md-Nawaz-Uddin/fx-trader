# AI-Generated Code - 2026-11-07 - Grok 4.7
"""Replay live fills on the cached tape. Seconds, not days.

  python -m forex.replay

Two checks. Decisions: for every fill and every shadow signal the runner
logged, does the lab take the same bar on Olymp Trade's official candles
(``decision_parity``)? Exits: for every closed fill, does the simulator's
path end where the broker's did (``replay_fills``)?

For each real DEMO close since the current system (22 Oct 2026), walk the
same entry, stop, and target through the live exit: stop before target,
breakeven trail, and the 90-minute dead-trade cut. Prints whether the
simulator's R has the same sign as the broker fill, and how far the R missed.

A rule that is negative here is a rule that loses live. Reject it before
the runner sits through another week.
"""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pandas as pd

from forex.cache import load_cache
from forex.config import DATA_DIR, TRAIL_AT_R
from forex.costs import commission_bps_at
from forex.risk import TradePlan, cost_r, path_result
from forex.universe import asset_class_for

# Fills before this were a different product: stops often never attached,
# and the stake was the whole cap. The comparison starts when the current
# stop, size, and exit rules were the ones being traded.
REPLAY_FROM = "2026-10-22"
PATH_MIN = 4 * 60


def _load_journal(path=None) -> list[dict]:
    path = DATA_DIR / "fx_auto_trade.jsonl" if path is None else path
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _clock_min(evs: list[dict]) -> int:
    """Minutes the live runner was willing to hold this fill.

    A time-stop event records the profile clock (3h on the mid profile,
    4h on the high one). Without one, the path may run to the 4h lab stop.
    """
    sent = next(
        (
            e
            for e in evs
            if e.get("event") == "time_stop" and e.get("held_s")
        ),
        None,
    )
    if sent is None:
        return PATH_MIN
    return max(1, min(PATH_MIN, int(int(sent["held_s"]) // 60)))


def _first_trail_min(evs: list[dict], place_ts: str) -> int | None:
    """Minutes from the fill to the first stop the runner actually moved."""
    first = next((e for e in evs if e.get("event") == "trail"), None)
    if first is None:
        return None
    try:
        gap = pd.Timestamp(str(first["ts_utc"])) - pd.Timestamp(place_ts)
    except (KeyError, ValueError):
        return None
    return int(gap.total_seconds() // 60)


def _first_r_min(plan: TradePlan, highs: list[float], lows: list[float], r: float) -> int | None:
    """First path minute on which the tape was ``r`` in the trade's favor."""
    for i, (hi, lo) in enumerate(zip(highs, lows, strict=False)):
        mfe = (hi - plan.entry) if plan.side == "UP" else (plan.entry - lo)
        if plan.risk > 0 and mfe / plan.risk >= r:
            return i
    return None


def _fills(rows: list[dict]) -> list[tuple[dict, dict, int, int | None]]:
    by: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        tid = row.get("trade_id")
        if isinstance(tid, int):
            by[tid].append(row)
    out: list[tuple[dict, dict, int, int | None]] = []
    for tid in sorted(by):
        evs = by[tid]
        place = next((e for e in evs if e.get("event") == "place_ok"), None)
        closes = [e for e in evs if e.get("event") == "focus_close"]
        if place is None or not closes:
            continue
        close = closes[-1]
        ts = str(place.get("ts_utc") or "")
        if ts < REPLAY_FROM or close.get("px") is None:
            continue
        # A restart that wrote $0 is a journal bug, not a price path.
        if close.get("result") == "manual" and abs(float(close.get("pnl") or 0)) < 0.001:
            continue
        if not place.get("entry") or not place.get("sl") or not place.get("tp"):
            continue
        out.append((place, close, _clock_min(evs), _first_trail_min(evs, ts)))
    return out


def _plan(place: dict) -> TradePlan | None:
    entry = float(place["entry"])
    sl = float(place["sl"])
    tp = float(place["tp"])
    risk = abs(entry - sl)
    if entry <= 0 or risk <= 0 or place.get("side") not in {"UP", "DOWN"}:
        return None
    atr = float(place["atr"]) if place.get("atr") else risk
    return TradePlan(
        side=str(place["side"]),
        entry=entry,
        sl=sl,
        tp=tp,
        risk=risk,
        reward=abs(tp - entry),
        rr=abs(tp - entry) / risk,
        atr=atr if atr > 0 else risk,
    )


def replay_fills(
    rows: list[dict] | None = None,
    histories: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Compare each live close with the simulator on that pair's 1m tape."""
    rows = _load_journal() if rows is None else rows
    histories = load_cache() if histories is None else histories
    compared = []
    skipped = []
    for place, close, clock_min, trail_min in _fills(rows):
        ticker = str(place.get("ticker") or "")
        df = histories.get(ticker)
        plan = _plan(place)
        if df is None or plan is None or df.empty:
            skipped.append({"ticker": ticker, "why": "no tape"})
            continue
        t0 = pd.Timestamp(str(place["ts_utc"]))
        if t0.tzinfo is None:
            t0 = t0.tz_localize("UTC")
        path = df[df.index >= t0.floor("min")].iloc[:clock_min]
        held_min = int(float(close.get("held_s") or 0) // 60)
        if len(path) < 5:
            skipped.append({"ticker": ticker, "why": f"tape {len(path)} bars"})
            continue
        # The cost pad of the day the trade was placed, not of today.
        pad = cost_r(
            asset_class_for(ticker),
            plan.entry,
            plan.risk,
            pair=ticker,
            bps=commission_bps_at(ticker, t0.timestamp()),
        )
        highs = [float(x) for x in path["High"]]
        lows = [float(x) for x in path["Low"]]
        sim_result, sim_held, sim_r = path_result(
            plan,
            highs,
            lows,
            [float(x) for x in path["Close"]],
            manage=True,
            stop_pad_r=pad,
        )
        # The simulator moves the stop to breakeven on the bar that reaches
        # +1R. Until 2026-11-23 the runner moved it only on an e:1 tick, and
        # on candle quotes that could be hours later or never. Where the
        # trail was still ahead of the exit, the fill is the runner's defect,
        # not the simulator's path.
        tape_1r = _first_r_min(plan, highs, lows, TRAIL_AT_R)
        late_trail = (
            tape_1r is not None
            and tape_1r < sim_held - 1
            and (trail_min is None or trail_min > tape_1r + 3)
        )
        px = float(close["px"])
        if plan.side == "UP":
            price_r = (px - plan.entry) / plan.risk
        else:
            price_r = (plan.entry - px) / plan.risk
        dollar_r = float(close["r"]) if close.get("r") is not None else price_r
        # A stock path of a handful of bars cannot show the stop the broker hit.
        thin = len(path) < 30 or (held_min > 20 and len(path) + 5 < held_min)
        flat = abs(price_r) <= 0.1 and abs(sim_r) <= 0.15
        same = flat or ((price_r > 0.05) == (sim_r > 0.05))
        compared.append(
            {
                "trade_id": place.get("trade_id"),
                "ts": place.get("ts_utc"),
                "ticker": ticker,
                "setup": place.get("setup"),
                "live_result": close.get("result"),
                "live_r": round(price_r, 3),
                "dollar_r": round(dollar_r, 3),
                "sim_result": sim_result,
                "sim_r": sim_r,
                "sim_held": sim_held,
                "live_held": held_min,
                "bars": len(path),
                "thin": thin,
                "late_trail": late_trail,
                "same_sign": same,
                "abs_err": round(abs(price_r - sim_r), 3),
            }
        )
    trusted = [c for c in compared if not c["thin"] and not c["late_trail"]]
    n = len(trusted)
    return {
        "from": REPLAY_FROM,
        "n": n,
        "n_thin": sum(1 for c in compared if c["thin"]),
        "n_late_trail": sum(1 for c in compared if c["late_trail"] and not c["thin"]),
        "late_trail_agree": sum(
            1 for c in compared if c["late_trail"] and not c["thin"] and c["same_sign"]
        ),
        "n_skipped": len(skipped),
        "sign_agree": sum(1 for c in trusted if c["same_sign"]),
        "mean_abs_err": round(sum(c["abs_err"] for c in trusted) / n, 3) if n else None,
        "rows": compared,
        "skipped": skipped,
    }


def _load_decisions(path=None) -> list[dict]:
    """Shadow signals and fills the runner logged with their signal bar."""
    from forex.config import SHADOW_LOG_PATH

    path = SHADOW_LOG_PATH if path is None else path
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open() as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("signal_close_epoch") and row.get("ticker"):
                rows.append(row)
    return rows


def _journal_decisions(rows: list[dict]) -> list[dict]:
    """Fills from the trade journal, for runs that predate the decision log.

    Those fills carry no signal bar. An order went in within the entry window
    of a 5m close, so the bar is the last 5m boundary before the fill.
    """
    out: list[dict] = []
    for row in rows:
        if row.get("event") != "place_ok" or str(row.get("ts_utc") or "") < REPLAY_FROM:
            continue
        if row.get("signal_close_epoch"):
            continue  # the decision log has this one
        try:
            when = pd.Timestamp(str(row["ts_utc"]), tz="UTC")
            px = float(row["entry"])
        except (KeyError, TypeError, ValueError):
            continue
        tf = str(row.get("tf") or "5min")
        out.append(
            {
                "kind": "fill",
                "ts": when.timestamp(),
                "ticker": str(row.get("ticker") or ""),
                "setup": str(row.get("setup") or ""),
                "tf": tf,
                "side": str(row.get("side") or ""),
                "signal_close_epoch": when.floor(tf).timestamp(),
                "px": px,
                "trade_id": row.get("trade_id"),
                "confirmed": False,
            }
        )
    return out


def decision_parity(
    decisions: list[dict],
    histories: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Does the lab take the bar the runner took, on the official candles?

    For every logged decision: score the same closed bar the lab's way on
    Olymp Trade's own 1m candles, plan at the runner's price, and walk the
    path from the minute the runner acted. ``agree`` is the share the lab
    would also have taken, on the same side.
    """
    from forex import tape as tape_store
    from forex.config import TIMEFRAMES
    from forex.walk import decision_at, path_from, prepare_frame, prepare_tape

    prepared: dict[tuple[str, str], tuple] = {}

    def prep(ticker: str, tf: str):
        key = (ticker, tf)
        if key in prepared:
            return prepared[key]
        spec = next((s for s in TIMEFRAMES if s["rule"] == tf), None)
        df = None
        if histories is not None:
            df = histories.get(ticker)
        else:
            arr = tape_store.read_arrays(ticker)
            df = None if arr is None else tape_store.arrays_to_df(arr)
        if spec is None or df is None or len(df) < 300:
            prepared[key] = (None, None, spec)
        else:
            prepared[key] = (prepare_tape(ticker, df), prepare_frame(df, spec), spec)
        return prepared[key]

    rows: list[dict] = []
    for d in decisions:
        ticker, tf = str(d["ticker"]), str(d.get("tf") or "5min")
        tp, frame, spec = prep(ticker, tf)
        base = {
            "kind": d.get("kind"),
            "ts": d.get("ts"),
            "ticker": ticker,
            "setup": d.get("setup"),
            "side": d.get("side"),
            "confirmed": bool(d.get("confirmed")),
            "blocked_by": list(d.get("blocked_by") or []),
        }
        close_s = float(d["signal_close_epoch"])
        if tp is None or frame is None or float(tp.ts[-1]) < close_s + 120:
            rows.append({**base, "lab": "no tape"})
            continue
        px = float(d["px"]) if d.get("px") else None
        # Decisions logged from 2026-11-24 carry the commission the runner
        # read; the lab prices the same stop with the same rate.
        rate = d.get("commission_bps")
        if not (isinstance(rate, (int, float)) and rate > 0) and d.get("ts"):
            rate = commission_bps_at(ticker, float(d["ts"]))
        got = decision_at(
            ticker,
            tp,
            frame,
            str(d.get("setup")),
            close_s,
            px=px,
            cost_bps=float(rate) if isinstance(rate, (int, float)) and rate > 0 else None,
        )
        same = bool(got["takes"]) and got.get("side") == d.get("side")
        row = {
            **base,
            "lab": "takes" if same else "passes",
            "lab_side": got.get("side"),
            "missing": got.get("missing") or ([] if same else ["other_side"]),
        }
        sig = d.get("signal") or {}
        bar = got.get("bar") or {}
        if sig.get("c") is not None and bar.get("Close") is not None:
            row["bar_matches"] = all(
                abs(float(sig[a]) - float(bar[b])) <= 1e-9 * max(1.0, abs(float(bar[b])))
                for a, b in (("o", "Open"), ("h", "High"), ("l", "Low"), ("c", "Close"))
            )
        if same:
            plan = got["plan"]
            start = int(got["entry_i"])
            if d.get("ts"):
                # The path begins in the minute the runner acted.
                at = int(float(d["ts"]) // 60 * 60)
                start = max(start, int(np.searchsorted(tp.ts, at, side="left")))
            if start < len(tp.ts) - 1:
                result, held, r = path_from(
                    tp,
                    plan,
                    start,
                    time_stop_min=int(spec["time_stop_min"]),
                    cost_in_r=float(got.get("cost_r") or 0.0),
                )
                row.update({"sim_result": result, "sim_r": r, "sim_held": held})
            if px is not None and plan.risk > 0:
                row["px_vs_lab_r"] = round((px - float(got["lab_entry"])) / plan.risk, 3)
        rows.append(row)
    judged = [r for r in rows if r["lab"] != "no tape" and not r["blocked_by"]]
    agree = [r for r in judged if r["lab"] == "takes"]
    why: dict[str, int] = defaultdict(int)
    for r in judged:
        if r["lab"] == "passes":
            for m in r.get("missing") or ["?"]:
                why[str(m)] += 1
    sims = [r for r in agree if r.get("sim_r") is not None]
    return {
        "n": len(judged),
        "agree": len(agree),
        "no_tape": sum(1 for r in rows if r["lab"] == "no tape"),
        "blocked": sum(1 for r in rows if r["blocked_by"]),
        "why": dict(sorted(why.items(), key=lambda kv: -kv[1])),
        "sim_n": len(sims),
        "sim_ev_r": round(sum(float(r["sim_r"]) for r in sims) / len(sims), 4) if sims else None,
        "bars_checked": sum(1 for r in judged if "bar_matches" in r),
        "bars_match": sum(1 for r in judged if r.get("bar_matches")),
        "rows": rows,
    }


def _print_parity(console, title: str, rep: dict) -> None:
    if not rep["rows"]:
        console.print(f"\n[bold]{title}[/]: nothing logged yet.")
        return
    n, agree = rep["n"], rep["agree"]
    pct = f"{100.0 * agree / n:.0f}%" if n else "n/a"
    console.print(
        f"\n[bold]{title}[/]: the lab takes the same bar, same side, on "
        f"{agree} of {n} ({pct})"
        + (f" · no official tape for {rep['no_tape']}" if rep["no_tape"] else "")
        + (f" · {rep['blocked']} the runner's own rules would have refused" if rep["blocked"] else "")
    )
    if rep["why"]:
        console.print(
            "  where the lab passes: "
            + ", ".join(f"{k} {v}" for k, v in list(rep["why"].items())[:8])
        )
    if rep["bars_checked"]:
        console.print(
            f"  signal bar identical to the official candle: "
            f"{rep['bars_match']} of {rep['bars_checked']}"
        )
    if rep["sim_n"]:
        console.print(
            f"  walked from the runner's own minute and price: n={rep['sim_n']} "
            f"EV={rep['sim_ev_r']:+.3f}R"
        )


def main() -> None:
    from rich.console import Console
    from rich.table import Table

    console = Console()
    logged = _load_decisions()
    _print_parity(
        console,
        "Decisions the runner logged with their signal bar (data/fx_shadow.jsonl)",
        decision_parity(logged),
    )
    _print_parity(
        console,
        "Fills by the earlier runner (sampled bars, forming-bar HTF, tiered stops, "
        "0.25R cost cap) judged by today's rules",
        decision_parity(_journal_decisions(_load_journal())),
    )
    report = replay_fills()
    table = Table(title=f"Live fills vs simulator since {report['from']}", box=None)
    for col in ("when", "pair", "price", "sim", "dollars", "mins", "tape"):
        table.add_column(col)
    for row in report["rows"]:
        mark = "" if row["same_sign"] else " !"
        tape = (
            f"{row['bars']}b"
            + (" thin" if row["thin"] else "")
            + (" late trail" if row["late_trail"] else "")
        )
        table.add_row(
            str(row["ts"])[5:16],
            str(row["ticker"]),
            f"{row['live_r']:+.2f}",
            f"{row['sim_result']} {row['sim_r']:+.2f}{mark}",
            f"{row['dollar_r']:+.2f}",
            f"{row['sim_held']}/{row['live_held']}",
            tape,
        )
    console.print(table)
    n = report["n"]
    agree = report["sign_agree"]
    err = report["mean_abs_err"]
    console.print(
        f"\nTrusted tapes: sign agrees {agree}/{n}"
        + (f", mean |R| miss {err:.2f}" if err is not None else "")
        + f". Thin tapes (cache missed the path): {report['n_thin']}."
        + f" Skipped: {report['n_skipped']}."
    )
    if report["n_late_trail"]:
        console.print(
            f"Late trail: {report['n_late_trail']} fills where the tape reached +1R "
            f"and the runner had not moved the stop within 3 minutes "
            f"({report['late_trail_agree']} still ended on the same side). "
            f"Those are counted apart: the runner did not do what the lab does."
        )
    if n and agree == n and (err or 1) <= 0.10:
        console.print(
            "Price path matches the log. Dollar R is the same path after "
            "Olymp Trade's commission. A rule that is negative on "
            "python -m forex.test loses live too."
        )
    else:
        console.print(
            "The simulator still misses the live fills by enough that a "
            "lab pass is not a reason to run it for days."
        )


if __name__ == "__main__":
    main()
