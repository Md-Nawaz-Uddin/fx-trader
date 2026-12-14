# AI-Generated Code - 2026-08-08 - Cursor Grok 4.5
"""
Live-path Fixed Time session simulator.

Replays the DEMO hunter stack on cached OT 1m history at accelerated time:
  • dual focus lanes
  • same evaluate_ft_setups + LIVE_SETUP_LANES
  • SessionPolicy (idle/near-miss dwell, pause, same-dir, ticker gap)
  • shortlist rotate from all pairs at the virtual clock
  • 1m settle vs next bar close

Not a perfect OTC clone (no tick latency / broker quirks), but far closer
to DEMO decisions than per-pair setup replay.

  .venv/bin/python ft_session_sim.py
  .venv/bin/python ft_session_sim.py --force-fetch --hours 8
  .venv/bin/python ft_session_sim.py --speed report
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ft_backtest import EVAL_WINDOW, MIN_WARM, fetch_histories
from ft_eval import MIN_FT_1M_BARS, evaluate_ft_setups
from ft_session_policy import SessionPolicy, prefer_right_regime, proximity_key
from trade_planner import LIVE_SETUP_LANES, LIVE_SIDE_MODE, approved_setup_ids

console = Console()
ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "ft_session_sim.json"
FLIP_COOLDOWN_S = 180.0
PAYOUT_PCT = 85.0


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _wilson_lower(wins: int, n: int, z: float = 1.645) -> float:
    if n <= 0:
        return 0.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100.0 * max(0.0, (centre - spread) / denom)


@dataclass
class SimTrade:
    trade_id: int
    lane: str
    ticker: str
    action: str
    setup_id: str
    place_ts: str
    entry: float
    settle_ts: str | None = None
    exit: float | None = None
    result: str | None = None
    quality: float = 0.0
    adx: float = 0.0
    change_pct: float = 0.0
    indicators: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    blocked_after_eval: str | None = None


@dataclass
class FocusLane:
    key: str
    ticker: str
    attached_ts: float
    open_trade: SimTrade | None = None
    last_signal: tuple[str, float] | None = None
    last_price: float | None = None
    last_change_ts: float = 0.0


@dataclass
class SimClock:
    t: float

    def __call__(self) -> float:
        return self.t


def _align_timeline(histories: dict[str, pd.DataFrame]) -> list[pd.Timestamp]:
    """Timestamps present on most pairs (strict intersection is too brittle)."""
    counts: Counter[pd.Timestamp] = Counter()
    for df in histories.values():
        for ts in pd.DatetimeIndex(df.index).tz_convert("UTC"):
            counts[ts] += 1
    need = max(2, int(0.7 * len(histories)))
    return sorted(ts for ts, n in counts.items() if n >= need)


def _window(
    histories: dict[str, pd.DataFrame],
    ticker: str,
    ts: pd.Timestamp,
) -> pd.DataFrame | None:
    df = histories.get(ticker)
    if df is None or df.empty:
        return None
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    else:
        idx = idx.tz_convert("UTC")
    # Rebind a tz-normalized view without copying OHLCV each time when possible.
    if df.index.tz is None or str(df.index.tz) != "UTC":
        df = df.copy()
        df.index = idx
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    if ts not in df.index:
        return None
    loc = df.index.get_loc(ts)
    if isinstance(loc, slice):
        return None
    i = int(loc)
    if i + 1 < MIN_WARM:
        return None
    start = max(0, i + 1 - EVAL_WINDOW)
    return df.iloc[start : i + 1]


def _next_close(
    histories: dict[str, pd.DataFrame],
    ticker: str,
    ts: pd.Timestamp,
) -> tuple[pd.Timestamp, float] | None:
    df = histories[ticker]
    loc = df.index.get_loc(ts)
    if isinstance(loc, slice):
        return None
    i = int(loc)
    if i + 1 >= len(df):
        return None
    nxt = df.index[i + 1]
    return nxt, float(df["Close"].iloc[i + 1])


def _range_pct(window: pd.DataFrame, bars: int = 30) -> float:
    tail = window.iloc[-bars:] if len(window) >= bars else window
    hi = float(tail["High"].max())
    lo = float(tail["Low"].min())
    mid = (hi + lo) / 2.0
    if mid <= 0:
        return 0.0
    return 100.0 * (hi - lo) / mid


def _rank_candidates(
    histories: dict[str, pd.DataFrame],
    ts: pd.Timestamp,
    *,
    skip: set[str],
    enabled: set[str],
) -> list[tuple[str, Any]]:
    scored: list[tuple[str, Any]] = []
    for ticker in histories:
        if ticker in skip:
            continue
        win = _window(histories, ticker, ts)
        if win is None or len(win) < MIN_FT_1M_BARS:
            continue
        r = evaluate_ft_setups(
            win,
            shortlist_rank=True,
            enabled_setups=enabled,
        )
        scored.append((ticker, r))
    scored = prefer_right_regime(
        scored,
        missing_of=lambda item: item[1].block_tags or item[1].hard_blocks,
    )
    scored.sort(
        key=lambda item: proximity_key(
            item[1].block_tags or item[1].hard_blocks,
            quality=float(item[1].quality),
            adx=float(item[1].adx),
        ),
    )
    # Prefer live-approved lane proximity when ranking focuses
    live_first = [
        (t, r)
        for t, r in scored
        if (r.setup_id or "") in enabled or r.qualifies
    ]
    return live_first + [x for x in scored if x not in live_first]


def _place_gate(
    policy: SessionPolicy,
    lane: FocusLane,
    action: str,
    ticker: str,
    score: float,
    adx: float,
    now: float,
) -> str | None:
    blocked = policy.place_blocked()
    if blocked:
        return blocked
    min_gap = policy.thresholds().min_gap_s
    if policy.last_place_ts > 0 and now - policy.last_place_ts < min_gap:
        return f"Global tap gap: wait {int(min_gap - (now - policy.last_place_ts))}s"
    same = policy.same_dir_blocked(action, score=None)
    if same:
        return same
    gap = policy.ticker_gap_blocked(ticker)
    if gap:
        return gap
    if lane.last_signal is not None:
        prev_action, prev_ts = lane.last_signal
        if prev_action != action and (now - prev_ts) < FLIP_COOLDOWN_S:
            left = int(FLIP_COOLDOWN_S - (now - prev_ts))
            return f"Flip cooldown: was {prev_action}, wait {left}s"
    dir_block = policy.direction_blocked(action, adx=adx, score=score)
    if dir_block:
        return dir_block
    if lane.open_trade is not None:
        return "Lane already has an open FT"
    return None


def run_session_sim(
    histories: dict[str, pd.DataFrame],
    *,
    hours: float | None = None,
    payout_pct: float = PAYOUT_PCT,
    side_mode: str | None = None,
) -> dict[str, Any]:
    timeline = _align_timeline(histories)
    if len(timeline) < MIN_WARM + 10:
        raise RuntimeError("Not enough synchronized bars for session sim")

    # Leave room for next-bar settlement and warmup.
    start_i = MIN_WARM
    end_i = len(timeline) - 2
    if hours is not None and hours > 0:
        end_i = min(end_i, start_i + int(hours * 60) - 1)
    stamps = timeline[start_i : end_i + 1]
    if len(stamps) < 30:
        raise RuntimeError("Requested window too short after warmup")

    clock = SimClock(t=float(stamps[0].timestamp()))
    policy = SessionPolicy(clock=clock)
    policy.last_qualify_ts = clock.t
    mode = (side_mode or LIVE_SIDE_MODE or "BOTH").upper()
    if mode not in {"UP", "DOWN", "BOTH"}:
        raise ValueError(f"Unknown side mode: {mode}")
    approved = approved_setup_ids()
    enabled = (
        {"up_pullback_reclaim_v2"}
        if mode == "UP"
        else {"trend_pullback"}
        if mode == "DOWN"
        else approved
    )

    skip: set[str] = set()
    ranked = _rank_candidates(histories, stamps[0], skip=skip, enabled=enabled)
    if not ranked:
        raise RuntimeError("Need at least one candidate pair to start single focus")
    lanes = {
        "A": FocusLane("A", ranked[0][0], clock.t),
    }
    for ln in lanes.values():
        policy.remember_ticker(ln.ticker)

    trades: list[SimTrade] = []
    events: list[dict[str, Any]] = []
    rotates = 0
    trade_seq = 0
    eval_cache: dict[tuple[Any, ...], Any] = {}

    def eval_at(
        ticker: str,
        ts: pd.Timestamp,
        *,
        shortlist: bool,
        enabled: set[str] | None,
    ) -> Any | None:
        win = _window(histories, ticker, ts)
        if win is None or len(win) < MIN_FT_1M_BARS:
            return None
        key = (
            ticker,
            str(ts),
            shortlist,
            tuple(sorted(enabled)) if enabled is not None else None,
        )
        if key in eval_cache:
            return eval_cache[key]
        r = evaluate_ft_setups(
            win,
            shortlist_rank=shortlist,
            enabled_setups=enabled,
        )
        eval_cache[key] = (win, r)
        return win, r

    def rank_at(ts: pd.Timestamp, skip: set[str]) -> list[tuple[str, Any]]:
        scored: list[tuple[str, Any]] = []
        for ticker in histories:
            if ticker in skip:
                continue
            packed = eval_at(ticker, ts, shortlist=True, enabled=enabled)
            if packed is None:
                continue
            _win, r = packed
            scored.append((ticker, r))
        scored = prefer_right_regime(
            scored,
            missing_of=lambda item: item[1].block_tags or item[1].hard_blocks,
        )
        scored.sort(
            key=lambda item: proximity_key(
                item[1].block_tags or item[1].hard_blocks,
                quality=float(item[1].quality),
                adx=float(item[1].adx),
            ),
        )
        live_first = [
            (t, r)
            for t, r in scored
            if (r.setup_id or "") in enabled or r.qualifies
        ]
        rest = [x for x in scored if x not in live_first]
        return live_first + rest

    cur_i = 0
    for cur_i, ts in enumerate(stamps):
        clock.t = float(ts.timestamp())

        # Settle open trades whose entry bar's next close is this bar.
        for lane in lanes.values():
            ot = lane.open_trade
            if ot is None:
                continue
            entry_ts = pd.Timestamp(ot.place_ts)
            settled = _next_close(histories, ot.ticker, entry_ts)
            if settled is None:
                continue
            settle_ts, exit_px = settled
            if settle_ts != ts:
                continue
            won = (
                (ot.action == "UP" and exit_px > ot.entry)
                or (ot.action == "DOWN" and exit_px < ot.entry)
            )
            ot.settle_ts = str(settle_ts)
            ot.exit = exit_px
            ot.result = "win" if won else "loss"
            note = policy.on_trade_result(ot.result)
            lane.open_trade = None
            events.append(
                {
                    "ts": str(ts),
                    "event": "result",
                    "trade_id": ot.trade_id,
                    "lane": lane.key,
                    "ticker": ot.ticker,
                    "result": ot.result,
                    "policy_note": note,
                }
            )

        def emit(kind: str, **kwargs: Any) -> None:
            events.append({"ts": str(ts), "event": kind, **kwargs})

        held = {ln.ticker for ln in lanes.values()}
        for lane in list(lanes.values()):
            packed = eval_at(
                lane.ticker, ts, shortlist=False, enabled=enabled
            )
            if packed is None:
                # Missing bar on this pair → rotate away.
                ranked = rank_at(ts, held | set(policy.recent_tickers))
                if ranked and ranked[0][0] != lane.ticker and lane.open_trade is None:
                    rotates += 1
                    new_ticker = ranked[0][0]
                    emit(
                        "rotate",
                        lane=lane.key,
                        from_ticker=lane.ticker,
                        to_ticker=new_ticker,
                        reason="missing bar on focus pair",
                    )
                    lane.ticker = new_ticker
                    lane.attached_ts = clock.t
                    lane.last_price = None
                    lane.last_change_ts = clock.t
                    lane.last_signal = None
                    policy.reset_for_new_pair(lane=lane.key)
                    policy.clock = clock
                    policy.remember_ticker(new_ticker)
                    policy.mark_warmup_done(lane=lane.key)
                    held = {ln.ticker for ln in lanes.values()}
                continue
            win, ft = packed
            price = float(win["Close"].iloc[-1])
            if lane.last_price is None:
                lane.last_price = price
                lane.last_change_ts = clock.t
            elif abs(price - lane.last_price) > 1e-12:
                lane.last_price = price
                lane.last_change_ts = clock.t

            no_move = clock.t - (lane.last_change_ts or lane.attached_ts)
            collecting = clock.t - lane.attached_ts
            stall = None
            if lane.last_change_ts and no_move >= 180.0:
                stall = f"no price move {no_move:.0f}s"
            elif collecting >= 240.0 and policy.warmup_done_ts is None:
                stall = f"no warmup after {collecting:.0f}s"
            policy.mark_warmup_done(lane=lane.key)

            missing = ft.block_tags or ft.hard_blocks
            why = stall or policy.note_market(
                adx=ft.adx or None,
                abs_chg=abs(ft.change_pct),
                qualifies=bool(ft.qualifies),
                candle_range_pct=_range_pct(win),
                warming_entry=False,
                missing=missing,
                quality=ft.quality,
                lane=lane.key,
            )

            if ft.qualifies and ft.action in {"UP", "DOWN"}:
                if (mode == "UP" and ft.action != "UP") or (
                    mode == "DOWN" and ft.action != "DOWN"
                ):
                    emit(
                        "side_shadow",
                        lane=lane.key,
                        ticker=lane.ticker,
                        action=ft.action,
                        side_mode=mode,
                    )
                    continue
                gate = _place_gate(
                    policy,
                    lane,
                    ft.action,
                    lane.ticker,
                    ft.score,
                    ft.adx,
                    clock.t,
                )
                if gate is None:
                    nxt = _next_close(histories, lane.ticker, ts)
                    if nxt is None:
                        continue
                    trade_seq += 1
                    tr = SimTrade(
                        trade_id=trade_seq,
                        lane=lane.key,
                        ticker=lane.ticker,
                        action=ft.action,
                        setup_id=ft.setup_id or "",
                        place_ts=str(ts),
                        entry=price,
                        quality=ft.quality,
                        adx=ft.adx,
                        change_pct=ft.change_pct,
                        indicators=dict(ft.indicators or {}),
                        reason=ft.reason,
                    )
                    lane.open_trade = tr
                    lane.last_signal = (ft.action, clock.t)
                    policy.register_place(ft.action, ticker=lane.ticker)
                    trades.append(tr)
                    emit(
                        "place",
                        trade_id=tr.trade_id,
                        lane=lane.key,
                        ticker=tr.ticker,
                        action=tr.action,
                        setup_id=tr.setup_id,
                        entry=tr.entry,
                    )
                    continue
                emit(
                    "place_blocked",
                    lane=lane.key,
                    ticker=lane.ticker,
                    action=ft.action,
                    reason=gate,
                )

            if why and lane.open_trade is None:
                ranked = rank_at(ts, held | set(policy.recent_tickers))
                if not ranked:
                    ranked = rank_at(ts, {lane.ticker})
                if ranked and ranked[0][0] != lane.ticker:
                    new_ticker = ranked[0][0]
                    rotates += 1
                    emit(
                        "rotate",
                        lane=lane.key,
                        from_ticker=lane.ticker,
                        to_ticker=new_ticker,
                        reason=why,
                    )
                    lane.ticker = new_ticker
                    lane.attached_ts = clock.t
                    lane.last_price = None
                    lane.last_change_ts = clock.t
                    lane.last_signal = None
                    policy.reset_for_new_pair(lane=lane.key)
                    policy.clock = clock
                    policy.remember_ticker(new_ticker)
                    policy.mark_warmup_done(lane=lane.key)
                    held = {ln.ticker for ln in lanes.values()}

    settled = [t for t in trades if t.result in {"win", "loss"}]
    wins = sum(t.result == "win" for t in settled)
    losses = len(settled) - wins
    by_side: dict[str, Counter] = defaultdict(Counter)
    by_setup: dict[str, Counter] = defaultdict(Counter)
    for t in settled:
        by_side[t.action][t.result] += 1
        by_setup[t.setup_id or "?"][t.result] += 1

    def pack_bucket(c: Counter) -> dict[str, Any]:
        n = c["win"] + c["loss"]
        w = c["win"]
        wr = 100.0 * w / n if n else 0.0
        return {
            "n": n,
            "wins": w,
            "losses": c["loss"],
            "wr_pct": round(wr, 2),
            "wilson90_lower_pct": round(_wilson_lower(w, n), 2),
            "expectancy_per_1": round(
                (w / n) * (payout_pct / 100.0) - ((n - w) / n) if n else 0.0,
                4,
            ),
        }

    # Chronological OOS by clock time, not by changing trade density.
    time_cut = stamps[0] + (stamps[-1] - stamps[0]) * 0.75
    train = [t for t in settled if pd.Timestamp(t.place_ts) < time_cut]
    oos = [t for t in settled if pd.Timestamp(t.place_ts) >= time_cut]

    payload = {
        "generated_at": _ts(),
        "payout_pct": payout_pct,
        "breakeven_wr_pct": round(100.0 / (1.0 + payout_pct / 100.0), 2),
        "live_lanes": sorted(LIVE_SETUP_LANES),
        "side_mode": mode,
        "focus_count": 1,
        "bars_simulated": len(stamps),
        "hours_simulated": round(len(stamps) / 60.0, 2),
        "start_ts": str(stamps[0]),
        "end_ts": str(stamps[-1]),
        "rotates": rotates,
        "places": len(trades),
        "settled": len(settled),
        "open_at_end": len(trades) - len(settled),
        "overall": pack_bucket(Counter(t.result for t in settled)),
        "by_side": {k: pack_bucket(v) for k, v in sorted(by_side.items())},
        "by_setup": {k: pack_bucket(v) for k, v in sorted(by_setup.items())},
        "train": pack_bucket(Counter(t.result for t in train)),
        "oos": pack_bucket(Counter(t.result for t in oos)),
        "oos_by_side": {
            side: pack_bucket(Counter(t.result for t in oos if t.action == side))
            for side in ("UP", "DOWN")
        },
        "trades": [
            {
                "trade_id": t.trade_id,
                "lane": t.lane,
                "ticker": t.ticker,
                "action": t.action,
                "setup_id": t.setup_id,
                "place_ts": t.place_ts,
                "settle_ts": t.settle_ts,
                "entry": t.entry,
                "exit": t.exit,
                "result": t.result,
                "quality": t.quality,
                "adx": round(t.adx, 3),
                "change_pct": round(t.change_pct, 6),
                "reason": t.reason,
                "indicators": t.indicators,
            }
            for t in trades
        ],
        "events_tail": events[-80:],
        "event_counts": dict(Counter(e["event"] for e in events)),
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _print_report(payload: dict[str, Any]) -> None:
    console.print(
        Panel(
            f"[bold]Session sim[/] · single focus · side {payload['side_mode']} · live lanes "
            f"{', '.join(payload['live_lanes']) or '—'}\n"
            f"{payload['hours_simulated']}h · {payload['bars_simulated']} bars · "
            f"{payload['rotates']} rotates · {payload['settled']} settled",
            border_style="cyan",
        )
    )
    t = Table(title="Results", box=None)
    t.add_column("Bucket")
    t.add_column("W/L")
    t.add_column("WR%")
    t.add_column("Wilson90")
    t.add_column("EV/$1")
    for name, key in (
        ("Overall", "overall"),
        ("Train 75% time", "train"),
        ("OOS 25% time", "oos"),
    ):
        b = payload[key]
        t.add_row(
            name,
            f"{b['wins']}/{b['losses']}",
            str(b["wr_pct"]),
            str(b["wilson90_lower_pct"]),
            str(b["expectancy_per_1"]),
        )
    for side, b in payload.get("by_side", {}).items():
        t.add_row(
            f"Side {side}",
            f"{b['wins']}/{b['losses']}",
            str(b["wr_pct"]),
            str(b["wilson90_lower_pct"]),
            str(b["expectancy_per_1"]),
        )
    for side, b in payload.get("oos_by_side", {}).items():
        t.add_row(
            f"OOS {side}",
            f"{b['wins']}/{b['losses']}",
            str(b["wr_pct"]),
            str(b["wilson90_lower_pct"]),
            str(b["expectancy_per_1"]),
        )
    console.print(t)
    be = payload["breakeven_wr_pct"]
    oos = payload["oos"]
    verdict = (
        "[green]OOS above breakeven[/]"
        if oos["n"] >= 20 and oos["wr_pct"] > be
        else "[yellow]OOS not yet DEMO-ready[/]"
    )
    console.print(
        f"{verdict} · breakeven {be}% · events {payload.get('event_counts')}\n"
        f"[dim]Full dump → {OUT_PATH.name}[/]"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Live-path FT session simulator")
    ap.add_argument("--force-fetch", action="store_true")
    ap.add_argument("--history-pages", type=int, default=3)
    ap.add_argument(
        "--side",
        choices=("UP", "DOWN", "BOTH"),
        default="UP",
        help="Side placed by the simulated live gate",
    )
    ap.add_argument("--cache-max-age", type=float, default=30.0, help="minutes")
    ap.add_argument(
        "--hours",
        type=float,
        default=0.0,
        help="Limit simulated hours from warmup (0 = full synced history)",
    )
    args = ap.parse_args()

    console.print(
        Panel(
            "[bold]FT session simulator[/]\n"
            "Single-focus hunter · POLICY · side gate · next-bar settle\n"
            "Accelerated offline · not a broker clone",
            border_style="green",
        )
    )
    hist = fetch_histories(
        force=args.force_fetch,
        max_age_s=max(60.0, args.cache_max_age * 60.0),
        history_pages=max(1, args.history_pages),
    )
    if not hist:
        console.print("[red]No history available.[/]")
        return
    hours = args.hours if args.hours > 0 else None
    payload = run_session_sim(hist, hours=hours, side_mode=args.side)
    _print_report(payload)


if __name__ == "__main__":
    main()
