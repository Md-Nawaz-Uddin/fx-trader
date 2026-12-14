# AI-Generated Code - 2026-09-15 - Composer
"""Real OT trading costs, straight from the broker.

Olymp Trade publishes a per-pair commission rate on e:1051 and the asset's
trading window on e:1054. Guessing these is how a backtest lies to you: the
commission alone is ~0.18% of volume, which on a 5m ATR stop is over 1R.

  python -m forex.costs            # calibrate every pair, write fx_costs.json

Everything downstream (lab, sweep, live gate) reads the calibration when it
exists and falls back to COST_BPS_BY_CLASS estimates when it doesn't.
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from forex.config import (
    CONF_TIER_HIGH,
    CONF_TIER_MID,
    MAX_RISK_FRAC,
    MIN_STOP_FRAC,
    MIN_STOP_USD,
    MIN_TP_FRAC,
)

COSTS_PATH = Path(__file__).resolve().parent / "data" / "fx_costs.json"

E_ASSET_COMMISSION = 1051
E_ASSET_INFO = 1054

# When OT hasn't published allowed_multiplicators yet, use class defaults
# measured from live e:1054 (2026-09-15).
_CLASS_DEFAULT_MULT: dict[str, int] = {
    "fx": 100,
    "currency": 100,
    "metal": 5,
    "crypto": 10,
    "stock": 10,
    "etf": 10,
    "commodity": 10,
    "index": 10,
    "other": 10,
}

_CACHE: dict[str, Any] | None = None


def load_costs() -> dict[str, Any]:
    """{pair: {commission_bps, group, time_open, time_close, …, multiplicators}}."""
    global _CACHE
    if _CACHE is None:
        try:
            _CACHE = json.loads(COSTS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            _CACHE = {}
    return _CACHE


def reload_costs() -> dict[str, Any]:
    global _CACHE
    _CACHE = None
    return load_costs()


def commission_bps(pair: str) -> float | None:
    """Measured round-trip cost in bps for a pair, or None if uncalibrated."""
    rec = load_costs().get(str(pair).upper())
    if not isinstance(rec, dict):
        return None
    bps = rec.get("commission_bps")
    return float(bps) if isinstance(bps, (int, float)) else None


COMMISSION_LOG_PATH = COSTS_PATH.parent / "fx_commission_log.jsonl"
# One line of the hunt pairs' rates at most this often: the record of how the
# rates move, for pricing past bars later.
COMMISSION_LOG_EVERY_S = 15 * 60.0
_LAST_LOGGED_AT = 0.0


def commission_age_s(pair: str, *, now: float | None = None) -> float | None:
    """Seconds since this pair's rate was read from Olymp Trade, or None."""
    rec = load_costs().get(str(pair).upper())
    at = rec.get("commission_at") if isinstance(rec, dict) else None
    if not isinstance(at, (int, float)):
        return None
    return max(0.0, (time.time() if now is None else float(now)) - float(at))


def commission_table_at() -> float | None:
    """When the newest rate in the table in force was read (epoch), or None."""
    stamps = [
        float(rec["commission_at"])
        for rec in load_costs().values()
        if isinstance(rec, dict) and isinstance(rec.get("commission_at"), (int, float))
    ]
    return max(stamps) if stamps else None


_HISTORY: tuple[float, list[tuple[int, dict[str, float]]]] | None = None


def commission_history() -> list[tuple[int, dict[str, float]]]:
    """Every rate table on record as (epoch, {pair: bps}), oldest first."""
    global _HISTORY
    try:
        mtime = COMMISSION_LOG_PATH.stat().st_mtime
    except OSError:
        return []
    if _HISTORY is not None and _HISTORY[0] == mtime:
        return _HISTORY[1]
    rows: list[tuple[int, dict[str, float]]] = []
    try:
        with COMMISSION_LOG_PATH.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                    rows.append((int(rec["ts"]), dict(rec["bps"])))
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue
    except OSError:
        return []
    rows.sort(key=lambda r: r[0])
    _HISTORY = (mtime, rows)
    return rows


def commission_bps_at(pair: str, ts: float) -> float | None:
    """The rate in force for a pair at a past moment, or None when unknown.

    The last table read at or before ``ts`` (the first one on record for
    anything older). A fill from October is replayed with October's rate:
    priced with November's, silver's wider cost pad stopped out a trade that
    in fact reached its target.
    """
    key = str(pair).upper()
    best: float | None = None
    for at, table in commission_history():
        rate = table.get(key)
        if not isinstance(rate, (int, float)) or rate <= 0:
            continue
        if at <= ts or best is None:
            best = float(rate)
        if at > ts:
            break
    return best


def apply_commissions(
    table: dict[str, float],
    *,
    now: float | None = None,
    persist: bool = True,
    log: bool = True,
) -> int:
    """Take a fresh e:1051 table as the rates in force. Returns pairs updated.

    The lab, the scan and the order all price a stop through
    ``commission_bps``, so one call here moves every one of them together.
    """
    global _LAST_LOGGED_AT
    ts = time.time() if now is None else float(now)
    costs = load_costs()
    n = 0
    for pair, bps in table.items():
        try:
            rate = float(bps)
        except (TypeError, ValueError):
            continue
        if not pair or not (rate > 0) or not math.isfinite(rate):
            continue
        rec = costs.setdefault(str(pair).upper(), {})
        rec["commission_bps"] = round(rate, 3)
        rec["commission_at"] = int(ts)
        n += 1
    if not n:
        return 0
    if persist:
        try:
            COSTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = COSTS_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(costs, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(COSTS_PATH)
        except OSError:
            pass
    if log and ts - _LAST_LOGGED_AT >= COMMISSION_LOG_EVERY_S:
        try:
            from forex.universe import search_jobs

            hunt = {str(t).upper() for t, _a in search_jobs()}
            row = {
                "ts": int(ts),
                "bps": {
                    str(p).upper(): round(float(b), 3)
                    for p, b in sorted(table.items())
                    if str(p).upper() in hunt
                },
            }
            with COMMISSION_LOG_PATH.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            _LAST_LOGGED_AT = ts
        except (OSError, TypeError, ValueError):
            pass
    return n


async def fetch_commissions_async(
    *, token: str | None = None, wait_s: float = 6.0
) -> dict[str, float]:
    """Every pair's commission right now, in bps, read from a fresh socket.

    Olymp Trade sends the whole e:1051 table once, when a socket subscribes
    to it. Subscribing again on the same socket is not answered (probed
    2026-11-24), so each reading is its own short connection. The rates
    move: the FX rates read on 24 Nov 2026 were about double those of 15 Sep
    (fills through 13 Nov still paid the September rates), and they drift a
    few percent from one minute to the next. Read-only: no order, no account
    call.
    """
    import websockets

    from ot_ws_feed import ORIGIN, USER_AGENT, WS_URIS, _fmt

    from forex.ot_token import load_token

    token = token or load_token()
    if not token:
        return {}
    got: dict[str, dict[str, Any]] = {}
    async with websockets.connect(
        WS_URIS[0],
        origin=ORIGIN,
        additional_headers={
            "Cookie": f"access_token={token}; session={token}",
            "User-Agent": USER_AGENT,
        },
        ping_interval=None,
        ping_timeout=None,
        open_timeout=8,
        max_size=4 * 1024 * 1024,
        close_timeout=2,
    ) as ws:
        await ws.send(_fmt(98, [E_ASSET_COMMISSION]))
        deadline = time.time() + float(wait_s)
        quiet_from: float | None = None
        while time.time() < deadline:
            # The table comes in one or two frames; stop once it has gone quiet.
            if quiet_from is not None and time.time() - quiet_from >= 0.5:
                break
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            before = len(got)
            _ingest(raw, got)
            if len(got) > before:
                quiet_from = time.time()
    return {
        pair: float(rec["commission_bps"])
        for pair, rec in got.items()
        if isinstance(rec.get("commission_bps"), (int, float))
    }


async def refresh_commissions_async(*, wait_s: float = 6.0) -> int:
    """Read the live table and put it in force. Returns pairs updated (0 = no answer)."""
    try:
        table = await fetch_commissions_async(wait_s=wait_s)
    except Exception:  # noqa: BLE001 — a failed reading keeps the last table
        return 0
    return apply_commissions(table) if table else 0


def _pair_mult_meta(pair: str) -> tuple[list[int], int | None]:
    """Return (allowed_multiplicators, default) for a pair from calibration."""
    rec = load_costs().get(str(pair).upper()) or {}
    allowed: list[int] = []
    allowed_raw = rec.get("allowed_multiplicators")
    if isinstance(allowed_raw, list):
        for x in allowed_raw:
            try:
                allowed.append(int(x))
            except (TypeError, ValueError):
                continue
    allowed = sorted(set(allowed))
    default = rec.get("default_multiplicator")
    try:
        default_i = int(default) if default is not None else None
    except (TypeError, ValueError):
        default_i = None
    return allowed, default_i


def multiplicator_for(pair: str, *, prefer: int | None = None) -> int:
    """OT-legal leverage for this pair (from e:1054), never a blind stock default.

    FX majors typically allow 50/100/200/500 (default 100). Stocks allow 1/10/20
    (default 10). Sending 10 on NZDJPY is refused as invalid_multiplicator_value.
    """
    from forex.universe import asset_class_for

    allowed, default_i = _pair_mult_meta(pair)
    rec = load_costs().get(str(pair).upper()) or {}

    if prefer is not None and allowed and prefer in allowed:
        return int(prefer)
    if prefer is not None and not allowed:
        return int(prefer)
    if default_i is not None and (not allowed or default_i in allowed):
        return default_i
    if allowed:
        # Prefer the broker default band: middle suggestion, else lowest allowed.
        suggestions = rec.get("multiplicator_suggestions") or []
        for s in suggestions:
            try:
                s_i = int(s)
            except (TypeError, ValueError):
                continue
            if s_i in allowed:
                return s_i
        return min(allowed)

    klass = str(rec.get("group") or asset_class_for(pair) or "other").lower()
    if klass == "currency":
        klass = "fx"
    return int(_CLASS_DEFAULT_MULT.get(klass, _CLASS_DEFAULT_MULT["other"]))


def confidence_score(
    *,
    quality: float = 0.0,
    lab_ev: float | None = None,
    adx: float = 0.0,
) -> float:
    """0..1 confidence from setup quality, lab expectancy, and ADX band.

    Live journal showed every place at conf=1.0 / profile=high because a
    fully-qualified setup already prints quality≈1.0, then lab_ev and ADX
    pushed it over the ceiling. Remap so a clean signal lands mid-tier and
    only genuinely strong confluence reaches HIGH.
    """
    q = max(0.0, min(1.0, float(quality or 0.0)))
    # quality 0.80 → ~0.55, quality 1.00 → ~0.70 (mid band, not high)
    score = 0.30 + 0.40 * q
    if lab_ev is not None and lab_ev > 0:
        score += min(0.12, float(lab_ev) * 0.4)
    adx_v = float(adx or 0.0)
    if 22.0 <= adx_v <= 35.0:
        score += 0.08
    elif adx_v > 45.0:
        # Very strong ADX often means late / extended — slight penalty.
        score -= 0.05
    return max(0.0, min(1.0, score))


def risk_budget_usd(
    cap: float,
    *,
    quality: float = 0.0,
    lab_ev: float | None = None,
) -> float:
    """Dollars this trade may lose at the stop. 5–10% of the cap, not the cap.

    Position = dollars at risk ÷ stop distance. A pattern on the +0.05R gate
    risks 5% of the cap. One at +0.30R risks 10%. Quality only tilts inside
    that band. On a $20 cap that is $1.00 to $2.00 at the stop.
    """
    cap_f = max(0.0, float(cap))
    if cap_f <= 0:
        return 0.0
    ev = float(lab_ev or 0.0)
    frac = 0.05 + 0.05 * min(1.0, max(0.0, (ev - 0.05) / 0.25))
    q = max(0.0, min(1.0, float(quality or 0.0)))
    frac *= 0.90 + 0.10 * q
    frac = min(0.10, max(0.05, frac))
    return round(cap_f * frac, 2)


def multiplicator_for_confidence(
    pair: str,
    *,
    quality: float = 0.0,
    lab_ev: float | None = None,
    adx: float = 0.0,
) -> int:
    """Pick OT-legal leverage from setup confidence — not a blind default.

    Tiers within the pair's allowed list (around the broker default):
      score < 0.65  → one step below default (cautious)
      0.65..0.82    → broker default
      >= 0.82       → one step above default (never the absolute max if >2× default)
    """
    allowed, default_i = _pair_mult_meta(pair)
    if not allowed:
        return multiplicator_for(pair)

    if default_i is not None and default_i in allowed:
        default = default_i
    else:
        default = multiplicator_for(pair)
        if default not in allowed:
            default = allowed[len(allowed) // 2]

    di = allowed.index(default)
    score = confidence_score(quality=quality, lab_ev=lab_ev, adx=adx)

    if score < CONF_TIER_MID:
        pick = allowed[max(0, di - 1)]
    elif score < CONF_TIER_HIGH:
        pick = default
    else:
        step_up = allowed[min(di + 1, len(allowed) - 1)]
        # Avoid leaping to a wild top tier (e.g. ×500) on a single hot score.
        if step_up > default * 2:
            pick = default
        else:
            pick = step_up
    return int(pick)


def multiplicator_for_risk(
    pair: str,
    *,
    entry: float,
    risk_px: float,
    amount: float,
    prefer: int,
    max_risk_frac: float = MAX_RISK_FRAC,
) -> tuple[int, float]:
    """Step leverage down until the plan's stop costs at most the risk budget.

    The dollar stop is ``(risk_px / entry) * amount * multiplicator``. A wide
    ATR stop on high leverage therefore risks far more of the stake than
    intended — EURCHF/USDCAD/GBPAUD each risked ~21% of stake at x200. Sizing
    leverage to the stop (instead of clipping the stop) keeps the exit exactly
    where the plan put it.

    Returns (multiplicator, projected_stop_usd).
    """
    allowed, _default = _pair_mult_meta(pair)
    prefer = int(prefer)
    if entry <= 0 or risk_px <= 0 or amount <= 0:
        return prefer, 0.0

    def stop_usd(mult: int) -> float:
        return (risk_px / entry) * float(amount) * float(mult)

    budget = float(max_risk_frac) * float(amount)
    candidates = [m for m in (allowed or [prefer]) if m <= prefer] or [
        min(allowed or [prefer])
    ]
    pick: int | None = None
    for mult in sorted(candidates, reverse=True):
        cost = stop_usd(mult)
        if cost <= budget:
            pick = int(mult)
            break
    if pick is None:
        # Even the smallest legal leverage exceeds the budget — use it and report.
        smallest = int(min(candidates))
        return smallest, stop_usd(smallest)
    # OT floors the dollar stop at MIN_STOP_USD. If the planned stop is worth
    # less than that at this leverage, the broker silently widens the REAL
    # stop (XAUUSD #367487432: plan $0.12 → OT $0.25 = 2× the ATR stop, RR
    # 2.5 → 1.2). Step leverage UP within the budget until the plan's own
    # stop clears the floor, so the exit stays where the plan put it.
    if stop_usd(pick) < MIN_STOP_USD:
        for mult in sorted(m for m in (allowed or []) if m > pick):
            cost = stop_usd(mult)
            if cost > budget:
                break
            pick = int(mult)
            if cost >= MIN_STOP_USD:
                break
    return pick, stop_usd(pick)


def size_stake_for_stops(
    pair: str,
    *,
    entry: float,
    risk_px: float,
    reward_px: float,
    amount: float,
    prefer: int,
) -> tuple[int, float, float]:
    """(multiplicator, stake, stop_usd) that OT will attach without widening.

    ``multiplicator_for_risk`` picks the dollar risk. OT then refuses that
    stop when it is under 6% of the margin (XAGUSD $50 ×5 risked $1.64 = 3.3%
    and every modify came back incorrect_stop_condition). Raising leverage
    and lowering the margin by the same factor keeps the dollar risk and the
    price stop, and makes that stop a legal fraction of the margin.

    Returns the caller's amount unchanged when the stop is already legal, or
    when no allowed leverage can reach 6% (the send path then widens it).
    """
    mult, stop_usd = multiplicator_for_risk(
        pair, entry=entry, risk_px=risk_px, amount=amount, prefer=prefer
    )
    amount = float(amount)
    if entry <= 0 or risk_px <= 0 or amount <= 0 or stop_usd <= 0:
        return mult, amount, stop_usd
    rr = (float(reward_px) / float(risk_px)) if reward_px and reward_px > 0 else 2.0
    need = max(MIN_STOP_FRAC, MIN_TP_FRAC / rr if rr > 0 else MIN_STOP_FRAC)
    if stop_usd / amount + 1e-12 >= need:
        return mult, amount, stop_usd
    per = float(risk_px) / float(entry)
    if per <= 0:
        return mult, amount, stop_usd
    allowed, _default = _pair_mult_meta(pair)
    pick: int | None = None
    for m in sorted(set(allowed or [mult])):
        if per * float(m) + 1e-12 >= need:
            pick = int(m)
            break
    if pick is None:
        return mult, amount, stop_usd
    sl_frac = per * float(pick)
    stake = min(amount, math.floor((stop_usd / sl_frac) * 100.0) / 100.0)
    min_stake = max(1.0, math.ceil((MIN_STOP_USD / sl_frac) * 100.0) / 100.0)
    if stake < min_stake:
        stake = min(amount, min_stake)
    return pick, stake, per * pick * stake


def size_for_fixed_risk(
    pair: str,
    *,
    entry: float,
    risk_px: float,
    reward_px: float,
    cap: float,
    risk_usd: float,
    prefer: int,
) -> tuple[int, float, float]:
    """(multiplicator, margin, stop_usd) so the stop loses about ``risk_usd``.

    Position = dollars at risk / stop distance (Tharp, Basso). Margin is
    whatever that requires, and never more than the cap. Olymp Trade also
    demands the stop be at least 6% of margin, so leverage is the smallest
    step that clears 6% without raising the dollar risk.
    """
    cap_f = max(0.0, float(cap))
    target = max(0.0, float(risk_usd))
    if entry <= 0 or risk_px <= 0 or cap_f <= 0 or target <= 0:
        return int(prefer), cap_f, 0.0
    per = float(risk_px) / float(entry)
    if per <= 0:
        return int(prefer), cap_f, 0.0
    rr = (float(reward_px) / float(risk_px)) if reward_px and reward_px > 0 else 2.0
    need = max(MIN_STOP_FRAC, MIN_TP_FRAC / rr if rr > 0 else MIN_STOP_FRAC)
    allowed, _default = _pair_mult_meta(pair)
    choices = sorted(set(allowed or [int(prefer)]))
    pick: int | None = None
    for m in choices:
        if per * float(m) + 1e-12 >= need:
            pick = int(m)
            break
    if pick is None:
        # No legal leverage clears 6%. Fall back to the cap-based sizer;
        # the send path widens the stop to the broker floor.
        return size_stake_for_stops(
            pair,
            entry=entry,
            risk_px=risk_px,
            reward_px=reward_px,
            amount=cap_f,
            prefer=prefer,
        )
    sl_frac = per * float(pick)
    margin = min(cap_f, math.floor((target / sl_frac) * 100.0) / 100.0)
    min_margin = max(1.0, math.ceil((MIN_STOP_USD / sl_frac) * 100.0) / 100.0)
    if margin < min_margin:
        margin = min(cap_f, min_margin)
    return pick, margin, per * pick * margin


def is_tradable_now(pair: str, *, now: float | None = None) -> bool | None:
    """Use OT's published window instead of discovering closure via a refusal.

    Returns False only when the snapshot still looks current. A stale
    ``locked_reason=schedule`` (common when ``fx_costs.json`` was calibrated
    outside the US cash session) used to permanently drop all stocks from the
    live book — Book scan 36 instead of 51 — until the next calibrate.
    """
    rec = load_costs().get(str(pair).upper())
    if not isinstance(rec, dict):
        return None
    ts = time.time() if now is None else now
    t_open, t_close = rec.get("time_open"), rec.get("time_close")
    has_window = isinstance(t_open, (int, float)) and isinstance(t_close, (int, float))
    # Both boundaries already in the past → calibration is stale; don't trust
    # locked_reason either. Unknown is safer than a permanent skip.
    if has_window and float(t_open) < ts and float(t_close) < ts:
        return None
    if rec.get("locked_reason"):
        return False
    if not has_window:
        return None
    # OT reports the next open/close boundary; closed when we're past close
    # and still short of the next open.
    if float(t_close) > ts:
        return True
    return ts >= float(t_open)


def _ingest(raw: str, out: dict[str, dict[str, Any]]) -> None:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        ev, d = msg.get("e"), msg.get("d")
        if not isinstance(d, list):
            continue
        for item in d:
            if not isinstance(item, dict):
                continue
            if ev == E_ASSET_COMMISSION:
                pair = str(item.get("pair") or "").upper()
                rate = item.get("commission")
                if pair and isinstance(rate, (int, float)):
                    out.setdefault(pair, {})["commission_bps"] = round(
                        float(rate) * 10_000.0, 3
                    )
            elif ev == E_ASSET_INFO:
                pair = str(item.get("id") or "").upper()
                if not pair:
                    continue
                rec = out.setdefault(pair, {})
                for src, dst in (
                    ("group", "group"),
                    ("time_open", "time_open"),
                    ("time_close", "time_close"),
                    ("locked_reason", "locked_reason"),
                    ("precision", "precision"),
                    ("allowed_multiplicators", "allowed_multiplicators"),
                    ("default_multiplicator", "default_multiplicator"),
                    ("min_multiplicator", "min_multiplicator"),
                    ("max_multiplicator", "max_multiplicator"),
                    ("multiplicator_suggestions", "multiplicator_suggestions"),
                ):
                    if src in item:
                        rec[dst] = item[src]


async def calibrate_async(pairs: list[str], *, per_pair_s: float = 0.35) -> dict:
    import websockets

    from ot_ws_feed import (
        E_SELECT_ASSET,
        ORIGIN,
        USER_AGENT,
        WS_URIS,
        _fmt,
    )

    # The forex token, not the fixed-time one beside trade_planner.py: that
    # file expired on 2026-09-20 and this calibration silently stopped.
    from forex.ot_token import load_token

    token = load_token()
    if not token:
        raise RuntimeError("No OT token — run the live flow once to log in.")

    out: dict[str, dict[str, Any]] = {}
    async with websockets.connect(
        WS_URIS[0],
        origin=ORIGIN,
        additional_headers={
            "Cookie": f"access_token={token}; session={token}",
            "User-Agent": USER_AGENT,
        },
        ping_interval=None,
        ping_timeout=None,
        open_timeout=12,
        max_size=4 * 1024 * 1024,
        close_timeout=3,
    ) as ws:
        await ws.send(_fmt(98, [E_ASSET_COMMISSION, E_ASSET_INFO]))
        for pair in pairs:
            await ws.send(_fmt(E_SELECT_ASSET, [{"pair": pair}]))
            await ws.send(_fmt(E_ASSET_COMMISSION, [{"pair": pair}]))
            await ws.send(_fmt(E_ASSET_INFO, [{"pair": pair}]))
            deadline = time.time() + per_pair_s
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=per_pair_s)
                except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                    break
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                _ingest(raw, out)
        # Drain whatever is still in flight.
        drain = time.time() + 5.0
        while time.time() < drain:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                break
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            _ingest(raw, out)
    return out


def main() -> None:
    from rich.console import Console

    from forex.universe import search_jobs

    console = Console()
    pairs = sorted({str(j).upper() for j in search_jobs()})
    console.print(f"[cyan]Calibrating OT costs[/] for {len(pairs)} pairs…")
    try:
        out = asyncio.run(calibrate_async(pairs))
    except Exception as exc:  # noqa: BLE001
        console.print(f"[red]Calibration failed:[/] {type(exc).__name__}: {exc}")
        return
    # Merge into any existing calibration so a partial fetch doesn't wipe history.
    existing = {}
    if COSTS_PATH.is_file():
        try:
            existing = json.loads(COSTS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = {}
    for pair, rec in out.items():
        existing.setdefault(pair, {}).update(rec)
    COSTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    COSTS_PATH.write_text(
        json.dumps(existing, indent=2, sort_keys=True), encoding="utf-8"
    )
    reload_costs()
    # Stamp the rates just read and add them to the rate history.
    apply_commissions(
        {
            pair: rec["commission_bps"]
            for pair, rec in out.items()
            if isinstance(rec.get("commission_bps"), (int, float))
        }
    )
    priced = {k: v for k, v in existing.items() if "commission_bps" in v}
    with_mult = {
        k: v for k, v in existing.items() if v.get("allowed_multiplicators")
    }
    if not priced and not with_mult:
        console.print("[yellow]No e:1051/1054 frames — is the token still valid?[/]")
        return
    if priced:
        vals = sorted(float(v["commission_bps"]) for v in priced.values())
        mid = vals[len(vals) // 2]
        console.print(
            f"[green]Calibrated {len(priced)} pairs[/] · median {mid:.1f} bps · "
            f"range {vals[0]:.1f}–{vals[-1]:.1f} bps → {COSTS_PATH}"
        )
    console.print(
        f"[green]Multipliers[/] for {len(with_mult)} pairs · "
        f"e.g. NZDJPY×{multiplicator_for('NZDJPY')} "
        f"EURUSD×{multiplicator_for('EURUSD')} "
        f"AAPL×{multiplicator_for('AAPL')} "
        f"XAUUSD×{multiplicator_for('XAUUSD')}"
    )
    console.print(
        "[dim]A 2R system needs stop distance ≫ cost. "
        "cost_r = commission / (stop distance as % of price).[/]"
    )


if __name__ == "__main__":
    main()
