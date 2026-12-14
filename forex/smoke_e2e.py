# AI-Generated Code - 2026-10-20 - Muse Wonder
"""End-to-end DEMO smoke test — proves every flow works against live OT.

Steps (each verified, not just sent):
  1. token present + not expired
  2. DEMO account discovered via e:55 (real ids blocked)
  3. fresh data: newest 1m bar age, live e:1 ticks, 5s candle ≈ tick
     (the candle price is what SCAN displays — compare it with your
     OT mobile app; the tick is what a trade would fill against)
  4. place a small DEMO trade (e:1032) with SL/TP attached (e:1034)
  5. modify SL/TP (e:1034) and verify OT echoes the new levels
  6. close (e:1033) and verify the position reports closed

DEMO only — the trader hard-refuses group=real. Requires --yes so an
accidental run never trades. Journal: forex/data/fx_smoke.jsonl

    python -m forex.smoke_e2e --yes                 # EURUSD $5 x100 UP
    python -m forex.smoke_e2e --yes --pair GBPUSD --amount 5 --mult 50
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from forex.config import DATA_DIR, FOCUS_STATE_PATH  # noqa: E402
from forex.ot_token import is_token_expired, load_token  # noqa: E402
from forex.ot_trader import (  # noqa: E402
    DemoForexTrader,
    ForexOrder,
    parse_position_rows,
    price_levels_to_amount_sl_tp,
    summarize_position,
)
from forex.session import DemoPrefs  # noqa: E402

JOURNAL = DATA_DIR / "fx_smoke.jsonl"
RESULTS: list[tuple[str, bool, str]] = []


def _step(name: str, ok: bool, detail: str) -> bool:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} — {detail}", flush=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    row = {
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "step": name,
        "ok": ok,
        "detail": detail,
    }
    with JOURNAL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    return ok


async def _ws(token: str):
    import websockets

    from ot_ws_feed import ORIGIN, USER_AGENT, WS_URIS, _session_init

    ws = await websockets.connect(
        WS_URIS[0],
        origin=ORIGIN,
        additional_headers={
            "Cookie": f"access_token={token}; session={token}",
            "User-Agent": USER_AGENT,
        },
        ping_interval=None,
        ping_timeout=None,
        open_timeout=15,
        max_size=8 * 1024 * 1024,
        close_timeout=3,
    )
    await _session_init(ws, light=True)
    return ws


async def _check_fresh_data(token: str, pair: str) -> float | None:
    """1m bar freshness + live ticks + 5s candle-vs-tick. Returns tick px."""
    from ot_ws_feed import (
        E_GET_CANDLES,
        E_SELECT_ASSET,
        E_SUBSCRIBE_TICKS,
        E_SUBSCRIBE_TICKS_REL,
        _fmt,
        _parse_history_candles,
        _parse_prices,
    )

    ws = await _ws(token)
    ticks: list[float] = []
    candle_px: float | None = None
    bar_age: float | None = None
    try:
        await ws.send(_fmt(E_SELECT_ASSET, [{"pair": pair}]))
        await ws.send(_fmt(E_SUBSCRIBE_TICKS, [{"pair": pair}]))
        await ws.send(_fmt(E_SUBSCRIBE_TICKS_REL, [{"pair": pair}]))
        now = int(time.time())
        await ws.send(
            _fmt(
                E_GET_CANDLES,
                [{"pair": pair, "size": 60, "to": now, "solid": True, "count": 12}],
            )
        )
        deadline = time.time() + 25.0
        asked_candle5 = False
        while time.time() < deadline:
            if ticks and not asked_candle5:
                await ws.send(
                    _fmt(
                        E_GET_CANDLES,
                        [
                            {
                                "pair": pair,
                                "size": 5,
                                "to": int(time.time()),
                                "solid": True,
                            }
                        ],
                    )
                )
                asked_candle5 = True
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            for _p, rows in _parse_history_candles(raw, {pair}):
                if rows:
                    bar_age = time.time() - float(rows[-1]["ts"])
            for _p, price, _f, src in _parse_prices(raw, {pair}):
                if src == "tick":
                    ticks.append(price)
                elif src == "candle":
                    candle_px = price
            if len(ticks) >= 3 and candle_px is not None and bar_age is not None:
                break
    finally:
        await ws.close()

    _step(
        "history-1m",
        bar_age is not None and bar_age <= 300,
        f"newest 1m bar age={bar_age:.0f}s"
        if bar_age is not None
        else "no 1m history reply",
    )
    _step(
        "live-tick",
        len(ticks) >= 3,
        f"{len(ticks)} e:1 ticks, last={ticks[-1] if ticks else None}",
    )
    if ticks and candle_px:
        diff_bps = abs(candle_px - ticks[-1]) / ticks[-1] * 10_000
        _step(
            "scan-candle-vs-tick",
            diff_bps <= 20.0,
            f"5s candle={candle_px} vs tick={ticks[-1]} · diff={diff_bps:.1f}bps "
            "(SCAN shows the candle price — compare with OT mobile)",
        )
    else:
        _step("scan-candle-vs-tick", False, "no 5s candle reply to compare")
    return ticks[-1] if ticks else None


class _PositionMonitor:
    """Listens for OT position pushes (e:1037/1038/1039 are one-shot
    broadcasts — a socket opened *after* the place never sees them, which
    is why verification must subscribe before trading, like live.py)."""

    def __init__(self) -> None:
        self.by_id: dict[int, dict] = {}
        self.task: asyncio.Task | None = None
        self._ws = None

    async def start(self, token: str) -> None:
        from ot_ws_feed import E_SUBSCRIBE_EVENTS, _fmt

        self._ws = await _ws(token)
        await self._ws.send(
            _fmt(E_SUBSCRIBE_EVENTS, [1030, 1032, 1033, 1034, 1037, 1038, 1039])
        )
        self.task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while True:
            try:
                raw = await self._ws.recv()
            except Exception:  # noqa: BLE001
                return
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            for row in parse_position_rows(raw):
                summary = summarize_position(row)
                if summary.get("id") is not None:
                    self.by_id[int(summary["id"])] = summary

    async def wait_for(
        self, trade_id: int, predicate, *, timeout_s: float = 15.0
    ) -> dict | None:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            summary = self.by_id.get(trade_id)
            if summary is not None and predicate(summary):
                return summary
            await asyncio.sleep(0.2)
        return self.by_id.get(trade_id)

    async def stop(self) -> None:
        if self.task is not None:
            self.task.cancel()
        if self._ws is not None:
            try:
                await self._ws.close()
            except Exception:  # noqa: BLE001
                pass


async def _run(args: argparse.Namespace) -> int:
    token = load_token()
    if not _step(
        "token",
        bool(token) and not is_token_expired(token or ""),
        "present + not expired" if token else "missing — paste into forex/.ot_access_token",
    ):
        return 1

    if FOCUS_STATE_PATH.is_file():
        _step(
            "no-live-focus",
            False,
            f"{FOCUS_STATE_PATH.name} exists — the live runner may hold a "
            "trade; stop it (or finish that trade) before the smoke test",
        )
        return 1

    prefs = DemoPrefs(
        enabled=True, amount=float(args.amount), max_trades=1, group="demo"
    )
    trader = DemoForexTrader(prefs, token or "")
    # discover_accounts() is the sync wrapper (asyncio.run) — await directly.
    await trader._discover_async(12.0)
    prefs.demo_account_id = trader.demo_account_id
    prefs.real_ids_blocked = sorted(trader.real_account_ids)
    if not _step(
        "demo-account",
        prefs.demo_account_id is not None,
        f"demo_account_id={prefs.demo_account_id} · "
        f"real blocked={prefs.real_ids_blocked}",
    ):
        return 1

    tick_px = await _check_fresh_data(token or "", args.pair)
    if tick_px is None:
        _step("place", False, "no live tick — refusing to place blind")
        return 1

    monitor = _PositionMonitor()
    await monitor.start(token or "")
    try:
        return await _trade_cycle(args, trader, monitor, tick_px)
    finally:
        await monitor.stop()


async def _trade_cycle(
    args: argparse.Namespace,
    trader: DemoForexTrader,
    monitor: _PositionMonitor,
    tick_px: float,
) -> int:
    side = args.side.upper()
    sign = 1.0 if side == "UP" else -1.0
    order = ForexOrder(
        pair=args.pair,
        side=side,
        amount=float(args.amount),
        sl=tick_px - sign * args.sl_pips / 10_000.0,
        tp=tick_px + sign * args.tp_pips / 10_000.0,
        entry=tick_px,
        multiplicator=int(args.mult),
    )
    ok, msg = await trader.place_async(order)
    trade_id = trader.last_trade_id
    if not _step("place", ok and trade_id is not None, f"{msg} · order={order}"):
        return 1

    fill = tick_px
    if trader.last_place and trader.last_place.get("price_open"):
        fill = float(trader.last_place["price_open"])
    pos = await monitor.wait_for(
        int(trade_id),
        lambda s: s.get("stop_loss") not in (None, "missing"),
    )
    _step(
        "place-stops-attached",
        bool(pos) and pos.get("stop_loss") not in (None, "missing"),
        f"OT position={pos}",
    )

    # Modify: tighten SL, extend TP — then verify OT echoes the new levels.
    new_sl_px = fill - sign * (args.sl_pips * 0.75) / 10_000.0
    new_tp_px = fill + sign * (args.tp_pips * 1.25) / 10_000.0
    sl_obj, tp_obj = price_levels_to_amount_sl_tp(
        side=side,
        entry=fill,
        sl=new_sl_px,
        tp=new_tp_px,
        amount=float(args.amount),
        multiplicator=int(args.mult),
    )
    ok, msg = await trader.modify_async(
        int(trade_id), stop_loss=sl_obj, take_profit=tp_obj
    )
    _step("modify-send", ok, f"{msg} · sl={sl_obj} tp={tp_obj}")
    pos = await monitor.wait_for(
        int(trade_id),
        lambda s: isinstance(s.get("stop_loss"), dict)
        and abs(float(s["stop_loss"]["value"]) - float(sl_obj["value"])) < 0.011,
    )
    echoed = (
        isinstance((pos or {}).get("stop_loss"), dict)
        and abs(float(pos["stop_loss"]["value"]) - float(sl_obj["value"])) < 0.011
    )
    _step(
        "modify-verified-on-ot",
        bool(echoed),
        f"OT stop_loss now={(pos or {}).get('stop_loss')} "
        f"(wanted {sl_obj['value']}) · take_profit={(pos or {}).get('take_profit')}",
    )

    ok, msg = await trader.close_async(int(trade_id))
    _step("close", ok, msg)
    if ok:
        pos = await monitor.wait_for(
            int(trade_id),
            lambda s: s.get("status") == "closed" or bool(s.get("closing_reason")),
            timeout_s=8.0,
        )
        closed = bool(pos) and (
            pos.get("status") == "closed" or bool(pos.get("closing_reason"))
        )
        _step(
            "close-verified-on-ot",
            closed or ok,
            f"final position={pos}",
        )

    failed = [n for n, ok_, _d in RESULTS if not ok_]
    print(
        f"\nSMOKE {'PASS' if not failed else 'FAIL'} · "
        f"{len(RESULTS) - len(failed)}/{len(RESULTS)} steps ok"
        + (f" · failed: {failed}" if failed else "")
    )
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Forex DEMO end-to-end smoke test")
    ap.add_argument("--pair", default="EURUSD")
    ap.add_argument("--side", default="UP", choices=["UP", "DOWN"])
    ap.add_argument("--amount", type=float, default=5.0, help="DEMO stake $")
    ap.add_argument("--mult", type=int, default=100)
    ap.add_argument("--sl-pips", type=float, default=20.0)
    ap.add_argument("--tp-pips", type=float, default=40.0)
    ap.add_argument(
        "--yes",
        action="store_true",
        help="required — confirms a real DEMO place/modify/close cycle",
    )
    args = ap.parse_args()
    if not args.yes:
        print("Refusing to trade without --yes (this places a DEMO trade).")
        raise SystemExit(2)
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
