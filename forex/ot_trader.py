# AI-Generated Code - 2026-09-14 - Claude Opus 4.6
"""DEMO-only Olymp Trade Forex session: discover demo account, refuse real.

Captured 2026-09-14 (AAPL DEMO):
  place  e:1032  amount + multiplicator + dir + pair + stop_loss/take_profit
  modify e:1034  id + stop_loss/take_profit (amount type)
  close  e:1033  id + group=demo
  ticks  e:1030  floating PnL on open positions

SL/TP on OT are dollar P&L amounts (type=amount), not price levels.
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import string
import threading
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import TypeVar

from ot_ws_feed import E_PING, E_SUBSCRIBE_EVENTS, ORIGIN, USER_AGENT, WS_URIS, _fmt

from forex.config import (
    DEBUG_PATH,
    DEMO_ONLY,
    MAX_DEMO_STAKE,
    MIN_STOP_FRAC,
    MIN_STOP_USD,
    MIN_TARGET_USD,
    MIN_TP_FRAC,
)
from forex.session import DemoPrefs

E_BALANCE = 55
E_FX_PLACE = 1032
E_FX_CLOSE = 1033
E_FX_MODIFY = 1034
E_FX_PNL = 1030
E_FX_PLACE_PUSH = 1038  # capture: open push before e:1032 t:3 ack
E_FX_CLOSE_PUSH = 1037
E_FX_MODIFY_PUSH = 1039
DEFAULT_MULTIPLICATOR = 10
PLACE_WAIT_S = 15.0

T = TypeVar("T")


def _uuid() -> str:
    alphabet = string.ascii_letters + string.digits + "_-"
    return "".join(random.choice(alphabet) for _ in range(12))


def _run_sync(factory: Callable[[], Coroutine[object, object, T]]) -> T:
    """Run an async factory from sync code, including inside a live event loop.

    ``asyncio.run`` cannot nest; when a loop is already running we spin a
    short-lived thread with its own loop (place/close open their own WS).
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())

    box: dict[str, object] = {}

    def worker() -> None:
        try:
            box["ok"] = asyncio.run(factory())
        except BaseException as exc:  # noqa: BLE001
            box["err"] = exc

    thr = threading.Thread(target=worker, daemon=True)
    thr.start()
    thr.join(timeout=PLACE_WAIT_S + 25.0)
    if thr.is_alive():
        raise TimeoutError("async place/close timed out in worker thread")
    if "err" in box:
        raise box["err"]  # type: ignore[misc]
    return box["ok"]  # type: ignore[return-value]


@dataclass(frozen=True)
class ForexOrder:
    pair: str
    side: str  # UP / DOWN
    amount: float
    sl: float  # price
    tp: float  # price
    entry: float = 0.0
    multiplicator: int = DEFAULT_MULTIPLICATOR


def side_to_dir(side: str) -> str:
    s = (side or "").upper()
    if s in {"UP", "BUY", "LONG"}:
        return "up"
    if s in {"DOWN", "SELL", "SHORT"}:
        return "down"
    raise ValueError(f"side must be UP/DOWN, got {side!r}")


def price_levels_to_amount_sl_tp(
    *,
    side: str,
    entry: float,
    sl: float,
    tp: float,
    amount: float,
    multiplicator: int,
) -> tuple[dict, dict]:
    """Convert price SL/TP into OT amount-type SL/TP (signed $ P&L).

    The dollar levels must track the ATR/structure plan. Flooring at a
    *fraction of the stake* (the old 0.25/0.13 x amount) silently replaced the
    plan with a fixed -25% / +50% of stake on every trade, widened the real
    stop beyond the planned price, and made the breakeven trail a no-op.

    Floors here are OT's absolute minimum in dollars, nothing more. Keeping the
    risk budget out of this conversion matters: clipping the dollar stop moves
    the real stop price away from the plan. Leverage is what gets sized to the
    budget instead (see ``costs.multiplicator_for_risk``).
    """
    if entry <= 0 or amount <= 0 or multiplicator < 1:
        raise ValueError("entry/amount/multiplicator required for amount SL/TP")
    volume = float(amount) * float(multiplicator)
    risk_px = abs(entry - sl)
    reward_px = abs(tp - entry)
    if risk_px <= 0 or reward_px <= 0:
        raise ValueError("SL/TP must differ from entry")
    raw_sl = (risk_px / entry) * volume
    raw_tp = (reward_px / entry) * volume
    rr = reward_px / risk_px if risk_px else 2.0

    # Absolute broker minimums — independent of stake.
    sl_amt = max(raw_sl, MIN_STOP_USD)
    # Target follows the plan's own distance; RR is only a fallback when the
    # planned target rounds below the broker minimum.
    tp_amt = max(raw_tp, MIN_TARGET_USD)
    if raw_tp < MIN_TARGET_USD:
        tp_amt = max(MIN_TARGET_USD, sl_amt * rr)

    sl_amt = -round(sl_amt, 2)
    tp_amt = round(tp_amt, 2)
    if sl_amt >= 0:
        sl_amt = -MIN_STOP_USD
    if tp_amt <= 0:
        tp_amt = MIN_TARGET_USD
    return (
        {
            "value": sl_amt,
            "type": "amount",
            "trailing": False,
            "trailing_step": 0,
        },
        {
            "value": tp_amt,
            "type": "amount",
            "trailing": False,
            "trailing_step": 0,
        },
    )


def legalize_amount_stops(
    sl_obj: dict, tp_obj: dict, amount: float
) -> tuple[dict, dict]:
    """Raise amount-type SL/TP to what OT will actually accept.

    The plan converter stays honest (a breakeven trail is a few cents). This
    is the payload we send: below 6% of the margin OT answers
    ``incorrect_stop_condition`` and the position is left with no broker
    stop (XAGUSD #367505478, #367517104, #367522951). Rounding is up to the
    cent so a value cannot land just under the floor.
    """

    def _ceil_cent(x: float) -> float:
        return math.ceil(x * 100.0 - 1e-9) / 100.0

    floor_sl = _ceil_cent(max(MIN_STOP_USD, MIN_STOP_FRAC * max(float(amount), 0.0)))
    floor_tp = _ceil_cent(max(MIN_TARGET_USD, MIN_TP_FRAC * max(float(amount), 0.0)))
    sl = dict(sl_obj)
    tp = dict(tp_obj)
    sl["value"] = -max(floor_sl, abs(float(sl.get("value") or 0.0)))
    tp["value"] = max(floor_tp, abs(float(tp.get("value") or 0.0)))
    sl["type"] = "amount"
    tp["type"] = "amount"
    return sl, tp


def build_place_payload(
    order: ForexOrder,
    *,
    account_id: int,
    with_stops: bool = False,
) -> list[dict]:
    """Build e:1032 payload.

    Default ``with_stops=False``: place with null SL/TP (always accepted in
    capture), then set stops via e:1034. Inline stops are rejected often with
    ``incorrect_stop_condition`` when the $ amounts are off.
    """
    direction = side_to_dir(order.side)
    entry = float(order.entry)
    if entry <= 0:
        entry = (float(order.sl) + float(order.tp)) / 2.0
    row: dict = {
        "amount": float(order.amount),
        "multiplicator": int(order.multiplicator),
        "dir": direction,
        "pair": str(order.pair).upper().replace("_OTC", ""),
        "stop_loss": None,
        "take_profit": None,
        "group": "demo",
        "account_id": int(account_id),
    }
    if with_stops:
        sl_obj, tp_obj = price_levels_to_amount_sl_tp(
            side=order.side,
            entry=entry,
            sl=float(order.sl),
            tp=float(order.tp),
            amount=float(order.amount),
            multiplicator=int(order.multiplicator),
        )
        row["stop_loss"] = sl_obj
        row["take_profit"] = tp_obj
    return [row]


def build_modify_payload(
    trade_id: int,
    *,
    stop_loss: dict | None,
    take_profit: dict | None,
) -> list[dict]:
    row: dict = {"id": int(trade_id), "group": "demo"}
    if stop_loss is not None:
        row["stop_loss"] = {
            "trailing": False,
            "trailing_step": 0,
            "type": stop_loss.get("type", "amount"),
            "value": float(stop_loss["value"]),
        }
    if take_profit is not None:
        row["take_profit"] = {
            "trailing": False,
            "trailing_step": 0,
            "type": take_profit.get("type", "amount"),
            "value": float(take_profit["value"]),
        }
    return [row]


def parse_position_rows(raw: str) -> list[dict]:
    """Extract position-like dicts from any OT FX frame (1030/1032/1033/…)."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    out: list[dict] = []
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        d = msg.get("d")
        rows = d if isinstance(d, list) else [d] if isinstance(d, dict) else []
        for row in rows:
            if not isinstance(row, dict):
                continue
            if "id" not in row:
                continue
            # Balance / catalog noise has no dir/pair/status/pnl.
            if not any(
                k in row
                for k in (
                    "dir",
                    "pair",
                    "status",
                    "floating_pnl",
                    "realized_pnl",
                    "price_current",
                    "price_open",
                    "closing_reason",
                    "stop_loss",
                    "take_profit",
                )
            ):
                continue
            enriched = dict(row)
            if "e" in msg:
                enriched["_e"] = msg.get("e")
            out.append(enriched)
    return out


def summarize_position(row: dict) -> dict:
    """Normalize an OT position row for focus / journaling."""
    def _f(key: str, default: float | None = None) -> float | None:
        try:
            if key not in row or row[key] is None:
                return default
            return float(row[key])
        except (TypeError, ValueError):
            return default

    def _i(key: str) -> int | None:
        try:
            return int(row[key])
        except (TypeError, ValueError, KeyError):
            return None

    def _amt(key: str) -> dict | None | str:
        if key not in row:
            return "missing"
        obj = row.get(key)
        if obj is None:
            return None
        if not isinstance(obj, dict):
            return "missing"
        try:
            val = float(obj["value"]) if obj.get("value") is not None else None
        except (TypeError, ValueError, KeyError):
            val = None
        return {
            "value": val,
            "type": str(obj.get("type") or "amount"),
            "trailing": bool(obj.get("trailing") or False),
            "trailing_step": float(obj.get("trailing_step") or 0),
        }

    return {
        "id": _i("id"),
        "account_id": _i("account_id"),
        "pair": str(row.get("pair") or "").upper(),
        "dir": str(row.get("dir") or "").lower(),
        "group": str(row.get("group") or "").lower(),
        "status": str(row.get("status") or "").lower(),
        "closing_reason": str(row.get("closing_reason") or ""),
        "price_open": _f("price_open"),
        "price_current": _f("price_current"),
        "price_close": _f("price_close"),
        "floating_pnl": _f("floating_pnl"),
        "realized_pnl": _f("realized_pnl"),
        "commission": _f("commission"),
        "commission_open": _f("commission_open"),
        "amount": _f("amount"),
        "multiplicator": _i("multiplicator"),
        "stop_loss": _amt("stop_loss"),
        "take_profit": _amt("take_profit"),
        "_e": row.get("_e"),
    }


def _write_place_debug(lines: list[str]) -> None:
    try:
        DEBUG_PATH.write_text("\n".join(lines)[-12000:], encoding="utf-8")
    except OSError:
        pass


def extract_ot_error(raw: str, *, want_uuid: str | None = None) -> str | None:
    """Return a human OT error string if the frame carries one."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        if want_uuid and msg.get("uuid") not in (None, want_uuid):
            continue
        err = msg.get("err") or msg.get("error") or msg.get("message")
        if err:
            return str(err)[:300]
        d = msg.get("d")
        if isinstance(d, dict) and (d.get("err") or d.get("error") or d.get("reason")):
            return str(d.get("err") or d.get("error") or d.get("reason"))[:300]
        if isinstance(d, list):
            for row in d:
                if isinstance(row, dict) and (
                    row.get("err") or row.get("error") or row.get("reason")
                ):
                    return str(
                        row.get("err") or row.get("error") or row.get("reason")
                    )[:300]
    return None


def parse_place_reply(
    raw: str,
    *,
    want_uuid: str | None,
    pair: str,
    direction: str,
    account_id: int,
) -> tuple[str, dict | str | None]:
    """Parse place ack → ("ok", summary) | ("err", msg) | ("none", None)."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return ("none", None)

    matched_uuid = False
    for msg in data if isinstance(data, list) else [data]:
        if not isinstance(msg, dict):
            continue
        if want_uuid and msg.get("uuid") == want_uuid:
            matched_uuid = True
            if msg.get("err") or msg.get("error"):
                return ("err", str(msg.get("err") or msg.get("error"))[:300])

    for row in parse_position_rows(raw):
        summary = summarize_position(row)
        if summary.get("id") is None:
            continue
        if summary.get("account_id") not in (None, account_id):
            continue
        if summary.get("group") and summary["group"] != "demo":
            continue
        pair_ok = not summary.get("pair") or summary["pair"] == pair.upper()
        dir_ok = not summary.get("dir") or summary["dir"] == direction.lower()
        status = summary.get("status") or ""
        if status == "closed":
            continue
        if pair_ok and dir_ok and (
            status in {"proceed", "open", "opened", ""}
            or summary.get("price_open") is not None
            or matched_uuid
        ):
            return ("ok", summary)

    err = extract_ot_error(raw, want_uuid=want_uuid)
    if matched_uuid:
        return ("err", err or "place ack without open position")
    return ("none", None)


def make_place_frame(order: ForexOrder, *, account_id: int) -> tuple[str, list[dict], str]:
    """Return (uuid, payload_rows, json body) for e:1032."""
    payload = build_place_payload(order, account_id=account_id)
    uid = _uuid()
    body = [{"t": 2, "e": E_FX_PLACE, "uuid": uid, "d": payload}]
    return uid, payload, json.dumps(body)


class DemoForexTrader:
    def __init__(self, prefs: DemoPrefs, token: str) -> None:
        if not DEMO_ONLY:
            raise RuntimeError("DEMO_ONLY is a hard lock")
        if prefs.group != "demo":
            raise RuntimeError("group must be demo")
        if prefs.amount <= 0 or prefs.amount > MAX_DEMO_STAKE:
            raise ValueError(f"Demo stake must be 0–{MAX_DEMO_STAKE}")
        self.prefs = prefs
        self.token = token
        self.amount = float(prefs.amount)
        self.max_trades = int(prefs.max_trades)
        self.trades_sent = 0
        self.demo_account_id: int | None = None
        self.real_account_ids: set[int] = set()
        self.last_trade_id: int | None = None
        self.last_place: dict | None = None
        self.last_place_uuid: str | None = None
        self.last_place_error: str | None = None
        # True only when OT echoed the position WITH a stop_loss object after
        # the post-place modify (live path sets it; see live._place_on_live_ws).
        self.last_stops_confirmed: bool = False

    def discover_accounts(self, *, timeout_s: float = 12.0) -> DemoPrefs:
        """Connect with the Forex token, read e:55 balances, pick DEMO id."""
        asyncio.run(self._discover_async(timeout_s))
        self.prefs.demo_account_id = self.demo_account_id
        self.prefs.real_ids_blocked = sorted(self.real_account_ids)
        return self.prefs

    async def _discover_async(self, timeout_s: float) -> None:
        import websockets

        uri = WS_URIS[0]
        deadline = time.time() + timeout_s
        try:
            async with websockets.connect(
                uri,
                origin=ORIGIN,
                additional_headers={
                    "Cookie": f"access_token={self.token}; session={self.token}",
                    "User-Agent": USER_AGENT,
                },
                ping_interval=None,
                ping_timeout=None,
                open_timeout=12,
                max_size=4 * 1024 * 1024,
                close_timeout=3,
            ) as ws:
                await ws.send(_fmt(E_SUBSCRIBE_EVENTS, [E_BALANCE]))
                await ws.send(_fmt(E_PING, {}))
                while time.time() < deadline and self.demo_account_id is None:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except asyncio.TimeoutError:
                        await ws.send(_fmt(E_SUBSCRIBE_EVENTS, [E_BALANCE]))
                        continue
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8", errors="replace")
                    self._ingest_balance(raw)
        except Exception as exc:  # noqa: BLE001
            try:
                DEBUG_PATH.write_text(
                    f"forex demo discover failed: {type(exc).__name__}: {exc}\n",
                    encoding="utf-8",
                )
            except OSError:
                pass

    def _ingest_balance(self, raw: str) -> None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return
        for msg in data if isinstance(data, list) else [data]:
            if not isinstance(msg, dict) or msg.get("e") != E_BALANCE:
                continue
            d = msg.get("d")
            if not isinstance(d, list):
                continue
            for acc in d:
                if not isinstance(acc, dict):
                    continue
                try:
                    aid = int(acc["account_id"])
                except (KeyError, TypeError, ValueError):
                    continue
                grp = str(acc.get("group") or "").lower()
                if grp == "real":
                    self.real_account_ids.add(aid)
                    if self.demo_account_id == aid:
                        self.demo_account_id = None
                elif grp == "demo" and aid not in self.real_account_ids:
                    self.demo_account_id = aid
        self.prefs.demo_account_id = self.demo_account_id
        self.prefs.real_ids_blocked = sorted(self.real_account_ids)

    def _place_gate(self, order: ForexOrder) -> str | None:
        ok, why = self.prefs.place_allowed()
        if not ok:
            return why
        if "OTC" in order.pair.upper():
            return "refused: FT OTC pair — Forex uses spot ids like EURUSD"
        if self.trades_sent >= self.max_trades:
            return f"max demo trades reached ({self.max_trades})"
        if order.amount > MAX_DEMO_STAKE:
            return "stake exceeds DEMO cap"
        if int(self.prefs.demo_account_id or 0) in self.real_account_ids:
            return "refused: account_id is REAL"
        if self.prefs.group != "demo":
            return "refused: group is not demo"
        return None

    def place(self, order: ForexOrder) -> tuple[bool, str]:
        gate = self._place_gate(order)
        if gate is not None:
            return False, gate
        try:
            return _run_sync(lambda: self._place_async(order))
        except Exception as exc:  # noqa: BLE001
            return False, f"place failed: {type(exc).__name__}: {exc}"

    async def place_async(self, order: ForexOrder) -> tuple[bool, str]:
        """Prefer this from the live WS loop (no nested asyncio.run)."""
        gate = self._place_gate(order)
        if gate is not None:
            return False, gate
        try:
            return await self._place_async(order)
        except Exception as exc:  # noqa: BLE001
            return False, f"place failed: {type(exc).__name__}: {exc}"

    async def _place_async(self, order: ForexOrder) -> tuple[bool, str]:
        import websockets

        from ot_ws_feed import _session_init

        acc_id = int(self.prefs.demo_account_id or 0)
        if acc_id <= 0 or acc_id in self.real_account_ids:
            return False, "refused: bad demo account_id"
        uid, payload, body = make_place_frame(order, account_id=acc_id)
        if payload[0].get("group") != "demo":
            return False, "refused: group is not demo"
        self.last_place_uuid = uid
        self.last_place_error = None
        want_pair = payload[0]["pair"]
        want_dir = payload[0]["dir"]
        uri = WS_URIS[0]
        debug: list[str] = [
            f"place uid={uid} pair={want_pair} dir={want_dir} amount={order.amount} "
            f"mult={order.multiplicator} entry={order.entry} sl={order.sl} tp={order.tp}",
            f"payload={json.dumps(payload)}",
        ]
        async with websockets.connect(
            uri,
            origin=ORIGIN,
            additional_headers={
                "Cookie": f"access_token={self.token}; session={self.token}",
                "User-Agent": USER_AGENT,
            },
            ping_interval=None,
            ping_timeout=None,
            open_timeout=12,
            max_size=4 * 1024 * 1024,
            close_timeout=3,
        ) as ws:
            await _session_init(ws, light=True)
            await ws.send(
                _fmt(
                    E_SUBSCRIBE_EVENTS,
                    [
                        E_BALANCE,
                        E_FX_PLACE,
                        E_FX_PLACE_PUSH,
                        E_FX_PNL,
                        E_FX_CLOSE,
                        E_FX_MODIFY,
                        E_FX_CLOSE_PUSH,
                        E_FX_MODIFY_PUSH,
                    ],
                )
            )
            await ws.send(_fmt(E_PING, {}))
            await asyncio.sleep(0.15)
            await ws.send(body)
            debug.append(f"sent {body}")
            deadline = time.time() + PLACE_WAIT_S
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.8)
                except asyncio.TimeoutError:
                    continue
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                debug.append(f"recv {raw[:800]}")
                self._ingest_balance(raw)
                kind, data = parse_place_reply(
                    raw,
                    want_uuid=uid,
                    pair=want_pair,
                    direction=want_dir,
                    account_id=acc_id,
                )
                if kind == "ok" and isinstance(data, dict):
                    self.trades_sent += 1
                    self.last_trade_id = int(data["id"])
                    self.last_place = data
                    # Attach stops like live path (place was without inline SL/TP).
                    try:
                        fill = float(data.get("price_open") or order.entry or 0)
                        risk = abs(float(order.entry) - float(order.sl))
                        reward = abs(float(order.tp) - float(order.entry))
                        if fill <= 0:
                            fill = float(order.entry)
                        if order.side.upper() in {"UP", "BUY", "LONG"}:
                            sl_px, tp_px = fill - risk, fill + reward
                        else:
                            sl_px, tp_px = fill + risk, fill - reward
                        sl_obj, tp_obj = price_levels_to_amount_sl_tp(
                            side=order.side,
                            entry=fill,
                            sl=sl_px,
                            tp=tp_px,
                            amount=float(order.amount),
                            multiplicator=int(order.multiplicator),
                        )
                        await self._modify_async(
                            int(data["id"]),
                            stop_loss=sl_obj,
                            take_profit=tp_obj,
                        )
                        debug.append(f"modify ok sl={sl_obj} tp={tp_obj}")
                    except Exception as mod_exc:  # noqa: BLE001
                        debug.append(f"modify skip: {mod_exc}")
                    _write_place_debug(debug + [f"OK id={self.last_trade_id}"])
                    return True, f"placed demo #{self.last_trade_id} {want_dir} {want_pair}"
                if kind == "err":
                    self.last_place_error = str(data)
                    _write_place_debug(debug + [f"ERR {data}"])
                    return False, f"OT refused: {data}"
        _write_place_debug(debug + ["TIMEOUT no place confirmation"])
        return False, "no place confirmation (see forex/.ot_ws_debug.log)"

    def _parse_place_confirm(
        self,
        raw: str,
        *,
        pair: str,
        direction: str,
        account_id: int,
        want_uuid: str | None = None,
    ) -> int | None:
        kind, data = parse_place_reply(
            raw,
            want_uuid=want_uuid or self.last_place_uuid,
            pair=pair,
            direction=direction,
            account_id=account_id,
        )
        if kind == "ok" and isinstance(data, dict):
            self.last_place = data
            return int(data["id"])
        if kind == "err":
            self.last_place_error = str(data)
        return None

    async def send_place_on_ws(self, ws: object, order: ForexOrder) -> tuple[str, list[dict]]:
        """Send e:1032 on the live WS. Caller waits via parse_place_reply on recv."""
        acc_id = int(self.prefs.demo_account_id or 0)
        if acc_id <= 0 or acc_id in self.real_account_ids:
            raise RuntimeError("refused: bad demo account_id")
        # Place without inline stops — set via e:1034 after confirm.
        uid, payload, body = make_place_frame(order, account_id=acc_id)
        if payload[0].get("group") != "demo":
            raise RuntimeError("refused: group is not demo")
        self.last_place_uuid = uid
        self.last_place_error = None
        await ws.send(body)  # type: ignore[attr-defined]
        return uid, payload

    async def send_modify_on_ws(
        self,
        ws: object,
        trade_id: int,
        *,
        stop_loss: dict | None,
        take_profit: dict | None,
    ) -> str:
        payload = build_modify_payload(
            trade_id, stop_loss=stop_loss, take_profit=take_profit
        )
        if payload[0].get("group") != "demo":
            raise RuntimeError("refused: group is not demo")
        uid = _uuid()
        body = [{"t": 2, "e": E_FX_MODIFY, "uuid": uid, "d": payload}]
        await ws.send(json.dumps(body))  # type: ignore[attr-defined]
        return uid

    async def modify_async(
        self,
        trade_id: int,
        *,
        stop_loss: dict | None,
        take_profit: dict | None,
    ) -> tuple[bool, str]:
        ok, why = self.prefs.place_allowed()
        if not ok:
            return False, why
        try:
            return await self._modify_async(
                int(trade_id), stop_loss=stop_loss, take_profit=take_profit
            )
        except Exception as exc:  # noqa: BLE001
            return False, f"modify failed: {type(exc).__name__}: {exc}"

    async def _modify_async(
        self,
        trade_id: int,
        *,
        stop_loss: dict | None,
        take_profit: dict | None,
    ) -> tuple[bool, str]:
        import websockets

        payload = build_modify_payload(
            trade_id, stop_loss=stop_loss, take_profit=take_profit
        )
        if payload[0].get("group") != "demo":
            return False, "refused: group is not demo"
        body = [{"t": 2, "e": E_FX_MODIFY, "uuid": _uuid(), "d": payload}]
        uri = WS_URIS[0]
        async with websockets.connect(
            uri,
            origin=ORIGIN,
            additional_headers={
                "Cookie": f"access_token={self.token}; session={self.token}",
                "User-Agent": USER_AGENT,
            },
            ping_interval=None,
            ping_timeout=None,
            open_timeout=12,
            max_size=4 * 1024 * 1024,
            close_timeout=3,
        ) as ws:
            await ws.send(_fmt(E_SUBSCRIBE_EVENTS, [E_FX_MODIFY, E_FX_PNL, E_BALANCE]))
            await ws.send(json.dumps(body))
            deadline = time.time() + 8.0
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.8)
                except asyncio.TimeoutError:
                    continue
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                err = extract_ot_error(raw)
                if err:
                    return False, f"OT refused: {err}"
                for row in parse_position_rows(raw):
                    summary = summarize_position(row)
                    if summary.get("id") != trade_id:
                        continue
                    if summary.get("group") != "demo":
                        continue
                    # OT echoes the position after modify; treat as ack.
                    return True, f"modified demo #{trade_id}"
        # Modify often has no explicit ack — treat send+timeout soft-ok if no error.
        return True, f"modify sent demo #{trade_id}"

    def close(self, trade_id: int) -> tuple[bool, str]:
        ok, why = self.prefs.place_allowed()
        if not ok:
            return False, why
        try:
            return _run_sync(lambda: self._close_async(int(trade_id)))
        except Exception as exc:  # noqa: BLE001
            return False, f"close failed: {type(exc).__name__}: {exc}"

    async def close_async(self, trade_id: int) -> tuple[bool, str]:
        ok, why = self.prefs.place_allowed()
        if not ok:
            return False, why
        try:
            return await self._close_async(int(trade_id))
        except Exception as exc:  # noqa: BLE001
            return False, f"close failed: {type(exc).__name__}: {exc}"

    async def _close_async(self, trade_id: int) -> tuple[bool, str]:
        import websockets

        body = [
            {
                "t": 2,
                "e": E_FX_CLOSE,
                "uuid": _uuid(),
                "d": [{"id": int(trade_id), "group": "demo"}],
            }
        ]
        uri = WS_URIS[0]
        async with websockets.connect(
            uri,
            origin=ORIGIN,
            additional_headers={
                "Cookie": f"access_token={self.token}; session={self.token}",
                "User-Agent": USER_AGENT,
            },
            ping_interval=None,
            ping_timeout=None,
            open_timeout=12,
            max_size=4 * 1024 * 1024,
            close_timeout=3,
        ) as ws:
            await ws.send(_fmt(E_SUBSCRIBE_EVENTS, [E_FX_CLOSE, E_BALANCE, E_FX_PNL]))
            await ws.send(json.dumps(body))
            deadline = time.time() + 8.0
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.8)
                except asyncio.TimeoutError:
                    continue
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                if self._parse_closed(raw, trade_id):
                    return True, f"closed demo #{trade_id}"
        return False, "no close confirmation"

    def _parse_closed(self, raw: str, trade_id: int) -> bool:
        for row in parse_position_rows(raw):
            summary = summarize_position(row)
            if summary.get("id") != trade_id:
                continue
            if summary.get("status") == "closed":
                return True
            if summary.get("closing_reason"):
                return True
        return False