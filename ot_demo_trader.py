# AI-Generated Code - 2026-08-02 - Composer
"""
Olymp Trade DEMO-only Fixed Time auto-trader (unofficial WebSocket).

HARD RULES:
  • group is "demo" unless the caller explicitly asks for the real account
  • a real account is used only in that mode, stake at most $1, and no new
    order goes out once real cash is under the cash floor
  • tiny stake only (default 1)
  • used for overnight accuracy tests so you need not watch the screen

See https://chipadevteam.github.io/OlympTradeAPI/api-reference.html
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Any

from ft_auto_log import auto_log
from ot_ws_feed import (
    ORIGIN,
    USER_AGENT,
    WS_URIS,
    E_PING,
    E_SELECT_ASSET,
    E_SUBSCRIBE_EVENTS,
    _fmt,
    _req_id,
)

E_PLACE = 23
E_TRADE_ACCEPTED = 22
E_TRADE_CLOSED = 26
E_BALANCE = 55
E_FT_PAYOUT = 72  # pushed 1–2.5s after a minute starts: [{"pair", "winperc"}] for assets that changed
E_FT_TABLE = 74  # whole table once on subscribe (payout, expiry limits, locks); later only lock changes

# Payout floor (2026-12-04). An asset's payout is repriced every minute and can
# fall from 80% to 10% within the hour — four DEMO wins on ETH paid $0.10 each
# while a loss still cost $1. The locked rules win about 57% of the time: that
# earns a little at 80% payout and nothing at 75% (breakeven 57.1%), so no
# ticket is sent below this, and none while the payout is unknown.
MIN_PAYOUT_PCT = 80.0

# NZDCHF test3: 2–5m gaps were weak — default floor 3m (policy may raise further)
AUTO_MIN_GAP_S = 180.0
# Wait longer for e:22; keep orphans for late confirms after reconnect
PLACE_WAIT_S = 18.0
ORPHAN_TTL_S = 90.0
# The server answers every ping within a second. The socket also dies silently
# every several minutes (no error raised), losing results until something
# finally fails — so this long without any frame means: reconnect now.
PING_EVERY_S = 10.0
DEAD_AFTER_S = 25.0
# Before an order: the socket must have delivered a frame this recently, or
# answer a ping within the wait.
ALIVE_FRESH_S = 3.0
ALIVE_WAIT_S = 2.0
STALE_ORDER_S = 20.0  # an order this old in the queue is dropped, never sent late
# Payouts are repriced once a minute and pushed 1.1–2.4s into it. Before an
# order the whole table is also read on a brand-new connection — once per
# minute, inside this window of the minute — so the floor never rests on
# pushes alone. Seen on 2026-12-04: the push of 16:30 came 4s late, and when
# an asset closed its payout went to 0 in a fresh table but was never pushed.
# That read takes about 2.4s (1.0s to connect, 1.4s until the table arrives).
CONFIRM_FROM_S = 2.6
CONFIRM_UNTIL_S = 57.0
CONFIRM_TIMEOUT_S = 6.0

# OTC is blocked for good (2026-12-02). The 28 OTC pairs are 7 independent
# synthetic feeds that do not follow the real market; 415k rule variants on
# 10M fresh bars left no edge at any expiry (ft_strategy_lab.json).
BLOCK_OTC = True


def is_otc_pair(pair: str) -> bool:
    return "OTC" in (pair or "").upper()


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if out == out else None


def _ft_row(old: dict[str, Any] | None, item: dict[str, Any]) -> dict[str, Any]:
    """
    One asset of the Fixed Time table after `item` (a full e:74 row, a partial
    one, or an e:72 payout push): only the fields the frame carries change.
    """
    row = dict(old or {})
    if "winperc" in item:
        row["payout"] = _num(item["winperc"])
    if "min_duration" in item:
        row["min_s"] = int(_num(item["min_duration"]) or 0)
    if "max_duration" in item:
        row["max_s"] = int(_num(item["max_duration"]) or 0)
    for key in ("locked", "locked_trading"):
        if key in item:
            row[key] = bool(item[key])
    return row


def _ft_table(raw: str | bytes) -> dict[str, dict[str, Any]] | None:
    """The asset table carried by a frame (e:74), or None if the frame has none."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    for msg in data if isinstance(data, list) else [data]:
        if isinstance(msg, dict) and msg.get("e") == E_FT_TABLE and isinstance(msg.get("d"), list):
            table = {
                str(it["id"]): _ft_row(None, it)
                for it in msg["d"]
                if isinstance(it, dict) and it.get("id")
            }
            if table:
                return table
    return None


def expiry_to_seconds(expiry: str, interval: str) -> int:
    text = (expiry or interval or "1m").strip().lower()
    if text.endswith("m") and text[:-1].isdigit():
        return max(60, int(text[:-1]) * 60)
    if text.endswith("s") and text[:-1].isdigit():
        return max(60, int(text[:-1]))
    return {"1m": 60, "5m": 300, "15m": 900}.get(interval, 60)


@dataclass
class TradeRequest:
    pair: str  # e.g. NZDJPY_OTC
    direction: str  # up / down
    duration_s: int
    amount: float
    journal_id: str
    done: threading.Event = field(default_factory=threading.Event)
    ok: bool = False
    message: str = ""
    trade_id: str = ""
    payout: float | None = None  # payout % the platform filled the ticket at
    retried: bool = False  # already sent back once for a fresh socket
    created: float = field(default_factory=time.time)


@dataclass
class TableCheck:
    """A request to the socket thread: confirm the payouts on a new connection."""

    done: threading.Event = field(default_factory=threading.Event)
    ok: bool = False


class _Frames:
    """
    The socket, read by one task that is never interrupted; everyone else takes
    whole frames from its queue, so giving up on a wait cannot hurt the
    connection. Interrupting websockets' own recv() in the middle of a
    multi-part message (the asset table is one) can: on 2026-12-04 a timed-out
    wait ended a reader with "cannot reset() while queue isn't empty".
    """

    def __init__(self, ws) -> None:
        self._ws = ws
        self._q: asyncio.Queue[Any] = asyncio.Queue()
        self._task = asyncio.create_task(self._pump())
        self._task.add_done_callback(lambda t: t.cancelled() or t.exception())

    async def _pump(self) -> None:
        try:
            while True:
                self._q.put_nowait(await self._ws.recv())
        except Exception as exc:  # noqa: BLE001 — closed or broken: every later recv() says so
            self._q.put_nowait(exc)

    async def recv(self) -> Any:
        item = await self._q.get()
        if isinstance(item, Exception):
            self._q.put_nowait(item)
            raise item
        return item

    async def send(self, message: str) -> None:
        await self._ws.send(message)

    async def __aenter__(self) -> _Frames:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self._task.cancel()


class DemoAutoTrader:
    """Background DEMO-only order placer + result listener."""

    def __init__(
        self,
        access_token: str,
        *,
        amount: float = 1.0,
        max_trades: int = 40,
        on_result: Callable[..., None] | None = None,
        on_late_place: Callable[[str, str, str], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        min_gap_s: float = AUTO_MIN_GAP_S,
        min_payout_pct: float = MIN_PAYOUT_PCT,
        read_only: bool = False,
        account_group: str = "demo",
        cash_floor: float = 0.0,
    ) -> None:
        if account_group not in ("demo", "real"):
            raise ValueError("account_group must be demo or real")
        if amount <= 0 or amount > 5:
            raise ValueError("Stake must be between 0 and 5")
        if account_group == "real" and amount > 1:
            raise ValueError("USD account stake is capped at 1")
        self.account_group = account_group
        self.cash_floor = max(0.0, float(cash_floor))
        self.real_cash: float | None = None
        self.bonus_cash: float | None = None
        self._funded_real_id: int | None = None
        self._real_ambiguous = False
        # Shortest pause between two orders. The hunter keeps the 3-minute floor;
        # the rule runner sets 0 because each locked rule holds its own ticket.
        self.min_gap_s = max(0.0, float(min_gap_s))
        # No ticket below this payout %. 0 switches the floor off (not advised).
        self.min_payout_pct = max(0.0, float(min_payout_pct))
        # Paper mode: follow payouts and results, never send an order.
        self.read_only = bool(read_only)
        # asset → {"payout", "min_s", "max_s", "locked", "locked_trading"}, kept live
        # from e:74 + e:72. Emptied on every reconnect, so a value in here is never
        # from a dead socket.
        self._ft: dict[str, dict[str, Any]] = {}
        self._confirmed_at = 0.0  # when the table was last read on a brand-new connection
        self._uri = WS_URIS[0]  # endpoint of the live socket; the confirming read uses it too
        self.fills_below_floor = 0
        self._reconnect = False  # set when the socket failed to answer before an order
        self.token = access_token
        self.amount = float(amount)
        self.max_trades = max(1, int(max_trades))
        self.on_result = on_result
        self.on_late_place = on_late_place
        self.on_status = on_status
        self._q: Queue[TradeRequest | TableCheck | None] = Queue()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.trades_sent = 0
        self.demo_account_id: int | None = None
        self._real_account_ids: set[int] = set()
        self._pair_cat: dict[str, str] = {}
        self._pending_journal: dict[str, str] = {}  # trade_id -> journal_id
        self._cooldown_until = 0.0
        # Places that may have filled on OT without an in-window ack
        self._orphans: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._last_rx = time.time()  # when the socket last delivered anything

    def _status(self, msg: str) -> None:
        if self.on_status:
            self.on_status(msg)

    def _cash_block(self) -> str:
        """Real mode only: no order until real cash is known and above the floor."""
        if self.account_group != "real":
            return ""
        if self._real_ambiguous or self._funded_real_id is None:
            return "refused: USD account is not a single funded real account"
        if self.real_cash is None:
            return "refused: real cash balance is unknown"
        if self.real_cash < self.cash_floor:
            return f"real cash ${self.real_cash:.2f} is under the ${self.cash_floor:.0f} floor"
        return ""

    def _note_real_balance(self, acc: dict) -> None:
        """Remember the one real account that actually has cash. An empty real account is ignored."""
        try:
            aid = int(acc["account_id"])
            real = float(acc.get("amount_real") or 0)
            bonus = float(acc.get("amount_bonus") or 0)
        except (KeyError, TypeError, ValueError):
            return
        if real <= 0:
            return
        if self._funded_real_id not in (None, aid):
            self._real_ambiguous = True
            if self.account_group == "real":
                self.demo_account_id = None
            return
        self._funded_real_id = aid
        self.real_cash = real
        self.bonus_cash = bonus
        if self.account_group == "real":
            self.demo_account_id = aid

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._thread_main, name="ot-demo-trader", daemon=True)
        self._thread.start()
        # wait briefly for demo account discovery
        for _ in range(50):
            if self.demo_account_id is not None or self._stop.is_set():
                break
            time.sleep(0.1)

    def stop(self) -> None:
        self._stop.set()
        self._q.put(None)
        if self._thread:
            self._thread.join(timeout=5)

    def place(
        self,
        pair: str,
        action: str,
        *,
        duration_s: int,
        journal_id: str,
        cooldown_s: float | None = None,
        meta: dict | None = None,
    ) -> tuple[bool, str]:
        extra = dict(meta or {})
        now = time.time()
        kind, blocked = self.ticket_block(pair, duration_s)
        if kind == "unknown" and self._thread and self._thread.is_alive():
            blocked = ""  # the socket thread reads the table afresh before it decides
        msg = ""
        if BLOCK_OTC and is_otc_pair(pair):
            msg = "OTC blocked — synthetic feed, no edge found"
        elif self.read_only:
            msg = "paper mode — orders are off"
        elif self.trades_sent >= self.max_trades:
            msg = f"max trades reached ({self.max_trades})"
        elif self._cash_block():
            msg = self._cash_block()
        elif now < self._cooldown_until:
            msg = f"cooldown {self._cooldown_until - now:.0f}s left"
        else:
            msg = blocked
        if msg:
            auto_log(
                "place_skip",
                reason=msg,
                journal_id=journal_id,
                pair=pair,
                action=action,
                **extra,
            )
            return False, msg
        direction = "up" if action.upper() == "UP" else "down"
        req = TradeRequest(
            pair=pair,
            direction=direction,
            duration_s=duration_s,
            amount=self.amount,
            journal_id=journal_id,
        )
        self._q.put(req)
        req.done.wait(timeout=25)
        if not req.done.is_set():
            auto_log(
                "place_skip",
                reason="place timed out",
                journal_id=journal_id,
                pair=pair,
                action=action,
                **extra,
            )
            return False, "place timed out"
        wait = cooldown_s if cooldown_s is not None else float(duration_s + 5)
        wait = max(wait, self.min_gap_s)
        if req.ok:
            self.trades_sent += 1
            self._cooldown_until = time.time() + wait
            auto_log(
                "place_ok",
                journal_id=journal_id,
                trade_id=req.trade_id,
                pair=pair,
                action=action.upper(),
                direction=direction,
                duration_s=duration_s,
                amount=self.amount,
                payout=req.payout,
                demo_account_id=self.demo_account_id,
                message=req.message,
                trades_sent=self.trades_sent,
                **extra,
            )
            # The floor is checked a moment before the order goes out; the fill
            # itself says what the platform really gave. A miss here means the
            # payout moved in that moment — it must be seen, not assumed away.
            if req.payout is not None and req.payout < self.min_payout_pct:
                self.fills_below_floor += 1
                auto_log(
                    "fill_below_floor",
                    journal_id=journal_id,
                    trade_id=req.trade_id,
                    pair=pair,
                    payout=req.payout,
                    floor=self.min_payout_pct,
                )
                self._status(
                    f"WARNING: {pair} filled at {req.payout:.0f}% payout — "
                    f"under the {self.min_payout_pct:.0f}% floor"
                )
        else:
            # Ambiguous fail often still filled on OT — cool down to avoid stacking
            if "no place confirmation" in (req.message or "").lower():
                self._cooldown_until = max(self._cooldown_until, time.time() + wait)
            auto_log(
                "place_fail",
                journal_id=journal_id,
                pair=pair,
                action=action,
                message=req.message,
                **extra,
            )
        return req.ok, req.message

    # ── payout floor ─────────────────────────────────────────────────────
    def payout(self, pair: str) -> float | None:
        """Live Fixed Time payout % of an asset — None while it is not known."""
        return (self._ft.get(pair) or {}).get("payout")

    def min_duration(self, pair: str) -> int | None:
        """Shortest expiry (seconds) the platform takes on this asset, if known."""
        return (self._ft.get(pair) or {}).get("min_s")

    def ticket_block(self, pair: str, duration_s: int) -> tuple[str, str]:
        """
        Why a ticket may not go out right now, as (kind, sentence); ("", "") if it may.
        kind is "payout" (under the floor), "unknown" (payout not known), "locked" or "expiry".
        """
        row = self._ft.get(pair)
        floor = self.min_payout_pct
        if row is None:
            return ("unknown", "payout unknown — not placing blind") if floor > 0 else ("", "")
        if row.get("locked") or row.get("locked_trading"):
            return "locked", f"{pair} is locked for trading"
        pay = row.get("payout")
        if floor > 0 and pay is None:
            return "unknown", "payout unknown — not placing blind"
        if floor > 0 and pay < floor:
            return "payout", f"payout {pay:.0f}% is under the {floor:.0f}% floor"
        lo, hi = row.get("min_s"), row.get("max_s")
        if lo and duration_s < lo:
            return "expiry", f"{duration_s // 60}m expiry is under {pair}'s minimum {lo // 60}m"
        if hi and duration_s > hi:
            return "expiry", f"{duration_s // 60}m expiry is over {pair}'s maximum {hi // 60}m"
        return "", ""

    def _ingest_ft(self, ev: int, d: Any) -> None:
        if not isinstance(d, list):
            return
        for it in d:
            if not isinstance(it, dict):
                continue
            pair = str(it.get("id") or it.get("pair") or "")
            # A payout push (e:72) only counts for an asset of the table: a bare
            # payout says nothing about locks or expiry limits.
            if not pair or (ev == E_FT_PAYOUT and pair not in self._ft):
                continue
            self._ft[pair] = _ft_row(self._ft.get(pair), it)

    def confirm_payouts(self, timeout: float = 9.0) -> bool:
        """
        Have the asset table read once more on a brand-new connection (at most
        once a minute), so a decision never rests on pushes alone. False = it
        could not be confirmed; orders are refused until it can.
        """
        if not (self._thread and self._thread.is_alive()):
            return False
        check = TableCheck()
        self._q.put(check)
        check.done.wait(timeout=timeout)
        return check.ok

    def _confirmed(self) -> bool:
        """Was the table read on a new connection in this clock minute, after its repricing?"""
        now, at = time.time(), self._confirmed_at
        return int(at // 60) == int(now // 60) and at % 60 >= CONFIRM_FROM_S

    async def _confirm_table(self) -> bool:
        sec = time.time() % 60
        if sec > CONFIRM_UNTIL_S:  # too close to the next repricing: let it happen first
            await asyncio.sleep(60 - sec + CONFIRM_FROM_S)
        elif sec < CONFIRM_FROM_S:
            await asyncio.sleep(CONFIRM_FROM_S - sec)
        if self._confirmed():
            return True
        try:
            fresh = await asyncio.wait_for(self._read_table(), timeout=CONFIRM_TIMEOUT_S)
        except Exception:  # noqa: BLE001 — timed out, refused, closed: all mean "not confirmed"
            fresh = None
        if not fresh:
            return False
        self._ft = fresh
        self._confirmed_at = time.time()
        return True

    async def _read_table(self) -> dict[str, dict[str, Any]] | None:
        """The whole Fixed Time table from a connection opened just for this."""
        import websockets

        async with websockets.connect(
            self._uri,
            origin=ORIGIN,
            additional_headers={
                "Cookie": f"access_token={self.token}; session={self.token}",
                "User-Agent": USER_AGENT,
            },
            ping_interval=None,
            ping_timeout=None,
            open_timeout=CONFIRM_TIMEOUT_S,
            max_size=4 * 1024 * 1024,
            close_timeout=0.2,  # the table is in hand; do not wait on a polite goodbye
        ) as ws:
            await ws.send(_fmt(E_SUBSCRIBE_EVENTS, [E_FT_PAYOUT, E_FT_TABLE]))
            while True:
                table = _ft_table(await ws.recv())
                if table:
                    return table

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._async_main())
        except Exception as exc:  # noqa: BLE001
            auto_log("crash", message=str(exc))
            self._status(f"demo trader crashed: {exc}")

    async def _async_main(self) -> None:
        import websockets

        uri_i = 0
        while not self._stop.is_set():
            uri = WS_URIS[uri_i % len(WS_URIS)]
            uri_i += 1
            try:
                self._status("Demo trader connecting…")
                async with websockets.connect(
                    uri,
                    origin=ORIGIN,
                    additional_headers={
                        "Cookie": f"access_token={self.token}; session={self.token}",
                        "User-Agent": USER_AGENT,
                    },
                    ping_interval=None,
                    ping_timeout=None,
                    open_timeout=15,
                    max_size=4 * 1024 * 1024,
                    close_timeout=3,
                ) as sock, _Frames(sock) as ws:
                    self._last_rx = time.time()
                    self._uri = uri
                    # Payouts of the old socket are not to be trusted, confirmed or not.
                    self._ft, self._confirmed_at = {}, 0.0
                    await ws.send(
                        _fmt(E_SUBSCRIBE_EVENTS, [55, 22, 26, 21, 23, E_FT_PAYOUT, E_FT_TABLE])
                    )
                    await ws.send(_fmt(E_PING, {}))
                    # discover demo account
                    await self._wait_demo_account(ws)
                    if self.demo_account_id is None and not self.read_only:
                        self._status(f"ERROR: no {self.account_group} account — auto-trade disabled")
                        return
                    where = (
                        f"USD real cash ${self.real_cash:.2f} · bonus ${self.bonus_cash or 0:.2f} · "
                        f"stop under ${self.cash_floor:.0f}"
                        if self.account_group == "real"
                        else f"account_id={self.demo_account_id}"
                    )
                    self._status(
                        f"{'USD' if self.account_group == 'real' else 'Demo'} trader ready · {where} · "
                        f"stake={self.amount} · max={self.max_trades} · "
                        + ("paper mode, no orders" if self.read_only
                           else f"payout floor {self.min_payout_pct:.0f}%")
                    )
                    auto_log(
                        "ready",
                        demo_account_id=self.demo_account_id,
                        amount=self.amount,
                        max_trades=self.max_trades,
                        real_ids_blocked=sorted(self._real_account_ids),
                    )
                    await self._loop(ws)
            except Exception as exc:  # noqa: BLE001
                if self._stop.is_set():
                    break
                from ot_ws_feed import is_ws_auth_error

                if is_ws_auth_error(exc):
                    self._status(
                        "AUTH FAIL: access_token rejected (invalid/expired). "
                        "A new token in .ot_access_token is picked up without a restart, "
                        "but only while this connection is still up — restart now."
                    )
                    self._stop.set()
                    break
                self._status(f"Demo trader reconnect: {exc}")
                await asyncio.sleep(2)

    async def _wait_demo_account(self, ws, timeout: float = 12.0) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline and self.demo_account_id is None:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                await ws.send(_fmt(E_SUBSCRIBE_EVENTS, [55]))
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            self._ingest(raw)

    async def _loop(self, ws) -> None:
        last_ping = time.time()
        while not self._stop.is_set():
            # Drain trade requests
            while True:
                try:
                    req = self._q.get_nowait()
                except Empty:
                    break
                if req is None:
                    return
                if isinstance(req, TableCheck):
                    req.ok = await self._confirm_table()
                    req.done.set()
                    continue
                await self._execute(ws, req)
                if self._reconnect:
                    self._reconnect = False
                    self._status("Demo trader: socket silent — reconnecting")
                    return

            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.35)
            except asyncio.TimeoutError:
                if time.time() - self._last_rx > DEAD_AFTER_S:
                    self._status("Demo trader: socket silent — reconnecting")
                    return
                if time.time() - last_ping >= PING_EVERY_S:
                    try:
                        await ws.send(_fmt(E_PING, {}))
                    except Exception:  # noqa: BLE001
                        return
                    last_ping = time.time()
                continue
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            self._ingest(raw)

    async def _socket_answers(self, ws) -> bool:
        """True if the socket delivered something in the last few seconds, or answers a ping now."""
        if time.time() - self._last_rx <= ALIVE_FRESH_S:
            return True
        try:
            await ws.send(_fmt(E_PING, {}))
        except Exception:  # noqa: BLE001
            return False
        deadline = time.time() + ALIVE_WAIT_S
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(0.5, ALIVE_WAIT_S))
            except asyncio.TimeoutError:
                continue
            except Exception:  # noqa: BLE001 — closed
                return False
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            self._ingest(raw)
            return True
        return False

    async def _drain(self, ws, limit: int = 200) -> None:
        """Take in every frame already waiting on the socket (a payout push may sit behind a fill)."""
        for _ in range(limit):
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.01)
            except Exception:  # noqa: BLE001 — nothing waiting, or closed (the send will tell)
                return
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            self._ingest(raw)

    async def _execute(self, ws, req: TradeRequest) -> None:
        requeued = False
        try:
            if self.demo_account_id is None:
                req.message = f"no {self.account_group} account"
                req.done.set()
                return
            cash_block = self._cash_block()
            if cash_block:
                req.ok = False
                req.message = cash_block
                return
            # place() stops waiting after 25s; an order it gave up on must not go out later.
            if time.time() - req.created > STALE_ORDER_S:
                req.message = "waited too long for a live socket — order not sent"
                return
            # Last gate before the wire. place() checked the floor on the pushed
            # table; here it is checked on a table read from a brand-new connection
            # in this very minute. Not confirmed = not sent.
            if self.read_only:
                blocked = "paper mode — orders are off"
            elif self.min_payout_pct > 0 and not await self._confirm_table():
                blocked = "payout could not be confirmed on a fresh connection — order not sent"
            else:
                blocked = self.ticket_block(req.pair, req.duration_s)[1]
            if blocked:
                req.ok = False
                req.message = blocked
                return
            # A socket can go half-dead: what we send still reaches the platform
            # while nothing comes back, so the fill and its result would go unseen.
            # An order only leaves on a socket that has just answered; if it has
            # not, reconnect and try this order once more.
            if not await self._socket_answers(ws):
                self._reconnect = True
                if not req.retried:
                    req.retried = requeued = True
                    self._q.put(req)
                else:
                    req.message = "trader socket silent — order not sent"
                return
            cat = await self._resolve_cat(ws, req.pair)
            acc_id = int(self.demo_account_id)
            group = self.account_group
            # Demo mode never sends to an account the platform marked real.
            # Real mode never sends to any account except the one funded USD account.
            if group == "demo" and acc_id in self._real_account_ids:
                req.ok = False
                req.message = "refused: account_id is REAL — not placing"
                return
            if group == "real" and (self._real_ambiguous or acc_id != self._funded_real_id):
                req.ok = False
                req.message = "refused: USD account is not the single funded real account"
                return
            payload = [{
                "amount": req.amount,
                "dir": req.direction,
                "pair": req.pair,
                "cat": cat,
                "pos": 0,
                "source": "platform",
                "account_id": acc_id,
                "group": group,
                "timestamp": int(time.time() * 1000),
                "risk_free_id": None,
                "is_flex": False,
                "duration": int(req.duration_s),
            }]
            if payload[0]["group"] != group:
                req.ok = False
                req.message = f"refused: group is not {group}"
                return
            # The very last look: anything the platform has already sent is taken in
            # first, then the floor is checked once more — and the order leaves at once.
            await self._drain(ws)
            blocked = self.ticket_block(req.pair, req.duration_s)[1]
            if blocked:
                req.ok = False
                req.message = blocked
                return
            msg = json.dumps([{"t": 2, "e": E_PLACE, "uuid": _req_id(), "d": payload}])
            await ws.send(msg)
            orphan = {
                "journal_id": req.journal_id,
                "pair": req.pair,
                "direction": req.direction,
                "expires": time.time() + ORPHAN_TTL_S,
                "meta_amount": req.amount,
            }
            with self._lock:
                self._orphans.append(orphan)
            # Wait longer — lesson session missed 7 fills with an 8s window
            deadline = time.time() + PLACE_WAIT_S
            while time.time() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=0.8)
                except asyncio.TimeoutError:
                    continue
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                placed = self._parse_place_response(raw, req)
                self._ingest(raw)
                if placed is not None:
                    break
            if req.ok:
                with self._lock:
                    self._orphans = [
                        o
                        for o in self._orphans
                        if o.get("journal_id") != req.journal_id
                    ]
                if req.payout is not None and req.payout < self.min_payout_pct:
                    # Filled under the floor: the table this order was checked against
                    # was already out of date. The fill is the newer fact — take it, and
                    # have the whole table read again before any further order.
                    if req.pair in self._ft:
                        self._ft[req.pair]["payout"] = req.payout
                    self._confirmed_at = 0.0
            elif not req.message:
                req.message = "no place confirmation (watching for late e:22)"
        except Exception as exc:  # noqa: BLE001
            req.ok = False
            req.message = str(exc)
        finally:
            if not requeued:
                req.done.set()

    async def _resolve_cat(self, ws, pair: str) -> str:
        if pair in self._pair_cat:
            return self._pair_cat[pair]
        await ws.send(_fmt(E_SELECT_ASSET, [{"pair": pair}]))
        deadline = time.time() + 3
        while time.time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=0.6)
            except asyncio.TimeoutError:
                break
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            self._ingest(raw)
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            for msg in data if isinstance(data, list) else [data]:
                if not isinstance(msg, dict) or msg.get("e") != E_SELECT_ASSET:
                    continue
                d = msg.get("d")
                if isinstance(d, list) and d and isinstance(d[0], dict):
                    cat = d[0].get("cat")
                    if cat is None or cat == "":
                        cat = "digital"
                    self._pair_cat[pair] = str(cat)
                    return self._pair_cat[pair]
        self._pair_cat[pair] = "digital"
        return "digital"

    def _parse_place_response(self, raw: str, req: TradeRequest) -> bool | None:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return None
        for msg in data if isinstance(data, list) else [data]:
            if not isinstance(msg, dict):
                continue
            ev = msg.get("e")
            if ev == E_PLACE and msg.get("err"):
                req.ok = False
                req.message = str(msg.get("err"))[:160]
                return False
            # e:22 accepted deal is the reliable confirmation (seen in live WS logs)
            if ev == E_TRADE_ACCEPTED:
                d = msg.get("d")
                items = d if isinstance(d, list) else [d] if isinstance(d, dict) else []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    if item.get("group") and item.get("group") != "demo":
                        continue
                    if str(item.get("pair") or "") != req.pair:
                        continue
                    if str(item.get("dir") or "").lower() != req.direction:
                        continue
                    tid = str(item.get("id") or item.get("deal_id") or "")
                    if tid and tid in self._pending_journal:
                        continue  # an update for a ticket already open, not this order
                    req.ok = True
                    req.trade_id = tid
                    req.payout = _num(item.get("winperc"))
                    req.message = f"placed {self.account_group} #{tid} {req.direction} {req.pair}" + (
                        f" at {req.payout:.0f}%" if req.payout is not None else ""
                    )
                    if tid:
                        self._pending_journal[tid] = req.journal_id
                    self._status(f"AUTO {self.account_group.upper()}: {req.message}")
                    return True
            if ev == E_PLACE:
                d = msg.get("d")
                if isinstance(d, list) and d and isinstance(d[0], dict):
                    tid = str(d[0].get("id") or d[0].get("deal_id") or "")
                    req.ok = True
                    req.trade_id = tid
                    req.payout = _num(d[0].get("winperc"))
                    req.message = f"placed {self.account_group} #{tid} {req.direction} {req.pair}"
                    if tid:
                        self._pending_journal[tid] = req.journal_id
                    self._status(f"AUTO {self.account_group.upper()}: {req.message}")
                    return True
        return None

    def _ingest(self, raw: str) -> None:
        self._last_rx = time.time()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return
        for msg in data if isinstance(data, list) else [data]:
            if not isinstance(msg, dict):
                continue
            ev = msg.get("e")
            if ev == E_BALANCE:
                d = msg.get("d")
                if isinstance(d, list):
                    for acc in d:
                        if not isinstance(acc, dict):
                            continue
                        try:
                            aid = int(acc["account_id"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        grp = str(acc.get("group") or "").lower()
                        if grp == "real":
                            self._real_account_ids.add(aid)
                            self._note_real_balance(acc)
                            if self.account_group != "real" and self.demo_account_id == aid:
                                self.demo_account_id = None
                        elif grp == "demo" and self.account_group == "demo":
                            if aid not in self._real_account_ids:
                                self.demo_account_id = aid
            if ev in {E_TRADE_CLOSED, E_TRADE_ACCEPTED, 21}:
                self._handle_trade_update(msg)
            if ev in {E_FT_TABLE, E_FT_PAYOUT}:
                self._ingest_ft(ev, msg.get("d"))

    def _prune_orphans(self) -> None:
        now = time.time()
        with self._lock:
            self._orphans = [o for o in self._orphans if o.get("expires", 0) > now]

    def _bind_orphan(self, item: dict[str, Any]) -> str | None:
        """Match a late e:22/e:26 to a place that timed out without ack."""
        if item.get("group") and str(item.get("group")).lower() != self.account_group:
            return None
        pair = str(item.get("pair") or "")
        direction = str(item.get("dir") or "").lower()
        tid = str(item.get("id") or item.get("deal_id") or "")
        if not pair or not direction or not tid:
            return None
        if tid in self._pending_journal:
            return self._pending_journal[tid]
        self._prune_orphans()
        with self._lock:
            for i, o in enumerate(self._orphans):
                if o.get("pair") != pair:
                    continue
                if o.get("direction") != direction:
                    continue
                jid = str(o.get("journal_id") or "")
                self._orphans.pop(i)
                self._pending_journal[tid] = jid
                self.trades_sent += 1
                self._cooldown_until = max(
                    self._cooldown_until, time.time() + self.min_gap_s
                )
                msg = f"placed {self.account_group} #{tid} {direction} {pair} (late confirm)"
                auto_log(
                    "place_ok_late",
                    journal_id=jid,
                    trade_id=tid,
                    pair=pair,
                    action=direction.upper(),
                    message=msg,
                    trades_sent=self.trades_sent,
                )
                self._status(f"AUTO {self.account_group.upper()} late confirm: {msg}")
                if self.on_late_place:
                    self.on_late_place(jid, tid, msg)
                return jid
        return None

    def _handle_trade_update(self, msg: dict[str, Any]) -> None:
        d = msg.get("d")
        items = d if isinstance(d, list) else [d] if isinstance(d, dict) else []
        for item in items:
            if not isinstance(item, dict):
                continue
            tid = str(item.get("id") or item.get("deal_id") or "")
            jid = self._pending_journal.get(tid)
            if not jid and tid:
                jid = self._bind_orphan(item) or ""
            if not jid and not tid:
                continue
            result = self._result_from_item(item)
            if result and jid:
                self._status(f"AUTO {self.account_group.upper()} result #{jid}: {result}")
                detail = {
                    "action": str(item.get("dir") or "").upper(),
                    "pair": item.get("pair"),
                    "group": item.get("group"),
                    "balance_change": item.get("balance_change"),
                    "payout": item.get("winperc"),  # what this ticket was filled at
                    "amount": item.get("amount"),
                    "status": item.get("status"),
                    "duration": item.get("duration"),
                    "curs_open": item.get("curs_open"),
                    "curs_close": item.get("curs_close"),
                }
                auto_log(
                    "result",
                    journal_id=jid,
                    trade_id=tid,
                    result=result,
                    **detail,
                )
                if self.on_result:
                    try:
                        self.on_result(jid, result, tid, detail)
                    except TypeError:
                        self.on_result(jid, result, tid)
                self._pending_journal.pop(tid, None)

    @staticmethod
    def _result_from_item(item: dict[str, Any]) -> str | None:
        # Live OT uses status win / loose (their spelling) on e:26
        for key in ("win", "is_win", "won"):
            if key in item:
                return "win" if item[key] else "loss"
        status = str(item.get("status") or item.get("result") or "").lower()
        if status in {"win", "won", "success", "profit"}:
            return "win"
        if status in {"loss", "lose", "lost", "loose", "fail", "failed"}:
            return "loss"
        # e:22 proceed / standoff = still open — not a result
        if status in {"proceed", "open", "pending", "standoff"}:
            return None
        bc = item.get("balance_change")
        try:
            if bc is not None:
                v = float(bc)
                if v > 0:
                    return "win"
                if v < 0:
                    return "loss"
        except (TypeError, ValueError):
            pass
        profit = item.get("profit", item.get("pnl", item.get("amount_end")))
        try:
            if profit is not None and float(profit) > 0:
                return "win"
            if profit is not None and float(profit) < 0:
                return "loss"
        except (TypeError, ValueError):
            pass
        return None
