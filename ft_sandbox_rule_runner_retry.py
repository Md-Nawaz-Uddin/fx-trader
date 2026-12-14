# AI-Generated Code - 2026-12-04 - Claude Fable 5.2
"""
Rule runner — the locked lab rules, live, on the DEMO account.

Every minute, right after a 1-minute bar closes, this fetches that bar, works
out the locked rules of one market with the *frozen* lab models (same code as
the lab, nothing refitted), and places one DEMO ticket per rule that fires.
Each rule holds one ticket per asset at a time, exactly as the lab counted.

  Check     .venv/bin/python ft_rule_runner.py --market crypto --selfcheck
            (live window gives the same signals as the lab's long history?)
  Paper     .venv/bin/python ft_rule_runner.py --market crypto --dry-run
  DEMO      .venv/bin/python ft_rule_runner.py --market crypto
  Results   .venv/bin/python ft_rule_runner.py --market crypto --report

Orders go through DemoAutoTrader, which only ever uses the demo account and
refuses OTC. Stop with Ctrl-C (or `kill <pid>`): open tickets still settle on
the platform, they are just no longer recorded here.

Payout floor: the platform reprices every asset's payout each minute (80% can
become 10% within the hour). A signal on an asset paying less than
--min-payout (default 80, never under 75) is journaled with its bar-model
outcome but not traded — in paper mode too, so paper shows what DEMO would do.
In a minute with signals the payouts are read once more on a brand-new
connection before anything is decided; if that fails, nothing is placed.

Token: inside 6 hours of expiry the log says so every 30 minutes. Replacing
the text in .ot_access_token is picked up on the next minute, with no restart.
The token itself is never written to the log.

Book limits: the rule file may carry "book": {"min_agree": N, "max_stack": M}.
min_agree takes a signal only when at least N rules of the list fire on that
asset in that direction on the same bar; a signal short of it is not a ticket
and its rule may look again next bar. max_stack refuses a ticket once M are
open on that asset in that direction; like the 10-ticket limit, that locks
the rule for its expiry. --min-agree / --max-stack override the file
(--max-stack 0 = no limit). A file without "book" runs as before: 1 and no limit.

Assets: the rule file may carry "assets": [...] to run on those assets only instead
of the lab's whole universe. That is refused for rules built from every asset
(model scores, triangle and currency-strength signals). While the platform has
every asset of the run locked (night, weekend), no bars are asked for.

Refused orders: an order the platform turns down with "Low market liquidity"
(off_quotes) was not placed. It is tried again, up to twice, after the minute's
other orders, while the signal is under 30s old and the book limits allow it.
No other failure is retried.

Journal: ft_rule_runner_<market>.jsonl. Never prints the token.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import pickle
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np

import ft_data_backfill as bf
import ft_forward_test as fwd
import ft_strategy_lab as lab
import ot_demo_trader as odt
import ot_ws_feed as F

ROOT = Path(__file__).resolve().parent
WARM_DAYS = 3  # history fed to the indicators (longest look-back is 240 bars)
MAX_LATE_S = 30.0  # a signal older than this is dropped, not chased
BAR_WAIT_S = 12.0  # how long to wait for the closed bar to appear in history
DRAIN_S = 20 * 60  # stop opening tickets this long before the token expires
TOKEN_WARN_WITHIN_S = 6 * 3600  # start saying so once expiry is inside this
TOKEN_WARN_EVERY_S = 30 * 60  # and repeat it on that cadence, not every minute
# Payout changes for a minute arrive 1–2s after it starts; no order goes out
# before they are in. (Entering up to 30s late costs nothing: ft_delay_stress.)
PLACE_NOT_BEFORE_S = 3.0
PAYOUT_FLOOR_LIMIT = 75.0  # --min-payout may not be set under this
MAX_FLOOR_BREACHES = 3  # fills that came back under the floor before the run stops itself
MAX_OPEN = 10  # the platform refuses an 11th open ticket (max_deals_limit_reached)
# "Low market liquidity. Please try again later." (code off_quotes) is an outright refusal: nothing was
# placed. Such an order is tried again once the minute's other orders have gone out, while its signal is
# still inside MAX_LATE_S. First live week: 91 of 229 orders were refused this way, and an order sent
# about 3s after a refused one went through 4 times in 10 (ft_sandbox_retry_patch.py).
REFUSAL_RETRY_CODE = "off_quotes"
REFUSAL_RETRY_ROUNDS = 2
REFUSAL_RETRY_PAUSE_S = 2.0

_jlock = threading.Lock()


def journal_path(market: str) -> Path:
    return ROOT / f"ft_rule_runner_{market}.jsonl"


def jlog(market: str, event: str, **fields) -> None:
    row = {"ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "event": event, **fields}
    with _jlock, journal_path(market).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + "\n")


def hhmm(ts: float) -> str:
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%H:%M")


# ── signals ──────────────────────────────────────────────────────────────
def market_pairs(market: str, size: int) -> list[str]:
    """The lab's universe, in the lab's order (cross-asset features depend on it)."""
    folder = bf.store_path("x", size, market).parent
    # Not the half-written "<asset>.<pid>.tmp.npz" of a history update running elsewhere:
    # read as an asset it would change every cross-asset feature, silently.
    pairs = sorted(f.stem for f in folder.glob("*.npz") if not f.name.endswith(".tmp.npz"))
    if not pairs:
        raise SystemExit(f"No data in {folder} — run ft_data_backfill.py --market {market} first.")
    return pairs


CROSS_ASSET_SIGNALS = ("ml_", "tri_z", "cur_strength_")  # built from every asset of the market


def rule_pairs(reg: dict, market: str, size: int) -> list[str]:
    """
    The assets a rule file runs on. Normally the lab's whole universe, because model
    scores and cross-asset signals are built from all of it. A file may list "assets"
    to fetch and trade only those; that is allowed only when none of its rules needs
    another asset's bars.
    """
    universe = market_pairs(market, size)
    only = reg.get("assets")
    if not only:
        return universe
    missing = [a for a in only if a not in universe]
    if missing:
        raise SystemExit(f"Rule file lists assets with no stored history: {', '.join(missing)}.")
    needs_all = [r["id"] for r in reg["rules"] if r["id"].startswith(CROSS_ASSET_SIGNALS)]
    if needs_all:
        raise SystemExit(f'"assets" cannot be used with a rule built from every asset: {needs_all[0]}')
    return [p for p in universe if p in only]


def window(bars: dict[str, dict[int, tuple]], days: float) -> dict[str, dict]:
    """Last `days` (rounded back to a UTC midnight) of each asset as arrays."""
    t_last = max(max(b) for b in bars.values())
    start = ((t_last - int(days * 86400)) // 86400) * 86400
    raw = {}
    for p, b in bars.items():
        ts = np.array(sorted(t for t in b if t >= start), dtype=np.int64)
        arr = np.array([b[int(t)] for t in ts], dtype=np.float64).reshape(-1, 4)
        raw[p] = {"ts": ts, "o": arr[:, 0], "h": arr[:, 1], "l": arr[:, 2], "c": arr[:, 3]}
    return raw


def rule_signals(raw: dict[str, dict], rules: list[dict], frozen: dict, size: int):
    """
    Direction per bar (+1 UP, -1 DOWN, 0 none) for every locked rule and asset,
    after its filter and inversion — the lab's own functions on a short window.
    Returns (bar timestamps, {(rule id, asset): array}, {asset: tradable mask}).
    """
    g = lab.grid_from_raw(raw, size)
    horizons = lab.HORIZONS_BY_SIZE[size]
    g.update({"D": int(g["day"].max()) + 1, "d1": 0, "d2": 0, "horizons": horizons})
    g["xfeat"] = lab.cross_pair_features(g)
    lab.build_ml_scores(g, 1, frozen=frozen)
    lab._G.clear()
    lab._G.update(g)
    out, ready = {}, {}
    for j, p in enumerate(g["pairs"]):
        short = p.replace("_OTC", "")
        ind = lab.pair_indicators(j)
        S, Fm = lab.pair_signals(j, ind), lab.pair_filters(ind)
        # The lab only trades a bar with an unbroken look-back behind it.
        cs = np.concatenate([[0], np.cumsum(g["present"][:, j])])
        i = np.arange(len(g["ts"]))
        lo = np.maximum(i - lab.LOOKBACK, 0)
        ready[p] = (i >= lab.LOOKBACK) & ((cs[i + 1] - cs[lo]) == lab.LOOKBACK + 1)
        for r in rules:
            rule, filt, _expiry, group = r["id"].split("|")
            if not (group == "ALL" or group == short or (group == "MAJORS" and short in lab.MAJORS)):
                continue
            s = np.where(Fm[lab.FILTERS.index(filt)], S[rule.removesuffix("~inv")], 0)
            out[(r["id"], p)] = (-s if rule.endswith("~inv") else s).astype(np.int8)
    return g["ts"], out, ready


def agree_counts(rules: list[dict], pairs: list[str], sigs: dict, usable: dict[str, bool]) -> dict[tuple[str, int], int]:
    """(asset, direction) → how many rules of the list fire on the bar that just closed."""
    out: dict[tuple[str, int], int] = {}
    for r in rules:
        for p in pairs:
            s = sigs.get((r["id"], p))
            if s is None or s[-1] == 0 or not usable.get(p):
                continue
            key = (p, int(s[-1]))
            out[key] = out.get(key, 0) + 1
    return out


def stack_open(stack: list[tuple[int, str, int]], pair: str, sgn: int) -> int:
    """Tickets still open on this asset in this direction."""
    return sum(1 for _until, q, d in stack if q == pair and d == sgn)


def load_locked(market: str, size: int) -> tuple[dict, dict]:
    path = fwd.rules_path(market, size)
    if not path.is_file():
        raise SystemExit(f"No locked rules for {market} — run ft_forward_test.py --market {market} --register.")
    reg = json.loads(path.read_text(encoding="utf-8"))
    if any(r["id"].startswith("clock_") for r in reg["rules"]):
        raise SystemExit("Clock rules are refitted from data and cannot run live.")
    with lab.frozen_path(market, size).open("rb") as fh:
        return reg, pickle.load(fh)


def hold_bars(rule_id: str, size: int) -> int:
    labels = [lab.horizon_label(h, size) for h in lab.HORIZONS_BY_SIZE[size]]
    return lab.HORIZONS_BY_SIZE[size][labels.index(rule_id.split("|")[2])]


def store_bars(pairs: list[str], size: int, market: str, days: float) -> dict[str, dict[int, tuple]]:
    bars = {}
    for p in pairs:
        z = dict(np.load(bf.store_path(p, size, market)))
        keep = z["ts"] >= z["ts"][-1] - int(days * 86400)
        bars[p] = {
            int(t): (float(o), float(h), float(l), float(c))
            for t, o, h, l, c in zip(z["ts"][keep], z["o"][keep], z["h"][keep], z["l"][keep], z["c"][keep])
        }
    return bars


# ── self-check ───────────────────────────────────────────────────────────
def selfcheck(market: str, size: int, last: int = 1440) -> None:
    """Do the 3-day live window and a 40-day history agree on the last day of signals?"""
    reg, frozen = load_locked(market, size)
    pairs = rule_pairs(reg, market, size)
    long_bars = store_bars(pairs, size, market, 41)
    t0 = time.time()
    ts_s, sig_s, rdy_s = rule_signals(window(long_bars, WARM_DAYS), reg["rules"], frozen, size)
    dt = time.time() - t0
    ts_l, sig_l, rdy_l = rule_signals(window(long_bars, 40), reg["rules"], frozen, size)
    assert ts_s[-1] == ts_l[-1]
    print(f"Self-check · {market.upper()} · last {last} bars to {hhmm(ts_s[-1])} UTC · live window computed in {dt:.2f}s")
    print(f"  {'rule | filter | expiry | asset':<52}{'signals':>8}{'differ':>8}")
    total = bad = 0
    for key in sig_s:
        a = np.where(rdy_s[key[1]], sig_s[key], 0)[-last:]
        b = np.where(rdy_l[key[1]], sig_l[key], 0)[-last:]
        fired, diff = int((b != 0).sum()), int((a != b).sum())
        total, bad = total + fired, bad + diff
        print(f"  {key[0] + ' · ' + key[1]:<52}{fired:>8}{diff:>8}")
    print(f"  {'ALL':<52}{total:>8}{bad:>8}   → {'same signals' if bad == 0 else f'{100 * bad / max(total, 1):.2f}% differ'}")


# ── live ─────────────────────────────────────────────────────────────────
class Runner:
    def __init__(self, args) -> None:
        self.market, self.size, self.dry = args.market, args.size, args.dry_run
        self.args = args
        self.reg, self.frozen = load_locked(self.market, self.size)
        self.rules = self.reg["rules"]
        self.pairs = rule_pairs(self.reg, self.market, self.size)
        self.closed_note = 0.0  # when "market closed" was last written to the log
        self.token = bf.pick_token()
        if not self.token:
            raise SystemExit("No unexpired OT token on disk — refresh .ot_access_token.")
        self.exp = F.token_exp_unix(self.token) or float("inf")
        self.token_warned = 0.0  # last time the expiry warning was written
        self.bars: dict[str, dict[int, tuple]] = {}
        self.next_ok: dict[tuple[str, str], int] = {}  # (rule, asset) → first bar it may trade again
        self.pending: list[dict] = []  # tickets waiting for their bar-model outcome
        self.open_until: list[float] = []
        # Book limits: from the rule file, unless the command line says otherwise.
        book = self.reg.get("book") or {}
        self.min_agree = int(args.min_agree if args.min_agree is not None else book.get("min_agree", 1))
        cap = args.max_stack if args.max_stack is not None else book.get("max_stack")
        self.max_stack = int(cap) if cap else None  # None or 0 = no limit
        self.stack: list[tuple[int, str, int]] = []  # (bar time it stops counting, asset, direction)
        self.last_close: dict[str, tuple[int, float]] = {}
        self.payout_seen: dict[str, float | None] = {}  # last payout journaled per asset
        self.floor_alarm = False  # fills came back under the payout floor: no more tickets
        self.stats = {"signals": 0, "placed": 0, "failed": 0, "win": 0, "loss": 0, "net": 0.0,
                      "skip_payout": 0, "skip_expiry": 0, "skip_crash": 0, "skip_agree": 0, "skip_stack": 0,
                      "fills_below_floor": 0, "bar_revised": 0, "bars": 0,
                      "minutes": 0, "minutes_skipped": 0, "reconnects": 0, "retry_placed": 0}
        self.stop = False
        self.trader = None
        self.ws = None

    def move_block(self, pair: str, sig_ts: int, sgn: int) -> str:
        """Skip a bet against a move that is already 1.5% in 30 minutes.

        Chosen in ft_sandbox_crashguard.py: on both halves of Olymp's own feed
        this cut losing days and raised the win rate, with fewer trades.
        """
        bars = self.bars.get(pair) or {}
        now, prev = bars.get(sig_ts), bars.get(sig_ts - 30 * self.size)
        if now is None or prev is None or not prev[3]:
            return ""
        ret = float(now[3]) / float(prev[3]) - 1.0
        if sgn > 0 and ret <= -0.015:
            return f"down {ret * 100:.1f}% in 30m — not buying the fall"
        if sgn < 0 and ret >= 0.015:
            return f"up {ret * 100:.1f}% in 30m — not selling the rally"
        return ""

    async def note_token(self) -> None:
        """Re-read .ot_access_token, and warn while expiry is inside 6 hours.

        A different unexpired token in the file replaces the one in use: the
        order socket reconnects with it and the data socket is dropped so the
        next fetch does the same. The token itself is never written to the log.
        """
        tok = bf.pick_token()
        if tok and tok != self.token:
            self.token = tok
            self.exp = F.token_exp_unix(tok) or float("inf")
            if self.trader is not None:
                self.trader.token = tok
                self.trader._q.put(None)  # its loop reconnects; _stop stays clear
            old, self.ws = self.ws, None
            if old is not None:
                try:
                    await asyncio.wait_for(old.close(), timeout=1.0)
                except Exception:  # noqa: BLE001
                    pass
            until = datetime.fromtimestamp(self.exp, timezone.utc).strftime("%d %b %H:%M")
            self.log(f"TOKEN updated from .ot_access_token · good until {until} UTC · no restart")
            jlog(self.market, "token", action="reloaded", good_until_utc=until)
            self.token_warned = time.time()
            return
        left = self.exp - time.time()
        if left > TOKEN_WARN_WITHIN_S or time.time() - self.token_warned < TOKEN_WARN_EVERY_S:
            return
        self.token_warned = time.time()
        until = datetime.fromtimestamp(self.exp, timezone.utc).strftime("%d %b %H:%M")
        self.log(
            f"TOKEN expires in {left / 3600:.1f}h ({until} UTC). "
            f"Update .ot_access_token — it is read while running, no restart."
        )
        jlog(self.market, "token", action="expiring", good_until_utc=until, hours_left=round(left / 3600, 2))

    def log(self, msg: str) -> None:
        print(f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}", flush=True)

    async def pause(self, seconds: float) -> None:
        await asyncio.sleep(seconds)

    def on_result(self, jid: str, result: str, tid: str = "", detail: dict | None = None) -> None:
        d = detail or {}
        if result in self.stats:
            self.stats[result] += 1
        try:
            change = float(d.get("balance_change"))
        except (TypeError, ValueError):
            change = 0.0
        self.stats["net"] = round(self.stats["net"] + change, 2)
        jlog(self.market, "result", jid=jid, trade_id=tid, result=result, curs_open=d.get("curs_open"),
             curs_close=d.get("curs_close"), balance_change=d.get("balance_change"), payout=d.get("payout"),
             amount=d.get("amount"))
        w, l = self.stats["win"], self.stats["loss"]
        paid = f" at {float(d['payout']):.0f}%" if d.get("payout") is not None else ""
        self.log(
            f"  result {result.upper():<4} {d.get('pair')} {change:+.2f}{paid} · DEMO so far {w}W {l}L "
            f"({100 * w / max(w + l, 1):.1f}%) · net ${self.stats['net']:+.2f}"
        )

    def payouts(self) -> str:
        """'Bitcoin 80% · ETHUSD 10% · …' for the log; journals every change."""
        parts = []
        for p in self.pairs:
            pay = self.trader.payout(p)
            if p not in self.payout_seen or self.payout_seen[p] != pay:
                jlog(self.market, "payout", pair=p, payout=pay, prev=self.payout_seen.get(p))
                self.payout_seen[p] = pay
            parts.append(f"{p} {'?' if pay is None else f'{pay:.0f}%'}")
        return " · ".join(parts)

    async def fetch(self, pair: str, to_ts: int) -> list:
        """
        One page of bars. The socket goes silent every several minutes without
        raising anything, so no answer within 1.5s (a normal one takes 0.3s)
        means: replace the socket and ask again straight away.
        """
        for _ in range(2):
            try:
                if self.ws is None:
                    self.ws = await bf._connect(self.token)
                rows = await bf._fetch_page(self.ws, pair, self.size, to_ts, wait_s=1.5)
                if rows:
                    return rows
            except Exception:  # noqa: BLE001 — treated like silence
                pass
            try:
                if self.ws is not None:
                    await asyncio.wait_for(self.ws.close(), timeout=1.0)
            except Exception:  # noqa: BLE001
                pass
            self.ws = None
            self.stats["reconnects"] += 1
        return []

    async def start(self) -> None:
        await bf.backfill(self.pairs, self.size, days=1.0, workers=len(self.pairs), market=self.market)
        self.bars = store_bars(self.pairs, self.size, self.market, WARM_DAYS + 1.5)
        # Paper mode keeps the same connection for payouts only: read_only refuses every order.
        self.trader = odt.DemoAutoTrader(
            self.token, amount=self.args.stake, max_trades=self.args.max_trades,
            on_result=self.on_result, on_status=lambda m: self.log(f"  [trader] {m}"), min_gap_s=0.0,
            min_payout_pct=self.args.min_payout, read_only=self.dry,
            account_group=self.args.account, cash_floor=self.args.cash_floor,
        )
        self.trader.start()
        if not self.dry and self.trader.demo_account_id is None:
            raise SystemExit(f"No {self.args.account} account found on this token — nothing placed.")
        if self.args.account == "real" and not self.dry:
            cash = self.trader.real_cash
            if cash is None or cash < self.args.cash_floor:
                self.trader.stop()
                raise SystemExit(
                    f"USD real cash ${0 if cash is None else cash:.2f} is under the "
                    f"${self.args.cash_floor:.0f} floor — nothing placed."
                )
        for _ in range(30):  # the payout table follows the connection by about a second
            if all(self.trader.payout(p) is not None for p in self.pairs):
                break
            await asyncio.sleep(0.1)
        mode = "paper" if self.dry else self.args.account
        jlog(self.market, "start", mode=mode, rules=[r["id"] for r in self.rules],
             assets=self.pairs, stake=self.args.stake, min_payout=self.args.min_payout,
             cash_floor=self.args.cash_floor if self.args.account == "real" else None,
             real_cash=self.trader.real_cash, bonus=self.trader.bonus_cash,
             min_agree=self.min_agree, max_stack=self.max_stack,
             frozen_utc=self.frozen.get("frozen_utc"))
        label = "PAPER (no orders)" if self.dry else ("USD" if self.args.account == "real" else "DEMO")
        extra = ""
        if self.args.account == "real" and not self.dry:
            extra = f" · real cash ${self.trader.real_cash:.2f} · bonus ${self.trader.bonus_cash or 0:.2f} · stop under ${self.args.cash_floor:.0f}"
        self.log(
            f"Rule runner · {self.market.upper()} · {label} · "
            f"{len(self.rules)} locked rules on {', '.join(self.pairs)} · token good until "
            f"{datetime.fromtimestamp(self.exp, timezone.utc):%d %b %H:%M} UTC{extra}"
        )
        self.log(f"Payout floor {self.args.min_payout:.0f}% · payout now: {self.payouts()}")
        self.log(
            f"Book: a signal needs {self.min_agree} rule(s) agreeing on its asset and direction · "
            + (f"at most {self.max_stack} open per asset and direction" if self.max_stack else "no limit per asset and direction")
            + f" · at most {self.args.max_open} open in all"
        )

    def settle_models(self, closed_ts: int) -> None:
        """Bar-model outcome of each ticket once its settle bar is in memory."""
        keep = []
        for t in self.pending:
            b = self.bars[t["pair"]]
            e, s = t["sig_ts"] + self.size, t["sig_ts"] + t["hold"] * self.size
            if s > closed_ts:
                keep.append(t)
            elif e in b and s in b:
                move = (b[s][3] - b[e][0]) * t["sgn"]
                jlog(self.market, "model", jid=t["jid"], model="win" if move > 0 else "loss" if move < 0 else "tie",
                     entry=b[e][0], settle=b[s][3])
            elif closed_ts - s < 30 * self.size:
                keep.append(t)  # bar may still arrive
        self.pending = keep

    def closed_assets(self) -> set[str]:
        """Assets the platform has locked for trading (market shut). No ticket can go out on them, so no bar is asked for."""
        if self.trader is None:
            return set()
        return {p for p in self.pairs if self.trader.ticket_block(p, 5 * self.size)[0] == "locked"}

    async def cycle(self, T: int) -> None:
        sig_ts = T - self.size  # the bar that has just closed
        closed = self.closed_assets()
        if len(closed) == len(self.pairs):
            # Night or weekend for this market: nothing to fetch or decide until the platform unlocks it.
            self.settle_models(sig_ts)
            if time.time() - self.closed_note > 3600:
                self.closed_note = time.time()
                self.log(f"  {', '.join(self.pairs)} locked by the platform (market closed) — waiting")
            return
        need, deadline = set(self.pairs) - closed, T + BAR_WAIT_S
        while need and time.time() < deadline:
            for p in sorted(need):
                for t, ohlc in await self.fetch(p, sig_ts):
                    if t <= sig_ts:
                        self.bars[p][t] = ohlc
                if sig_ts in self.bars[p]:
                    need.discard(p)
            if need:
                await asyncio.sleep(0.4)
        need |= closed  # a locked asset has no bar this minute and gives no signal
        for p in self.pairs:  # was last minute's bar final when we traded on it?
            prev = self.last_close.get(p)
            if prev and prev[0] in self.bars[p] and self.bars[p][prev[0]][3] != prev[1]:
                self.stats["bar_revised"] += 1
            if sig_ts in self.bars[p]:
                self.last_close[p] = (sig_ts, self.bars[p][sig_ts][3])
                self.stats["bars"] += 1
            cut = sig_ts - int((WARM_DAYS + 1.5) * 86400)
            if len(self.bars[p]) > (WARM_DAYS + 2) * 1440:
                self.bars[p] = {t: v for t, v in self.bars[p].items() if t >= cut}
        self.settle_models(sig_ts)
        self.stats["minutes"] += 1
        if len(need) == len(self.pairs):
            self.stats["minutes_skipped"] += 1
            self.log(f"  no closed bar for {hhmm(sig_ts)} from any asset — skipped")
            return
        got_at = time.time() - T
        ts, sigs, ready = rule_signals(window(self.bars, WARM_DAYS), self.rules, self.frozen, self.size)
        sig_at = time.time() - T
        # Signals of this bar whose rule holds no ticket on that asset yet.
        todo = []
        agree: dict[tuple[str, int], int] = {}
        if int(ts[-1]) == sig_ts:
            agree = agree_counts(self.rules, self.pairs, sigs, {p: bool(ready[p][-1]) and p not in need for p in self.pairs})
            for k, r in enumerate(self.rules):
                hold = hold_bars(r["id"], self.size)
                for p in self.pairs:
                    s = sigs.get((r["id"], p))
                    if s is None or s[-1] == 0 or not ready[p][-1] or p in need:
                        continue
                    if self.next_ok.get((r["id"], p), 0) > sig_ts:
                        continue
                    todo.append((k, r, p, hold, int(s[-1])))
        # Something to decide: have the payouts read once more on a brand-new
        # connection, rather than trust this minute's pushes alone. (The trader
        # itself waits for the minute's repricing before it reads.)
        confirmed = not todo or await asyncio.to_thread(self.trader.confirm_payouts)
        await asyncio.sleep(max(0.0, T + PLACE_NOT_BEFORE_S - time.time()))  # this minute's payouts are in
        payouts = self.payouts()
        if self.args.verbose:
            # Only signals that can become tickets: an asset still short of its look-back is not counted.
            fired = sum(1 for (_rid, p), s in sigs.items() if s[-1] != 0 and ready[p][-1] and p not in need)
            self.log(
                f"  {hhmm(sig_ts)} bar · {len(self.pairs) - len(need)}/{len(self.pairs)} assets · bar ready "
                f"+{got_at:.1f}s · signals ready +{sig_at:.1f}s · {fired} rule(s) firing · payout {payouts}"
                + ("" if confirmed else " — NOT confirmed")
            )
        if not todo:
            return
        # The floor is checked before every order and the fill reports what was really
        # paid. Fills under the floor mean that check is not holding — stop, don't hope.
        self.stats["fills_below_floor"] = self.trader.fills_below_floor
        if self.trader.fills_below_floor >= MAX_FLOOR_BREACHES and not self.floor_alarm:
            self.floor_alarm = True
            self.log(
                f"NO MORE TICKETS: {self.trader.fills_below_floor} fills came back under the "
                f"{self.args.min_payout:.0f}% payout floor — ending the run once open tickets settle."
            )
            jlog(self.market, "error", message="payout floor breached on fills",
                 fills_below_floor=self.trader.fills_below_floor)
        draining = self.floor_alarm or time.time() > min(self.exp - DRAIN_S, self.t_end)
        now = time.time()
        self.open_until = [t for t in self.open_until if t > now]
        self.stack = [t for t in self.stack if t[0] > sig_ts]
        retry: list[dict] = []  # orders refused for low liquidity, tried again after the others
        for k, r, p, hold, sgn in todo:
            action = "UP" if sgn > 0 else "DOWN"
            jid = f"{self.market}-{sig_ts}-{k}-{p}"
            self.stats["signals"] += 1
            late = time.time() - T
            pay = self.trader.payout(p)
            # Payout floor, lock and expiry limits first: those are the platform's
            # terms for this ticket. The trader checks them again before it sends.
            skip, why = (
                ("draining", "winding down") if draining
                else ("unknown", "payout not confirmed on a fresh connection — not placing blind") if not confirmed
                else self.trader.ticket_block(p, hold * self.size)
            )
            if not why:
                crash = self.move_block(p, sig_ts, sgn)
                if crash:
                    skip, why = "crash", crash
            if not why and agree.get((p, sgn), 0) < self.min_agree:
                skip, why = "agree", f"{agree.get((p, sgn), 0)} rule(s) agree, {self.min_agree} needed"
            if not why and late > MAX_LATE_S:
                skip, why = "late", f"late {late:.0f}s"
            elif not why and len(self.open_until) >= self.args.max_open:
                skip, why = "open_limit", f"{len(self.open_until)} tickets open"
            elif not why and self.max_stack and stack_open(self.stack, p, sgn) >= self.max_stack:
                skip, why = "stack", f"{stack_open(self.stack, p, sgn)} already open {action} on {p}"
            ok, msg = False, why
            if not why and self.dry:
                ok, msg = True, "paper"
            elif not why:
                ok, msg = self.trader.place(
                    p, action, duration_s=hold * self.size, journal_id=jid, cooldown_s=0.0,
                    meta={"rule": r["id"], "source": "rule_runner", "signal_bar_ts": sig_ts},
                )
                if not ok and REFUSAL_RETRY_CODE in msg:
                    # Nothing was placed. The rule is locked as for any refused order; the order itself
                    # gets another try below, and its journal row is written when that is settled.
                    self.next_ok[(r["id"], p)] = sig_ts + hold * self.size
                    self.pending.append({"jid": jid, "pair": p, "sig_ts": sig_ts, "hold": hold, "sgn": sgn})
                    retry.append({"r": r, "p": p, "hold": hold, "sgn": sgn, "action": action, "jid": jid,
                                  "pay": pay, "msg": msg, "tries": 0})
                    self.log(f"{hhmm(sig_ts)} bar · {action:<4} {p:<8} {hold * self.size // 60:>2}m · {r['id']} → "
                             f"refused (low liquidity) — will try again")
                    continue
                self.stats["placed" if ok else "failed"] += 1
                skip = "" if ok else "payout" if msg.startswith("payout") else "refused"
            if ok:
                self.open_until.append(time.time() + hold * self.size)
                self.stack.append((sig_ts + hold * self.size, p, sgn))
            if skip in ("payout", "unknown"):
                self.stats["skip_payout"] += 1
            elif skip == "expiry":
                self.stats["skip_expiry"] += 1
            elif skip == "crash":
                self.stats["skip_crash"] += 1
            elif skip == "agree":
                self.stats["skip_agree"] += 1
            elif skip == "stack":
                self.stats["skip_stack"] += 1
            # A crash or agreement skip is not a ticket, so the rule may look again next bar.
            if not draining and skip not in ("crash", "agree"):
                self.next_ok[(r["id"], p)] = sig_ts + hold * self.size
                self.pending.append({"jid": jid, "pair": p, "sig_ts": sig_ts, "hold": hold, "sgn": sgn})
            jlog(self.market, "signal", jid=jid, rule=r["id"], pair=p, action=action, sig_ts=sig_ts,
                 hold_m=hold * self.size // 60, placed=bool(ok and not self.dry), paper=self.dry,
                 delay_s=round(time.time() - T, 1), payout=pay, skip=skip, msg=msg)
            self.log(f"{hhmm(sig_ts)} bar · {action:<4} {p:<8} {hold * self.size // 60:>2}m · {r['id']} → {msg}")
        for attempt in range(1, REFUSAL_RETRY_ROUNDS + 1):
            if not retry:
                break
            await self.pause(REFUSAL_RETRY_PAUSE_S)
            again: list[dict] = []
            for it in retry:
                r, p, hold, sgn, action, jid = it["r"], it["p"], it["hold"], it["sgn"], it["action"], it["jid"]
                ok, skip, msg = False, "refused", it["msg"]
                late = time.time() - T
                if late > MAX_LATE_S:
                    msg += f" · not tried again: {late:.0f}s late"
                elif len(self.open_until) >= self.args.max_open:
                    skip, msg = "open_limit", f"refused, and by now {len(self.open_until)} tickets open"
                elif self.max_stack and stack_open(self.stack, p, sgn) >= self.max_stack:
                    skip, msg = "stack", f"refused, and by now {stack_open(self.stack, p, sgn)} open {action} on {p}"
                else:
                    it["tries"] += 1
                    ok, msg = self.trader.place(
                        p, action, duration_s=hold * self.size, journal_id=jid, cooldown_s=0.0,
                        meta={"rule": r["id"], "source": "rule_runner", "signal_bar_ts": sig_ts, "retry": it["tries"]},
                    )
                    if not ok and REFUSAL_RETRY_CODE in msg and attempt < REFUSAL_RETRY_ROUNDS:
                        it["msg"] = msg
                        again.append(it)
                        continue
                    skip = "" if ok else "payout" if msg.startswith("payout") else "refused"
                if ok:
                    self.open_until.append(time.time() + hold * self.size)
                    self.stack.append((sig_ts + hold * self.size, p, sgn))
                    self.stats["placed"] += 1
                    self.stats["retry_placed"] += 1
                elif skip == "stack":
                    self.stats["skip_stack"] += 1
                else:
                    self.stats["failed"] += 1
                    if skip == "payout":
                        self.stats["skip_payout"] += 1
                jlog(self.market, "signal", jid=jid, rule=r["id"], pair=p, action=action, sig_ts=sig_ts,
                     hold_m=hold * self.size // 60, placed=bool(ok and not self.dry), paper=self.dry,
                     delay_s=round(time.time() - T, 1), payout=it["pay"], skip=skip, msg=msg, retries=it["tries"])
                self.log(f"{hhmm(sig_ts)} bar · {action:<4} {p:<8} {hold * self.size // 60:>2}m · {r['id']} → {msg}"
                         + (f" (try {it['tries'] + 1})" if it["tries"] else ""))
            retry = again

    async def run(self) -> None:
        await self.start()
        self.t_end = time.time() + self.args.hours * 3600 if self.args.hours else float("inf")
        beat = time.time()
        while not self.stop:
            now = time.time()
            T = (int(now) // self.size + 1) * self.size
            await asyncio.sleep(T + 0.3 - now)
            if self.stop:
                break
            try:
                await self.cycle(T)
            except Exception as exc:  # noqa: BLE001 — one bad minute must not end the run
                self.log(f"  cycle error: {type(exc).__name__}: {exc}")
                jlog(self.market, "error", message=f"{type(exc).__name__}: {exc}")
            if self.trader is not None and self.trader._stop.is_set():
                self.log("Trader stopped (token rejected?) — ending run.")
                break
            await self.note_token()
            done = self.floor_alarm or time.time() > min(self.exp - DRAIN_S, self.t_end)
            if done and not self.pending and not [t for t in self.open_until if t > time.time()]:
                self.log("Run window over and every ticket settled — ending run.")
                break
            if time.time() > self.exp - 90:
                break
            if time.time() - beat > 900:
                beat = time.time()
                s = self.stats
                self.log(
                    f"  … {s['signals']} signals · {s['placed']} placed ({s['retry_placed']} on a second try) · "
                    f"{s['failed']} failed · "
                    f"{s['skip_payout']} under the payout floor · {s['skip_crash']} crash-guard · "
                    f"{s['skip_agree']} short of agreement · {s['skip_stack']} over the stack limit · "
                    f"{s['win']}W {s['loss']}L · net ${s['net']:+.2f} · "
                    f"minutes skipped {s['minutes_skipped']}/{s['minutes']} · "
                    f"data reconnects {s['reconnects']} · bars revised after use {s['bar_revised']}/{s['bars']}"
                )
        await asyncio.sleep(2)
        if self.trader is not None:
            self.trader.stop()
        jlog(self.market, "stop", **self.stats)
        self.log(f"Stopped · {self.stats}")


# ── report ───────────────────────────────────────────────────────────────
def report(market: str, size: int) -> None:
    path = journal_path(market)
    if not path.is_file():
        raise SystemExit(f"No journal yet ({path.name}).")
    reg = json.loads(fwd.rules_path(market, size).read_text(encoding="utf-8"))
    be = 100 * lab.breakeven(reg["payout_pct"])
    sig, res, mod, net, paid = {}, {}, {}, {}, {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "signal":
            sig[row["jid"]] = row
        elif row.get("event") == "result":
            res[row["jid"]] = row["result"]
            try:
                net[row["jid"]] = float(row.get("balance_change"))
                if row["result"] == "win":  # what a win paid per $1 staked
                    paid[row["jid"]] = net[row["jid"]] / float(row.get("amount") or 1.0)
            except (TypeError, ValueError):
                pass
        elif row.get("event") == "model":
            mod[row["jid"]] = row["model"]
    z90 = NormalDist().inv_cdf(0.95)

    def line(label: str, jids: list[str]) -> str:
        placed = [j for j in jids if sig[j]["placed"]]
        w = sum(res.get(j) == "win" for j in placed)
        l = sum(res.get(j) == "loss" for j in placed)
        mw = sum(mod.get(j) == "win" for j in jids)
        ml = sum(mod.get(j) == "loss" for j in jids)
        both = [j for j in placed if j in res and mod.get(j) in ("win", "loss")]
        agree = sum(res[j] == mod[j] for j in both)
        n = w + l
        lo = 100 * lab.wilson_lower(w, n, z90) if n else float("nan")
        pct = lambda x, width: f"{x:>{width}.1f}%" if x == x else f"{'—':>{width + 1}}"
        return (
            f"  {label:<44}{len(jids):>6}{len(placed):>7}{f'{w}-{l}':>9}"
            f"{pct(100 * w / n if n else float('nan'), 7)}{pct(lo, 7)}"
            f"{sum(net.get(j, 0.0) for j in placed):>+8.2f}"
            f"{pct(100 * mw / (mw + ml) if mw + ml else float('nan'), 8)}/{mw + ml:<5}"
            f"{(f'{agree}/{len(both)}' if both else '—'):>8}"
        )

    print(f"\nRule runner · {market.upper()} · breakeven {be:.2f}% at {reg['payout_pct']}% payout · {path.name}")
    print(f"  {'rule | filter | expiry | assets':<44}{'signals':>6}{'placed':>7}{'DEMO W-L':>9}{'DEMO':>8}{'low90':>8}{'net $':>8}{'bar model':>15}{'agree':>8}")
    for r in reg["rules"]:
        print(line(r["id"], [j for j, s in sig.items() if s["rule"] == r["id"]]))
    listed = {r["id"] for r in reg["rules"]}
    for rid in dict.fromkeys(s["rule"] for s in sig.values()):
        if rid not in listed:  # a rule since taken off the list keeps its history here
            print(line(f"{rid} (retired)", [j for j, s in sig.items() if s["rule"] == rid]))
    print(line("ALL RULES", list(sig)))
    lost = sum(1 for j, s in sig.items() if s["placed"] and j not in res)
    if lost:
        print(f"  {lost} placed ticket(s) have no recorded result (still open, or the run was stopped first).")
    if paid:
        floor = odt.MIN_PAYOUT_PCT
        low = sum(1 for v in paid.values() if 100 * v < floor - 0.5)
        print(
            f"  Wins paid ${sum(paid.values()) / len(paid):.2f} per $1 on average"
            + (f" — {low} of {len(paid)} wins were filled under {floor:.0f}% payout." if low else ".")
        )
    under = [j for j, s in sig.items() if s.get("skip") in ("payout", "unknown")]
    if under:
        mw, ml = (sum(mod.get(j) == x for j in under) for x in ("win", "loss"))
        print(
            f"  {len(under)} signal(s) not traded because the payout was under the floor (or could not be "
            f"confirmed) · the bar model scores those {mw}-{ml}."
        )
    for key, text in (("agree", "too few rules agreed"), ("stack", "enough tickets were already open on that asset and direction")):
        n_skip = sum(1 for s in sig.values() if s.get("skip") == key)
        if n_skip:
            print(f"  {n_skip} signal(s) not traded because {text}.")
    print("  low90 = lower end of the 90% range for the DEMO win rate; 'agree' = DEMO result equals the lab's bar model.")
    print("  net $ = recorded results only; the Olymp app is the full record.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the locked lab rules on DEMO")
    ap.add_argument("--market", default="crypto")
    ap.add_argument("--size", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true", help="signals and bar-model outcomes only, no orders")
    ap.add_argument("--selfcheck", action="store_true", help="live window vs long history, then exit")
    ap.add_argument("--report", action="store_true", help="DEMO results per rule, then exit")
    ap.add_argument("--account", choices=("demo", "real"), default="demo",
                    help="demo, or the funded USD account (stake capped at 1)")
    ap.add_argument("--cash-floor", type=float, default=20.0,
                    help="USD mode: stop opening tickets once real cash is under this")
    ap.add_argument("--stake", type=float, default=1.0, help="stake per ticket (max 5 on DEMO, max 1 on USD)")
    ap.add_argument("--max-trades", type=int, default=1000)
    ap.add_argument("--max-open", type=int, default=MAX_OPEN, help="most DEMO tickets open at once (platform limit 10)")
    ap.add_argument("--min-agree", type=int, default=None,
                    help="rules that must fire together on an asset and direction (default: the rule file's book, else 1)")
    ap.add_argument("--max-stack", type=int, default=None,
                    help="most tickets open on one asset in one direction (default: the rule file's book; 0 = no limit)")
    ap.add_argument("--min-payout", type=float, default=odt.MIN_PAYOUT_PCT,
                    help=f"no ticket on an asset paying less than this %% (default {odt.MIN_PAYOUT_PCT:.0f}, lowest allowed {PAYOUT_FLOOR_LIMIT:.0f})")
    ap.add_argument("--hours", type=float, default=0.0, help="stop opening tickets after this long (0 = until token expiry)")
    ap.add_argument("--verbose", action="store_true", help="one line per minute, with timings")
    args = ap.parse_args()
    if args.min_payout < PAYOUT_FLOOR_LIMIT:
        raise SystemExit(f"--min-payout {args.min_payout:g} refused: the floor may not go under {PAYOUT_FLOOR_LIMIT:.0f}%.")
    if args.account == "real" and args.stake > 1:
        raise SystemExit("--stake on the USD account is capped at 1 while real cash is about $27.")
    if (args.min_agree is not None and args.min_agree < 1) or (args.max_stack is not None and args.max_stack < 0):
        raise SystemExit("--min-agree must be 1 or more and --max-stack 0 or more.")
    if args.account == "real" and args.cash_floor <= 0:
        raise SystemExit("--cash-floor must stay above 0 on the USD account.")
    if args.selfcheck:
        selfcheck(args.market, args.size)
        return
    if args.report:
        report(args.market, args.size)
        return
    runner = Runner(args)

    def _halt(*_a) -> None:
        runner.stop = True

    signal.signal(signal.SIGTERM, _halt)
    try:
        asyncio.run(runner.run())
    except KeyboardInterrupt:
        if runner.trader is not None:
            runner.trader.stop()
        jlog(args.market, "stop", **runner.stats)
        print(f"\nStopped · {runner.stats}")


if __name__ == "__main__":
    main()
