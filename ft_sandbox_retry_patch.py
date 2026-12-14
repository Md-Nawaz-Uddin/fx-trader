# AI-Generated Code - 2026-12-13 - Claude Fable 5.2
"""
Retry for orders the platform refuses with "Low market liquidity. Please try
again later." (code off_quotes). Built and tested here; the live runner file
is only read until `apply` is run on purpose.

Why: in the first live week 91 of 229 crypto orders were refused this way, 58
of them on one weekend. A refusal is explicit: nothing was placed. An order
sent about 3 seconds after a refused one went through 4 times in 10, and the
tickets placed right after a refusal won 19 of 28, no worse than the rest.

The change, as exact text edits to ft_rule_runner.py (EDITS below):
  - an order refused with off_quotes locks its rule as before, then waits
    until the minute's other orders have gone out;
  - it is tried again up to 2 times, 2 seconds apart, only while the signal is
    still inside the runner's 30-second lateness limit and the book limits
    (open tickets, 2 per asset and direction) still allow it;
  - any other refusal, a timeout, or "no place confirmation" is never retried;
  - one journal row per signal, as now, with the number of extra tries.

  build   write the patched copy ft_sandbox_rule_runner_retry.py (sandbox file)
  test    replay stored bars through the live runner code and the patched copy
          with a stand-in trader: no network, no token, no order, no journal
  apply   put the same edits into ft_rule_runner.py. Refuses while a runner is
          up. Keeps the old file. Does not start anything.

  nice -n 15 .venv/bin/python -u ft_sandbox_retry_patch.py test
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import asyncio
import hashlib
import importlib.util
import json
import pickle
import py_compile
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "ft_rule_runner.py"
COPY = ROOT / "ft_sandbox_rule_runner_retry.py"
BARS = ROOT / ".ot_lab_data" / "60s_crypto_paper"  # sandbox bars, refreshed by ft_sandbox_fx_history.py --market crypto
OUT = ROOT / "ft_sandbox_retry_test.json"
OFF_QUOTES = "[{'mess': 'Low market liquidity. Please try again later.', 'code': 'off_quotes'}]"
PAIR_GONE = "[{'mess': 'The currency pair will be unavailable when the trade closes', 'code': 'pair_unavailable'}]"

EDITS = [
    # 1. what is retried, how often, how far apart
    (
        "MAX_OPEN = 10  # the platform refuses an 11th open ticket (max_deals_limit_reached)\n",
        "MAX_OPEN = 10  # the platform refuses an 11th open ticket (max_deals_limit_reached)\n"
        "# \"Low market liquidity. Please try again later.\" (code off_quotes) is an outright refusal: nothing was\n"
        "# placed. Such an order is tried again once the minute's other orders have gone out, while its signal is\n"
        "# still inside MAX_LATE_S. First live week: 91 of 229 orders were refused this way, and an order sent\n"
        "# about 3s after a refused one went through 4 times in 10 (ft_sandbox_retry_patch.py).\n"
        "REFUSAL_RETRY_CODE = \"off_quotes\"\n"
        "REFUSAL_RETRY_ROUNDS = 2\n"
        "REFUSAL_RETRY_PAUSE_S = 2.0\n",
    ),
    # 2. the docstring says so
    (
        "Journal: ft_rule_runner_<market>.jsonl. Never prints the token.\n",
        "Refused orders: an order the platform turns down with \"Low market liquidity\"\n"
        "(off_quotes) was not placed. It is tried again, up to twice, after the minute's\n"
        "other orders, while the signal is under 30s old and the book limits allow it.\n"
        "No other failure is retried.\n\n"
        "Journal: ft_rule_runner_<market>.jsonl. Never prints the token.\n",
    ),
    # 3. a counter for tickets that needed a second try
    (
        "                      \"minutes\": 0, \"minutes_skipped\": 0, \"reconnects\": 0}\n",
        "                      \"minutes\": 0, \"minutes_skipped\": 0, \"reconnects\": 0, \"retry_placed\": 0}\n",
    ),
    # 4. the pause between tries, as a method
    (
        "    def log(self, msg: str) -> None:\n"
        "        print(f\"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}\", flush=True)\n",
        "    def log(self, msg: str) -> None:\n"
        "        print(f\"{datetime.now(timezone.utc).strftime('%H:%M:%S')} {msg}\", flush=True)\n"
        "\n"
        "    async def pause(self, seconds: float) -> None:\n"
        "        await asyncio.sleep(seconds)\n",
    ),
    # 5. the list of orders to try again
    (
        "        self.stack = [t for t in self.stack if t[0] > sig_ts]\n"
        "        for k, r, p, hold, sgn in todo:\n",
        "        self.stack = [t for t in self.stack if t[0] > sig_ts]\n"
        "        retry: list[dict] = []  # orders refused for low liquidity, tried again after the others\n"
        "        for k, r, p, hold, sgn in todo:\n",
    ),
    # 6. a low-liquidity refusal is set aside instead of being final
    (
        "                    meta={\"rule\": r[\"id\"], \"source\": \"rule_runner\", \"signal_bar_ts\": sig_ts},\n"
        "                )\n"
        "                self.stats[\"placed\" if ok else \"failed\"] += 1\n",
        "                    meta={\"rule\": r[\"id\"], \"source\": \"rule_runner\", \"signal_bar_ts\": sig_ts},\n"
        "                )\n"
        "                if not ok and REFUSAL_RETRY_CODE in msg:\n"
        "                    # Nothing was placed. The rule is locked as for any refused order; the order itself\n"
        "                    # gets another try below, and its journal row is written when that is settled.\n"
        "                    self.next_ok[(r[\"id\"], p)] = sig_ts + hold * self.size\n"
        "                    self.pending.append({\"jid\": jid, \"pair\": p, \"sig_ts\": sig_ts, \"hold\": hold, \"sgn\": sgn})\n"
        "                    retry.append({\"r\": r, \"p\": p, \"hold\": hold, \"sgn\": sgn, \"action\": action, \"jid\": jid,\n"
        "                                  \"pay\": pay, \"msg\": msg, \"tries\": 0})\n"
        "                    self.log(f\"{hhmm(sig_ts)} bar · {action:<4} {p:<8} {hold * self.size // 60:>2}m · {r['id']} → \"\n"
        "                             f\"refused (low liquidity) — will try again\")\n"
        "                    continue\n"
        "                self.stats[\"placed\" if ok else \"failed\"] += 1\n",
    ),
    # 7. the tries themselves, after the minute's other orders
    (
        "            self.log(f\"{hhmm(sig_ts)} bar · {action:<4} {p:<8} {hold * self.size // 60:>2}m · {r['id']} → {msg}\")\n"
        "\n"
        "    async def run(self) -> None:\n",
        "            self.log(f\"{hhmm(sig_ts)} bar · {action:<4} {p:<8} {hold * self.size // 60:>2}m · {r['id']} → {msg}\")\n"
        "        for attempt in range(1, REFUSAL_RETRY_ROUNDS + 1):\n"
        "            if not retry:\n"
        "                break\n"
        "            await self.pause(REFUSAL_RETRY_PAUSE_S)\n"
        "            again: list[dict] = []\n"
        "            for it in retry:\n"
        "                r, p, hold, sgn, action, jid = it[\"r\"], it[\"p\"], it[\"hold\"], it[\"sgn\"], it[\"action\"], it[\"jid\"]\n"
        "                ok, skip, msg = False, \"refused\", it[\"msg\"]\n"
        "                late = time.time() - T\n"
        "                if late > MAX_LATE_S:\n"
        "                    msg += f\" · not tried again: {late:.0f}s late\"\n"
        "                elif len(self.open_until) >= self.args.max_open:\n"
        "                    skip, msg = \"open_limit\", f\"refused, and by now {len(self.open_until)} tickets open\"\n"
        "                elif self.max_stack and stack_open(self.stack, p, sgn) >= self.max_stack:\n"
        "                    skip, msg = \"stack\", f\"refused, and by now {stack_open(self.stack, p, sgn)} open {action} on {p}\"\n"
        "                else:\n"
        "                    it[\"tries\"] += 1\n"
        "                    ok, msg = self.trader.place(\n"
        "                        p, action, duration_s=hold * self.size, journal_id=jid, cooldown_s=0.0,\n"
        "                        meta={\"rule\": r[\"id\"], \"source\": \"rule_runner\", \"signal_bar_ts\": sig_ts, \"retry\": it[\"tries\"]},\n"
        "                    )\n"
        "                    if not ok and REFUSAL_RETRY_CODE in msg and attempt < REFUSAL_RETRY_ROUNDS:\n"
        "                        it[\"msg\"] = msg\n"
        "                        again.append(it)\n"
        "                        continue\n"
        "                    skip = \"\" if ok else \"payout\" if msg.startswith(\"payout\") else \"refused\"\n"
        "                if ok:\n"
        "                    self.open_until.append(time.time() + hold * self.size)\n"
        "                    self.stack.append((sig_ts + hold * self.size, p, sgn))\n"
        "                    self.stats[\"placed\"] += 1\n"
        "                    self.stats[\"retry_placed\"] += 1\n"
        "                elif skip == \"stack\":\n"
        "                    self.stats[\"skip_stack\"] += 1\n"
        "                else:\n"
        "                    self.stats[\"failed\"] += 1\n"
        "                    if skip == \"payout\":\n"
        "                        self.stats[\"skip_payout\"] += 1\n"
        "                jlog(self.market, \"signal\", jid=jid, rule=r[\"id\"], pair=p, action=action, sig_ts=sig_ts,\n"
        "                     hold_m=hold * self.size // 60, placed=bool(ok and not self.dry), paper=self.dry,\n"
        "                     delay_s=round(time.time() - T, 1), payout=it[\"pay\"], skip=skip, msg=msg, retries=it[\"tries\"])\n"
        "                self.log(f\"{hhmm(sig_ts)} bar · {action:<4} {p:<8} {hold * self.size // 60:>2}m · {r['id']} → {msg}\"\n"
        "                         + (f\" (try {it['tries'] + 1})\" if it[\"tries\"] else \"\"))\n"
        "            retry = again\n"
        "\n"
        "    async def run(self) -> None:\n",
    ),
    # 8. the quarter-hour line shows it
    (
        "                    f\"  … {s['signals']} signals · {s['placed']} placed · {s['failed']} failed · \"\n",
        "                    f\"  … {s['signals']} signals · {s['placed']} placed ({s['retry_placed']} on a second try) · \"\n"
        "                    f\"{s['failed']} failed · \"\n",
    ),
]


def say(msg: str = "") -> None:
    print(msg, flush=True)


def patched_source(src: str) -> str:
    for old, new in EDITS:
        if src.count(old) != 1:
            raise SystemExit(f"anchor found {src.count(old)} times, expected once:\n{old[:120]}")
        src = src.replace(old, new)
    return src


def build() -> None:
    COPY.write_text(patched_source(LIVE.read_text(encoding="utf-8")), encoding="utf-8")
    py_compile.compile(str(COPY), doraise=True)
    say(f"wrote {COPY.name} · {len(EDITS)} edits · compiles")


def load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── replay with a stand-in trader ────────────────────────────────────────
class Clock:
    now = 0.0

    def time(self) -> float:
        return self.now


class Trader:
    """Answers like the platform: each order takes 2.7s; `policy(jid, try_no)` says what comes back."""

    fills_below_floor, real_cash, bonus_cash = 0, None, None

    def __init__(self, clock: Clock, policy) -> None:
        self.clock, self.policy = clock, policy
        self.calls: list[dict] = []
        self.tries: Counter = Counter()
        self.cycle_T = 0

    def payout(self, _p):
        return 80.0

    def confirm_payouts(self):
        return True

    def ticket_block(self, _p, _s):
        return "", ""

    def place(self, pair, action, *, duration_s, journal_id, cooldown_s=None, meta=None):
        sent_at = self.clock.now - self.cycle_T
        self.clock.now += 2.7
        n = self.tries[journal_id]
        self.tries[journal_id] += 1
        back = self.policy(journal_id, n)
        self.calls.append({"jid": journal_id, "try": n, "sent_at": round(sent_at, 1), "back": "placed" if back is True else back,
                           "pair": pair, "action": action})
        return (True, f"placed stand-in #{len(self.calls)} {action} {pair}") if back is True else (False, back)


def coin(jid: str, n: int, p: float) -> bool:
    """A fixed coin flip per order and try, the same for both runners."""
    h = hashlib.sha256(f"{jid}|{n}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64 < p


POLICIES = {
    "never refused": lambda jid, n: True,
    "every first try refused, then accepted": lambda jid, n: True if n >= 1 else OFF_QUOTES,
    "always refused": lambda jid, n: OFF_QUOTES,
    "each try refused 4 times in 10 (the live week's rate)": lambda jid, n: OFF_QUOTES if coin(jid, n, 0.40) else True,
    "refused for another reason (pair unavailable)": lambda jid, n: PAIR_GONE if coin(jid, 0, 0.40) else True,
}


def replay(mod, policy, store, ts_run, cached) -> tuple[list[dict], Trader, dict]:
    import ft_data_backfill as bf
    import ot_ws_feed as F

    rows: list[dict] = []
    clock = Clock()
    real = (mod.time, mod.jlog, mod.rule_signals, mod.window, bf.pick_token, F.token_exp_unix)
    ts_all, sig_all, ready_all = cached

    def signals(raw, _rules, _frozen, _size):
        last = max(int(z["ts"][-1]) for z in raw.values())
        i = int(np.searchsorted(ts_all, last)) + 1
        return ts_all[:i], {k: v[:i] for k, v in sig_all.items()}, {p: v[:i] for p, v in ready_all.items()}

    try:
        mod.time, bf.pick_token, F.token_exp_unix = clock, (lambda: "replay"), (lambda _t: None)
        mod.jlog = lambda _m, event, **f: rows.append({"event": event, **f})
        mod.rule_signals = signals
        # The stand-in above only needs the last bar's time; building the full 3-day window each minute is the slow part.
        mod.window = lambda bars, _days: {p: {"ts": np.array([max(b)], np.int64)} for p, b in bars.items()}
        args = argparse.Namespace(market="crypto", size=60, dry_run=False, account="demo", stake=1.0, cash_floor=20.0,
                                  max_open=mod.MAX_OPEN, min_payout=80.0, verbose=False, hours=0.0, max_trades=100000,
                                  min_agree=None, max_stack=None)
        run = mod.Runner(args)
        run.log = lambda _msg: None
        trader = Trader(clock, policy)
        run.trader, run.t_end = trader, float("inf")
        t0 = int(ts_run[0])
        run.bars = {p: {t: v for t, v in b.items() if t0 - int((mod.WARM_DAYS + 1.5) * 86400) <= t < t0} for p, b in store.items()}

        async def fetch(pair, to_ts):
            return [(to_ts, store[pair][to_ts])] if to_ts in store[pair] else []

        run.fetch = fetch
        if hasattr(run, "pause"):
            async def pause(seconds):
                clock.now += seconds

            run.pause = pause

        async def minutes():
            for t in ts_run:
                T = int(t) + 60
                clock.now = float(T) + 5.0  # five seconds into the next minute, like the live runner
                trader.cycle_T = T
                await run.cycle(T)

        asyncio.run(minutes())
        return rows, trader, dict(run.stats)
    finally:
        mod.time, mod.jlog, mod.rule_signals, mod.window, bf.pick_token, F.token_exp_unix = real


def check(rows: list[dict], trader: Trader, max_stack: int = 2, max_open: int = 10) -> dict:
    """Things that must hold whatever the platform answers."""
    sig = [r for r in rows if r["event"] == "signal"]
    by_jid = Counter(r["jid"] for r in sig)
    placed = [r for r in sig if r["placed"]]
    accepted = [c for c in trader.calls if c["back"] == "placed"]
    problems = []
    if any(v > 1 for v in by_jid.values()):
        problems.append("a signal has more than one journal row")
    if sorted(r["jid"] for r in placed) != sorted(c["jid"] for c in accepted):
        problems.append("journal rows marked placed do not match the orders the trader accepted")
    if len({c["jid"] for c in accepted}) != len(accepted):
        problems.append("one signal was placed twice")
    if any(c["sent_at"] > 30.0 for c in trader.calls):
        problems.append("an order went out more than 30s after its bar closed")
    open_by: dict[tuple, list[int]] = defaultdict(list)
    all_open: list[int] = []
    for r in sorted(placed, key=lambda r: (r["sig_ts"], r["delay_s"])):
        t, until = int(r["sig_ts"]), int(r["sig_ts"]) + 60 * int(r["hold_m"])
        key = (r["pair"], r["action"])
        open_by[key] = [u for u in open_by[key] if u > t]
        all_open = [u for u in all_open if u > t]
        if len(open_by[key]) >= max_stack:
            problems.append(f"more than {max_stack} open on {key} at {t}")
        if len(all_open) >= max_open:
            problems.append(f"more than {max_open} open at {t}")
        open_by[key].append(until)
        all_open.append(until)
    tries = Counter(trader.tries.values())
    return {"signals_with_an_order": len(trader.tries), "orders_sent": len(trader.calls), "placed": len(placed),
            "placed_on_a_later_try": sum(1 for r in placed if r.get("retries")), "tries_per_signal": dict(sorted(tries.items())),
            "latest_send_s": max((c["sent_at"] for c in trader.calls), default=None), "problems": sorted(set(problems))}


def test() -> None:
    warnings.filterwarnings("ignore")
    build()
    import ft_rule_runner as live
    import ft_strategy_lab as lab

    new = load(COPY, "ft_sandbox_rule_runner_retry")
    store = {}
    for p in ("Bitcoin", "ETHUSD", "LTCUSD"):
        z = np.load(BARS / f"{p}.npz")
        store[p] = {int(t): (float(o), float(h), float(l), float(c)) for t, o, h, l, c in zip(z["ts"], z["o"], z["h"], z["l"], z["c"])}
    end = min(max(b) for b in store.values()) - 20 * 60
    start = end - 4 * 86400
    ts_run = np.arange(start, end, 60)
    # Signals once, with the runner's own code; every replay minute then reads its slice of them.
    reg = json.loads((ROOT / "ft_forward_rules_crypto_60s.json").read_text(encoding="utf-8"))
    with lab.frozen_path("crypto", 60).open("rb") as fh:
        frozen = pickle.load(fh)
    cached = live.rule_signals(live.window({p: {t: v for t, v in b.items() if t <= end} for p, b in store.items()}, 9),
                               reg["rules"], frozen, 60)
    f = lambda t: datetime.fromtimestamp(int(t), timezone.utc).strftime("%d %b %H:%M")
    say(f"replaying {f(start)} → {f(end)} UTC · {len(ts_run)} minutes · {len(reg['rules'])} live rules · stand-in trader")
    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), "minutes": int(len(ts_run)), "cases": {}}
    all_ok = True
    for name, policy in POLICIES.items():
        rows_l, tr_l, st_l = replay(live, policy, store, ts_run, cached)
        rows_n, tr_n, st_n = replay(new, policy, store, ts_run, cached)
        cl, cn = check(rows_l, tr_l), check(rows_n, tr_n)
        key = lambda rows: sorted((r["rule"], r["pair"], int(r["sig_ts"])) for r in rows if r["event"] == "signal" and r["placed"])  # noqa: E731
        same = key(rows_l) == key(rows_n)
        verdict = []
        if name in ("never refused", "refused for another reason (pair unavailable)"):
            # Nothing to retry: the patched runner must do exactly what the live one does, row for row.
            strip = lambda rows: [{k: v for k, v in r.items() if k != "delay_s"} for r in rows if r["event"] == "signal"]  # noqa: E731
            identical = strip(rows_l) == strip(rows_n)
            verdict.append("identical to the live runner, row for row" if identical else "DIFFERS from the live runner")
            all_ok &= identical and cn["orders_sent"] == cl["orders_sent"]
        if name == "every first try refused, then accepted":
            # A first pass of refusals costs 2.7s an order, so a minute with many rules firing runs out of its
            # 30 seconds before the second tries. Every ticket not recovered must be one of those, and say so.
            want = key(replay(live, POLICIES["never refused"], store, ts_run, cached)[0])
            gave_up = [r for r in rows_n if r["event"] == "signal" and not r["placed"] and r.get("skip") == "refused"]
            out_of_time = all("not tried again" in str(r["msg"]) for r in gave_up)
            good = cl["placed"] == 0 and cn["placed"] >= 0.8 * len(want) and out_of_time
            verdict.append(f"recovers {cn['placed']} of the {len(want)} tickets of a stretch with no refusals; "
                           f"the {len(gave_up)} orders it gave up on had all run out of the 30 seconds"
                           if good else "does NOT recover the tickets")
            all_ok &= good
        if name == "always refused":
            good = cn["placed"] == 0 and max(cn["tries_per_signal"]) <= 1 + new.REFUSAL_RETRY_ROUNDS
            verdict.append(f"nothing placed, at most {1 + new.REFUSAL_RETRY_ROUNDS} tries per signal" if good else "WRONG")
            all_ok &= good
        if name.startswith("each try refused"):
            verdict.append(f"live runner places {cl['placed']}, patched {cn['placed']} "
                           f"({cn['placed_on_a_later_try']} on a later try, {100 * (cn['placed'] / max(cl['placed'], 1) - 1):+.0f}%)")
            all_ok &= cn["placed"] > cl["placed"]
        all_ok &= not cl["problems"] and not cn["problems"]
        res["cases"][name] = {"live_runner": cl, "patched": cn, "same_tickets": same, "verdict": verdict,
                              "patched_stats": {k: st_n.get(k) for k in ("signals", "placed", "failed", "retry_placed", "skip_stack")}}
        say(f"\n{name}")
        say(f"   live runner  {cl['orders_sent']:>4} orders sent · {cl['placed']:>4} placed · latest send {cl['latest_send_s']}s · problems: {cl['problems'] or 'none'}")
        say(f"   patched      {cn['orders_sent']:>4} orders sent · {cn['placed']:>4} placed · latest send {cn['latest_send_s']}s · "
            f"tries per signal {cn['tries_per_signal']} · problems: {cn['problems'] or 'none'}")
        say("   → " + "; ".join(verdict))
    res["all_checks_passed"] = bool(all_ok)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    say(f"\nALL CHECKS PASSED: {all_ok}")
    say(f"wrote {OUT.name}")


def apply() -> None:
    """The same edits into the live file. Only with the runners stopped; the old file is kept; nothing is started."""
    up = subprocess.run(["pgrep", "-f", "ft_rule_runner.py --market"], capture_output=True, text=True).stdout.strip()
    if up:
        raise SystemExit("a runner is up — stop ft-rule-runner first. The live file is not changed under a running runner.")
    src = LIVE.read_text(encoding="utf-8")
    new = patched_source(src)
    keep = ROOT / f"ft_rule_runner.before_retry_{datetime.now(timezone.utc):%Y%m%d}.py"
    if keep.exists():
        raise SystemExit(f"{keep.name} already exists — not overwriting it")
    keep.write_text(src, encoding="utf-8")
    LIVE.write_text(new, encoding="utf-8")
    py_compile.compile(str(LIVE), doraise=True)
    say(f"{LIVE.name} now retries low-liquidity refusals · old file kept as {keep.name} · nothing was started")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"build": build, "test": test, "apply": apply}.get(cmd, lambda: say(__doc__))()
