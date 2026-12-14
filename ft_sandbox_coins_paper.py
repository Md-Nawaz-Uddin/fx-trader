# AI-Generated Code - 2026-12-10 - Claude Fable 5.2
"""
Paper run of the Bitcoin list, without a second runner on the account.

A second runner would write into the live journal and the live bar store and
open more connections on the same login. This does the same job from the
outside: it takes bars from a sandbox folder, computes the signals with the
live runner's own signal code (ft_rule_runner.rule_signals), runs the book
with the live limits, and drops any ticket whose coin was paying under 80% in
that minute according to the payout logger.

Days counted: from 3 Dec 2026 on. The Bitcoin list was picked on days up to
early Jan 2026 and tested on days up to 2 Dec 2026, so none of these days was
used for it. The live ETH list is run the same way beside it and compared
with the real ETH tickets in the journal, to show how close paper is to the
account.

Nothing is placed. No live file is written. To add a new day:

  nice -n 15 .venv/bin/python -u ft_sandbox_fx_history.py --market crypto --from 2026-11-27 Bitcoin ETHUSD LTCUSD
  nice -n 15 .venv/bin/python -u ft_sandbox_coins_paper.py
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import pickle
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

import ft_rule_runner as rr
import ft_sandbox_book as sbk
import ft_sandbox_rescan as rs
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
BARS = ROOT / ".ot_lab_data" / "60s_crypto_paper"
CANDIDATE = ROOT / "ft_sandbox_rules_crypto_eth_btc.json"
PAYOUTS = ROOT / ".ot_lab_data" / "60s_index" / "payout_minute.jsonl"
JOURNAL = ROOT / "ft_rule_runner_crypto.jsonl"
OUT = ROOT / "ft_sandbox_coins_paper.json"
PAIRS = ("Bitcoin", "ETHUSD", "LTCUSD")
LIMITS = {"min_agree": 3, "max_stack": 2}
PAPER_FROM = int(datetime(2026, 12, 3, tzinfo=timezone.utc).timestamp())
LIVE_LIST_FROM = "2026-12-05 16:43:49"  # the current ETH list went live on the USD account
BTC_LIVE_FROM = "2026-12-09 22:48:30"  # the Bitcoin rules joined the live file
IST = timezone(timedelta(hours=5, minutes=30))
say = rs.say


def ist_day(ts: int) -> str:
    return datetime.fromtimestamp(int(ts), IST).strftime("%d %b")


def main() -> None:
    warnings.filterwarnings("ignore")
    cand_ids = [r["id"] for r in json.loads(CANDIDATE.read_text(encoding="utf-8"))["rules"]]
    live_ids = rs.ids_of(rs.LIVE_RULES)
    btc_ids = [x for x in cand_ids if x.endswith("|Bitcoin")]
    bars = {}
    for p in PAIRS:
        z = np.load(BARS / f"{p}.npz")
        bars[p] = {int(t): (float(o), float(h), float(l), float(c))
                   for t, o, h, l, c in zip(z["ts"], z["o"], z["h"], z["l"], z["c"])}
    raw = rr.window(bars, 13)
    with lab.frozen_path("crypto", 60).open("rb") as fh:
        frozen = pickle.load(fh)
    ts, sig_s, ready = rr.rule_signals(raw, [{"id": x} for x in cand_ids], frozen, 60)
    g = lab.grid_from_raw(raw, 60)
    if not np.array_equal(g["ts"], ts) or list(g["pairs"]) != list(PAIRS):
        raise SystemExit("grid mismatch")
    G = {**g, "_lab": {}}
    sig: dict[int, dict[str, np.ndarray]] = {j: {} for j in range(3)}
    for (rid, pair), s in sig_s.items():
        sig[PAIRS.index(pair)][rid] = np.where(ready[pair], s, 0).astype(np.int8)
    # The live file holds both coins since 9 Dec, so the ETH book is the live file's ETH rules only.
    eth_ids = [x for x in live_ids if x.endswith("|ETHUSD")]
    lists = {"Bitcoin (new list)": btc_ids, "ETH (live list)": eth_ids, "ETH + Bitcoin": cand_ids}
    ev = rs.events_for(G, sig, lists)
    books = {k: rs.book(ev[k], LIMITS) for k in lists}
    last_ts = int(ts[-1])
    say(f"bars to {sbk.stamp(last_ts)} UTC · paper days from {sbk.stamp(PAPER_FROM)} UTC")

    # Payout in the minute the order would have gone out.
    pay: dict[int, tuple[dict, set]] = {}
    with PAYOUTS.open() as fh:
        for line in fh:
            r = json.loads(line)
            pay[int(r["minute"])] = (r.get("payout") or {}, set(r.get("locked") or []))
    pay_from = min(pay)

    def paper(t, ids):
        """Tickets of the paper days, with the payout floor applied where the logger has that minute."""
        t = t[(t.ts >= PAPER_FROM) & (t.pnl != 0)].copy()
        coin = [PAIRS[j] for j in t.coin]
        ok, known = [], []
        for c, s in zip(coin, t.ts):
            row = pay.get(int(s) + 60)
            known.append(row is not None)
            ok.append(True if row is None else (c not in row[1] and float(row[0].get(c, 0)) >= 80.0))
        t["coin_name"], t["pay_ok"], t["pay_known"] = coin, ok, known
        t["rule_id"] = [ids[k] for k in t.rule]
        return t

    res: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                 "bars_to_utc": sbk.stamp(last_ts), "paper_from_utc": sbk.stamp(PAPER_FROM),
                 "payout_log_from_utc": sbk.stamp(pay_from), "books": {}}
    days: dict[str, dict] = defaultdict(dict)
    for name, ids in lists.items():
        t = paper(books[name], ids)
        kept = t[t.pay_ok]
        n, w = len(kept), int((kept.pnl > 0).sum())
        rec = {"tickets": n, "wins": w, "losses": n - w, "wr": round(100 * w / n, 1) if n else None,
               "dollars": round(float(kept.pnl.sum()), 2), "dropped_for_payout": int((~t.pay_ok).sum()),
               "minutes_without_payout_log": int((~t.pay_known).sum())}
        res["books"][name] = rec
        say(f"{name}: {n} tickets · {w}W-{n - w}L · {rec['wr']}% · ${rec['dollars']:+.2f} · "
            f"{rec['dropped_for_payout']} more dropped because the payout was under 80%")
        for d, x in kept.groupby([ist_day(s + 60) for s in kept.ts], sort=False):
            days[d][name] = (len(x), int((x.pnl > 0).sum()), round(float(x.pnl.sum()), 2))
        if name == "ETH (live list)":
            eth_paper = kept
        if name == "Bitcoin (new list)":
            btc_paper = kept

    # The account's own tickets, per coin, from the moment that coin's rules were live.
    rows = [json.loads(x) for x in JOURNAL.read_text(encoding="utf-8").splitlines() if x.strip()]
    res_by = {r["jid"]: r for r in rows if r.get("event") == "result"}
    res["paper_vs_account"] = {}
    for coin, label, since_utc, pp in (("ETHUSD", "ETH", LIVE_LIST_FROM, eth_paper), ("Bitcoin", "Bitcoin", BTC_LIVE_FROM, btc_paper)):
        real = [r for r in rows if r.get("event") == "signal" and r.get("placed") and not r.get("paper") and r.get("pair") == coin
                and r["ts_utc"] >= since_utc and int(r["sig_ts"]) <= last_ts - 20 * 60]
        real_keys = {(r["rule"], int(r["sig_ts"])) for r in real}
        since = int(datetime.strptime(since_utc, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
        ep = pp[pp.ts >= since]
        paper_keys = {(rid, int(s)) for rid, s in zip(ep.rule_id, ep.ts)}
        both = real_keys & paper_keys
        real_w = sum(res_by.get(r["jid"], {}).get("result") == "win" for r in real)
        real_l = sum(res_by.get(r["jid"], {}).get("result") == "loss" for r in real)
        pw = int((ep.pnl > 0).sum())
        say(f"\n{label}, paper against the account since its rules went live ({since_utc} UTC):")
        say(f"   account {len(real)} tickets, {real_w}W-{real_l}L · paper {len(ep)} tickets, {pw}W-{len(ep) - pw}L (${float(ep.pnl.sum()):+.2f}) · "
            f"{len(both)} are the same rule on the same minute")
        why = Counter()
        sig_rows = {(r["rule"], int(r["sig_ts"])): r for r in rows if r.get("event") == "signal" and r["ts_utc"] >= since_utc}
        missed = {"down": [0, 0], "refused": [0, 0]}
        pnl_of = {(rid, int(s)): float(v) for rid, s, v in zip(ep.rule_id, ep.ts, ep.pnl)}
        for k in paper_keys - real_keys:
            r = sig_rows.get(k)
            reason = "runner off or reconnecting" if r is None else f"journal: {r.get('skip') or 'placed'}"
            why[reason] += 1
            bucket = "down" if r is None else "refused" if r.get("skip") == "refused" else None
            if bucket:
                missed[bucket][0] += 1
                missed[bucket][1] += pnl_of[k]
        say("   paper tickets the account did not place: " + (", ".join(f"{v} × {k}" for k, v in why.most_common()) or "none"))
        say(f"   what those were worth on the bars: downtime {missed['down'][0]} tickets ${missed['down'][1]:+.2f} · "
            f"refused by the platform {missed['refused'][0]} tickets ${missed['refused'][1]:+.2f}")
        res["paper_vs_account"][label] = {"account": [len(real), real_w, real_l], "paper": [len(ep), pw, len(ep) - pw],
                                          "same_rule_same_minute": len(both), "paper_only_reasons": dict(why), "missed": missed}
        for r in real:
            d = ist_day(int(r["sig_ts"]) + 60)
            a = days[d].setdefault(f"{label} (account)", [0, 0, 0.0])
            a[0] += 1
            rr_ = res_by.get(r["jid"])
            if rr_:
                a[1] += rr_["result"] == "win"
                a[2] = round(a[2] + float(rr_.get("balance_change") or 0), 2)

    say("\nby day (IST): tickets, wins, dollars")
    order = sorted(days, key=lambda d: datetime.strptime(d + " 2026", "%d %b %Y"))
    for d in order:
        cells = []
        for name in ("Bitcoin (new list)", "Bitcoin (account)", "ETH (live list)", "ETH (account)"):
            v = days[d].get(name)
            short = name.replace(" (new list)", " paper").replace(" (live list)", " paper").replace(" (account)", " account")
            cells.append(f"{short}: " + (f"{v[0]:>3} tickets {v[1]:>2}W ${v[2]:+.2f}" if v else "  —"))
        say(f"   {d}  " + "   ".join(cells))
    res["by_day_ist"] = {d: {k: list(v) for k, v in days[d].items()} for d in order}
    OUT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    say(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
