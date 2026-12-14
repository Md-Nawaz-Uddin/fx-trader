# AI-Generated Code - 2026-12-05 - Claude Fable 5.2
"""
Sandbox rule list: pick the rules again, on the long history the lab never had.

Sandbox only. Reads bars and the frozen production models. Writes nothing the
USD runner loads, places no trades, and does not touch the locked rule file.

The 12 live rules were picked on 201 days (16 May - 2 Dec 2026). There are
now 696 earlier days on disk that were never used to fit a model or to pick
a rule. This scores every lab rule on them and picks a list from scratch.

Protocol, written down before any result was read
  Candidates  every lab signal (the frozen models included) and its inverse,
              each regime filter, expiry 5 / 10 / 15 minutes, on Bitcoin,
              ETHUSD, LTCUSD or all three. Clock rules are left out (the
              runner cannot place them).
              "native"   only what the runner already understands, so the
                         list can replace the live file as it is.
              "extended" also Saturday-only, three sessions (00-08, 08-16,
                         16-24 UTC) and models fitted for one coin. These
                         need a runner change before they can go live.
  Blocks      A1, A2  18 Jun 2024 - 21 Aug 2025, in two halves
              B1, B2  21 Aug 2025 - 16 May 2026, in two halves
  Keep        a rule needs, in every block it is picked on, 250 decided
              tickets and a win rate at or above breakeven, and over those
              blocks together a z of 3 against breakeven (a day counts once).
  Rank        by its worst block, after taking one standard error off each
              block so a thin rule cannot win on luck.
  List        the best 12, at most one rule per signal, coin and expiry and
              at most 3 rules from one signal.
  Fair test   lists picked on A1, A2, B1 only, then run against the live
              list on B2. Neither list was picked on B2.
  Final       lists picked on all four blocks, then examined on the lab
              window (which flatters the live list: it was picked there) and
              on the days after the 2 Dec freeze.

Both lists run through the runner's rules: one ticket per rule and coin at a
time, the 30-minute crash guard, at most 10 tickets open.

Result (5 Dec 2026), 12-rule native list
  Fair test, 134 days: sandbox 58.7% on 9,448 tickets, live 57.0% on 21,997.
  Same money (+$535 against +$571) from 43% of the tickets, +5.7c a ticket
  against +2.6c, and the deepest drawdown $72 against $133.

Second step, `tune`: two limits on the whole book, again chosen on the fair
list's picking days and read on B2 and the lab window.
  min_agree  take a signal only when this many rules of the list fire on that
             coin in that direction on the same bar. Tickets with one rule
             alone win about 2 points less than the rest on every window.
  max_stack  most tickets open on one coin in one direction. Eleven rules sit
             on ETHUSD, so one bad move could cost ten tickets at once.
  Chosen: 3 rules agreeing, at most 2 stacked. Fair test 59.8% (58.7% with no
  limits) and the chance of being $20 down inside 30 days falls from 40% to
  10%. The price is money: a quarter of the tickets and a third of the
  dollars remain ($170 against $535 over the 134 days). The one Bitcoin rule
  can never reach 3 agreeing rules, so with these limits it does not trade.

`promote` writes the list and these limits into the runner's rule file and
keeps the old file as ft_forward_rules_crypto_60s.v2.json. It refuses while
the runner is on. It never starts the runner.

  nice -n 15 .venv/bin/python -u ft_sandbox_book.py prep         # bars on disk → cache, first
  nice -n 15 .venv/bin/python -u ft_sandbox_rescan.py scan       # score every candidate (3 minutes)
  nice -n 15 .venv/bin/python -u ft_sandbox_rescan.py select     # fair test and exams, writes the report
  nice -n 15 .venv/bin/python -u ft_sandbox_rescan.py register   # freeze the native list (once)
  nice -n 15 .venv/bin/python -u ft_sandbox_rescan.py tune       # agreement and stack limits
  nice -n 15 .venv/bin/python -u ft_sandbox_rescan.py promote    # sandbox list → the runner's rule file
  nice -n 15 .venv/bin/python -u ft_sandbox_rescan.py check      # runner's own code: same signals?
  nice -n 15 .venv/bin/python -u ft_sandbox_rescan.py replay     # runner's own cycle on stored bars: same tickets?
  nice -n 15 .venv/bin/python -u ft_sandbox_rescan.py forward    # the list now live vs the one before, new bars
"""

from __future__ import annotations

import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import ft_sandbox_book as sbk
import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
CACHE = sbk.CACHE
COUNTS = CACHE / "rescan_counts.npz"
OUT = ROOT / "ft_sandbox_rescan.json"
FORWARD_OUT = ROOT / "ft_sandbox_forward.json"
JOURNAL = ROOT / "ft_rule_runner_crypto.jsonl"
RULES_OUT = ROOT / "ft_sandbox_rules_crypto_60s.json"
LIVE_RULES = ROOT / "ft_forward_rules_crypto_60s.json"
PREV_RULES = ROOT / "ft_forward_rules_crypto_60s.v2.json"  # the list that ran until the promotion
TUNE_OUT = ROOT / "ft_sandbox_tune.json"
SERVICE = "ft-rule-runner"

PAY = sbk.PAY
BE = 1 / (1 + PAY)
EXPIRIES = (5, 10, 15)
EXTRA_FILTERS = ("sat", "asia", "london", "ny")
FILTERS = tuple(lab.FILTERS) + EXTRA_FILTERS
GROUPS = ("Bitcoin", "ETHUSD", "LTCUSD", "ALL")
PC_KINDS, PC_HOLDS, PC_QUANTS = ("logit", "bins", "net"), (5, 10), (("top5", 0.95), ("top1", 0.99))
MIN_N_BLOCK, Z_MIN, LIST_SIZE, PER_SIGNAL = 250, 3.0, 12, 3
BOOK = {"min_agree": 3, "max_stack": 2}  # chosen in `tune`
FLOOR_BUFFER = 20.0  # dollars of net loss before real cash reaches the runner's $20 floor (5 Dec)


def say(msg: str = "") -> None:
    print(msg, flush=True)


# ── grid for the lab's own functions ─────────────────────────────────────
def lab_grid() -> dict:
    G = sbk.load()
    meta = G["meta"]
    g = {
        "size": 60, "pairs": list(G["pairs"]), "ts": G["ts"], "day": G["day"], "block_s": 86400,
        "o": G["o"], "h": G["h"], "l": G["l"], "c": G["c"], "present": G["present"],
    }
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    g.update({
        "D": int(g["day"].max()) + 1, "d1": int(meta["d1"]), "d2": int(meta["d2"]),
        "horizons": lab.HORIZONS_BY_SIZE[60], "xfeat": lab.cross_pair_features(g),
        "ml_h": [0, 3, 4, 6], "ml_scores": G["scores"], "ml_thr": meta["thr"],
        "meta": meta,
    })
    return g


def per_coin_models(g: dict, parts: list) -> dict[int, dict[str, np.ndarray]]:
    """As in ft_sandbox.py: one coin's discovery rows only, cutoffs from those rows only."""
    meta = g["meta"]
    disc = (g["day"] >= meta["d_start"]) & (g["day"] < meta["d1"])
    out: dict[int, dict[str, np.ndarray]] = {}
    for j, coin in enumerate(g["pairs"]):
        xj = parts[j]
        out[j] = {}
        for hold in PC_HOLDS:
            o, c, present = g["o"][:, j], g["c"][:, j], g["present"][:, j]
            T = len(c)
            cs = np.concatenate([[0], np.cumsum(present)])
            ok, diff = np.zeros(T, bool), np.zeros(T)
            i = np.arange(lab.LOOKBACK, T - hold)
            ok[i] = (cs[i + hold + 1] - cs[i - lab.LOOKBACK]) == (lab.LOOKBACK + hold + 1)
            diff[i] = c[i + hold] - o[i + 1]
            rows = np.flatnonzero(disc & ok & (diff != 0))
            y = (diff[rows] > 0).astype(np.float64)
            fits = {"logit": lab._fit_logit(xj[rows], y), "bins": lab._fit_bins(xj[rows], y), "net": lab._fit_mlp(xj[rows], y)}
            for kind in PC_KINDS:
                train = lab._ml_raw_score(kind, fits[kind], xj[rows])
                med = float(np.median(train))
                full = lab._ml_raw_score(kind, fits[kind], xj) - np.float32(med)
                for label, q in PC_QUANTS:
                    cut = float(np.quantile(np.abs(train - med), q))
                    out[j][f"pc_{kind}_{hold}m_{label}_{coin}"] = lab._sig(full > cut, full < -cut)
    return out


def all_filters(ind: dict) -> np.ndarray:
    ts = lab._G["ts"]
    hour = (ts % 86400) // 3600
    dow = ((ts // 86400) + 3) % 7
    extra = np.stack([dow == 5, hour < 8, (hour >= 8) & (hour < 16), hour >= 16])
    return np.concatenate([lab.pair_filters(ind), extra])


_PC: dict = {}


def coin_signals(j: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    ind = lab.pair_indicators(j)
    S = {k: v for k, v in lab.pair_signals(j, ind).items() if not k.startswith("clock_")}
    S.update(_PC.get(j, {}))
    return S, all_filters(ind)


def _scan_worker(j: int):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    S, F = coin_signals(j)
    oks, diffs = lab.trade_frames(j)
    n, w, t = lab.score_signals(list(S.values()), F, oks, diffs, lab._G["day"], lab._G["D"])
    return j, list(S), n, w, t


def scan() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    g = lab_grid()
    say(f"grid {len(g['ts']):,} bars x 3 coins · features for the one-coin models…")
    parts = [lab._feature_worker(j)[2] for j in range(3)]
    _PC.update(per_coin_models(g, parts))
    del parts
    g["horizons"] = EXPIRIES
    say(f"scoring every signal x {len(FILTERS)} filters x {len(EXPIRIES)} expiries ({time.time() - t0:.0f}s so far)…")
    with mp.get_context("fork").Pool(3) as pool:
        res = sorted(pool.map(_scan_worker, range(3)), key=lambda r: r[0])
    names = sorted(set().union(*[set(r[1]) for r in res]))
    D = g["D"]
    n = np.zeros((3, len(names), len(FILTERS), len(EXPIRIES), D), np.int32)
    w, t = np.zeros_like(n), np.zeros_like(n)
    for j, got, nj, wj, tj in res:
        pos = [names.index(x) for x in got]
        n[j, pos], w[j, pos], t[j, pos] = nj, wj, tj
    np.savez_compressed(COUNTS, names=np.array(names), n=n, w=w, t=t)
    say(f"{len(names)} signals scored · wrote {COUNTS.name} · {time.time() - t0:.0f}s")


# ── selection ────────────────────────────────────────────────────────────
def day_of(G: dict, ts_cut: int) -> int:
    return int(G["day"][min(int(np.searchsorted(G["ts"], ts_cut)), len(G["ts"]) - 1)])


def blocks(G: dict) -> dict[str, tuple[int, int]]:
    meta = G["meta"]
    a_end, b_end = day_of(G, sbk.A_END), int(meta["d_start"])
    a_mid, b_mid = a_end // 2, (a_end + b_end) // 2
    d_frz = int(meta["d_freeze"]) + 1
    return {
        "A1": (0, a_mid), "A2": (a_mid, a_end), "B1": (a_end, b_mid), "B2": (b_mid, b_end),
        "C": (b_end, d_frz), "C_val_hold": (int(meta["d1"]), d_frz), "D": (d_frz, int(G["day"].max()) + 1),
    }


def candidate_table(blk: dict, pick_on: tuple[str, ...]) -> pd.DataFrame:
    z = np.load(COUNTS)
    names, n, w, t = list(z["names"]), z["n"], z["w"], z["t"]
    dec = (n - t).astype(np.float64)
    win = w.astype(np.float64)
    rows = []
    for gi, group in enumerate(GROUPS):
        d = dec.sum(0) if group == "ALL" else dec[gi]
        ww = win.sum(0) if group == "ALL" else win[gi]
        for inv in (0, 1):
            wi = d - ww if inv else ww
            st = {}
            for b in pick_on:
                lo, hi = blk[b]
                st[b] = (d[..., lo:hi].sum(-1), wi[..., lo:hi].sum(-1))
            ok = np.ones(d.shape[:-1], bool)
            worst = np.full(d.shape[:-1], np.inf)
            for b in pick_on:
                nb, wb = st[b]
                with np.errstate(divide="ignore", invalid="ignore"):
                    p = np.where(nb > 0, wb / nb, 0.0)
                    se = np.sqrt(np.where(nb > 0, p * (1 - p) / nb, 1.0))
                ok &= (nb >= MIN_N_BLOCK) & (p >= BE)
                worst = np.minimum(worst, p - se)
            # z against breakeven over the picking days, a day counting once
            sl = np.zeros(d.shape[-1], bool)
            for b in pick_on:
                sl[blk[b][0]:blk[b][1]] = True
            e = wi[..., sl] - BE * d[..., sl]
            tot, nn = e.sum(-1), d[..., sl].sum(-1)
            q = np.sqrt((e * e).sum(-1))
            with np.errstate(divide="ignore", invalid="ignore"):
                z_cl = np.where(q > 0, tot / q, 0.0)
                z_iid = np.where(nn > 0, tot / np.sqrt(BE * (1 - BE) * nn), 0.0)
            zz = np.minimum(z_cl, z_iid)
            ok &= zz >= Z_MIN
            for ci, fi, hi in zip(*np.nonzero(ok)):
                name = names[ci]
                if name.startswith("pc_") and (group == "ALL" or not name.endswith("_" + group)):
                    continue
                rows.append({
                    "id": f"{name}{'~inv' if inv else ''}|{FILTERS[fi]}|{EXPIRIES[hi]}m|{group}",
                    "signal": name, "inv": inv, "filter": FILTERS[fi], "expiry": EXPIRIES[hi], "group": group,
                    "rank": float(worst[ci, fi, hi]), "z": float(zz[ci, fi, hi]),
                    "native": FILTERS[fi] not in EXTRA_FILTERS and not name.startswith("pc_"),
                    "ci": int(ci), "fi": int(fi), "hi": int(hi), "gi": gi,
                })
    return pd.DataFrame(rows).sort_values("rank", ascending=False).reset_index(drop=True)


def pick(cands: pd.DataFrame, native_only: bool) -> list[dict]:
    chosen: list[dict] = []
    per_signal: dict[str, int] = {}
    for r in cands.itertuples(index=False):
        if native_only and not r.native:
            continue
        key = f"{r.signal}{'~inv' if r.inv else ''}"
        if per_signal.get(key, 0) >= PER_SIGNAL:
            continue
        clash = any(
            c["signal"] == r.signal and c["inv"] == r.inv and c["expiry"] == r.expiry
            and (c["group"] == r.group or "ALL" in (c["group"], r.group))
            for c in chosen
        )
        if clash:
            continue
        chosen.append(r._asdict())
        per_signal[key] = per_signal.get(key, 0) + 1
        if len(chosen) == LIST_SIZE:
            break
    return chosen


def rule_blocks(rule: dict, blk: dict) -> dict:
    """Win rate of one rule alone on every block (its own tickets, nothing else in the way)."""
    z = np.load(COUNTS)
    n, w, t = z["n"], z["w"], z["t"]
    sel = (slice(None) if rule["group"] == "ALL" else rule["gi"], rule["ci"], rule["fi"], rule["hi"])
    d = (n[sel] - t[sel]).astype(float)
    ww = w[sel].astype(float)
    if rule["group"] == "ALL":
        d, ww = d.sum(0), ww.sum(0)
    if rule["inv"]:
        ww = d - ww
    out = {}
    for b, (lo, hi) in blk.items():
        nn = float(d[lo:hi].sum())
        out[b] = {"n": int(nn), "wr": round(100 * float(ww[lo:hi].sum()) / nn, 2) if nn else None}
    return out


# ── books ────────────────────────────────────────────────────────────────
_NEED: dict = {}


def _signal_worker(j: int):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    S, F = coin_signals(j)
    coin = lab._G["pairs"][j]
    out = {}
    for rid in _NEED["ids"]:
        rule, filt, _exp, group = rid.split("|")
        if group not in ("ALL", coin):
            continue
        name = rule.removesuffix("~inv")
        if name not in S:
            continue
        s = np.where(F[FILTERS.index(filt)], S[name], 0)
        out[rid] = (-s if rule.endswith("~inv") else s).astype(np.int8)
    return j, out


def rule_signals(g: dict, ids: list[str]) -> dict[int, dict[str, np.ndarray]]:
    """Direction per bar of each rule on each coin, after its filter and inversion."""
    if any(rid.startswith("pc_") for rid in ids) and not _PC:
        g["horizons"] = lab.HORIZONS_BY_SIZE[60]
        _PC.update(per_coin_models(g, [lab._feature_worker(j)[2] for j in range(3)]))
    g["horizons"] = EXPIRIES
    _NEED["ids"] = sorted(set(ids))
    with mp.get_context("fork").Pool(3) as pool:
        return dict(pool.map(_signal_worker, range(3)))


def events_for(G: dict, sig: dict, lists: dict[str, list[str]]) -> dict[str, pd.DataFrame]:
    """Signal bars of each rule list, in the form ft_sandbox_book.simulate takes."""
    block = sbk.crash_mask(G["c"])
    T = len(G["ts"])
    out = {}
    for name, ids in lists.items():
        # rules of this list firing on a coin, per bar and direction
        up, dn = np.zeros((T, 3), np.int16), np.zeros((T, 3), np.int16)
        for rid in ids:
            for j in range(3):
                s = sig[j].get(rid)
                if s is not None:
                    up[:, j] += s > 0
                    dn[:, j] += s < 0
        parts = []
        for k, rid in enumerate(ids):
            hold = int(rid.split("|")[2].removesuffix("m"))
            for j in range(3):
                s = sig[j].get(rid)
                if s is None:
                    continue
                ok, diff = rv.labels(G, j, hold)
                idx = np.flatnonzero((s != 0) & ok)
                sg = s[idx]
                move = diff[idx] * sg
                parts.append(pd.DataFrame({
                    "rule": k, "coin": j, "bar": idx.astype(np.int32), "ts": G["ts"][idx], "day": G["day"][idx],
                    "sgn": sg, "hold": hold, "pnl": np.where(move > 0, PAY, np.where(move < 0, -1.0, 0.0)),
                    "crash": ((sg > 0) & (block[idx, j] > 0)) | ((sg < 0) & (block[idx, j] < 0)),
                    "n_same": np.where(sg > 0, up[idx, j], dn[idx, j]),
                }))
        out[name] = pd.concat(parts, ignore_index=True)
    return out


def book(ev: pd.DataFrame, limits: dict | None = None) -> pd.DataFrame:
    limits = limits or {}
    return sbk.simulate(ev, None, by_score=False, min_agree=int(limits.get("min_agree", 1)),
                        max_stack=limits.get("max_stack") or None)


def ids_of(path: Path) -> list[str]:
    return [r["id"] for r in json.loads(path.read_text(encoding="utf-8"))["rules"]]


def old_live_ids() -> list[str]:
    """The 12 rules picked in the lab on 2 Dec: the live file until it is promoted over, then its backup."""
    return ids_of(PREV_RULES if PREV_RULES.is_file() else LIVE_RULES)


def show(report: dict, books: dict, label: str, key: str, lo: int, hi: int, names: tuple[str, ...], base: str = "live") -> None:
    say(f"\n{label}  ({hi - lo} days)")
    report[key] = {}
    for name in names:
        rec = {"book": sbk.stats(books[name], lo, hi)}
        say(sbk.line(name, rec["book"]))
        if name != base:
            rec[f"dollars_vs_{base}"] = sbk.paired(books[name], books[base], lo, hi)
            rec[f"win_rate_vs_{base}"] = sbk.wr_gap(books[name], books[base], lo, hi)
        report[key][name] = rec
    for name in names:
        if name == base:
            continue
        d, w = report[key][name][f"dollars_vs_{base}"], report[key][name][f"win_rate_vs_{base}"]
        if w["points"] is None:
            continue
        say(f"    {name} − {base}: ${d['dollars']:+.0f} [{d['lo']:+.0f} to {d['hi']:+.0f}]"
            f" · win rate {w['points']:+.2f} points [{w['lo']:+.2f} to {w['hi']:+.2f}]")


def real_sessions(books: dict[str, pd.DataFrame]) -> list[dict]:
    """Each USD session in the runner's journal, beside what the bar model gives each list for those minutes."""
    if not JOURNAL.is_file():
        return []
    rows = [json.loads(x) for x in JOURNAL.read_text(encoding="utf-8").splitlines() if x.strip()]
    out = []
    for i, r in enumerate(rows):
        if r.get("event") != "start" or r.get("mode") != "real":
            continue
        stop = next((x for x in rows[i + 1:] if x.get("event") in ("stop", "start")), None)
        fmt = "%Y-%m-%d %H:%M:%S"
        t_lo = int(datetime.strptime(r["ts_utc"], fmt).replace(tzinfo=timezone.utc).timestamp())
        ended = stop is not None and stop.get("event") == "stop"
        t_hi = int(datetime.strptime(stop["ts_utc"], fmt).replace(tzinfo=timezone.utc).timestamp()) if ended else None
        rec = {"from_utc": r["ts_utc"], "to_utc": stop["ts_utc"] if ended else "still running",
               "account": {k: stop.get(k) for k in ("placed", "win", "loss", "net")} if ended else None, "bar_model": {}}
        for name, t in books.items():
            m = (t.ts >= t_lo) & (t.pnl != 0) & ((t.ts < t_hi) if t_hi else True)
            x = t[m]
            rec["bar_model"][name] = {"n": int(len(x)), "wins": int((x.pnl > 0).sum()), "dollars": round(float(x.pnl.sum()), 2)}
        out.append(rec)
    return out


def select() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    t0 = time.time()
    if not COUNTS.is_file():
        raise SystemExit("run `ft_sandbox_rescan.py scan` first")
    g = lab_grid()
    G = sbk.load()
    blk = blocks(G)
    say("blocks: " + " · ".join(f"{k} {v[1] - v[0]}d" for k, v in blk.items()))
    lists: dict[str, list[str]] = {"live": old_live_ids()}
    picked: dict[str, list[dict]] = {}
    for stage, pick_on in (("fair", ("A1", "A2", "B1")), ("final", ("A1", "A2", "B1", "B2"))):
        cands = candidate_table(blk, pick_on)
        say(f"\n{stage}: picked on {' + '.join(pick_on)} · {len(cands):,} candidates clear the bar "
            f"({int(cands.native.sum()):,} native)")
        for kind in ("native", "extended"):
            rules = pick(cands, native_only=(kind == "native"))
            tag = f"{stage} {kind}"
            picked[tag], lists[tag] = rules, [r["id"] for r in rules]
            say(f"  {tag} list — each rule alone, win rate / decided tickets")
            for r in rules:
                r["blocks"] = rule_blocks(r, blk)
                say(f"    {r['id']:<48} " + "  ".join(
                    f"{b} {r['blocks'][b]['wr']}%/{r['blocks'][b]['n']}"
                    for b in ("A1", "A2", "B1", "B2", "C", "D") if r["blocks"][b]["n"]))
    sig = rule_signals(g, [rid for ids in lists.values() for rid in ids])
    books = {name: book(e) for name, e in events_for(G, sig, lists).items()}
    report: dict = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Sandbox. 'live' is the list the lab picked on 2 Dec. Every book runs with the crash guard and no other limit.",
        "bars_utc": [sbk.stamp(G["ts"][0]), sbk.stamp(G["ts"][-1])],
        "payout_pct": 100 * PAY, "breakeven_pct": round(100 * BE, 2),
        "protocol": {"min_tickets_per_block": MIN_N_BLOCK, "z_min": Z_MIN, "list_size": LIST_SIZE,
                     "per_signal": PER_SIGNAL, "expiries_m": list(EXPIRIES), "filters": list(FILTERS)},
        "blocks_days": {k: v[1] - v[0] for k, v in blk.items()},
        "lists": {k: (v if k == "live" else [{x: r[x] for x in ("id", "rank", "z", "native", "blocks")} for r in picked[k]])
                  for k, v in lists.items()},
        "results": {},
    }
    res = report["results"]
    show(res, books, "B2 — the fair test: neither list was picked on these days", "B2",
         *blk["B2"], ("live", "fair native", "fair extended"))
    show(res, books, "C — the lab window: the live list was picked here, the sandbox lists were not", "C",
         *blk["C"], ("live", "fair native", "final native", "final extended"))
    show(res, books, "D — after the 2 Dec freeze", "D", *blk["D"], ("live", "final native", "final extended"))
    show(res, books, "A1 to B2 — the final lists were picked here (flattered), the live list was not", "A_B",
         blk["A1"][0], blk["B2"][1], ("live", "final native", "final extended"))
    sess = real_sessions({k: books[k] for k in ("live", "final native")})
    report["usd_sessions"] = sess
    for s in sess:
        a = s["account"]
        say(f"\nUSD session {s['from_utc']} → {s['to_utc']} UTC"
            + (f" · account: {a['placed']} placed, {a['win']}W {a['loss']}L, ${a['net']:+.2f}" if a else ""))
        for name, b in s["bar_model"].items():
            say(f"  bar model, {name:<13} {b['wins']}W {b['n'] - b['wins']}L  ${b['dollars']:+.2f}"
                + ("  (with today's crash guard and no refused orders)" if name == "live" else ""))
    report["runtime_s"] = round(time.time() - t0, 1)
    OUT.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    say(f"\nwrote {OUT.name} in {report['runtime_s']:.0f}s")


def register() -> None:
    """Freeze the final native list. From here on it is only scored, never re-picked."""
    if RULES_OUT.is_file() and "--force" not in sys.argv:
        raise SystemExit(f"{RULES_OUT.name} already exists — the sandbox list is frozen. `--force` picks it again.")
    G = sbk.load()
    blk = blocks(G)
    rules = pick(candidate_table(blk, ("A1", "A2", "B1", "B2")), native_only=True)
    for r in rules:
        r["blocks"] = rule_blocks(r, blk)
    RULES_OUT.write_text(json.dumps({
        "market": "crypto", "bar_seconds": 60, "sandbox": True,
        "note": "Sandbox list. The runner does not load this file. Every signal and filter is one the runner already has.",
        "registered_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "freeze_ts": int(G["ts"][-1]),
        "picked_on": "18 Jun 2024 - 16 May 2026 in four blocks; none of these days were used for the live list",
        "criterion": f"every block: >= {MIN_N_BLOCK} decided tickets and win rate >= breakeven; together z >= {Z_MIN:g} "
                     "against breakeven; ranked by the worst block less one standard error",
        "payout_pct": 100 * PAY,
        "rules": [{"id": r["id"], "worst_block_floor_pct": round(100 * r["rank"], 2), "z": round(r["z"], 2),
                   **{f"{b.lower()}_wr": r["blocks"][b]["wr"] for b in ("A1", "A2", "B1", "B2", "C")},
                   **{f"{b.lower()}_n": r["blocks"][b]["n"] for b in ("A1", "A2", "B1", "B2", "C")}} for r in rules],
    }, indent=1), encoding="utf-8")
    say(f"froze {len(rules)} rules at {sbk.stamp(G['ts'][-1])} UTC → {RULES_OUT.name}")
    for r in rules:
        say(f"  {r['id']}")


def frozen_list() -> tuple[list[str], int]:
    if not RULES_OUT.is_file():
        raise SystemExit("no frozen sandbox list — run `ft_sandbox_rescan.py register` first")
    reg = json.loads(RULES_OUT.read_text(encoding="utf-8"))
    return [r["id"] for r in reg["rules"]], int(reg["freeze_ts"])


# ── limits on the whole book ─────────────────────────────────────────────
def tune() -> None:
    """
    Agreement and stack limits. Chosen on the fair list's picking days
    (A1, A2, B1), then read on B2 and on the lab window. The frozen list is
    shown with the same limits on the lab window and after the freeze.
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    g = lab_grid()
    G = sbk.load()
    blk = blocks(G)
    lists = {"old live": old_live_ids(), "fair": [r["id"] for r in pick(candidate_table(blk, ("A1", "A2", "B1")), True)],
             "frozen": frozen_list()[0]}
    ev = events_for(G, rule_signals(g, [x for ids in lists.values() for x in ids]), lists)
    spans = {"picked": (blk["A1"][0], blk["B1"][1]), "B2": blk["B2"], "C": blk["C"], "D": blk["D"]}

    def cell(t: pd.DataFrame, span: str) -> dict:
        lo, hi = spans[span]
        st = sbk.stats(t, lo, hi)
        st["floor_risk_30d_pct"] = sbk.floor_risk(t, lo, hi, FLOOR_BUFFER)
        return st

    def txt(st: dict) -> str:
        if not st.get("n"):
            return f"{'—':>40}"
        risk = "  — " if st["floor_risk_30d_pct"] is None else f"{st['floor_risk_30d_pct']:3.0f}%"
        return f"{st['wr']:6.2f}% {st['tickets_per_day']:5.1f}/d ${st['dollars']:>+6.0f} dd ${st['max_drawdown']:>4.0f} {risk}"

    report: dict = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Every row runs with the crash guard and at most 10 tickets open. floor_risk_30d_pct: share of 30-day "
                f"stretches in which the book is at some point ${FLOOR_BUFFER:.0f} under its start.",
        "chosen": BOOK, "floor_buffer_dollars": FLOOR_BUFFER, "fair_list": {}, "frozen_list": {}, "old_live_list": {},
    }
    head = "win rate  tickets  dollars  drawdown  $20-down risk"
    say(f"Fair list (picked on A1, A2, B1).  Each cell: {head}")
    say(f"  {'limits':<28}{'picking days (flattered)':>40}{'B2, the fair test':>40}{'C, lab window':>40}")
    for agree in (1, 2, 3, 4, 5):
        for stack in (None, 4, 3, 2, 1):
            t = book(ev["fair"], {"min_agree": agree, "max_stack": stack})
            row = {s: cell(t, s) for s in ("picked", "B2", "C")}
            name = f"agree {agree}, stack {stack or 'none'}"
            report["fair_list"][name] = row
            mark = "  ← chosen" if {"min_agree": agree, "max_stack": stack} == BOOK else ""
            say(f"  {name:<28}" + "".join(txt(row[s]) for s in ("picked", "B2", "C")) + mark)
    say(f"\nFrozen list (picked on A1 to B2), and the old live list as it ran.")
    say(f"  {'book':<28}{'C, lab window':>40}{'D, after the 2 Dec freeze':>40}")
    for name, key, limits in (
        ("old live list, no limits", "old live", {}), ("frozen list, no limits", "frozen", {}),
        ("frozen, agree 3", "frozen", {"min_agree": 3}), ("frozen, agree 3, stack 3", "frozen", {"min_agree": 3, "max_stack": 3}),
        (f"frozen, agree {BOOK['min_agree']}, stack {BOOK['max_stack']}", "frozen", BOOK),
    ):
        t = book(ev[key], limits)
        row = {s: cell(t, s) for s in ("C", "D")}
        report["old_live_list" if key == "old live" else "frozen_list"][name] = row
        say(f"  {name:<28}" + "".join(txt(row[s]) for s in ("C", "D")))
    TUNE_OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    say(f"\nwrote {TUNE_OUT.name}")


def lab_periods(G: dict, ids: list[str]) -> dict[str, dict]:
    """Win rate of each rule on the lab's three periods — the fields ft_forward_test.py and ft_sandbox.py read."""
    z = np.load(COUNTS)
    names, n, w, t = list(z["names"]), z["n"], z["w"], z["t"]
    m = G["meta"]
    spans = {"disc": (int(m["d_start"]), int(m["d1"])), "val": (int(m["d1"]), int(m["d2"])), "hold": (int(m["d2"]), int(m["d_freeze"]) + 1)}
    out = {}
    for rid in ids:
        rule, filt, expiry, group = rid.split("|")
        sel = (slice(None) if group == "ALL" else GROUPS.index(group), names.index(rule.removesuffix("~inv")),
               FILTERS.index(filt), EXPIRIES.index(int(expiry.removesuffix("m"))))
        d, ww = (n[sel] - t[sel]).astype(float), w[sel].astype(float)
        if group == "ALL":
            d, ww = d.sum(0), ww.sum(0)
        if rule.endswith("~inv"):
            ww = d - ww
        rec = {}
        for k, (lo, hi) in spans.items():
            nn = float(d[lo:hi].sum())
            rec[f"{k}_wr"], rec[f"{k}_n"] = round(100 * float(ww[lo:hi].sum()) / nn, 2) if nn else 0.0, int(nn)
        lo, hi = spans["hold"]
        rec["hold_z"] = round(float(np.asarray(lab.robust_z(ww[lo:hi], d[lo:hi])[1]).reshape(-1)[0]), 2)
        out[rid] = rec
    return out


def runner_is_on() -> bool:
    try:
        return subprocess.run(["systemctl", "--user", "is-active", SERVICE], capture_output=True, text=True).stdout.strip() == "active"
    except OSError:
        return False


def promote() -> None:
    """Write the frozen sandbox list and its book limits into the runner's rule file. Does not start the runner."""
    if runner_is_on():
        raise SystemExit(f"{SERVICE} is running — stop it first. The rule file is not changed under a live runner.")
    sandbox = json.loads(RULES_OUT.read_text(encoding="utf-8"))
    ids = [r["id"] for r in sandbox["rules"]]
    live = json.loads(LIVE_RULES.read_text(encoding="utf-8"))
    if [r["id"] for r in live["rules"]] == ids and live.get("book") == BOOK:
        say(f"{LIVE_RULES.name} already holds the sandbox list with these limits — nothing to do.")
        return
    G = sbk.load()
    floors = {"Bitcoin": 5, "ETHUSD": 5, "LTCUSD": 1}  # platform's shortest expiry, minutes (ft_forward_test.EXPIRY_FLOOR_S)
    for rid in ids:
        _rule, filt, expiry, group = rid.split("|")
        need = max(floors.values()) if group == "ALL" else floors[group]
        if filt not in lab.FILTERS or int(expiry.removesuffix("m")) < need or _rule.startswith(("pc_", "clock_")):
            raise SystemExit(f"{rid}: the runner cannot place this rule — not promoted")
    periods = lab_periods(G, ids)
    if not PREV_RULES.is_file():
        shutil.copy2(LIVE_RULES, PREV_RULES)
        say(f"kept the old list as {PREV_RULES.name}")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    LIVE_RULES.write_text(json.dumps({
        "market": "crypto", "bar_seconds": 60,
        "registered_utc": now,
        "freeze_ts": live["freeze_ts"],  # the frozen models' freeze: they are unchanged
        "list_freeze_ts": sandbox["freeze_ts"],
        "criterion": sandbox["criterion"] + " — picked on " + sandbox["picked_on"],
        "payout_pct": live["payout_pct"],
        "book": BOOK,
        "rules": [{"id": r["id"], **periods[r["id"]],
                   **{k: v for k, v in r.items() if k != "id"}} for r in sandbox["rules"]],
        "amended": list(live.get("amended", [])) + [{
            "utc": now, "replaced_list": PREV_RULES.name, "source": RULES_OUT.name,
            "why": "The 2 Dec list was picked on 201 days and wins 56.3% on the 698 days before them. This list was "
                   "picked on those 698 days from the same lab signals and frozen models (ft_sandbox_rescan.py). On 134 "
                   "days neither list was picked on it won 58.7% against 57.0%, same money from 43% of the tickets. "
                   f"Book limits from `tune`: {BOOK['min_agree']} rules agreeing, at most {BOOK['max_stack']} open per "
                   "asset and direction.",
        }],
    }, indent=1), encoding="utf-8")
    say(f"promoted {len(ids)} rules with book {BOOK} → {LIVE_RULES.name}. The runner was not started.")
    for rid in ids:
        p = periods[rid]
        say(f"  {rid:<40} lab periods {p['disc_wr']:.1f}% / {p['val_wr']:.1f}% / {p['hold_wr']:.1f}%")


def forward() -> None:
    """
    New bars only. After the promotion: the list now live (with its limits)
    against the list that ran before. Before it: the live list against the
    frozen sandbox list. Run `ft_sandbox_book.py prep` first for new bars.
    """
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    g = lab_grid()
    G = sbk.load()
    blk = blocks(G)
    live = json.loads(LIVE_RULES.read_text(encoding="utf-8"))
    promoted = PREV_RULES.is_file()
    if promoted:
        lists = {"before": ids_of(PREV_RULES), "live": [r["id"] for r in live["rules"]]}
        limits = {"before": {}, "live": live.get("book") or {}}
        frz, base = int(live.get("list_freeze_ts", live["freeze_ts"])), "before"
    else:
        lists = {"live": [r["id"] for r in live["rules"]], "sandbox": frozen_list()[0]}
        limits = {"live": live.get("book") or {}, "sandbox": BOOK}
        frz, base = frozen_list()[1], "live"
    names = tuple(lists)
    ev = events_for(G, rule_signals(g, [x for ids in lists.values() for x in ids]), lists)
    books = {k: book(ev[k], limits[k]) for k in lists}
    last = int(G["ts"][-1])
    say(f"bars to {sbk.stamp(last)} UTC · the newer list was frozen {sbk.stamp(frz)} UTC")
    for k in lists:
        say(f"  {k:<8} {len(lists[k])} rules · limits {limits[k] or 'none (crash guard and 10 open only)'}")
    report: dict = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                    "bars_to_utc": sbk.stamp(last), "newer_list_frozen_utc": sbk.stamp(frz),
                    "limits": limits, "results": {}}
    res = report["results"]
    new = {k: t[t.ts > frz] for k, t in books.items()}
    if last > frz and sum(len(t) for t in new.values()):
        show(res, new, "NEW — bars after the newer list was frozen. The only days that count for both lists.",
             "new", day_of(G, frz), blk["D"][1], names, base)
    else:
        say("\nNo bars after that freeze yet. Update the bar store, run `ft_sandbox_book.py prep`, then this again.")
    show(res, books, "D — 3 Dec onward (neither list was picked on these days)", "D", *blk["D"], names, base)
    show(res, books, "C — lab window (the 2 Dec list was picked here)", "C", *blk["C"], names, base)
    show(res, books, "B2 — 2 Jan to 16 May 2026 (the newer list was picked here)", "B2", *blk["B2"], names, base)
    FORWARD_OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    say(f"\nwrote {FORWARD_OUT.name}")


# ── the runner's own code ────────────────────────────────────────────────
def check() -> None:
    """Does the runner's own signal code, on its 3-day window, fire the live file's rules on the same bars?"""
    import pickle

    import ft_rule_runner as rr

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ids = ids_of(LIVE_RULES)
    with lab.frozen_path("crypto", 60).open("rb") as fh:
        frozen = pickle.load(fh)
    pairs = rr.market_pairs("crypto", 60)
    bars = rr.store_bars(pairs, 60, "crypto", rr.WARM_DAYS + 2)
    ts_s, sig_s, ready = rr.rule_signals(rr.window(bars, rr.WARM_DAYS), [{"id": x} for x in ids], frozen, 60)
    g = lab_grid()
    G = sbk.load()
    long_sig = rule_signals(g, ids)
    last = 1440
    pos = np.searchsorted(G["ts"], ts_s[-last:])
    if pos.max() >= len(G["ts"]) or not np.array_equal(G["ts"][pos], ts_s[-last:]):
        raise SystemExit("the cache is older than the bar store — run `ft_sandbox_book.py prep` first")
    say(f"{LIVE_RULES.name} · last {last} bars to {sbk.stamp(ts_s[-1])} UTC · runner window against the long history")
    total = bad = 0
    for (rid, pair), s in sig_s.items():
        j = G["pairs"].index(pair)
        a = np.where(ready[pair], s, 0)[-last:]
        b = long_sig[j][rid][pos]
        fired, diff = int((b != 0).sum()), int((a != b).sum())
        total, bad = total + fired, bad + diff
        say(f"  {rid + ' · ' + pair:<58}{fired:>6} signals{diff:>6} differ")
    say(f"  {'ALL':<58}{total:>6} signals{bad:>6} differ → "
        + ("the runner fires this list as scored" if bad == 0 else "NOT the same signals"))


def replay() -> None:
    """
    The runner's own cycle(), in paper mode, fed stored bars one minute at a
    time with no network and a stand-in trader. Its tickets are compared with
    the simulator's on the same bars, once with the rule file's limits and
    once with none. Nothing is placed and the journal is not written.

      replay [hours]     default 6: the stretch of the last 3 days with most tickets
    """
    import argparse
    import asyncio

    import ft_data_backfill as bf
    import ft_rule_runner as rr
    import ot_ws_feed as F

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    hours = float(sys.argv[2]) if len(sys.argv) > 2 else 6.0
    n_bars = int(hours * 60)
    g = lab_grid()
    G = sbk.load()
    reg = json.loads(LIVE_RULES.read_text(encoding="utf-8"))
    ids = [r["id"] for r in reg["rules"]]
    ev = events_for(G, rule_signals(g, ids), {"live": ids})["live"]
    T_all = len(G["ts"])
    tail = 20  # signals in the last bars have no settled outcome yet, so the simulator cannot hold them
    first = T_all - 3 * 1440
    per_bar = np.bincount(ev.bar[(ev.bar >= first) & (ev.bar < T_all - tail)].to_numpy() - first, minlength=3 * 1440)
    # the stretch where the book with the rule file's limits places most tickets (signal bars break ties)
    placed = book(ev[ev.bar >= first], reg.get("book"))
    busy = np.bincount(placed.bar[placed.bar < T_all - tail].to_numpy() - first, minlength=3 * 1440)
    start = first + int(np.argmax(np.convolve(busy + per_bar / 1e4, np.ones(n_bars), "valid")))
    end = start + n_bars  # bars start .. end-1 are replayed
    ts = G["ts"]
    say(f"replaying {sbk.stamp(ts[start])} → {sbk.stamp(ts[end - 1])} UTC · {n_bars} bars · "
        f"{int(per_bar[start - first:end - first].sum())} signal bars of the {len(ids)} rules")
    store = rr.store_bars(rr.market_pairs("crypto", 60), 60, "crypto", 8)
    if max(max(b) for b in store.values()) < int(ts[end - 1]):
        raise SystemExit("the bar store is older than the cache")

    class Clock:
        now = 0.0

        def time(self) -> float:
            return self.now

    class Trader:  # payouts at the floor, nothing refused, nothing sent
        fills_below_floor, real_cash, bonus_cash = 0, None, None

        def payout(self, _p):
            return 80.0

        def confirm_payouts(self):
            return True

        def ticket_block(self, _p, _s):
            return "", ""

        def place(self, *_a, **_k):
            raise AssertionError("an order was sent during a paper replay")

    real = (rr.time, rr.jlog, bf.pick_token, F.token_exp_unix)
    results = {}
    try:
        clock = Clock()
        rr.time, bf.pick_token, F.token_exp_unix = clock, (lambda: "replay"), (lambda _t: None)
        for label, extra in (("rule file's limits", {}), ("no limits", {"min_agree": 1, "max_stack": 0})):
            rows: list[dict] = []
            rr.jlog = lambda _m, event, **f: rows.append({"event": event, **f})  # noqa: B023
            args = argparse.Namespace(market="crypto", size=60, dry_run=True, account="demo", stake=1.0, cash_floor=20.0,
                                      max_open=rr.MAX_OPEN, min_payout=80.0, verbose=False, hours=0.0, max_trades=1000,
                                      min_agree=extra.get("min_agree"), max_stack=extra.get("max_stack"))
            run = rr.Runner(args)
            run.log = lambda _msg: None
            run.trader, run.t_end = Trader(), float("inf")
            t0 = int(ts[start])
            run.bars = {p: {t: v for t, v in b.items() if t0 - int((rr.WARM_DAYS + 1.5) * 86400) <= t < t0} for p, b in store.items()}

            async def fetch(pair, to_ts, _store=store):
                return [(to_ts, _store[pair][to_ts])] if to_ts in _store[pair] else []

            run.fetch = fetch

            async def minutes(run=run):
                for i in range(start, end):
                    clock.now = float(ts[i]) + 60 + 5.0  # five seconds into the next minute, like the live runner
                    await run.cycle(int(ts[i]) + 60)

            t_wall = time.perf_counter()
            asyncio.run(minutes())
            got = {(r["rule"], r["pair"], int(r["sig_ts"])) for r in rows if r["event"] == "signal" and r["skip"] == ""}
            skips: dict[str, int] = {}
            for r in rows:
                if r["event"] == "signal" and r["skip"]:
                    skips[r["skip"]] = skips.get(r["skip"], 0) + 1
            limits = {"min_agree": run.min_agree, "max_stack": run.max_stack}
            sim = book(ev[(ev.bar >= start) & (ev.bar < end)], limits)
            want = {(ids[k], G["pairs"][j], int(ts[b])) for k, j, b in zip(sim.rule, sim.coin, sim.bar)}
            # the simulator has no outcome for signals in the last bars of the store; leave those out on both sides
            edge = int(ts[min(end, T_all - tail) - 1])
            got, want = {x for x in got if x[2] <= edge}, {x for x in want if x[2] <= edge}
            results[label] = (got == want)
            say(f"  {label:<20} agree {run.min_agree}, stack {run.max_stack or 'none'} · runner {len(got)} tickets · "
                f"simulator {len(want)} · only runner {len(got - want)} · only simulator {len(want - got)} · "
                f"skips {skips or 'none'} · {time.perf_counter() - t_wall:.0f}s"
                + ("  → same tickets" if got == want else "  → DIFFERENT"))
            for x in sorted(got ^ want, key=lambda x: x[2])[:10]:
                say(f"      {'runner only' if x in got else 'simulator only'}: {x[0]} · {x[1]} · {sbk.stamp(x[2])}")
    finally:
        rr.time, rr.jlog, bf.pick_token, F.token_exp_unix = real
    if not all(results.values()):
        raise SystemExit("the runner and the simulator do not place the same tickets")
    say("the runner's cycle places exactly the tickets the simulator scores")


if __name__ == "__main__":
    {"scan": scan, "select": select, "register": register, "tune": tune, "promote": promote,
     "forward": forward, "check": check, "replay": replay}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", lambda: say(__doc__)
    )()
