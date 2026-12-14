# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Production book versus the sandbox changes that were candidates to replace it.

The decision sample is the long history that was not used to accept those
changes: everything before 16 May 2026. It is split in two.

  early   18 Jun 2024 – 21 Aug 2025. Never used to keep a sandbox edit.
  olymp   21 Aug 2025 – 16 May 2026. Olymp's own feed, before the lab window.

A replacement is promotable only when, on both parts, the copy makes more
money than the live rule and its win rate is not lower. The money gap also
has to clear zero after giving a whole day one vote. Otherwise production
stays as it is.

  nice -n 15 .venv/bin/python -u ft_sandbox_promote.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox as sb
import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_promote.json"
PAYOUT = 80.0
EARLY_END = int(datetime(2025, 8, 21, tzinfo=timezone.utc).timestamp())
EDITS = (
    ("z120_snap3.0|all|10m|ALL", "asia", "00–08 UTC"),
    ("donch_break_240~inv|vol_hi|5m|ALL", "asia", "00–08 UTC"),
    ("z120_snap3.0|vol_hi|5m|ALL", "ny", "16–24 UTC"),
    ("ml_bins_5m_top5|vol_hi|5m|ETHUSD", "volcap", "atr below 2.5× normal"),
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def money(st: dict) -> float:
    if not st.get("n"):
        return 0.0
    return st["wins"] * PAYOUT / 100 - (st["n"] - st["wins"])


def collect(G: dict, sigs: dict, hold: int, lo: int, hi: int):
    ts, day = G["ts"], G["day"]
    days, wins = [], []
    for j, sig in sigs.items():
        idx, win = rv.tickets(G, sig, j, hold)
        m = (ts[idx] >= lo) & (ts[idx] < hi)
        days.append(day[idx[m]])
        wins.append(win[m])
    if not days or sum(len(w) for w in wins) == 0:
        return {"n": 0, "wins": 0, "wr": None, "lo": None, "hi": None}, np.array([], np.int32), np.array([], bool)
    dd, ww = np.concatenate(days), np.concatenate(wins)
    return rv.rate(dd, ww), dd, ww


def gap(child_day, child_win, parent_day, parent_win, n_days: int) -> dict:
    """Child minus parent, in dollars, with a 95% range that gives each day one vote."""
    def bucket(day, win):
        if len(win) == 0:
            return np.zeros(n_days), np.zeros(n_days)
        pnl = np.where(win, PAYOUT / 100, -1.0)
        return (
            np.bincount(day, weights=pnl, minlength=n_days),
            np.bincount(day, minlength=n_days).astype(float),
        )

    child_pnl, child_n = bucket(child_day, child_win)
    parent_pnl, parent_n = bucket(parent_day, parent_win)
    diff = child_pnl - parent_pnl
    used = np.flatnonzero((child_n > 0) | (parent_n > 0))
    x = diff[used]
    if len(x) < 20:
        return {"dollars": round(float(diff.sum()), 2), "lo": None, "hi": None, "days": int(len(x))}
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    total = float(x.sum())
    return {
        "dollars": round(total, 2),
        "lo": round(total - 1.96 * se * len(x), 2),
        "hi": round(total + 1.96 * se * len(x), 2),
        "days": int(len(x)),
    }


def mask_hours(sigs: dict, ts: np.ndarray, lo: int, hi: int) -> dict:
    hour = (ts % 86400) // 3600
    keep = (hour >= lo) & (hour < hi)
    return {j: np.where(keep, s, 0).astype(np.int8) for j, s in sigs.items()}


def mask_vol(G: dict, sigs: dict) -> dict:
    out = {}
    for j, s in sigs.items():
        rel = G["atr_rel"][:, j]
        with np.errstate(invalid="ignore"):
            out[j] = np.where(rel < 2.5, s, 0).astype(np.int8)
    return out


def main() -> None:
    G = rv.load()
    meta = G["meta"]
    ts = G["ts"]
    n_days = int(G["day"].max()) + 2
    lab_start = int(meta["data_start_ts"])
    windows = (
        ("early", int(ts[0]), EARLY_END),
        ("olymp", EARLY_END, lab_start),
    )
    parents = {}
    for rule in meta["rules"]:
        sigs, hold = rv.rule_signal(G, rule["id"])
        parents[rule["id"]] = (sigs, hold)

    say("Each sandbox copy against the live rule it would replace.")
    say("Dollars are per $1 stake at an 80% payout. A positive gap means the copy made more.")
    rows = []
    promotable = []
    for rule_id, kind, label in EDITS:
        sigs, hold = parents[rule_id]
        if kind == "asia":
            child = mask_hours(sigs, ts, 0, 8)
        elif kind == "ny":
            child = mask_hours(sigs, ts, 16, 24)
        else:
            child = mask_vol(G, sigs)
        rec = {"id": f"{rule_id} [{label}]", "parent": rule_id, "windows": {}}
        say(f"\n{rule_id}")
        say(f"  edit: {label}")
        ok = True
        reasons = []
        for name, lo, hi in windows:
            pst, pd_, pw = collect(G, sigs, hold, lo, hi)
            cst, cd, cw = collect(G, child, hold, lo, hi)
            g = gap(cd, cw, pd_, pw, n_days)
            rec["windows"][name] = {"parent": pst, "child": cst, "gap": g}
            say(
                f"  {name:<6} live {rv.fmt(pst)}  ${money(pst):+.0f}"
                f"    copy {rv.fmt(cst)}  ${money(cst):+.0f}"
                f"    gap ${g['dollars']:+.0f}"
                + (f"  [{g['lo']:+.0f} to {g['hi']:+.0f}]" if g["lo"] is not None else "")
            )
            if not cst.get("n") or cst["wr"] < pst["wr"] or money(cst) <= money(pst) or g["lo"] is None or g["lo"] <= 0:
                ok = False
                reasons.append(name)
        rec["promotable"] = ok
        rec["failed_on"] = reasons
        rows.append(rec)
        say("  promote" if ok else "  keep the live rule")
        if ok:
            promotable.append(rec["id"])

    # The whole book, live rules versus the four copies swapped in.
    say("\nWhole book, the four copies swapped in together")
    swapped = dict(parents)
    for rule_id, kind, _label in EDITS:
        sigs, hold = parents[rule_id]
        if kind == "asia":
            swapped[rule_id] = (mask_hours(sigs, ts, 0, 8), hold)
        elif kind == "ny":
            swapped[rule_id] = (mask_hours(sigs, ts, 16, 24), hold)
        else:
            swapped[rule_id] = (mask_vol(G, sigs), hold)

    book = {}
    for name, lo, hi in windows:
        def book_of(src):
            days, wins = [], []
            for sigs, hold in src.values():
                st, dd, ww = collect(G, sigs, hold, lo, hi)
                if st.get("n"):
                    days.append(dd)
                    wins.append(ww)
            dd, ww = np.concatenate(days), np.concatenate(wins)
            st = rv.rate(dd, ww)
            return st, dd, ww

        live_st, ld, lw = book_of(parents)
        copy_st, cd, cw = book_of(swapped)
        g = gap(cd, cw, ld, lw, n_days)
        book[name] = {"live": live_st, "swapped": copy_st, "gap": g,
                      "live_dollars": round(money(live_st), 2), "copy_dollars": round(money(copy_st), 2)}
        say(
            f"  {name:<6} live {rv.fmt(live_st)}  ${money(live_st):+.0f}   wins {live_st['wins']:,}"
            f"\n         copy {rv.fmt(copy_st)}  ${money(copy_st):+.0f}   wins {copy_st['wins']:,}"
            f"\n         gap ${g['dollars']:+.0f}"
            + (f"  [{g['lo']:+.0f} to {g['hi']:+.0f}]" if g["lo"] is not None else "")
        )

    # Agreement rules: new rules, not replacements. Same two windows.
    say("\nAgreement rules (these would be added beside the live book)")
    by_coin = {j: [] for j in range(3)}
    for _rid, (sigs, _hold) in parents.items():
        for j, s in sigs.items():
            by_coin[j].append(s)
    agrees = []
    for k in (2, 3):
        for group, idxs in (("Bitcoin", (0,)), ("ETHUSD", (1,)), ("LTCUSD", (2,)), ("ALL", (0, 1, 2))):
            sigs = {j: sb._agree(by_coin[j], k) for j in idxs}
            for hold in (5, 10):
                rid = f"locked agree{k}|{hold}m|{group}"
                if rid not in json.loads((ROOT / "ft_sandbox_finetune.json").read_text())["prod_capable"]:
                    continue
                rec = {"id": rid, "windows": {}}
                add = True
                line = f"  {rid}"
                for name, lo, hi in windows:
                    st, _d, _w = collect(G, sigs, hold, lo, hi)
                    rec["windows"][name] = st
                    line += f"   {name} {rv.fmt(st)} ${money(st):+.0f}"
                    if not st.get("n") or st["lo"] is None or st["lo"] <= 100 / 1.8:
                        add = False
                rec["add"] = add
                agrees.append(rec)
                say(line + ("   add" if add else "   leave out"))

    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "rule": "Promote only if both windows show a higher win rate and a money gap whose lower range is above zero.",
        "windows": {
            "early": "before 21 Aug 2025, not used to accept the sandbox edits",
            "olymp": "21 Aug 2025 to 16 May 2026, Olymp's own feed, before the lab window",
        },
        "replacements": rows,
        "promotable": promotable,
        "book": book,
        "agreements": agrees,
        "production_changed": False,
    }, indent=1), encoding="utf-8")
    say(f"\nwrote {OUT.name}")
    say("Promoted: " + (", ".join(promotable) if promotable else "none. Production is unchanged."))


if __name__ == "__main__":
    main()
