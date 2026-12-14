# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Sandbox copy of live rule 1 only. The running USD book is not touched.

  ml_bins_1m_top1|all|5m|ETHUSD

Edits are ranked on 21 Aug 2025 – 16 May 2026. The top three each get one look
at 16 May 2026 onward. An edit is kept only when that later window has a win
rate at least as high and smaller losing days. A second round may stack one
more edit on whatever was kept. Fewer trades are allowed.

  nice -n 15 .venv/bin/python -u ft_sandbox_rule1.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv
import ft_strategy_lab as lab

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_rule1.json"
RULE = "ml_bins_1m_top1|all|5m|ETHUSD"
PAY = 0.8
CHOOSE = (
    int(datetime(2025, 8, 21, tzinfo=timezone.utc).timestamp()),
    int(datetime(2026, 5, 16, tzinfo=timezone.utc).timestamp()),
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def crash_mask(close: np.ndarray, minutes: int, thr: float) -> np.ndarray:
    """Per bar: +1 block UP, -1 block DOWN."""
    r = np.zeros_like(close)
    r[minutes:] = close[minutes:] / close[:-minutes] - 1.0
    out = np.zeros(close.shape, np.int8)
    out[r <= -thr] = 1
    out[r >= thr] = -1
    return out


def apply_block(sigs: dict, block: np.ndarray) -> dict:
    out = {}
    for j, s in sigs.items():
        b = block[:, j]
        s2 = s.copy()
        s2[(s2 > 0) & (b > 0)] = 0
        s2[(s2 < 0) & (b < 0)] = 0
        out[j] = s2
    return out


def hours(sigs: dict, ts: np.ndarray, lo: int, hi: int) -> dict:
    hour = (ts % 86400) // 3600
    keep = (hour >= lo) & (hour < hi)
    return {j: np.where(keep, s, 0).astype(np.int8) for j, s in sigs.items()}


def weekday(sigs: dict, ts: np.ndarray) -> dict:
    weekend = ((ts // 86400) + 3) % 7 >= 5
    return {j: np.where(~weekend, s, 0).astype(np.int8) for j, s in sigs.items()}


def with_filter(sigs: dict, filt: np.ndarray, name: str) -> dict:
    fi = lab.FILTERS.index(name)
    return {j: np.where(filt[j, fi], s, 0).astype(np.int8) for j, s in sigs.items()}


def vol_cap(sigs: dict, atr_rel: np.ndarray) -> dict:
    out = {}
    for j, s in sigs.items():
        with np.errstate(invalid="ignore"):
            out[j] = np.where(atr_rel[:, j] < 2.5, s, 0).astype(np.int8)
    return out


def one_side(sigs: dict, side: int) -> dict:
    return {j: np.where(s == side, s, 0).astype(np.int8) for j, s in sigs.items()}


def collect(G, sigs: dict, hold: int, lo: int, hi: int) -> dict:
    ts, day = G["ts"], G["day"]
    n_days = int(day.max()) + 2
    pnl = np.zeros(n_days)
    wins = n = 0
    for j, s in sigs.items():
        idx, win = rv.tickets(G, s, j, hold)
        m = (ts[idx] >= lo) & (ts[idx] < hi)
        idx, win = idx[m], win[m]
        if len(idx) == 0:
            continue
        pnl += np.bincount(day[idx], weights=np.where(win, PAY, -1.0), minlength=n_days)
        wins += int(win.sum())
        n += int(len(idx))
    return {
        "n": n,
        "wins": wins,
        "wr": None if n == 0 else round(100 * wins / n, 2),
        "dollars": round(float(pnl.sum()), 2),
        "loss_days": round(float(pnl[pnl < 0].sum()), 2),
        "worst_day": round(float(pnl.min()) if n else 0.0, 2),
    }


def better(st: dict, base: dict) -> bool:
    return (
        st["n"] >= 400
        and st["wr"] is not None
        and base["wr"] is not None
        and st["wr"] >= base["wr"]
        and st["loss_days"] > base["loss_days"]
    )


def edits(G, sigs: dict) -> list[tuple[str, dict]]:
    ts = G["ts"]
    out = [
        ("30m move over 1.5% blocked", apply_block(sigs, crash_mask(G["c"], 30, 0.015))),
        ("60m move over 2% blocked", apply_block(sigs, crash_mask(G["c"], 60, 0.02))),
        ("120m move over 2% blocked", apply_block(sigs, crash_mask(G["c"], 120, 0.02))),
        ("Asia 00-08 UTC", hours(sigs, ts, 0, 8)),
        ("London 08-16 UTC", hours(sigs, ts, 8, 16)),
        ("New York 16-24 UTC", hours(sigs, ts, 16, 24)),
        ("weekdays only", weekday(sigs, ts)),
        ("only when trend is strong", with_filter(sigs, G["filt"], "adx_hi")),
        ("only when trend is quiet", with_filter(sigs, G["filt"], "adx_lo")),
        ("only when volatility is high", with_filter(sigs, G["filt"], "vol_hi")),
        ("only when volatility is low", with_filter(sigs, G["filt"], "vol_lo")),
        ("drop when volatility is above 2.5x", vol_cap(sigs, G["atr_rel"])),
        ("UP only", one_side(sigs, 1)),
        ("DOWN only", one_side(sigs, -1)),
    ]
    return out


def round_of(G, base_sigs, hold, lo_c, hi_c, confirm, base_choose, base_confirm, label: str):
    say(f"\n{label}")
    ranked = []
    for name, sigs in edits(G, base_sigs):
        st = collect(G, sigs, hold, lo_c, hi_c)
        ranked.append((name, sigs, st))
        mark = "screen" if better(st, base_choose) else ""
        say(
            f"  {name:<32} {st['wr']}% / {st['n']:<6} ${st['dollars']:+.0f}"
            f"  losing days ${st['loss_days']:.0f}  {mark}"
        )
    passed = [row for row in ranked if better(row[2], base_choose)]
    passed.sort(key=lambda row: (row[2]["wr"], row[2]["loss_days"]), reverse=True)
    for name, sigs, choose_st in passed[:3]:
        conf = collect(G, sigs, hold, confirm, int(G["ts"][-1]) + 60)
        ok = better(conf, base_confirm)
        say(
            f"  check {name}: later {conf['wr']}% / {conf['n']} ${conf['dollars']:+.0f}"
            f"  losing days ${conf['loss_days']:.0f} (book ${base_confirm['loss_days']:.0f})"
            f"  {'KEEP' if ok else 'no'}"
        )
        if ok:
            return name, sigs, choose_st, conf
    return None


def main() -> None:
    G = rv.load()
    sigs, hold = rv.rule_signal(G, RULE)
    end = int(G["ts"][-1]) + 60
    base_choose = collect(G, sigs, hold, *CHOOSE)
    base_confirm = collect(G, sigs, hold, CHOOSE[1], end)
    say(RULE)
    say(
        f"  earlier  {base_choose['wr']}% / {base_choose['n']}  ${base_choose['dollars']:+.0f}"
        f"  losing days ${base_choose['loss_days']:.0f}  worst day ${base_choose['worst_day']:.0f}"
    )
    say(
        f"  later    {base_confirm['wr']}% / {base_confirm['n']}  ${base_confirm['dollars']:+.0f}"
        f"  losing days ${base_confirm['loss_days']:.0f}  worst day ${base_confirm['worst_day']:.0f}"
    )
    kept = []
    current = sigs
    first = round_of(
        G, current, hold, *CHOOSE, CHOOSE[1], base_choose, base_confirm, "Round 1, against the live rule",
    )
    if first:
        name, current, ch, co = first
        kept.append({"edit": name, "choose": ch, "confirm": co})
        second = round_of(
            G, current, hold, *CHOOSE, CHOOSE[1], ch, co, "Round 2, on top of the kept edit",
        )
        if second:
            name2, current, ch2, co2 = second
            kept.append({"edit": name2, "choose": ch2, "confirm": co2})
    say("\nKept: " + (" then ".join(k["edit"] for k in kept) if kept else "nothing. The live rule is already the best of this set."))
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "rule": RULE,
        "production_changed": False,
        "baseline": {"choose": base_choose, "confirm": base_confirm},
        "kept": kept,
    }, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
