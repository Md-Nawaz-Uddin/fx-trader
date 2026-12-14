# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Two app buttons, tested on the live rules. Sandbox only.

Flip: halfway through the ticket, if price is on the wrong side of the entry,
switch the direction and keep the same expiry. This is the most the button can
give, before its fee.

More time: at the original expiry, if the ticket is losing, keep the same
direction and settle one expiry later. Again before any fee.

The fee that would wipe the gain out is reported in cents per $1 stake.
Olymp's own feed only, from 21 Aug 2025.

  nice -n 15 .venv/bin/python -u ft_sandbox_appfeatures.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_appfeatures.json"
START = int(datetime(2025, 8, 21, tzinfo=timezone.utc).timestamp())
PAYOUT = 0.80


def say(msg: str = "") -> None:
    print(msg, flush=True)


def main() -> None:
    G = rv.load()
    ts = G["ts"]
    use = ts >= START
    rows = []
    say("Live rules on Olymp's own feed, from 21 Aug 2025.")
    say("Flip is used only when the trade is losing at the halfway bar.")
    say("More time is used only when the trade is losing at the original expiry.")
    say("Flip column: of trades down at halfway, how often the original call still wins.")
    say("More-time column: of trades losing at expiry, how often one extra expiry saves them.")
    say(f"{'rule':<42} {'hold':>4} {'flip, fee ceiling':>28} {'more time, fee ceiling':>24}")
    for rule in G["meta"]["rules"]:
        sigs, hold = rv.rule_signal(G, rule["id"])
        mid_n = mid_recover = ext_n = ext_recover = 0
        for j, sig in sigs.items():
            idx, win = rv.tickets(G, sig, j, hold)
            m = use[idx]
            idx, win = idx[m], win[m]
            if len(idx) == 0:
                continue
            entry = G["o"][idx + 1, j]
            half = hold // 2
            against = (G["c"][idx + half, j] - entry) * sig[idx] < 0
            # Original ticket still wins after being down at the halfway bar.
            mid_n += int(against.sum())
            mid_recover += int(win[against].sum())
            # Losing at the original expiry: does one more expiry reach the entry?
            lose = ~win
            ext_idx = idx[lose]
            settle_at = ext_idx + 2 * hold
            inside = settle_at < len(ts)
            ext_idx, settle_at = ext_idx[inside], settle_at[inside]
            ext_idx = ext_idx[G["present"][settle_at, j]]
            if len(ext_idx):
                saved = (G["c"][ext_idx + 2 * hold, j] - G["o"][ext_idx + 1, j]) * sig[ext_idx] > 0
                ext_n += int(len(ext_idx))
                ext_recover += int(saved.sum())
        # Down at halfway, then the original direction still wins this often.
        # Above 50%, flipping those tickets loses money even with no fee.
        flip_w = None if mid_n == 0 else mid_recover / mid_n
        flip_fee = None if flip_w is None else (1 - 2 * flip_w) * (1 + PAYOUT)
        ext_r = None if ext_n == 0 else ext_recover / ext_n
        ext_fee = None if ext_r is None else ext_r * (1 + PAYOUT)

        def flip_txt():
            if flip_w is None:
                return "—"
            if flip_fee <= 0:
                return f"{100 * flip_w:4.1f}% still win  no"
            return f"{100 * flip_w:4.1f}% still win  <{100 * flip_fee:.0f}c"

        def ext_txt():
            if ext_r is None:
                return "—"
            return f"{100 * ext_r:4.1f}% saved  <{100 * ext_fee:.0f}c"

        say(f"{rule['id']:<42} {hold:>3}m {flip_txt():>28} {ext_txt():>24}")
        rows.append({
            "id": rule["id"], "hold_m": hold,
            "flip_down_n": mid_n,
            "flip_original_still_wins_pct": None if flip_w is None else round(100 * flip_w, 2),
            "flip_fee_cents_max": None if flip_fee is None else round(100 * flip_fee, 1),
            "extend_down_n": ext_n,
            "extend_saved_pct": None if ext_r is None else round(100 * ext_r, 2),
            "extend_fee_cents_max": None if ext_fee is None else round(100 * ext_fee, 1),
        })
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Fee is the most you could pay per $1 stake and still break even versus leaving the ticket alone. Olymp feed from 21 Aug 2025.",
        "rules": rows,
    }, indent=1), encoding="utf-8")
    say(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
