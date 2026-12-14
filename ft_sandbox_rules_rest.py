# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
The same sandbox test as rule 1 and rule 2, for the rest of the live list.

A cut is kept only when the trades it removes contain more losses than wins,
on 21 Aug 2025 – 16 May 2026 and again from 16 May 2026 onward.
The USD runner and the live rule file are not touched.

  nice -n 15 .venv/bin/python -u ft_sandbox_rules_rest.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv
import ft_sandbox_rule2 as r2

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_rules_rest.json"
DONE = {
    "ml_bins_1m_top1|all|5m|ETHUSD",
    "ml_net_5m_top5|adx_hi|10m|ETHUSD",
}


def say(msg: str = "") -> None:
    print(msg, flush=True)


def model_of(rule_id: str, thr: dict, pack) -> tuple[np.ndarray | None, float | None, str]:
    name = rule_id.split("|")[0]
    if not name.startswith("ml_"):
        return None, None, ""
    base, quant = name.rsplit("_", 1)
    return pack[base], float(thr[base][quant]), quant


def candidates(G, sigs, scores, cut) -> list[tuple[str, dict]]:
    ts, c, rel = G["ts"], G["c"], G["atr_rel"]
    rows = [(f"volatility cap {cap:g}x", r2.vol_cap(sigs, rel, cap)) for cap in (1.75, 2.0, 2.25, 2.5, 3.0)]
    if scores is not None and cut is not None:
        for mult in (1.1, 1.2, 1.35, 1.5):
            rows.append((f"tighter score x{mult}", _tight(sigs, scores, cut * mult)))
    for minutes, thr, sides, label in (
        (30, 0.015, "both", "block both sides after a 1.5% move in 30m"),
        (30, 0.015, "up", "block UP only after a 1.5% drop in 30m"),
        (60, 0.02, "both", "block both sides after a 2% move in 60m"),
        (60, 0.02, "up", "block UP only after a 2% drop in 60m"),
        (15, 0.01, "up", "block UP only after a 1% drop in 15m"),
    ):
        rows.append((label, r2.move_block(sigs, c, minutes, thr, sides)))
    for lo, hi in ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)):
        rows.append((f"only {lo:02d}-{hi:02d} UTC", r2.hours(sigs, ts, lo, hi)))
    rows.append(("only when the 2-hour stretch agrees with a fade", r2.z_agree(sigs, c)))
    return rows


def _tight(sigs: dict, scores: np.ndarray, cut: float) -> dict:
    out = {}
    for j, s in sigs.items():
        out[j] = np.where(np.abs(scores[:, j]) >= cut, s, 0).astype(np.int8)
    return out


def one(G, rule_id: str, scores, cut, end: int) -> dict:
    raw, hold = rv.rule_signal(G, rule_id)
    current = raw
    kept = []
    closest = None
    for _round in range(1, 5):
        base_c = r2.collect(G, current, hold, *r2.CHOOSE)
        base_k = r2.collect(G, current, hold, r2.CHOOSE[1], end)
        ranked = []
        for name, sigs in candidates(G, current, scores, cut):
            st = r2.collect(G, sigs, hold, *r2.CHOOSE)
            dw, dl = r2.removed(base_c, st)
            if st["n"] < base_c["n"] and st["n"] >= 400:
                gap = dl - dw
                if closest is None or gap > closest["gap"]:
                    closest = {"edit": name, "gap": gap, "losses_cut": dl, "wins_cut": dw, "left_n": st["n"], "left_wr": st["wr"]}
            if r2.worth(base_c, st):
                ranked.append((dl - dw, name, sigs))
        ranked.sort(reverse=True)
        if not ranked:
            break
        kept_this = None
        for _gap, name, sigs in ranked[:3]:
            conf = r2.collect(G, sigs, hold, r2.CHOOSE[1], end)
            if r2.worth(base_k, conf):
                cw, cl = r2.removed(base_k, conf)
                kept_this = (name, sigs, {"confirm_losses_cut": cl, "confirm_wins_cut": cw, **conf})
                break
        if kept_this is None:
            break
        name, current, info = kept_this
        kept.append({"edit": name, **info})
    live_c = r2.collect(G, raw, hold, *r2.CHOOSE)
    live_k = r2.collect(G, current, hold, r2.CHOOSE[1], end)
    raw_k = r2.collect(G, raw, hold, r2.CHOOSE[1], end)
    return {
        "rule": rule_id,
        "kept": kept,
        "closest_earlier": closest,
        "live_earlier": live_c,
        "live_later": raw_k,
        "copy_later": live_k,
    }


def main() -> None:
    G = rv.load()
    meta = json.loads((ROOT / ".ot_lab_data" / "sbx_review" / "meta.json").read_text(encoding="utf-8"))
    pack = np.load(ROOT / ".ot_lab_data" / "sbx_review" / "frozen_scores.npz")
    end = int(G["ts"][-1]) + 60
    rules = [r["id"] for r in json.loads((ROOT / "ft_forward_rules_crypto_60s.json").read_text())["rules"]]
    results = []
    for i, rule_id in enumerate(rules, start=1):
        if rule_id in DONE:
            say(f"{i}. {rule_id}  already tested, unchanged")
            continue
        scores, cut, quant = model_of(rule_id, meta["thr"], pack)
        say(f"\n{i}. {rule_id}")
        rec = one(G, rule_id, scores, cut, end)
        results.append(rec)
        if rec["kept"]:
            say("  kept: " + " then ".join(k["edit"] for k in rec["kept"]))
        else:
            c = rec["closest_earlier"]
            if c:
                say(f"  no cut kept. closest dropped {c['losses_cut']} losses and {c['wins_cut']} wins ({c['edit']})")
            else:
                say("  no cut kept")
        live, copy = rec["live_later"], rec["copy_later"]
        say(f"  later live {live['wr']}% / {live['n']} {live['wins']}W {live['losses']}L ${live['dollars']:+.0f}")
        if rec["kept"]:
            say(f"       copy {copy['wr']}% / {copy['n']} {copy['wins']}W {copy['losses']}L ${copy['dollars']:+.0f}")
    OUT.write_text(json.dumps({
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "production_changed": False,
        "precision_rule": "Keep an edit only when it removes more losses than wins on both windows.",
        "already_done": sorted(DONE),
        "results": results,
    }, indent=1), encoding="utf-8")
    say(f"\nwrote {OUT.name}")


if __name__ == "__main__":
    main()
