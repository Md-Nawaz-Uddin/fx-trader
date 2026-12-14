# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Further passes on the sandbox copy of rule 1. The USD runner is not touched.

Starts from the copy already kept: skip the trade when volatility is above
2.5x normal. A new edit is kept only when the trades it removes contain more
losses than wins, on the earlier window and again on the later window.

  nice -n 15 .venv/bin/python -u ft_sandbox_rule1_next.py
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import ft_sandbox_review as rv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ft_sandbox_rule1.json"
RULE = "ml_bins_1m_top1|all|5m|ETHUSD"
PAY = 0.8
CHOOSE = (
    int(datetime(2025, 8, 21, tzinfo=timezone.utc).timestamp()),
    int(datetime(2026, 5, 16, tzinfo=timezone.utc).timestamp()),
)
TOP1 = 3.089301347732544


def say(msg: str = "") -> None:
    print(msg, flush=True)


def vol_cap(sigs: dict, atr_rel: np.ndarray, cap: float) -> dict:
    out = {}
    for j, s in sigs.items():
        with np.errstate(invalid="ignore"):
            out[j] = np.where(atr_rel[:, j] < cap, s, 0).astype(np.int8)
    return out


def move_block(sigs: dict, close: np.ndarray, minutes: int, thr: float, sides: str) -> dict:
    r = np.zeros_like(close)
    r[minutes:] = close[minutes:] / close[:-minutes] - 1.0
    out = {}
    for j, s in sigs.items():
        s2 = s.copy()
        if sides in ("both", "up"):
            s2[(s2 > 0) & (r[:, j] <= -thr)] = 0
        if sides in ("both", "down"):
            s2[(s2 < 0) & (r[:, j] >= thr)] = 0
        out[j] = s2
    return out


def hours(sigs: dict, ts: np.ndarray, lo: int, hi: int) -> dict:
    hour = (ts % 86400) // 3600
    keep = (hour >= lo) & (hour < hi)
    return {j: np.where(keep, s, 0).astype(np.int8) for j, s in sigs.items()}


def tighter(sigs: dict, scores: np.ndarray, mult: float) -> dict:
    cut = TOP1 * mult
    out = {}
    for j, s in sigs.items():
        out[j] = np.where(np.abs(scores[:, j]) >= cut, s, 0).astype(np.int8)
    return out


def z_agree(sigs: dict, close: np.ndarray) -> dict:
    c = close
    # 120-bar z-score. A positive z means the price is high, so a DOWN call agrees with a fade.
    z = np.zeros_like(c)
    for j in range(c.shape[1]):
        s = c[:, j]
        # causal rolling mean/std via cumsum is enough at this length
        x = np.cumsum(np.insert(s, 0, 0.0))
        x2 = np.cumsum(np.insert(s * s, 0, 0.0))
        n = 120
        sm = x[n:] - x[:-n]
        sm2 = x2[n:] - x2[:-n]
        mean = sm / n
        var = np.maximum(sm2 / n - mean * mean, 0.0)
        sd = np.sqrt(var)
        zz = np.zeros(len(s))
        ok = sd > 0
        zz[n - 1:][ok] = (s[n - 1:][ok] - mean[ok]) / sd[ok]
        z[:, j] = zz
    out = {}
    for j, s in sigs.items():
        # Fade agreement: UP only when z is negative, DOWN only when z is positive.
        agree = ((s > 0) & (z[:, j] < 0)) | ((s < 0) & (z[:, j] > 0))
        out[j] = np.where(agree, s, 0).astype(np.int8)
    return out


def collect(G, sigs: dict, hold: int, lo: int, hi: int) -> dict:
    ts, day = G["ts"], G["day"]
    wins = n = 0
    for j, s in sigs.items():
        idx, win = rv.tickets(G, s, j, hold)
        m = (ts[idx] >= lo) & (ts[idx] < hi)
        win = win[m]
        if len(win) == 0:
            continue
        wins += int(win.sum())
        n += int(len(win))
    losses = n - wins
    dollars = wins * PAY - losses
    return {"n": n, "wins": wins, "losses": losses, "wr": None if n == 0 else round(100 * wins / n, 2),
            "dollars": round(dollars, 2)}


def removed(base: dict, new: dict) -> tuple[int, int]:
    return base["wins"] - new["wins"], base["losses"] - new["losses"]


def worth(base: dict, new: dict) -> bool:
    dw, dl = removed(base, new)
    return new["n"] >= 400 and new["n"] < base["n"] and dw >= 0 and dl > dw


def candidates(G, sigs, scores, raw, try_caps: bool) -> list[tuple[str, dict]]:
    ts, c, rel = G["ts"], G["c"], G["atr_rel"]
    rows = []
    if try_caps:
        for cap in (1.75, 2.0, 2.25, 2.5, 3.0):
            rows.append((f"volatility cap {cap:g}x", vol_cap(sigs, rel, cap)))
    for mult in (1.1, 1.2, 1.35, 1.5):
        rows.append((f"tighter than top 1%, x{mult}", tighter(sigs, scores, mult)))
    for minutes, thr, sides, label in (
        (30, 0.015, "both", "block both sides after a 1.5% move in 30m"),
        (30, 0.015, "up", "block UP only after a 1.5% drop in 30m"),
        (60, 0.02, "both", "block both sides after a 2% move in 60m"),
        (60, 0.02, "up", "block UP only after a 2% drop in 60m"),
        (15, 0.01, "up", "block UP only after a 1% drop in 15m"),
    ):
        rows.append((label, move_block(sigs, c, minutes, thr, sides)))
    for lo, hi in ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)):
        rows.append((f"only {lo:02d}-{hi:02d} UTC", hours(sigs, ts, lo, hi)))
    rows.append(("only when the 2-hour stretch agrees with a fade", z_agree(sigs, c)))
    return rows


def main() -> None:
    G = rv.load()
    raw, hold = rv.rule_signal(G, RULE)
    scores = np.load(ROOT / ".ot_lab_data" / "sbx_review" / "frozen_scores.npz")["ml_bins_1m"]
    current = raw
    end = int(G["ts"][-1]) + 60
    history = []
    say(f"{RULE}  starting from the live rule")
    for round_no in range(1, 5):
        base_c = collect(G, current, hold, *CHOOSE)
        base_k = collect(G, current, hold, CHOOSE[1], end)
        say(
            f"\nRound {round_no}  now {base_c['wr']}% / {base_c['n']} earlier,"
            f" {base_k['wr']}% / {base_k['n']} later, ${base_k['dollars']:+.0f}"
        )
        ranked = []
        for name, sigs in candidates(G, current, scores, raw, try_caps=True):
            st = collect(G, sigs, hold, *CHOOSE)
            dw, dl = removed(base_c, st)
            if worth(base_c, st):
                ranked.append((dl - dw, name, sigs, st, dw, dl))
        ranked.sort(reverse=True)
        if not ranked:
            say("  no edit cut more losses than wins on the earlier window")
            break
        kept_this = None
        for _gap, name, sigs, st, dw, dl in ranked[:3]:
            conf = collect(G, sigs, hold, CHOOSE[1], end)
            cw, cl = removed(base_k, conf)
            ok = worth(base_k, conf)
            say(
                f"  {name}: earlier dropped {dl} losses and {dw} wins"
                f" → later {conf['wr']}% / {conf['n']}  dropped {cl} losses and {cw} wins"
                f"  {'KEEP' if ok else 'no'}"
            )
            if ok and kept_this is None:
                kept_this = (name, sigs, conf)
        if kept_this is None:
            say("  none of the top three held up on the later window")
            break
        name, current, conf = kept_this
        history.append({"edit": name, "confirm": conf})
        say(f"  kept: {name}")
    final_c = collect(G, current, hold, *CHOOSE)
    final_k = collect(G, current, hold, CHOOSE[1], end)
    raw_c = collect(G, raw, hold, *CHOOSE)
    raw_k = collect(G, raw, hold, CHOOSE[1], end)
    say("\nRule 1 sandbox copy versus the live rule")
    say(f"  earlier  live {raw_c['wr']}% / {raw_c['n']} {raw_c['wins']}W {raw_c['losses']}L ${raw_c['dollars']:+.0f}")
    say(f"           copy {final_c['wr']}% / {final_c['n']} {final_c['wins']}W {final_c['losses']}L ${final_c['dollars']:+.0f}")
    say(f"  later    live {raw_k['wr']}% / {raw_k['n']} {raw_k['wins']}W {raw_k['losses']}L ${raw_k['dollars']:+.0f}")
    say(f"           copy {final_k['wr']}% / {final_k['n']} {final_k['wins']}W {final_k['losses']}L ${final_k['dollars']:+.0f}")
    prev = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}
    prev.update({
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "rule": RULE,
        "production_changed": False,
        "precision_rule": "Keep an edit only when it removes more losses than wins on both windows.",
        "kept": history,
        "stack": history,
        "final_versus_live": {"choose_live": raw_c, "choose_copy": final_c, "confirm_live": raw_k, "confirm_copy": final_k},
    })
    OUT.write_text(json.dumps(prev, indent=1), encoding="utf-8")
    say(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
