# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Large-sample check of the sandbox edits that beat their parent.

The 63% holdout readings used a few hundred trades. This scores the same
four edits on every bar we have, in 30-day blocks, and asks whether 70%
is still inside the confidence range. One further edit is tried on top:
the session cut plus the volatility ceiling. It is kept only when discovery
and validation both rise. The full history is the report, not a place to
pick a new slice.

Does not place trades and does not edit the locked list.

  .venv/bin/python ft_sandbox_large.py
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np

import ft_sandbox as sb
import ft_sandbox_finetune as ft
import ft_strategy_lab as lab

OUT = sb.ROOT / "ft_sandbox_large.json"
BLOCK = 30  # days
Z95 = 1.96


def _wilson(wins: float, n: float, z: float = Z95) -> tuple[float, float]:
    lo = lab.wilson_lower(wins, n, z)
    hi = 1.0 - lab.wilson_lower(n - wins, n, z)
    return 100 * lo, 100 * hi


def _z_vs(wr_pct: float, n: float, target: float) -> float:
    if n <= 0:
        return 0.0
    p = wr_pct / 100.0
    return (p - target) / (target * (1.0 - target) / n) ** 0.5


def _mask(sig: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return np.where(keep, sig, 0).astype(np.int8)


def main() -> None:
    t0 = time.time()
    ctx = ft._prep()
    g, pairs = ctx["g"], ctx["pairs"]
    hour = ((g["ts"] % 86400) // 3600).astype(np.int16)
    asia, ny = (hour >= 0) & (hour < 8), (hour >= 16) & (hour < 24)
    built = {}
    for j in range(3):
        ind = lab.pair_indicators(j)
        built[j] = {
            "sig": lab.pair_signals(j, ind),
            "filt": lab.pair_filters(ind),
            "rel": ind["atr_rel"].to_numpy(dtype=float),
        }
        sb._say(f"  {pairs[j]} signals ready")

    reg = json.loads((sb.ROOT / "ft_forward_rules_crypto_60s.json").read_text(encoding="utf-8"))
    by_id = {}
    for r in reg["rules"]:
        rule, filt, expiry, group = r["id"].split("|")
        inv = rule.endswith("~inv")
        name = rule.removesuffix("~inv")
        hold = int(expiry.removesuffix("m"))
        idxs = tuple(range(3)) if group == "ALL" else (pairs.index(group),)
        fi = lab.FILTERS.index(filt)
        sigs = {j: ft._parent_signal(built[j]["sig"][name], inv, built[j]["filt"][fi]) for j in idxs}
        by_id[r["id"]] = {"hold": hold, "idxs": idxs, "sigs": sigs, "rel_ok": {
            j: np.isfinite(built[j]["rel"]) & (built[j]["rel"] < ft.VOL_CAP) for j in idxs
        }}

    edits = {
        "z120 10m Asia": ("z120_snap3.0|all|10m|ALL", asia, False),
        "donchian 5m Asia": ("donch_break_240~inv|vol_hi|5m|ALL", asia, False),
        "z120 5m New York": ("z120_snap3.0|vol_hi|5m|ALL", ny, False),
        "ETH bins vol cap": ("ml_bins_5m_top5|vol_hi|5m|ETHUSD", None, True),
    }

    def materialise(key: str, extra_cap: bool) -> dict:
        pid, clock, cap = edits[key]
        src = by_id[pid]
        sigs = {}
        for j in src["idxs"]:
            keep = np.ones(len(g["ts"]), bool)
            if clock is not None:
                keep &= clock
            if cap or extra_cap:
                keep &= src["rel_ok"][j]
            sigs[j] = _mask(src["sigs"][j], keep)
        day, win = ft._outcomes(sigs, src["hold"], src["idxs"], g["day"])
        return {"parent": pid, "day": day, "win": win}

    def window(rec: dict, lo: int, hi: int) -> dict:
        return ft._stats(rec["day"], rec["win"], lo, hi, max(hi - lo, 1))

    d0, d_start = 0, ctx["d_start"]
    d1, d2, d_freeze = ctx["d1"], ctx["d2"], ctx["d_freeze"]
    d_end = int(g["day"].max()) + 1
    # Older bars plus the holdout: neither was used to choose the session or the cap.
    def exam_mask(day: np.ndarray) -> np.ndarray:
        return ((day >= d0) & (day < d_start)) | ((day >= d2) & (day < d_freeze + 1))

    rows = []
    sb._say("\nFull history, then the exam only (older 220 days + 50-day holdout)")
    sb._say("  95% range is the Wilson interval. 'vs 70%' is how many standard errors below a 70% rule.")
    made = {name: materialise(name, False) for name in edits}
    for name, rec in made.items():
        all_st = window(rec, d0, d_end)
        ex = exam_mask(rec["day"])
        n = int(ex.sum())
        w = float(rec["win"][ex].sum()) if n else 0.0
        wr = 100.0 * w / n if n else 0.0
        lo, hi = _wilson(w, n) if n else (0.0, 0.0)
        whole_lo, whole_hi = _wilson(all_st["wins"], all_st["n"]) if all_st["n"] else (0.0, 0.0)
        line = {
            "id": name, "parent": rec["parent"],
            "all_n": all_st["n"], "all_wr": all_st["wr"],
            "all_lo": round(whole_lo, 2), "all_hi": round(whole_hi, 2),
            "exam_n": n, "exam_wins": int(w), "exam_wr": round(wr, 2),
            "exam_lo": round(lo, 2), "exam_hi": round(hi, 2),
            "z_vs_70": round(_z_vs(wr, n, 0.70), 2),
        }
        rows.append(line)
        sb._say(
            f"  {name:<22} all {all_st['wr']:.1f}%/{all_st['n']}  [{whole_lo:.1f}-{whole_hi:.1f}]"
            f"   exam {wr:.1f}%/{n}  [{lo:.1f}-{hi:.1f}]   vs 70% z {line['z_vs_70']}"
        )

    sb._say("\nExam window in 30-day blocks — a hot block is not the rule")
    blocks = []
    span = d_freeze + 1
    for name, rec in made.items():
        sb._say(f"  {name}")
        for lo in list(range(0, d_start, BLOCK)) + list(range(d2, span, BLOCK)):
            hi = min(lo + BLOCK, d_start if lo < d_start else span)
            st = window(rec, lo, hi)
            if st["n"] < 30:
                continue
            t_lo = int(g["ts"][np.searchsorted(g["day"], lo, side="left")])
            label = datetime.fromtimestamp(t_lo, timezone.utc).strftime("%Y-%m-%d")
            hot = st["wr"] >= 70
            sb._say(f"    {label}  {st['wr']:5.1f}%/{st['n']:<4}" + ("  ← touches 70 on this block only" if hot else ""))
            blocks.append({"rule": name, "from": label, "n": st["n"], "wr": st["wr"]})

    sb._say("\nNext edit — session cut plus the 2.5× volatility ceiling.")
    sb._say("  Kept only if discovery and validation both beat the session cut by 0.5pp.")
    d_mid = ctx["d_mid"]
    stacked = []
    for name in ("z120 10m Asia", "donchian 5m Asia", "z120 5m New York"):
        base = made[name]
        both = materialise(name, True)
        disc_b, val_b = window(base, d_start, d1), window(base, d1, d2)
        disc_s, val_s = window(both, d_start, d1), window(both, d1, d2)
        ok = (
            disc_s["n"] >= 150 and val_s["n"] >= 60
            and disc_s["wr"] >= disc_b["wr"] + ft.BEAT and val_s["wr"] >= val_b["wr"] + ft.BEAT
        )
        ex = exam_mask(both["day"])
        n = int(ex.sum())
        w = float(both["win"][ex].sum()) if n else 0.0
        wr = 100.0 * w / n if n else 0.0
        lo, hi = _wilson(w, n) if n else (0.0, 0.0)
        sb._say(
            f"  {'KEEP' if ok else 'drop'} {name} + vol cap   "
            f"disc {disc_s['wr']:.1f}%/{disc_s['n']} (was {disc_b['wr']:.1f})  "
            f"val {val_s['wr']:.1f}%/{val_s['n']} (was {val_b['wr']:.1f})"
            + (f"   exam {wr:.1f}%/{n} [{lo:.1f}-{hi:.1f}]" if ok else "")
        )
        stacked.append({
            "id": name + " + vol cap", "kept": ok,
            "disc": disc_s["wr"], "disc_n": disc_s["n"], "val": val_s["wr"], "val_n": val_s["n"],
            "parent_disc": disc_b["wr"], "parent_val": val_b["wr"],
            "exam_wr": round(wr, 2) if ok else None, "exam_n": n if ok else None,
            "exam_lo": round(lo, 2) if ok else None, "exam_hi": round(hi, 2) if ok else None,
        })

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Large-sample check. 70% is rejected when z_vs_70 is below -2. Production was not modified.",
        "rules": rows,
        "blocks": blocks,
        "stacked_vol_cap": stacked,
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    sb._say(f"wrote {OUT.name} in {report['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
