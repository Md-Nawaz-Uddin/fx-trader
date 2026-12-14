# AI-Generated Code - 2026-12-05 - Grok 4.7
"""
Fine-tune the locked crypto rules inside the sandbox.

Each change is a copy of one production rule with one edit. The edit is kept
only when it beats that rule on data the edit was not fitted on. The holdout
and the older 220 days are opened after that decision, once.

Does not place trades and does not edit the locked list or the frozen models.

  .venv/bin/python ft_sandbox_finetune.py
"""

from __future__ import annotations

import json
import pickle
import time
import warnings
from datetime import datetime, timezone

import numpy as np

import ft_sandbox as sb
import ft_strategy_lab as lab

OUT = sb.ROOT / "ft_sandbox_finetune.json"
BEAT = 0.5  # percentage points a change must add, on the confirm window and on validation
HOUR_MIN_N = 20
HOUR_MIN_KEEP, HOUR_MAX_KEEP = 6, 18
SESSIONS = (("asia", 0, 8), ("london", 8, 16), ("ny", 16, 24))
VOL_CAP = 2.5  # atr relative to its own 4-hour median; the lab's vol filter has no ceiling


def _fmt(st: dict) -> str:
    return f"{st['wr']:.1f}%/{st['n']}"


def _prep() -> dict:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    hashes = {name: sb._sha(sb.ROOT / name) for name in sb.PROD_FILES}
    g = lab.load_grid(60, None, 86400, "crypto")
    with lab.frozen_path("crypto", 60).open("rb") as fh:
        frozen = pickle.load(fh)
    lab._G.clear()
    lab._G.update(g)
    g = lab._G
    pairs = [p.replace("_OTC", "") for p in g["pairs"]]
    if pairs != ["Bitcoin", "ETHUSD", "LTCUSD"]:
        raise SystemExit(f"expected the three cryptos, found {pairs}")
    d_start = int(g["day"][np.searchsorted(g["ts"], frozen["data_start_ts"])])
    d1 = int(g["day"][np.searchsorted(g["ts"], frozen["discovery_end_ts"])])
    d_freeze = int(g["day"][np.searchsorted(g["ts"], frozen["freeze_ts"])])
    d2 = d1 + 51
    if d1 - d_start != 100 or (d_freeze + 1) - d2 != 50:
        raise SystemExit("split does not match the lab that locked production")
    d_mid = d_start + 50
    g.update({
        "D": int(g["day"].max()) + 1, "d1": d1, "d2": d2,
        "horizons": lab.HORIZONS_BY_SIZE[60], "xfeat": lab.cross_pair_features(g),
    })
    g["ml_h"] = sorted({0, min(3, len(g["horizons"]) - 1), min(4, len(g["horizons"]) - 1), min(6, len(g["horizons"]) - 1)})
    sb._say("features and the frozen production models…")
    parts = [lab._feature_worker(j) for j in range(3)]
    if parts[0][1] != frozen["features"]:
        raise SystemExit("feature list changed — refusing to score against the production models")
    x_all = np.concatenate([p[2] for p in parts])
    scores, thr = {}, {}
    for name, m in frozen["models"].items():
        sc = lab._ml_raw_score(m["kind"], m["params"], x_all) - np.float32(m["median"])
        scores[name] = sc.reshape(3, len(g["ts"])).T.astype(np.float32)
        thr[name] = m["thr"]
    g["ml_scores"], g["ml_thr"] = scores, thr
    g["horizons"] = (5, 10, 15)
    return {
        "g": g, "pairs": pairs, "frozen_scores": scores, "hashes": hashes,
        "d_start": d_start, "d_mid": d_mid, "d1": d1, "d2": d2, "d_freeze": d_freeze,
        "D": g["D"],
    }


def _parent_signal(raw: np.ndarray, inv: bool, filt: np.ndarray) -> np.ndarray:
    sig = (-raw if inv else raw).astype(np.int8)
    sig[sig != 0] = np.sign(sig[sig != 0]).astype(np.int8)
    return np.where(filt, sig, 0).astype(np.int8)


def _outcomes(sigs: dict[int, np.ndarray], hold: int, idxs: tuple[int, ...], day: np.ndarray):
    days, wins = [], []
    for j in idxs:
        sig = sigs[j]
        ok, diff = sb._labels(j, hold)
        base = np.flatnonzero(sig)
        if len(base) == 0:
            continue
        base = base[ok[base]]
        if len(base) == 0:
            continue
        idx = lab._thin(base, hold)
        move = diff[idx] * sig[idx]
        keep = move != 0
        if not np.any(keep):
            continue
        days.append(day[idx[keep]])
        wins.append(move[keep] > 0)
    if not days:
        return np.zeros(0, np.int32), np.zeros(0, bool)
    return np.concatenate(days).astype(np.int32), np.concatenate(wins)


def _stats(day: np.ndarray, win: np.ndarray, lo: int, hi: int, n_days: int) -> dict:
    m = (day >= lo) & (day < hi) if len(day) else np.zeros(0, bool)
    width = int(day.max()) + 1 if len(day) else hi
    width = max(width, hi)
    if len(day) == 0 or not np.any(m):
        n_day = np.zeros(width)
        w_day = np.zeros(width)
    else:
        n_day = np.bincount(day[m], minlength=width).astype(np.float64)
        w_day = np.bincount(day[m], weights=win[m].astype(np.float64), minlength=width)
    return sb._window(n_day, w_day, slice(lo, hi), n_days)


def main() -> None:
    t0 = time.time()
    ctx = _prep()
    g, pairs = ctx["g"], ctx["pairs"]
    d_start, d_mid, d1, d2 = ctx["d_start"], ctx["d_mid"], ctx["d1"], ctx["d2"]
    d_freeze, n_forward = ctx["d_freeze"], int(g["day"].max()) + 1
    hour = ((g["ts"] % 86400) // 3600).astype(np.int16)
    disc_a = (g["day"] >= d_start) & (g["day"] < d_mid)
    reg = json.loads((sb.ROOT / "ft_forward_rules_crypto_60s.json").read_text(encoding="utf-8"))
    weakest = min(min(r["disc_wr"], r["val_wr"], r["hold_wr"]) for r in reg["rules"])

    built = {}
    for j in range(3):
        ind = lab.pair_indicators(j)
        built[j] = {
            "sig": lab.pair_signals(j, ind),
            "filt": lab.pair_filters(ind),
            "rel": ind["atr_rel"].to_numpy(dtype=float),
        }
        sb._say(f"  {pairs[j]} signals ready")

    parents = []
    for r in reg["rules"]:
        rule, filt, expiry, group = r["id"].split("|")
        inv = rule.endswith("~inv")
        name = rule.removesuffix("~inv")
        hold = int(expiry.removesuffix("m"))
        idxs = tuple(range(3)) if group == "ALL" else (pairs.index(group),)
        fi = lab.FILTERS.index(filt)
        sigs = {
            j: _parent_signal(built[j]["sig"][name], inv, built[j]["filt"][fi]) for j in idxs
        }
        day, win = _outcomes(sigs, hold, idxs, g["day"])
        parents.append({
            "id": r["id"], "name": name, "inv": inv, "filt": filt, "hold": hold,
            "group": group, "idxs": idxs, "sigs": sigs, "day": day, "win": win,
            "ml": name.startswith("ml_"),
            "fit": _stats(day, win, d_start, d_mid, 50),
            "confirm": _stats(day, win, d_mid, d1, 50),
            "disc": _stats(day, win, d_start, d1, 100),
            "val": _stats(day, win, d1, d2, 51),
        })

    def child_stats(sigs: dict[int, np.ndarray], hold: int, idxs: tuple[int, ...]) -> dict:
        day, win = _outcomes(sigs, hold, idxs, g["day"])
        return {
            "day": day, "win": win,
            "fit": _stats(day, win, d_start, d_mid, 50),
            "confirm": _stats(day, win, d_mid, d1, 50),
            "disc": _stats(day, win, d_start, d1, 100),
            "val": _stats(day, win, d1, d2, 51),
        }

    def beats(child: dict, parent: dict, confirm_key: str, n_confirm: int, n_val: int) -> bool:
        c, v = child[confirm_key], child["val"]
        return (
            c["n"] >= n_confirm and v["n"] >= n_val
            and c["wr"] >= parent[confirm_key]["wr"] + BEAT and c["wr"] >= sb.BE_PCT
            and v["wr"] >= parent["val"]["wr"] + BEAT and v["wr"] >= sb.BE_PCT
        )

    qualified: list[dict] = []

    def consider(family: str, label: str, parent: dict | None, stats: dict, ok: bool, note: str) -> None:
        mark = "KEEP" if ok else "drop"
        base = ""
        if parent is not None:
            key = "confirm" if family in ("hour", "tighter") else "disc"
            base = f"  parent { _fmt(parent[key]) } / val {_fmt(parent['val'])}"
        sb._say(f"  {mark:<4} {label:<52} {_fmt(stats['disc'])} disc  {_fmt(stats['val'])} val{base}  {note}")
        if ok:
            qualified.append({"family": family, "id": label, "parent": None if parent is None else parent["id"], "stats": stats})

    sb._say("\nBaseline — the 12 production rules, copied, not yet changed")
    sb._say("  win rate is fit-half / confirm-half / validation. Holdout stays closed.")
    for p in parents:
        sb._say(f"  {p['id']:<44} {_fmt(p['fit']):>12}  {_fmt(p['confirm']):>12}  {_fmt(p['val']):>12}")

    sb._say("\n1. Session cut — same signal, one 8-hour block. Must beat the parent by 0.5pp on discovery and validation.")
    for p in parents:
        for sess, lo, hi in SESSIONS:
            sigs = {j: np.where((hour >= lo) & (hour < hi), p["sigs"][j], 0).astype(np.int8) for j in p["idxs"]}
            st = child_stats(sigs, p["hold"], p["idxs"])
            consider("session", f"{p['id']} @{sess}", p, st, beats(st, p, "disc", 150, 60), "")

    sb._say("\n2. Hour cut — hours chosen on the fit half only (n>=20 and at least the parent's fit-half win rate).")
    sb._say("  A cut is kept only when the other discovery half and validation both rise by 0.5pp.")
    for p in parents:
        fit_hours, fit_wins, kept_hours = [], [], []
        for j in p["idxs"]:
            sig = p["sigs"][j]
            ok, diff = sb._labels(j, p["hold"])
            base = np.flatnonzero(sig)
            if len(base) == 0:
                continue
            base = base[ok[base]]
            idx = lab._thin(base, p["hold"]) if len(base) else base
            if len(idx) == 0:
                continue
            move = diff[idx] * sig[idx]
            take = (move != 0) & disc_a[idx]
            fit_hours.append(hour[idx[take]])
            fit_wins.append(move[take] > 0)
        if fit_hours:
            fh, fw = np.concatenate(fit_hours), np.concatenate(fit_wins)
            for h in range(24):
                sel = fh == h
                n = int(sel.sum())
                wr = 100.0 * float(fw[sel].mean()) if n else 0.0
                if n >= HOUR_MIN_N and wr >= p["fit"]["wr"]:
                    kept_hours.append(h)
        note = f"kept {len(kept_hours)} hours"
        if not (HOUR_MIN_KEEP <= len(kept_hours) <= HOUR_MAX_KEEP):
            sb._say(f"  drop {p['id']} @hours   {note} — outside {HOUR_MIN_KEEP}-{HOUR_MAX_KEEP}, not a cut")
            continue
        allow = np.isin(hour, np.array(kept_hours, dtype=np.int16))
        sigs = {j: np.where(allow, p["sigs"][j], 0).astype(np.int8) for j in p["idxs"]}
        st = child_stats(sigs, p["hold"], p["idxs"])
        consider("hour", f"{p['id']} @hours {kept_hours}", p, st, beats(st, p, "confirm", 80, 60), note)

    sb._say("\n3. Volatility ceiling — drop the parent signal when atr is above 2.5x its recent median.")
    for p in parents:
        sigs = {
            j: np.where(np.isfinite(built[j]["rel"]) & (built[j]["rel"] < VOL_CAP), p["sigs"][j], 0).astype(np.int8)
            for j in p["idxs"]
        }
        st = child_stats(sigs, p["hold"], p["idxs"])
        consider("vol_cap", f"{p['id']} atr<2.5", p, st, beats(st, p, "disc", 200, 80), "")

    sb._say("\n4. Tighter model cut — one step past the parent's quantile, threshold fit on the fit half only.")
    for p in parents:
        if not p["ml"] or p["inv"]:
            continue
        model, quant = p["name"].rsplit("_", 1)
        q = {"top5": 0.98, "top1": 0.995}.get(quant)
        if q is None or model not in g["ml_scores"]:
            continue
        sc = g["ml_scores"][model]
        sample = np.abs(sc[disc_a][:, list(p["idxs"])]).ravel()
        cut = float(np.quantile(sample, q))
        sigs = {}
        fi = lab.FILTERS.index(p["filt"])
        for j in p["idxs"]:
            raw = lab._sig(sc[:, j] > cut, sc[:, j] < -cut)
            sigs[j] = np.where(built[j]["filt"][fi], raw, 0).astype(np.int8)
        st = child_stats(sigs, p["hold"], p["idxs"])
        consider("tighter", f"{p['id']} → top {100 * (1 - q):.1f}%", p, st, beats(st, p, "confirm", 80, 60), f"cut {cut:.3f}")

    sb._say("\n5. Agreement of the locked rules — trade when 2 or 3 of them agree and none disagree.")
    for k in (2, 3):
        for group, idxs in (
            ("Bitcoin", (0,)), ("ETHUSD", (1,)), ("LTCUSD", (2,)), ("ALL", (0, 1, 2))
        ):
            sigs = {}
            for j in idxs:
                cols = [p["sigs"][j] for p in parents if j in p["idxs"]]
                sigs[j] = sb._agree(cols, k)
            for hold in (5, 10):
                st = child_stats(sigs, hold, idxs)
                ok = (
                    st["disc"]["n"] >= 200 and st["val"]["n"] >= 80
                    and st["disc"]["wr"] >= 57.0 and st["val"]["wr"] >= 57.0
                )
                consider("agree", f"locked agree{k}|{hold}m|{group}", None, st, ok, "bar is 57% on discovery and validation")

    sb._say(f"\nExam — {len(qualified)} change(s) earned a look at the holdout and the older 220 days")
    capable = []
    for q in qualified:
        st = q["stats"]
        hold = _stats(st["day"], st["win"], d2, d_freeze + 1, 50)
        back = _stats(st["day"], st["win"], 0, d_start, d_start)
        fwd = _stats(st["day"], st["win"], d_freeze + 1, n_forward, max(n_forward - (d_freeze + 1), 1))
        parent = next((p for p in parents if p["id"] == q["parent"]), None)
        parent_hold = None if parent is None else _stats(parent["day"], parent["win"], d2, d_freeze + 1, 50)
        # Hour and tighter cuts were fitted on the first discovery half, so that half does not count.
        left = st["confirm"] if q["family"] in ("hour", "tighter") else st["disc"]
        worst = min(left["wr"], st["val"]["wr"], hold["wr"])
        upgrade = parent_hold is not None and hold["wr"] >= parent_hold["wr"] and back["wr"] >= sb.BE_PCT
        prod_ok = (
            hold["n"] >= 200 and hold["wr"] >= sb.BE_PCT and hold["z"] >= 2.0
            and back["n"] >= 200 and back["wr"] >= sb.BE_PCT
            and worst > weakest
            and (parent is None or upgrade)
        )
        q.update(hold=hold, back=back, forward=fwd, worst=round(worst, 2), prod_capable=prod_ok)
        versus = ""
        if parent_hold is not None:
            versus = f"  parent hold {_fmt(parent_hold)}"
        sb._say(
            f"  {'ADD' if prod_ok else 'no':<4} {q['id']}"
            f"  hold {_fmt(hold)} z {hold['z']:.2f}  older {_fmt(back)}  forward {_fmt(fwd)}"
            f"{versus}  worst {worst:.1f}"
        )
        if prod_ok:
            capable.append(q["id"])

    if not capable:
        sb._say("  no sandbox change is strong enough to add beside the locked rules")
    same = {name: sb._sha(sb.ROOT / name) == digest for name, digest in ctx["hashes"].items()}
    if not all(same.values()):
        raise SystemExit(f"a production file changed during the run: {same}")

    def slim(st: dict) -> dict:
        return {k: st[k] for k in ("n", "wr", "z", "ev_per_1")}

    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Sandbox fine-tune of copies of the locked rules. Production was not modified.",
        "beat_margin_pp": BEAT,
        "weakest_locked_worst3": weakest,
        "parents": [
            {"id": p["id"], "fit": slim(p["fit"]), "confirm": slim(p["confirm"]), "disc": slim(p["disc"]), "val": slim(p["val"])}
            for p in parents
        ],
        "qualified": [
            {
                "id": q["id"], "family": q["family"], "parent": q["parent"], "prod_capable": q["prod_capable"],
                "worst": q["worst"],
                "disc": slim(q["stats"]["disc"]), "confirm": slim(q["stats"]["confirm"]), "val": slim(q["stats"]["val"]),
                "hold": slim(q["hold"]), "back": slim(q["back"]), "forward": slim(q["forward"]),
            }
            for q in qualified
        ],
        "prod_capable": capable,
        "prod_files_unchanged": same,
        "runtime_s": round(time.time() - t0, 1),
    }
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    sb._say(f"wrote {OUT.name} in {report['runtime_s']:.0f}s · production hashes unchanged")


if __name__ == "__main__":
    main()
