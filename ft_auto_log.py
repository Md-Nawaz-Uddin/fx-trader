# AI-Generated Code - 2026-08-01 - Composer
"""
Append-only log for DEMO auto-trade accuracy tests.

Writes one JSON object per line to ft_auto_trade.jsonl so overnight
sessions can be reviewed for filter improvements (win rate by score,
pair, direction, skips, errors).
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOG_PATH = Path(__file__).resolve().parent / "ft_auto_trade.jsonl"

_lock = threading.Lock()


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def auto_log(event: str, **fields: Any) -> None:
    """Append a structured event (thread-safe)."""
    row = {"ts_utc": _ts(), "event": event, **fields}
    line = json.dumps(row, ensure_ascii=True, default=str)
    with _lock:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def summarize_auto_log(limit: int = 5000) -> dict[str, Any]:
    """Quick stats from the auto log (last `limit` lines)."""
    if not LOG_PATH.is_file():
        return {"file": str(LOG_PATH), "lines": 0}
    placed = wins = losses = skips = errors = 0
    by_action: dict[str, list[int]] = {"UP": [0, 0], "DOWN": [0, 0]}
    with LOG_PATH.open(encoding="utf-8") as f:
        lines = f.readlines()[-limit:]
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        ev = row.get("event")
        if ev == "place_ok":
            placed += 1
        elif ev == "place_skip":
            skips += 1
        elif ev == "result":
            r = str(row.get("result") or "").lower()
            raw_act = str(row.get("action") or row.get("direction") or "").lower()
            act = "UP" if raw_act in {"up", "u"} else "DOWN" if raw_act in {"down", "d"} else ""
            if r == "win":
                wins += 1
                if act in by_action:
                    by_action[act][0] += 1
            elif r == "loss":
                losses += 1
                if act in by_action:
                    by_action[act][1] += 1
        elif ev in {"error", "crash", "refused"}:
            errors += 1
    n = wins + losses
    up_n = by_action["UP"][0] + by_action["UP"][1]
    down_n = by_action["DOWN"][0] + by_action["DOWN"][1]
    return {
        "file": LOG_PATH.name,
        "lines": len(lines),
        "place_ok": placed,
        "place_skip": skips,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round(100.0 * wins / n, 1) if n else None,
        "errors": errors,
        "up_wl": f"{by_action['UP'][0]}/{up_n}" if up_n else "—",
        "down_wl": f"{by_action['DOWN'][0]}/{down_n}" if down_n else "—",
    }
