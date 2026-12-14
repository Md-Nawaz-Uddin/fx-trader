# AI-Generated Code - 2026-08-08 - GPT-5.4
"""
Pair performance memory for Fixed Time DEMO.

Learns from recent journal + live session results:
  • Short exact-pair cool after a loss — stops immediate re-taps
  • Bayesian pair ranking — small samples shrink toward the market prior
  • No broad family hard-cools (they blocked almost half the FX universe)

Survives within one process; also reloads last journal rows on import.
"""

from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

JOURNAL_PATH = Path(__file__).resolve().parent / "ft_signal_journal.csv"


@dataclass
class PairMemory:
    """Rolling W/L per ticker."""

    # ticker → deque of "win"/"loss" (newest right)
    history: dict[str, deque[str]] = field(default_factory=dict)
    max_len: int = 12
    # After 2 consecutive losses → longer avoid (legacy cold streak)
    avoid_min_n: int = 2
    avoid_wr_floor: float = 50.0
    avoid_ttl_s: float = 60 * 60.0  # 60 min cool-off for cold streak
    # Aug4 evening: EURUSD/CADJPY/CHFJPY re-tapped losers → sit out after 1L
    loss_cool_s: float = 15 * 60.0
    avoid_until: dict[str, float] = field(default_factory=dict)
    hot_bonus: int = 4
    cold_penalty: int = 10
    # Family cool on any loss in the family (AUD overnight; JPY evening 1W/7L).
    # AUD*+JPY* is 13 of 28 pairs, so a full 45m family block starved the hunter
    # for ~46% of the universe — keep the regime-flip guard but make it short.
    family_cool_substrings: tuple[str, ...] = ()
    family_cool_s: float = 0.0
    # family substring → unix ts. Kept off `avoid_until` so a peer's 45m/60m
    # exact-pair cool can no longer stretch the whole family block.
    family_until: dict[str, float] = field(default_factory=dict)
    # Extra-fragile exact tickers (deep BT + live)
    fragile_tickers: tuple[str, ...] = ("GBPCAD", "GBPNZD", "AUDNZD")
    fragile_substrings: tuple[str, ...] = ()  # families handled above
    fragile_avoid_after: int = 1

    def _is_fragile(self, ticker: str) -> bool:
        t = (ticker or "").upper()
        if t in {x.upper() for x in self.fragile_tickers}:
            return True
        return any(s in t for s in self.fragile_substrings)

    def _family_keys(self, ticker: str) -> list[str]:
        t = (ticker or "").upper()
        return [s for s in self.family_cool_substrings if s in t]

    def _avoid_streak_needed(self, ticker: str) -> int:
        if self._is_fragile(ticker):
            return int(self.fragile_avoid_after)
        return int(self.avoid_min_n)

    def _q(self, ticker: str) -> deque[str]:
        t = (ticker or "").upper()
        if t not in self.history:
            self.history[t] = deque(maxlen=self.max_len)
        return self.history[t]

    def _cool(self, ticker: str, ttl: float) -> None:
        t = (ticker or "").upper()
        if not t:
            return
        until = time.time() + float(ttl)
        prev = self.avoid_until.get(t, 0.0)
        if until > prev:
            self.avoid_until[t] = until

    def _cool_family(self, fam: str) -> None:
        until = time.time() + float(self.family_cool_s)
        if until > self.family_until.get(fam, 0.0):
            self.family_until[fam] = until

    def record(self, ticker: str, result: str) -> str | None:
        """Record win/loss. Returns note if pair enters avoid list."""
        result = (result or "").lower().strip()
        if result not in {"win", "loss"}:
            return None
        t = (ticker or "").upper()
        if not t:
            return None
        self._q(t).append(result)
        note_parts: list[str] = []
        wr, n = self.wr(t)

        if result == "loss":
            # Always cool the exact ticker after a loss (anti re-tap)
            self._cool(t, self.loss_cool_s)
            note_parts.append(
                f"Pair memory: {t} loss-cool ~{int(self.loss_cool_s / 60)}m"
            )
            # Family cool (AUD* / JPY*) — shorter than the exact-pair cool
            for fam in self._family_keys(t):
                self._cool_family(fam)
                note_parts.append(f"cool all {fam}* ~{int(self.family_cool_s / 60)}m")
            if n >= 3 and wr is not None and wr < self.avoid_wr_floor:
                posterior, _ = self.posterior_wr(t)
                note_parts.append(
                    f"{t} cold raw {wr:.0f}%/{n}, posterior {posterior:.0f}% — rank later"
                )

        if result == "win" and t in self.avoid_until:
            self.avoid_until.pop(t, None)
            note_parts.append(f"{t} avoid cleared on win")

        if not note_parts:
            return None
        return " · ".join(note_parts)

    def wr(self, ticker: str) -> tuple[float | None, int]:
        q = list(self._q(ticker))
        if not q:
            return None, 0
        w = q.count("win")
        n = len(q)
        return 100.0 * w / n, n

    def posterior_wr(self, ticker: str) -> tuple[float, int]:
        """Beta-binomial pair estimate, shrunk to a 55% market prior."""
        q = list(self._q(ticker))
        wins = q.count("win")
        n = len(q)
        prior_strength = 8.0
        posterior = (wins + 0.55 * prior_strength) / (n + prior_strength)
        return 100.0 * posterior, n

    def is_avoided(self, ticker: str) -> str | None:
        t = (ticker or "").upper()
        until = self.avoid_until.get(t, 0.0)
        left = int(until - time.time())
        if left > 0:
            wr, n = self.wr(t)
            return (
                f"Pair memory avoid {t} ({left}s left"
                + (f", WR {wr:.0f}%/{n}" if wr is not None else "")
                + ")"
            )
        if t in self.avoid_until and left <= 0:
            self.avoid_until.pop(t, None)
        # Family: recent loss in this family → sit out briefly (regime flip)
        for fam in self.family_cool_substrings:
            if fam not in t:
                continue
            left_f = int(self.family_until.get(fam, 0.0) - time.time())
            if left_f > 0:
                return f"Pair memory avoid {t} ({fam} family cool, {left_f}s)"
        return None

    def score_nudge(self, ticker: str) -> int:
        """Kept for compatibility; setup lanes never alter gates from outcomes."""
        return 0

    def rotate_penalty(self, ticker: str) -> float:
        """Higher = worse; posterior shrinkage prevents low-n overreaction."""
        if self.is_avoided(ticker):
            return 100.0
        posterior, n = self.posterior_wr(ticker)
        confidence = n / (n + 8.0)
        return max(0.0, 55.0 - posterior) * confidence

    def load_from_journal(self, last_n: int = 80) -> int:
        if not JOURNAL_PATH.is_file():
            return 0
        with JOURNAL_PATH.open(newline="", encoding="utf-8") as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r.get("result") in {"win", "loss"}
            ][-last_n:]
        for r in rows:
            self.record(r.get("ticker") or "", r["result"])
        # clear avoids from historical replay (only live results should set avoid)
        self.avoid_until.clear()
        self.family_until.clear()
        # re-apply if last print was a loss (recent loser still cool)
        for t, q in list(self.history.items()):
            if q and q[-1] == "loss":
                self._cool(t, self.loss_cool_s)
        return len(rows)

    def banner(self) -> str:
        avoided = [t for t, u in self.avoid_until.items() if u > time.time()]
        hot = []
        cold = []
        for t, q in self.history.items():
            if len(q) < 3:
                continue
            wr, n = self.wr(t)
            if wr is None:
                continue
            if wr >= 70:
                hot.append(f"{t}:{wr:.0f}%({n})")
            elif wr < 40:
                cold.append(f"{t}:{wr:.0f}%({n})")
        parts = []
        if avoided:
            parts.append("avoid " + ",".join(avoided[:5]))
        if hot:
            parts.append("hot " + ",".join(sorted(hot)[:4]))
        if cold:
            parts.append("cold " + ",".join(sorted(cold)[:4]))
        return "pair-memory: " + (" · ".join(parts) if parts else "warming (need results)")


MEMORY = PairMemory()
MEMORY.load_from_journal()
