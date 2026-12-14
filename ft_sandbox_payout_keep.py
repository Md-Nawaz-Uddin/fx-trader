# AI-Generated Code - 2026-12-07 - Grok 4.7
"""Keep the Fixed Time payout logger on a live token.

Read-only. Spawns ft_sandbox_index_payout.py, which calls pick_token() once
at start. When either token file changes, or the token pick_token() would
return is no longer the one the child was started with, this stops that
child and starts another so the new process reads the file again.

Never prints the token. Never sends an order. Never selects an account.

  nice -n 15 .venv/bin/python -u ft_sandbox_payout_keep.py
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ft_data_backfill import TOKEN_PATHS, pick_token

ROOT = Path(__file__).resolve().parent
LOG = ROOT / ".ot_lab_data" / "60s_index" / "payout_logger.out"
CHILD = [sys.executable, "-u", str(ROOT / "ft_sandbox_index_payout.py")]
POLL_S = 15.0


def utc(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def say(msg: str) -> None:
    print(f"{utc()} {msg}", flush=True)


def token_id() -> str:
    """Identity of the token pick_token() would hand out. Empty if none."""
    tok = pick_token()
    if not tok:
        return ""
    return hashlib.sha256(tok.encode("utf-8")).hexdigest()[:16]


def file_stamp() -> tuple:
    out = []
    for path in TOKEN_PATHS:
        if path.is_file():
            st = path.stat()
            out.append((str(path), st.st_mtime_ns, st.st_size))
        else:
            out.append((str(path), 0, 0))
    return tuple(out)


def spawn() -> subprocess.Popen:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    fh = LOG.open("a", encoding="utf-8")
    proc = subprocess.Popen(
        CHILD,
        cwd=ROOT,
        stdout=fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    say(f"payout logger started pid {proc.pid}")
    return proc


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(25):
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


def main() -> None:
    say("payout keep alive")
    proc: subprocess.Popen | None = None
    seen_id = ""
    seen_files = None
    stopping = False

    def shutdown(signum, _frame) -> None:
        nonlocal stopping
        stopping = True
        say(f"signal {signum}, stopping child")
        if proc is not None:
            stop(proc)
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    while not stopping:
        files = file_stamp()
        ident = token_id()
        dead = proc is not None and proc.poll() is not None
        changed = ident != seen_id or files != seen_files
        need = proc is None or dead or changed
        if need:
            if not ident:
                say("no unexpired token on disk — waiting")
                if proc is not None and proc.poll() is None:
                    stop(proc)
                    proc = None
                seen_id, seen_files = "", files
            else:
                if proc is not None and proc.poll() is None:
                    why = "token file changed" if files != seen_files or ident != seen_id else "child exited"
                    say(f"{why} — restarting payout logger")
                    stop(proc)
                elif proc is not None:
                    say("payout logger exited — restarting")
                proc = spawn()
                seen_id, seen_files = ident, files
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()
