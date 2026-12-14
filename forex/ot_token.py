# AI-Generated Code - 2026-08-28 - Cursor Grok 4.6
"""Forex-only access token. Does not touch ~/ps-docs/.ot_access_token."""

from __future__ import annotations

import time

from forex.config import TOKEN_PATH


def load_token() -> str | None:
    if not TOKEN_PATH.is_file():
        return None
    tok = TOKEN_PATH.read_text(encoding="utf-8").strip()
    return tok or None


def save_token(token: str) -> None:
    TOKEN_PATH.write_text(token.strip() + "\n", encoding="utf-8")
    try:
        TOKEN_PATH.chmod(0o600)
    except OSError:
        pass


def token_exp_unix(token: str) -> float | None:
    try:
        import base64
        import json

        parts = (token or "").split(".")
        if len(parts) < 2:
            return None
        pad = "=" * ((4 - len(parts[1]) % 4) % 4)
        payload = json.loads(base64.urlsafe_b64decode(parts[1] + pad))
        exp = payload.get("exp")
        return float(exp) if exp is not None else None
    except Exception:  # noqa: BLE001
        return None


def is_token_expired(token: str, *, skew_s: float = 60.0) -> bool:
    exp = token_exp_unix(token)
    if exp is None:
        return False
    return time.time() >= (exp - skew_s)
