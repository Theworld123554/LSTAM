from __future__ import annotations

from typing import Any, Optional


def cfg_get(cfg: Any, new_key: str, legacy_key: Optional[str] = None, default=None):
    """
    Read config with backward-compatible key fallback.

    - Prefers `new_key` if present.
    - Falls back to `legacy_key` if provided and present.
    - Returns `default` otherwise.
    """
    if hasattr(cfg, new_key):
        return getattr(cfg, new_key)
    if legacy_key and hasattr(cfg, legacy_key):
        return getattr(cfg, legacy_key)
    return default


def cfg_require(cfg: Any, key: str):
    """Read required config key or raise a clear error."""
    if not hasattr(cfg, key):
        raise AttributeError(f"Missing required config key: {key}")
    return getattr(cfg, key)

