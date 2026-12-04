"""Machine-specific settings (robot computer, model server account), kept outside the repository.

They are read from ~/.config/pglpa/site.json (or the file named by PGLPA_SITE):
    {"pi": "user@host", "pi_host_alias": "...", "llm_key_ssh": "user@host", "llm_key_path": "..."}
"""
from __future__ import annotations

import json
import os
from pathlib import Path

_PATH = Path(os.environ.get("PGLPA_SITE", Path.home() / ".config" / "pglpa" / "site.json"))
SITE: dict = json.loads(_PATH.read_text()) if _PATH.exists() else {}


def get(key: str) -> str:
    if key not in SITE:
        raise KeyError(f"'{key}' is not set in {_PATH}")
    return SITE[key]
