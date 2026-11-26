"""Load local secrets from .env files before settings are read.

Process environment variables win. A value already set in the shell is not
replaced by the file. The subscription key stays in the API process. It is
not sent to the browser.
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

_LOADED = False


def load_env() -> None:
    global _LOADED
    if _LOADED:
        return
    root = Path(__file__).resolve().parents[2]
    # override=False: an exported variable beats the file.
    load_dotenv(root / ".env", override=False)
    load_dotenv(root / "backend" / ".env", override=False)
    _LOADED = True
