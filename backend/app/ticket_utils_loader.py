"""Load v1/ticket_utils.py without copying it into this package."""

from __future__ import annotations

import importlib.util
from functools import lru_cache
from types import ModuleType

from .config import settings


@lru_cache(maxsize=1)
def ticket_utils() -> ModuleType:
    path = settings.ticket_utils
    if not path.is_file():
        raise FileNotFoundError(f"ticket_utils.py not found at {path}")
    spec = importlib.util.spec_from_file_location("v1_ticket_utils", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
