"""Production default-OFF DreaMS-Ana v2 spectral analogue retrieval & chemistry-verified affinity module.

Zero imports from `pipeline.results.*` or `legacy-pipeline` — safe for offline Kaggle `code.zip`.
"""
from __future__ import annotations

from pipeline.dreams_ana.prod_scorer import (
    CACHE_KEY,
    VERSION,
    apply_mode_dreams_ana,
)

__all__ = ["CACHE_KEY", "VERSION", "apply_mode_dreams_ana"]
