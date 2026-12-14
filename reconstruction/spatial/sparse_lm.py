"""Thin re-export shim: the sparse LM solver's canonical home is
``engine.core.sparse_linalg`` (both perception and reconstruction may
import engine.core). This module keeps the historical import path
working; no algorithm change.
"""

from engine.core.sparse_linalg import LMResult, _rho_and_weight, solve_sparse_lm

__all__ = ["LMResult", "_rho_and_weight", "solve_sparse_lm"]
