from typing import Literal

import numpy as np

from pythc.decomp.cholesky import AsymMetric, SymMetric

type Mode = Literal['ao', 'ov', 'oo', 'vv', 'mo']

def validate_mode(mode: Mode) -> None:
    if mode not in ("ao", "ov", "oo", "vv", "mo"):
        raise ValueError(f"unsupported fitting mode: {mode!r}")


def _mode_blocks(mode: Mode, n_columns: int, n_occ: int) -> tuple[slice, slice]:
    """Return the left and right orbital blocks selected by ``mode``."""
    validate_mode(mode)

    if mode in ("ao", "mo"):
        return slice(None), slice(None)
    if mode == "oo":
        return slice(None, n_occ), slice(None, n_occ)
    if mode == "vv":
        return slice(n_occ, None), slice(n_occ, None)
    return slice(None, n_occ), slice(n_occ, n_columns)


def mode_metric(mode: Mode, X: np.ndarray, n_occ: int):
    """Build the grid metric for the pair space selected by ``mode``.

    ``None`` is returned when that pair space is empty, which callers use to
    retain the existing zero-rank fallback for spin channels without
    occupation.
    """
    left, right = _mode_blocks(mode, X.shape[1], n_occ)
    if X[:, left].shape[1] == 0 or X[:, right].shape[1] == 0:
        return None
    if mode == "ov":
        return AsymMetric(X[:, left], X[:, right])
    return SymMetric(X[:, left])


def mode_pair_kernel(mode: Mode, X_a: np.ndarray, X_b: np.ndarray, n_occ: int) -> np.ndarray:
    """Return the pair kernel between two collocation matrices for ``mode``."""
    left, right = _mode_blocks(mode, X_a.shape[1], n_occ)
    if X_a[:, left].shape[1] == 0 or X_a[:, right].shape[1] == 0:
        return np.zeros((X_a.shape[0], X_b.shape[0]))

    if mode == "ov":
        return (X_a[:, left] @ X_b[:, left].T) * (X_a[:, right] @ X_b[:, right].T)
    return (X_a[:, left] @ X_b[:, left].T) ** 2

