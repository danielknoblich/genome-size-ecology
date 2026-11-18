"""Small statistics helpers used in several steps."""

import numpy as np


def r2(observed, predicted):
    """R² = share of the variance in `observed` that the prediction explains.
    1 = perfect, 0 = no better than always guessing the mean, < 0 = worse than that."""
    o, p = np.asarray(observed), np.asarray(predicted)
    return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)


def pct(log2_diff):
    """A difference on the log2 scale as a % difference (e.g. 1 -> +100%, -1 -> -50%)."""
    return 100 * (2 ** np.asarray(log2_diff) - 1)


def benjamini_hochberg(p, m=None):
    """Benjamini-Hochberg q-values. `m` = number of tests (default: len(p)); a larger m
    (e.g. counting untested pairs as p = 1) can only make q larger, i.e. more conservative."""
    p = np.asarray(p, dtype=float)
    m = len(p) if m is None else m
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum.accumulate((p[order] * m / np.arange(1, len(p) + 1))[::-1])[::-1]
    return q
