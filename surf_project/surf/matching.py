"""Descriptor matching with the Laplacian-sign shortcut and a ratio test."""
import numpy as np


def match_descriptors(desc_a, desc_b, sign_a=None, sign_b=None, ratio=0.8):
    """Nearest-neighbour matching with a distance-ratio test.

    If Laplacian signs are given, a pair is only compared when both points
    have the same contrast type (bright blob on dark ground or the reverse).
    Pairs of opposite sign are never even scored, which in a real index would
    halve the work; here they are masked out of the distance matrix.

    Returns
    -------
    matches : (M, 2) int array of (index_in_a, index_in_b)
    distances : (M,) Euclidean distances of the accepted matches
    comparisons : number of descriptor pairs actually compared
    """
    a = np.asarray(desc_a, dtype=np.float64)
    b = np.asarray(desc_b, dtype=np.float64)
    if len(a) == 0 or len(b) < 2:
        return np.zeros((0, 2), int), np.zeros(0), 0
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2.0 * a @ b.T
    d2 = np.maximum(d2, 0.0)
    if sign_a is not None and sign_b is not None:
        same = np.asarray(sign_a)[:, None] == np.asarray(sign_b)[None, :]
        d2 = np.where(same, d2, np.inf)
        comparisons = int(same.sum())
    else:
        comparisons = d2.size

    order = np.argsort(d2, axis=1)[:, :2]
    rows = np.arange(len(a))
    best = d2[rows, order[:, 0]]
    second = d2[rows, order[:, 1]]
    ok = np.isfinite(best) & (np.sqrt(best) < ratio * np.sqrt(second))
    matches = np.stack([rows[ok], order[ok, 0]], axis=1)
    return matches, np.sqrt(best[ok]), comparisons
