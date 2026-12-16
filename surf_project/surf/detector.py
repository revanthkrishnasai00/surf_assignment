"""Fast-Hessian interest point detector.

Steps
-----
1. Approximate the Gaussian second derivatives Lxx, Lyy, Lxy with box
   filters Dxx, Dyy, Dxy evaluated on the integral image.
2. Build the scale space by *growing the filter* (9, 15, 21, 27, ...)
   instead of shrinking the image.
3. Score each sample with det(H) ~= Dxx*Dyy - (0.9*Dxy)^2.
4. Keep samples that beat a threshold and all 26 neighbours in a 3x3x3
   block (position x position x scale).
5. Refine position and scale with a quadratic (second order Taylor) fit.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter

from .integral import box_sum


@dataclass
class Keypoint:
    x: float          # column (sub-pixel)
    y: float          # row (sub-pixel)
    scale: float      # s = 1.2 * L / 9
    response: float   # det(H) value
    laplacian: int    # +1 or -1, sign of the trace Dxx + Dyy
    angle: float = 0.0


def octave_filter_sizes(octave, layers=4):
    """Filter side lengths L for one octave.

    Octave 0 -> 9, 15, 21, 27; octave 1 -> 15, 27, 39, 51; octave 2 -> 27, 51, 75, 99 ...
    """
    step = 6 * (2 ** octave)
    first = 3 * (2 ** (octave + 1) + 1)
    return [first + i * step for i in range(layers)]


def hessian_layer(ii, L, rows, cols):
    """Box-filter Hessian determinant and Laplacian sign for filter size L.

    rows/cols are 1-D arrays of the sample coordinates of the grid.
    Returns (det, sign) arrays of shape (len(rows), len(cols)).
    """
    l = L // 3                 # lobe size (odd)
    half_l = (l - 1) // 2
    half_L = (L - 1) // 2
    r = rows[:, None]
    c = cols[None, :]

    # Dyy: three stacked lobes (+1, -2, +1), each l tall and 2l-1 wide.
    full = box_sum(ii, r - half_L, c - (l - 1), r + half_L + 1, c + l)
    mid = box_sum(ii, r - half_l, c - (l - 1), r + half_l + 1, c + l)
    dyy = full - 3.0 * mid

    # Dxx: the same filter rotated by 90 degrees.
    full = box_sum(ii, r - (l - 1), c - half_L, r + l, c + half_L + 1)
    mid = box_sum(ii, r - (l - 1), c - half_l, r + l, c + half_l + 1)
    dxx = full - 3.0 * mid

    # Dxy: four l x l squares in the diagonal quadrants, separated by a
    # one-pixel cross through the centre.
    tl = box_sum(ii, r - l, c - l, r, c)
    tr = box_sum(ii, r - l, c + 1, r, c + l + 1)
    bl = box_sum(ii, r + 1, c - l, r + l + 1, c)
    br = box_sum(ii, r + 1, c + 1, r + l + 1, c + l + 1)
    dxy = tl + br - tr - bl

    norm = 1.0 / (L * L)       # makes responses comparable across scales
    dxx *= norm
    dyy *= norm
    dxy *= norm
    det = dxx * dyy - (0.9 * dxy) ** 2
    sign = np.where(dxx + dyy >= 0, 1, -1).astype(np.int8)
    return det, sign


def _refine(stack, k, i, j):
    """Quadratic interpolation of an extremum in a (layer, row, col) stack.

    Returns the offset (dk, di, dj) and the interpolated value, or None when
    the offset is larger than half a sample (unstable extremum).
    """
    v = stack
    d = np.array([
        (v[k + 1, i, j] - v[k - 1, i, j]) / 2.0,
        (v[k, i + 1, j] - v[k, i - 1, j]) / 2.0,
        (v[k, i, j + 1] - v[k, i, j - 1]) / 2.0,
    ])
    c = v[k, i, j]
    dkk = v[k + 1, i, j] - 2 * c + v[k - 1, i, j]
    dii = v[k, i + 1, j] - 2 * c + v[k, i - 1, j]
    djj = v[k, i, j + 1] - 2 * c + v[k, i, j - 1]
    dki = (v[k + 1, i + 1, j] - v[k + 1, i - 1, j] - v[k - 1, i + 1, j] + v[k - 1, i - 1, j]) / 4.0
    dkj = (v[k + 1, i, j + 1] - v[k + 1, i, j - 1] - v[k - 1, i, j + 1] + v[k - 1, i, j - 1]) / 4.0
    dij = (v[k, i + 1, j + 1] - v[k, i + 1, j - 1] - v[k, i - 1, j + 1] + v[k, i - 1, j - 1]) / 4.0
    hess = np.array([[dkk, dki, dkj], [dki, dii, dij], [dkj, dij, djj]])
    try:
        off = -np.linalg.solve(hess, d)
    except np.linalg.LinAlgError:
        return None
    if np.any(np.abs(off) >= 0.5):
        return None
    return off, c + 0.5 * d.dot(off)


def fast_hessian(ii, threshold=0.0004, octaves=4, layers=4, init_step=1,
                 interpolate=True, max_points=None):
    """Detect blob-like interest points.

    Parameters
    ----------
    ii : integral image from :func:`integral_image`.
    threshold : minimum det(H) response (image intensities in [0, 1]).
    octaves, layers : size of the scale space (paper: 4 x 4).
    init_step : sampling step of the first octave; it doubles every octave.
    interpolate : sub-pixel / sub-scale refinement on or off.
    max_points : optionally keep only the strongest N points.
    """
    h = ii.shape[0] - 1
    w = ii.shape[1] - 1
    keypoints = []
    for o in range(octaves):
        sizes = octave_filter_sizes(o, layers)
        step = init_step * (2 ** o)
        rows = np.arange(0, h, step)
        cols = np.arange(0, w, step)
        if sizes[-1] > min(h, w):
            break
        dets, signs = [], []
        for L in sizes:
            d, s = hessian_layer(ii, L, rows, cols)
            dets.append(d)
            signs.append(s)
        stack = np.stack(dets)
        sign_stack = np.stack(signs)

        local_max = maximum_filter(stack, size=(3, 3, 3), mode="constant", cval=-np.inf)
        cand = (stack == local_max) & (stack > threshold)
        cand[0] = False
        cand[-1] = False
        cand[:, 0, :] = cand[:, -1, :] = False
        cand[:, :, 0] = cand[:, :, -1] = False

        ds = sizes[1] - sizes[0]
        for k, i, j in zip(*np.nonzero(cand)):
            # skip points whose largest neighbouring filter leaves the image
            margin = (sizes[k + 1] // 2 + 1)
            y0, x0 = rows[i], cols[j]
            if y0 < margin or x0 < margin or y0 >= h - margin or x0 >= w - margin:
                continue
            if interpolate:
                res = _refine(stack, k, i, j)
                if res is None:
                    continue
                (dk, di, dj), val = res
            else:
                dk = di = dj = 0.0
                val = stack[k, i, j]
            L = sizes[k] + dk * ds
            keypoints.append(Keypoint(
                x=float((j + dj) * step),
                y=float((i + di) * step),
                scale=float(1.2 * L / 9.0),
                response=float(val),
                laplacian=int(sign_stack[k, i, j]),
            ))
    keypoints.sort(key=lambda kp: kp.response, reverse=True)
    if max_points is not None:
        keypoints = keypoints[:max_points]
    return keypoints
