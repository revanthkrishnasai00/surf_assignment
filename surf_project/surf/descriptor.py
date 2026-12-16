"""Orientation assignment and the SURF descriptor.

All computations are vectorised over keypoints: every keypoint contributes a
fixed number of sample positions, Haar responses are read for all of them at
once from the integral image, and the results are reduced with numpy.
"""
import numpy as np

from .integral import haar_x, haar_y


def _haar_size(scale, factor):
    """Wavelet side length rounded to an even integer of at least 2 pixels."""
    n = np.round(factor * scale / 2.0).astype(int) * 2
    return np.maximum(n, 2)


# Sample offsets (in units of s) inside a circle of radius 6s.
_ii, _jj = np.mgrid[-6:7, -6:7]
_circle = (_ii ** 2 + _jj ** 2) <= 36
ORI_DX = _jj[_circle].astype(np.float64)
ORI_DY = _ii[_circle].astype(np.float64)
ORI_WEIGHT = np.exp(-(ORI_DX ** 2 + ORI_DY ** 2) / (2 * 2.0 ** 2))   # sigma = 2s


def assign_orientations(ii, keypoints, window=np.pi / 3, n_windows=42):
    """Dominant orientation of each keypoint (radians, image coordinates).

    Haar responses of size 4s are taken at the 109 sample points within a
    radius of 6s, weighted by a Gaussian (sigma = 2s) and treated as 2-D
    vectors. A sector of angle pi/3 is rotated around the origin; the sector
    whose summed vector is longest gives the orientation.
    """
    if not keypoints:
        return keypoints
    x = np.array([kp.x for kp in keypoints])[:, None]
    y = np.array([kp.y for kp in keypoints])[:, None]
    s = np.array([kp.scale for kp in keypoints])[:, None]

    cols = np.round(x + ORI_DX[None, :] * s).astype(int)
    rows = np.round(y + ORI_DY[None, :] * s).astype(int)
    size = np.broadcast_to(_haar_size(s, 4.0), rows.shape)
    gx = haar_x(ii, rows, cols, size) * ORI_WEIGHT
    gy = haar_y(ii, rows, cols, size) * ORI_WEIGHT
    ang = np.arctan2(gy, gx)                              # (K, N)

    centres = np.linspace(-np.pi, np.pi, n_windows, endpoint=False)
    diff = np.angle(np.exp(1j * (ang[:, None, :] - centres[None, :, None])))
    inside = np.abs(diff) <= window / 2                   # (K, W, N)
    sx = (inside * gx[:, None, :]).sum(axis=2)
    sy = (inside * gy[:, None, :]).sum(axis=2)
    best = np.argmax(sx ** 2 + sy ** 2, axis=1)
    k = np.arange(len(keypoints))
    theta = np.arctan2(sy[k, best], sx[k, best])
    for kp, t in zip(keypoints, theta):
        kp.angle = float(t)
    return keypoints


# 20 x 20 grid of sample offsets (units of s) covering the 20s window.
_g = np.arange(-10, 10) + 0.5
DESC_V, DESC_U = np.meshgrid(_g, _g, indexing="ij")      # v: rows, u: cols
DESC_U = DESC_U.ravel()
DESC_V = DESC_V.ravel()
DESC_WEIGHT = np.exp(-(DESC_U ** 2 + DESC_V ** 2) / (2 * 3.3 ** 2))  # sigma = 3.3s
# index (0..15) of the 4x4 sub-region each sample belongs to
_sub_r = ((DESC_V + 10) // 5).astype(int)
_sub_c = ((DESC_U + 10) // 5).astype(int)
DESC_CELL = _sub_r * 4 + _sub_c


def compute_descriptors(ii, keypoints, extended=False, upright=False):
    """Return an (N, 64) or (N, 128) array of unit-length SURF descriptors.

    The square window of side 20s is aligned with the keypoint orientation
    (or with the image axes when upright=True, i.e. U-SURF) and split into
    4 x 4 cells. Each cell holds 5 x 5 samples of Haar responses (size 2s)
    and contributes (sum dx, sum dy, sum |dx|, sum |dy|). In the extended
    (SURF-128) variant the dx sums are split by the sign of dy and vice versa.
    """
    n = len(keypoints)
    dim = 128 if extended else 64
    if n == 0:
        return np.zeros((0, dim))
    x = np.array([kp.x for kp in keypoints])[:, None]
    y = np.array([kp.y for kp in keypoints])[:, None]
    s = np.array([kp.scale for kp in keypoints])[:, None]
    theta = np.zeros((n, 1)) if upright else np.array([kp.angle for kp in keypoints])[:, None]
    co, si = np.cos(theta), np.sin(theta)

    # rotate the sample grid into the image
    px = x + s * (DESC_U * co - DESC_V * si)
    py = y + s * (DESC_U * si + DESC_V * co)
    cols = np.round(px).astype(int)
    rows = np.round(py).astype(int)
    size = np.broadcast_to(_haar_size(s, 2.0), rows.shape)
    gx = haar_x(ii, rows, cols, size)
    gy = haar_y(ii, rows, cols, size)

    # express gradients in the keypoint frame and weight them
    dx = (gx * co + gy * si) * DESC_WEIGHT
    dy = (-gx * si + gy * co) * DESC_WEIGHT

    if extended:
        feats = np.stack([
            np.where(dy < 0, dx, 0), np.where(dy < 0, np.abs(dx), 0),
            np.where(dy >= 0, dx, 0), np.where(dy >= 0, np.abs(dx), 0),
            np.where(dx < 0, dy, 0), np.where(dx < 0, np.abs(dy), 0),
            np.where(dx >= 0, dy, 0), np.where(dx >= 0, np.abs(dy), 0),
        ], axis=-1)                                       # (N, 400, 8)
    else:
        feats = np.stack([dx, dy, np.abs(dx), np.abs(dy)], axis=-1)  # (N, 400, 4)

    desc = np.zeros((n, 16, feats.shape[-1]))
    for cell in range(16):
        desc[:, cell, :] = feats[:, DESC_CELL == cell, :].sum(axis=1)
    desc = desc.reshape(n, -1)
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    return desc / np.maximum(norm, 1e-12)
