"""Integral image (summed-area table) utilities.

The integral image lets us add up the pixels of any axis-aligned rectangle
with four memory reads, no matter how large the rectangle is. Every filter
used by SURF (box approximations of second derivatives and Haar wavelets)
is built on top of the two helpers in this module.
"""
import numpy as np


def to_gray_float(image):
    """Convert an image (gray or RGB, uint8 or float) to float64 in [0, 1]."""
    img = np.asarray(image)
    if img.ndim == 3:
        img = img[..., :3].astype(np.float64)
        # ITU-R BT.601 luma weights
        img = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
    else:
        img = img.astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0
    return img


def integral_image(gray):
    """Return the summed-area table with one extra leading row/column of zeros.

    ii[r, c] holds the sum of gray[:r, :c], so ii has shape (H + 1, W + 1).
    The zero padding removes all special cases at the top/left border.
    """
    gray = np.asarray(gray, dtype=np.float64)
    h, w = gray.shape
    ii = np.zeros((h + 1, w + 1), dtype=np.float64)
    ii[1:, 1:] = gray.cumsum(axis=0).cumsum(axis=1)
    return ii


def box_sum(ii, r0, c0, r1, c1):
    """Sum of pixels in rows [r0, r1) and columns [c0, c1).

    All arguments may be scalars or broadcastable integer arrays, which is
    how the detector evaluates a filter at every grid position in one call.
    Rectangles that leave the image are clipped, i.e. pixels outside the
    image count as zero.
    """
    h = ii.shape[0] - 1
    w = ii.shape[1] - 1
    r0 = np.clip(r0, 0, h)
    r1 = np.clip(r1, 0, h)
    c0 = np.clip(c0, 0, w)
    c1 = np.clip(c1, 0, w)
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def haar_x(ii, row, col, size):
    """Horizontal Haar wavelet response (right half minus left half).

    `size` is the side length of the square wavelet (even integer >= 2),
    centred on (row, col). Inputs may be arrays of equal shape.
    """
    half = size // 2
    r0 = row - half
    r1 = row + half
    left = box_sum(ii, r0, col - half, r1, col)
    right = box_sum(ii, r0, col, r1, col + half)
    return right - left


def haar_y(ii, row, col, size):
    """Vertical Haar wavelet response (bottom half minus top half)."""
    half = size // 2
    c0 = col - half
    c1 = col + half
    top = box_sum(ii, row - half, c0, row, c1)
    bottom = box_sum(ii, row, c0, row + half, c1)
    return bottom - top
