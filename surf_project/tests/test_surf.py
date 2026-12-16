import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surf import (SURF, box_sum, haar_x, haar_y, integral_image,  # noqa: E402
                  match_descriptors, octave_filter_sizes)


def blob_image(size=200, cx=100, cy=90, sigma=6.0, bright=True):
    yy, xx = np.mgrid[:size, :size]
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return 0.5 + (0.4 if bright else -0.4) * g


def test_box_sum_matches_numpy():
    rng = np.random.default_rng(0)
    img = rng.random((37, 53))
    ii = integral_image(img)
    for _ in range(50):
        r0, r1 = sorted(rng.integers(0, 38, 2))
        c0, c1 = sorted(rng.integers(0, 54, 2))
        assert np.isclose(box_sum(ii, r0, c0, r1, c1), img[r0:r1, c0:c1].sum())


def test_box_sum_clips_outside_image():
    img = np.ones((10, 10))
    ii = integral_image(img)
    assert box_sum(ii, -5, -5, 3, 3) == 9


def test_haar_signs():
    img = np.zeros((20, 20))
    img[:, 10:] = 1.0            # bright on the right
    ii = integral_image(img)
    assert haar_x(ii, 10, 10, 4) > 0
    assert abs(haar_y(ii, 10, 10, 4)) < 1e-12
    ii = integral_image(img.T)   # bright at the bottom
    assert haar_y(ii, 10, 10, 4) > 0


def test_filter_sizes_follow_paper():
    assert octave_filter_sizes(0) == [9, 15, 21, 27]
    assert octave_filter_sizes(1) == [15, 27, 39, 51]
    assert octave_filter_sizes(2) == [27, 51, 75, 99]


def test_detects_blob_at_right_place_and_scale():
    for bright, sign in ((True, -1), (False, 1)):
        img = blob_image(bright=bright)
        kps = SURF(threshold=1e-4).detect(img)
        best = kps[0]
        assert abs(best.x - 100) < 1.5 and abs(best.y - 90) < 1.5
        # a Gaussian blob of std sigma is found at scale ~ sigma
        assert 4.0 < best.scale < 9.0
        # bright blob -> negative trace, dark blob -> positive trace
        assert best.laplacian == sign


def test_descriptor_shape_and_norm():
    rng = np.random.default_rng(1)
    img = (rng.random((160, 160)) * 255).astype(np.uint8)
    img = np.kron(img[::8, ::8], np.ones((8, 8)))  # blocky texture
    for ext, dim in ((False, 64), (True, 128)):
        kps, desc = SURF(threshold=1e-4, extended=ext).detect_and_compute(img)
        assert desc.shape == (len(kps), dim)
        assert np.allclose(np.linalg.norm(desc, axis=1), 1.0)


def test_rotation_invariance_90_degrees():
    from skimage import data
    img = data.camera()[100:356, 100:356]
    rot = np.rot90(img).copy()          # exact 90 degree rotation
    s = SURF(threshold=2e-4, max_points=300)
    k1, d1 = s.detect_and_compute(img)
    k2, d2 = s.detect_and_compute(rot)
    m, _, _ = match_descriptors(d1, d2, SURF.signs(k1), SURF.signs(k2))
    n = img.shape[0]
    # np.rot90 maps (x, y) -> (y, n - 1 - x)
    a = np.array([[k1[i].y, n - 1 - k1[i].x] for i in m[:, 0]])
    b = np.array([[k2[j].x, k2[j].y] for j in m[:, 1]])
    ok = np.linalg.norm(a - b, axis=1) < 2
    assert len(m) > 50 and ok.mean() > 0.85


def test_matching_identity():
    rng = np.random.default_rng(2)
    d = rng.normal(size=(40, 64))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    m, dist, comps = match_descriptors(d, d)
    assert len(m) == 40 and np.all(m[:, 0] == m[:, 1]) and np.allclose(dist, 0, atol=1e-6)
    signs = np.where(np.arange(40) % 2 == 0, 1, -1)
    _, _, comps2 = match_descriptors(d, d, signs, signs)
    assert comps2 == 800 and comps == 1600
