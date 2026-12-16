"""Shared helpers for the experiments: test images, synthetic warps, baselines
and evaluation metrics."""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from surf import (SURF, integral_image, to_gray_float, fast_hessian,  # noqa: E402
                  assign_orientations, compute_descriptors, match_descriptors)


def load_test_images():
    """Four standard images bundled with scikit-image, as uint8 grayscale."""
    from skimage import data
    imgs = {
        "camera": data.camera(),
        "astronaut": data.astronaut(),
        "coffee": data.coffee(),
        "rocket": data.rocket(),
    }
    out = {}
    for name, im in imgs.items():
        if im.ndim == 3:
            im = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        out[name] = im
    return out


# ---------------------------------------------------------------- warps ----
def rotation_h(shape, degrees):
    h, w = shape
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), degrees, 1.0)
    return np.vstack([m, [0, 0, 1]])


def scale_h(factor):
    return np.diag([factor, factor, 1.0])


def viewpoint_h(shape, strength):
    """Perspective tilt: the top edge shrinks by `strength` of the width."""
    h, w = shape
    d = strength * w / 2.0
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[d, strength * h * 0.3], [w - d, strength * h * 0.3], [w, h], [0, h]])
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def apply_transform(img, kind, level):
    """Return (transformed image, homography mapping img -> transformed)."""
    h, w = img.shape
    if kind == "rotation":
        H = rotation_h(img.shape, level)
        return cv2.warpPerspective(img, H, (w, h)), H
    if kind == "scale":
        H = scale_h(level)
        size = (int(round(w * level)), int(round(h * level)))
        interp = cv2.INTER_AREA if level < 1 else cv2.INTER_LINEAR
        return cv2.resize(img, size, interpolation=interp), H
    if kind == "viewpoint":
        H = viewpoint_h(img.shape, level)
        return cv2.warpPerspective(img, H, (w, h)), H
    if kind == "blur":
        out = img if level == 0 else cv2.GaussianBlur(img, (0, 0), level)
        return out, np.eye(3)
    if kind == "noise":
        rng = np.random.default_rng(0)
        out = np.clip(img.astype(np.float64) + rng.normal(0, level, img.shape), 0, 255)
        return out.astype(np.uint8), np.eye(3)
    if kind == "brightness":
        # contrast * level and a brightness offset, clipped to 8 bits
        out = np.clip(img.astype(np.float64) * level + 20 * (level - 1), 0, 255)
        return out.astype(np.uint8), np.eye(3)
    raise ValueError(kind)


def project(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def inside(pts, shape, margin=0):
    h, w = shape
    return ((pts[:, 0] >= margin) & (pts[:, 0] < w - margin) &
            (pts[:, 1] >= margin) & (pts[:, 1] < h - margin))


# ------------------------------------------------------------- methods ----
class Method:
    """Uniform interface: run(img) -> (points (N,2), descriptors, signs, seconds)."""
    name = ""
    norm = "l2"

    def run(self, img):
        raise NotImplementedError


class SurfMethod(Method):
    def __init__(self, upright=False, extended=False, max_points=1000, threshold=0.0002):
        self.cfg = SURF(threshold=threshold, upright=upright, extended=extended,
                        max_points=max_points)
        self.name = self.cfg.name

    def run(self, img):
        t = time.perf_counter()
        kps, desc = self.cfg.detect_and_compute(img)
        dt = time.perf_counter() - t
        pts = np.array([[k.x, k.y] for k in kps]).reshape(-1, 2)
        return pts, desc, SURF.signs(kps), dt


class OpenCVMethod(Method):
    def __init__(self, kind, max_points=1000):
        self.kind = kind
        self.name = kind
        if kind == "SIFT":
            self.det = cv2.SIFT_create(nfeatures=max_points)
        elif kind == "ORB":
            self.det = cv2.ORB_create(nfeatures=max_points)
            self.norm = "hamming"
        else:
            raise ValueError(kind)

    def run(self, img):
        t = time.perf_counter()
        kps, desc = self.det.detectAndCompute(img, None)
        dt = time.perf_counter() - t
        pts = np.array([k.pt for k in kps]).reshape(-1, 2)
        if desc is None:
            desc = np.zeros((0, 32 if self.norm == "hamming" else 128))
        return pts, desc, None, dt


def match(method, d1, d2, s1, s2, ratio=0.8):
    """Ratio-test matching for any method (Hamming for ORB)."""
    if method.norm == "hamming":
        if len(d1) == 0 or len(d2) < 2:
            return np.zeros((0, 2), int)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        pairs = bf.knnMatch(d1, d2, k=2)
        good = [(p[0].queryIdx, p[0].trainIdx) for p in pairs
                if len(p) == 2 and p[0].distance < ratio * p[1].distance]
        return np.array(good, int).reshape(-1, 2)
    m, _, _ = match_descriptors(d1, d2, s1, s2, ratio=ratio)
    return m


# ------------------------------------------------------------- metrics ----
def repeatability(p1, p2, H, shape1, shape2, eps=2.5):
    """Share of points re-detected within eps pixels in the overlap region.

    Distances are measured in whichever image has the lower resolution so
    that zooming in does not inflate the tolerance.
    """
    if len(p1) == 0 or len(p2) == 0:
        return 0.0, 0
    Hinv = np.linalg.inv(H)
    p1_in_2 = project(H, p1)
    p2_in_1 = project(Hinv, p2)
    keep1 = inside(p1_in_2, shape2, 5)
    keep2 = inside(p2_in_1, shape1, 5)
    a = p1[keep1]
    b = p2[keep2]
    if len(a) == 0 or len(b) == 0:
        return 0.0, 0
    scale = np.sqrt(abs(np.linalg.det(H[:2, :2])))
    if scale >= 1:   # image 1 is the coarser one -> measure there
        d = np.linalg.norm(a[:, None, :] - project(Hinv, b)[None, :, :], axis=2)
    else:
        d = np.linalg.norm(project(H, a)[:, None, :] - b[None, :, :], axis=2)
    close = d < eps
    # count each point at most once on both sides so clustered detections
    # cannot push the score above 1
    corr = int(min(close.any(axis=1).sum(), close.any(axis=0).sum()))
    return corr / min(len(a), len(b)), corr


def match_quality(p1, p2, matches, H, eps=3.0):
    """(#correct matches, precision) using the ground-truth homography."""
    if len(matches) == 0:
        return 0, 0.0
    a = project(H, p1[matches[:, 0]])
    b = p2[matches[:, 1]]
    scale = np.sqrt(abs(np.linalg.det(H[:2, :2])))
    err = np.linalg.norm(a - b, axis=1) / max(scale, 1.0)
    correct = int((err < eps).sum())
    return correct, correct / len(matches)
