"""Runs every experiment in the report and writes figures + JSON results.

Usage:  python experiments/run_experiments.py  [--quick]
"""
import argparse
import json
import os
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

from common import (SURF, SurfMethod, OpenCVMethod, apply_transform, assign_orientations,  # noqa: E402
                    compute_descriptors, fast_hessian, integral_image, load_test_images,
                    match, match_descriptors, match_quality, project, repeatability,
                    to_gray_float)
from surf.detector import hessian_layer  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
FIG = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG, exist_ok=True)

COLORS = {"SURF": "#2a6fdb", "U-SURF": "#20a39e", "SURF-128": "#7b4fd6",
          "SIFT": "#e07a2f", "ORB": "#8c8c8c", "Box filter": "#2a6fdb",
          "Gaussian": "#e07a2f"}


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# --------------------------------------------------------------------------
def exp_box_vs_gaussian(img):
    """E1: how close are box filters to Gaussian derivatives, and how fast?"""
    gray = to_gray_float(img)
    ii = integral_image(gray)
    h, w = gray.shape
    rows, cols = np.arange(h), np.arange(w)
    sizes = [9, 15, 21, 27, 39, 51, 75, 99]
    out = {"L": sizes, "corr": [], "t_box": [], "t_gauss": []}
    for L in sizes:
        t = time.perf_counter()
        det_box, _ = hessian_layer(ii, L, rows, cols)
        out["t_box"].append(time.perf_counter() - t)

        sigma = 1.2 * L / 9.0
        t = time.perf_counter()
        lxx = gaussian_filter(gray, sigma, order=(0, 2))
        lyy = gaussian_filter(gray, sigma, order=(2, 0))
        lxy = gaussian_filter(gray, sigma, order=(1, 1))
        det_g = (lxx * lyy - lxy ** 2) * sigma ** 4
        out["t_gauss"].append(time.perf_counter() - t)

        m = L
        a = det_box[m:-m, m:-m].ravel()
        b = det_g[m:-m, m:-m].ravel()
        out["corr"].append(float(np.corrcoef(a, b)[0, 1]))

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.plot(sizes, np.array(out["t_box"]) * 1000, "o-", color=COLORS["Box filter"], label="Box filter (integral image)")
    ax.plot(sizes, np.array(out["t_gauss"]) * 1000, "s-", color=COLORS["Gaussian"], label="Gaussian derivatives (SciPy)")
    style(ax, "Cost of one Hessian layer (512x512)", "filter size L (pixels)", "time (ms)")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.plot(sizes, out["corr"], "o-", color=COLORS["SURF"])
    ax.set_ylim(0.8, 1.0)
    style(ax, "Agreement of det(H): box vs Gaussian", "filter size L (pixels)", "Pearson correlation")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "e1_box_vs_gaussian.png"), dpi=150)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------
def exp_timing(images, repeats=3):
    """E2: per-stage run time of the implementation and of OpenCV references."""
    res = {}
    for name, img in images.items():
        stages = {"integral": [], "detect": [], "orient": [], "desc64": [], "desc128": [], "desc_upright": []}
        n_pts = 0
        for _ in range(repeats):
            t0 = time.perf_counter()
            ii = integral_image(to_gray_float(img))
            t1 = time.perf_counter()
            kps = fast_hessian(ii, threshold=0.0002)
            t2 = time.perf_counter()
            compute_descriptors(ii, kps, upright=True)
            t3 = time.perf_counter()
            assign_orientations(ii, kps)
            t4 = time.perf_counter()
            compute_descriptors(ii, kps)
            t5 = time.perf_counter()
            compute_descriptors(ii, kps, extended=True)
            t6 = time.perf_counter()
            for k, v in zip(stages, [t1 - t0, t2 - t1, t4 - t3, t5 - t4, t6 - t5, t3 - t2]):
                stages[k].append(v)
            n_pts = len(kps)
        cv = {}
        for kind in ("SIFT", "ORB"):
            det = cv2.SIFT_create() if kind == "SIFT" else cv2.ORB_create(nfeatures=n_pts)
            ts = []
            for _ in range(repeats):
                t = time.perf_counter()
                k, _ = det.detectAndCompute(img, None)
                ts.append(time.perf_counter() - t)
            cv[kind] = {"time": float(np.median(ts)), "points": len(k)}
        res[name] = {"points": n_pts, "shape": list(img.shape),
                     "stages": {k: float(np.median(v)) for k, v in stages.items()},
                     "opencv": cv}
    return res


# --------------------------------------------------------------------------
TRANSFORMS = {
    "rotation": [0, 15, 30, 45, 60, 90, 135, 180],
    "scale": [0.5, 0.67, 0.8, 1.25, 1.5, 2.0],
    "viewpoint": [0.1, 0.2, 0.3, 0.4, 0.5],
    "blur": [0.5, 1.0, 2.0, 3.0, 4.0],
    "noise": [5, 10, 20, 30],
    "brightness": [0.5, 0.7, 1.3, 1.6],
}
UNITS = {"rotation": "rotation angle (degrees)", "scale": "scale factor",
         "viewpoint": "perspective strength", "blur": "Gaussian blur sigma (px)",
         "noise": "noise std (grey levels)", "brightness": "contrast factor"}


def exp_robustness(images, methods, transforms):
    """E3 + E4: repeatability of detectors and correctness of matches."""
    results = {m.name: {k: {"rep": [], "correct": [], "precision": []} for k in transforms}
               for m in methods}
    base = {}
    for name, img in images.items():
        base[name] = {m.name: m.run(img) for m in methods}
    for kind, levels in transforms.items():
        for lv in levels:
            acc = {m.name: {"rep": [], "correct": [], "precision": []} for m in methods}
            for name, img in images.items():
                img2, H = apply_transform(img, kind, lv)
                for m in methods:
                    p1, d1, s1, _ = base[name][m.name]
                    p2, d2, s2, _ = m.run(img2)
                    rep, _ = repeatability(p1, p2, H, img.shape, img2.shape)
                    mt = match(m, d1, d2, s1, s2)
                    c, prec = match_quality(p1, p2, mt, H)
                    acc[m.name]["rep"].append(rep)
                    acc[m.name]["correct"].append(c)
                    acc[m.name]["precision"].append(prec)
            for m in methods:
                for key in ("rep", "correct", "precision"):
                    results[m.name][kind][key].append(float(np.mean(acc[m.name][key])))
            print(f"  {kind:10s} {lv:>6}: " + "  ".join(
                f"{m.name}={results[m.name][kind]['correct'][-1]:.0f}/"
                f"{results[m.name][kind]['precision'][-1]:.2f}" for m in methods), flush=True)
    return results


def plot_robustness(results, transforms, key, ylabel, fname, methods_order, ylim=None):
    kinds = list(transforms)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    for ax, kind in zip(axes.ravel(), kinds):
        for mname in methods_order:
            if mname not in results:
                continue
            ax.plot(transforms[kind], results[mname][kind][key], "o-", ms=4,
                    color=COLORS[mname], label=mname)
        style(ax, kind.capitalize(), UNITS[kind], ylabel)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
def exp_laplacian(images):
    """E5: effect of the Laplacian-sign test on matching cost and accuracy."""
    surf = SURF(threshold=0.0002, max_points=1000)
    rows = []
    for name, img in images.items():
        img2, H = apply_transform(img, "rotation", 30)
        k1, d1 = surf.detect_and_compute(img)
        k2, d2 = surf.detect_and_compute(img2)
        s1, s2 = SURF.signs(k1), SURF.signs(k2)
        p1 = np.array([[k.x, k.y] for k in k1])
        p2 = np.array([[k.x, k.y] for k in k2])
        entry = {"image": name, "pos_fraction": float((s1 > 0).mean())}
        for label, sa, sb in (("with_sign", s1, s2), ("without_sign", None, None)):
            m, _, comps = match_descriptors(d1, d2, sa, sb)
            c, prec = match_quality(p1, p2, m, H)
            entry[label] = {"comparisons": comps, "matches": int(len(m)),
                            "correct": c, "precision": prec}
        rows.append(entry)
    return rows


# --------------------------------------------------------------------------
def draw_matches(img1, img2, p1, p2, matches, good, path, max_lines=120):
    h1, w1 = img1.shape
    h2, w2 = img2.shape
    canvas = np.full((max(h1, h2), w1 + w2 + 10), 255, np.uint8)
    canvas[:h1, :w1] = img1
    canvas[:h2, w1 + 10:] = img2
    fig, ax = plt.subplots(figsize=(11, 11 * canvas.shape[0] / canvas.shape[1]))
    ax.imshow(canvas, cmap="gray")
    rng = np.random.default_rng(1)
    idx = rng.permutation(len(matches))[:max_lines]
    for i in idx:
        a, b = matches[i]
        col = "#21c55d" if good[i] else "#ef4444"
        ax.plot([p1[a, 0], p2[b, 0] + w1 + 10], [p1[a, 1], p2[b, 1]], "-", color=col, lw=0.7)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def exp_registration(images):
    """E6: homography estimation (RANSAC) from SURF matches on a synthetic
    perspective + rotation + scale + lighting change."""
    surf = SURF(threshold=0.0002, max_points=1500)
    out = []
    for name, img in images.items():
        h, w = img.shape
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[60, 40], [w - 30, 70], [w - 70, h - 20], [20, h - 60]])
        H = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        H = H @ np.array([[np.cos(0.35), -np.sin(0.35), 0.15 * w],
                          [np.sin(0.35), np.cos(0.35), -0.05 * h], [0, 0, 1]])
        H = np.diag([0.8, 0.8, 1.0]) @ H
        img2 = cv2.warpPerspective(img, H, (w, h))
        img2 = np.clip(img2.astype(float) * 1.2 - 15, 0, 255).astype(np.uint8)

        t = time.perf_counter()
        k1, d1 = surf.detect_and_compute(img)
        k2, d2 = surf.detect_and_compute(img2)
        m, _, _ = match_descriptors(d1, d2, SURF.signs(k1), SURF.signs(k2))
        p1 = np.array([[k.x, k.y] for k in k1])
        p2 = np.array([[k.x, k.y] for k in k2])
        H_est, mask = cv2.findHomography(p1[m[:, 0]], p2[m[:, 1]], cv2.RANSAC, 3.0)
        elapsed = time.perf_counter() - t
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]], float)
        err = np.linalg.norm(project(H, corners) - project(H_est, corners), axis=1)
        good = np.linalg.norm(project(H, p1[m[:, 0]]) - p2[m[:, 1]], axis=1) < 3
        out.append({"image": name, "matches": int(len(m)), "inliers": int(mask.sum()),
                    "true_correct": int(good.sum()), "corner_error_px": float(err.mean()),
                    "time_s": elapsed})
        if name in ("astronaut", "rocket"):
            draw_matches(img, img2, p1, p2, m, good, os.path.join(FIG, f"e6_matches_{name}.png"))
            warped = cv2.warpPerspective(img, H_est, (w, h))
            overlay = np.dstack([img2, warped, img2])
            cv2.imwrite(os.path.join(FIG, f"e6_overlay_{name}.png"), overlay)
    return out


def exp_stereo():
    """E7: a real image pair (Middlebury motorcycle stereo pair, shipped by
    scikit-image) with a ground-truth disparity map."""
    from skimage import data
    left, right, disp = data.stereo_motorcycle()
    l = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    r = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    res = {}
    methods = [SurfMethod(upright=True), SurfMethod(), SurfMethod(extended=True),
               OpenCVMethod("SIFT"), OpenCVMethod("ORB")]
    for meth in methods:
        p1, d1, s1, t1 = meth.run(l)
        p2, d2, s2, t2 = meth.run(r)
        m = match(meth, d1, d2, s1, s2)
        if len(m) == 0:
            res[meth.name] = {"matches": 0, "correct": 0, "precision": 0.0}
            continue
        a, b = p1[m[:, 0]], p2[m[:, 1]]
        xi = np.clip(np.round(a[:, 0]).astype(int), 0, disp.shape[1] - 1)
        yi = np.clip(np.round(a[:, 1]).astype(int), 0, disp.shape[0] - 1)
        d = disp[yi, xi]
        valid = np.isfinite(d)
        ok = valid & (np.abs(a[:, 1] - b[:, 1]) < 2) & (np.abs((a[:, 0] - d) - b[:, 0]) < 3)
        res[meth.name] = {"points_left": int(len(p1)), "matches": int(len(m)),
                          "checked": int(valid.sum()), "correct": int(ok.sum()),
                          "precision": float(ok.sum() / max(valid.sum(), 1)),
                          "time_pair_s": t1 + t2}
        if meth.name == "U-SURF":
            draw_matches(l, r, p1, p2, m, ok, os.path.join(FIG, "e7_stereo_usurf.png"), 150)
    return res


def plot_keypoints(img, path):
    surf = SURF(threshold=0.0004, max_points=300)
    kps, _ = surf.detect_and_compute(img)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap="gray")
    for k in kps:
        r = 2.5 * k.scale
        col = "#22d3ee" if k.laplacian > 0 else "#f97316"
        ax.add_patch(plt.Circle((k.x, k.y), r, fill=False, color=col, lw=0.8))
        ax.plot([k.x, k.x + r * np.cos(k.angle)], [k.y, k.y + r * np.sin(k.angle)], color=col, lw=0.8)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer images/levels")
    args = ap.parse_args()

    images = load_test_images()
    transforms = TRANSFORMS
    if args.quick:
        images = {"camera": images["camera"]}
        transforms = {k: v[:2] for k, v in TRANSFORMS.items()}

    results = {}
    print("E0: keypoint visualisation")
    plot_keypoints(images["camera"], os.path.join(FIG, "e0_keypoints_camera.png"))
    print("E1: box filters vs Gaussian derivatives")
    results["box_vs_gaussian"] = exp_box_vs_gaussian(images["camera"])
    print("E2: timing")
    results["timing"] = exp_timing(images)
    print("E3/E4: robustness")
    methods = [SurfMethod(), SurfMethod(upright=True), SurfMethod(extended=True),
               OpenCVMethod("SIFT"), OpenCVMethod("ORB")]
    rob = exp_robustness(images, methods, transforms)
    results["robustness"] = {"levels": transforms, "by_method": rob}
    order = ["SURF", "U-SURF", "SURF-128", "SIFT", "ORB"]
    plot_robustness(rob, transforms, "rep", "repeatability", "e3_repeatability.png",
                    ["SURF", "SIFT", "ORB"], (0, 1))
    plot_robustness(rob, transforms, "correct", "correct matches", "e4_correct_matches.png", order)
    plot_robustness(rob, transforms, "precision", "match precision", "e4_precision.png", order, (0, 1.02))
    print("E5: Laplacian sign")
    results["laplacian"] = exp_laplacian(images)
    print("E6: registration")
    results["registration"] = exp_registration(images)
    print("E7: real stereo pair")
    try:
        results["stereo"] = exp_stereo()
    except Exception as exc:  # the stereo pair is downloaded on first use
        print("  skipped:", exc)
        results["stereo"] = {"skipped": str(exc)}

    with open(os.path.join(ROOT, "results", "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("done")


if __name__ == "__main__":
    main()
