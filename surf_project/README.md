# SURF from scratch (NumPy)

An implementation of **SURF: Speeded Up Robust Features** (H. Bay, T. Tuytelaars,
L. Van Gool) written from first principles in Python. Only NumPy is used for the
algorithm itself (plus `scipy.ndimage.maximum_filter` for the 3x3x3 non-maximum
search). OpenCV is used only to create test transformations and as a reference
baseline (SIFT, ORB) in the experiments.

## What is implemented

| Paper component | Where |
|---|---|
| Integral image, constant-time box sums, Haar wavelets | `surf/integral.py` |
| Box-filter approximations Dxx, Dyy, Dxy; det(H) with weight 0.9 | `surf/detector.py::hessian_layer` |
| Scale space by growing filters (9, 15, 21, 27, ...; 4 octaves x 4 layers) | `surf/detector.py::octave_filter_sizes` |
| 3x3x3 non-maximum suppression + quadratic sub-pixel/sub-scale refinement | `surf/detector.py::fast_hessian` |
| Orientation from Haar responses (radius 6s, sigma 2s, sliding pi/3 window) | `surf/descriptor.py::assign_orientations` |
| 64-D descriptor (4x4 cells, sum dx, dy, abs dx, abs dy), sigma 3.3s weighting | `surf/descriptor.py::compute_descriptors` |
| SURF-128 (extended) and U-SURF (upright) variants | same function, `extended=` / `upright=` |
| Laplacian-sign indexing + nearest-neighbour ratio matching | `surf/matching.py` |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                 # 8 unit tests
python experiments/run_experiments.py     # all experiments (~5 min on 4 CPU cores)
python experiments/run_experiments.py --quick
```

```python
from surf import SURF, match_descriptors
surf = SURF(threshold=0.0004)             # intensities are scaled to [0, 1]
kps1, d1 = surf.detect_and_compute(img1)
kps2, d2 = surf.detect_and_compute(img2)
matches, dist, _ = match_descriptors(d1, d2, SURF.signs(kps1), SURF.signs(kps2))
```

`SURF(upright=True)` gives U-SURF, `SURF(extended=True)` gives SURF-128.

## Outputs

* `results/results.json` – every number reported in the report
* `results/figures/` – all plots and match visualisations
* `results/run_log.txt` – console log of the last full run

## Layout

```
surf/          the algorithm (integral.py, detector.py, descriptor.py, matching.py)
experiments/   common.py (warps, metrics, baselines), run_experiments.py
tests/         unit tests
results/       generated figures and numbers
```
