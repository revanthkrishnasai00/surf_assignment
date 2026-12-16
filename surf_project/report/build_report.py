"""Builds the project report (DOCX) from results/results.json and the figures."""
import json
import os

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "results", "figures")
R = json.load(open(os.path.join(ROOT, "results", "results.json")))
OUT = os.path.join(ROOT, "report", "SURF_Implementation_Report.docx")

doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(11)
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.2)
    s.top_margin = s.bottom_margin = Cm(2.0)

fig_no = [0]
tab_no = [0]


def H(text, level=1):
    doc.add_heading(text, level=level)


def P(text, bold_lead=None, italic=False):
    p = doc.add_paragraph()
    if bold_lead:
        p.add_run(bold_lead).bold = True
    r = p.add_run(text)
    r.italic = italic
    p.paragraph_format.space_after = Pt(6)
    return p


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            p.add_run(it)


def eq(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Cambria Math"


def figure(path, caption, width=16):
    fig_no[0] += 1
    doc.add_picture(path, width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = c.add_run(f"Figure {fig_no[0]}. {caption}")
    r.italic = True
    r.font.size = Pt(9.5)
    return fig_no[0]


def table(header, rows, caption, widths=None):
    tab_no[0] += 1
    c = doc.add_paragraph()
    r = c.add_run(f"Table {tab_no[0]}. {caption}")
    r.bold = True
    r.font.size = Pt(9.5)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        t.rows[0].cells[i].text = h
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = str(v)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(9.5)
    doc.add_paragraph()
    return tab_no[0]


def ms(x):
    return f"{1000 * x:.0f}"


# ------------------------------------------------------------------ data --
tim = R["timing"]
rob = R["robustness"]["by_method"]
lv = R["robustness"]["levels"]
lap = R["laplacian"]
reg = R["registration"]
ste = R["stereo"]
box = R["box_vs_gaussian"]


def mean_over(method, kind, key):
    return float(np.mean(rob[method][kind][key]))


# ----------------------------------------------------------------- title --
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Implementing SURF from First Principles")
r.bold = True
r.font.size = Pt(20)
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("A NumPy re-implementation of “SURF: Speeded Up Robust Features” "
              "(Bay, Tuytelaars and Van Gool) with an experimental evaluation")
r.font.size = Pt(12)
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = t.add_run("Implementation report – M.Tech assignment\nName: ____________________     "
              "Roll No.: ____________________")
r.font.size = Pt(11)
r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

# -------------------------------------------------------------- abstract --
H("Abstract")
avg_pts = np.mean([v["points"] for v in tim.values()])
sp = R["stereo"].get("SURF", {})
P("This report describes a complete, self-written implementation of the SURF local feature "
  "pipeline and a set of experiments that test the claims of the original paper. The code builds "
  "the detector, the orientation step, the 64- and 128-dimensional descriptors, the upright variant "
  "(U-SURF) and the Laplacian-sign matching strategy on top of a single integral image, using only "
  "NumPy array operations. It was checked with unit tests and then evaluated on four standard "
  "images under six families of controlled distortions (rotation, scale, perspective, blur, noise "
  "and contrast), on a homography-recovery task, and on a real stereo pair with ground-truth "
  "disparity. OpenCV's SIFT and ORB serve as reference points. The results confirm the "
  "central ideas of the paper: box-filter cost does not depend on filter size, the detector is "
  "markedly more stable than SIFT's under blur and noise, the orientation step is what makes the "
  "descriptor rotation invariant, and the Laplacian sign halves the number of descriptor "
  "comparisons at no cost in accuracy. Two claims were not reproduced in this setting: SURF-128 "
  "did not beat the 64-dimensional descriptor, and match precision drops noticeably for rotations "
  "that are not multiples of 90 degrees. Absolute run times are not comparable with compiled code "
  "and are discussed separately.")

# ---------------------------------------------------------- introduction --
H("1. Introduction")
P("Many computer vision systems start by finding a few hundred distinctive image locations and "
  "summarising the neighbourhood of each one with a vector of numbers. When the same physical "
  "point is found again in another photograph, and its vector is close to the first one, the two "
  "images can be related to each other. Panorama stitching, visual odometry, structure from "
  "motion and instance-level object recognition are all built on this idea.")
P("The quality of such a local feature is judged on two axes that pull against each other. The "
  "feature must survive changes of viewpoint, zoom, lighting and image quality, and it must be "
  "cheap enough to compute for every frame of a video. At the time SURF was proposed, SIFT was the "
  "accepted standard for robustness but was slow, because it filters the image with many Gaussian "
  "kernels and describes each point with 128 numbers. SURF sets out to keep most of that "
  "robustness while replacing every expensive operation with an approximation that can be "
  "evaluated from an integral image in constant time.")
P("The aims of this work were:", None)
bullets([
    "to write every stage of SURF without relying on an existing SURF library (the patented "
    "implementation is not shipped with the standard OpenCV packages in any case);",
    "to verify the implementation with tests that have known answers;",
    "to measure how well the implementation meets the paper's three promises: speed, "
    "repeatability of the detector, and distinctiveness of the descriptor; and",
    "to explain, in plain terms, where the results agree or disagree with the original paper "
    "and why.",
])

# ---------------------------------------------------------- method -------
H("2. The SURF method in brief")
P("SURF has three parts: a detector that decides where the features are and how large they are, "
  "a descriptor that turns the surrounding patch into a vector, and a matching rule. All three "
  "read pixel data only through an integral image.")

H("2.1 Integral image", 2)
P("The integral image IΣ stores, at every location, the sum of all pixels above and to the "
  "left of it. After one pass over the image, the sum inside any upright rectangle with corners "
  "A (top-left), B, C and D (bottom-right) is obtained from four look-ups:")
eq("Σ = IΣ(D) − IΣ(B) − IΣ(C) + IΣ(A)")
P("The important consequence is that a filter made of a few rectangles costs the same whether "
  "it is 9 pixels wide or 99. My implementation pads the table with a leading row and column of "
  "zeros so that rectangles touching the top or left edge need no special handling, and it "
  "clips rectangles at the borders so pixels outside the image count as zero.")

H("2.2 Fast-Hessian detector", 2)
P("Blob-like structures are found where the determinant of the Hessian matrix of the smoothed "
  "image is large. The Hessian at scale σ contains the second derivatives Lxx, Lyy and Lxy of "
  "the Gaussian-smoothed image. SURF replaces each Gaussian second-derivative kernel with a "
  "coarse box filter: Dyy is three stacked bands weighted +1, −2, +1; Dxx is the same "
  "pattern turned on its side; and Dxy is four squares in the diagonal quadrants with alternating "
  "signs. The smallest filter is 9×9 and corresponds to σ = 1.2. Because the boxes are "
  "only an approximation, the mixed term is re-weighted when forming the response:")
eq("det(H_approx) = Dxx · Dyy − (0.9 · Dxy)²")
P("Each response is divided by the filter area so that values from different filter sizes can "
  "be compared directly. Rather than shrinking the image to build a pyramid, SURF enlarges the "
  "filter. The first octave uses sizes 9, 15, 21 and 27; every further octave doubles the size "
  "increment (15, 27, 39, 51, then 27, 51, 75, 99, and so on) and doubles the sampling step. "
  "A filter of size L corresponds to a scale s = 1.2·L/9.")
P("A sample becomes a candidate if its response exceeds a threshold and is larger than all 26 "
  "neighbours in a 3×3×3 block across position and scale. The location and scale are then "
  "refined by fitting a quadratic to the neighbourhood (a second-order Taylor expansion) and "
  "solving for its peak; candidates whose peak lies more than half a sample away are discarded "
  "as unstable. The sign of the trace Dxx + Dyy (the Laplacian) is stored with each point: it "
  "says whether the blob is darker or brighter than its surroundings.")

H("2.3 Orientation", 2)
P("To make the descriptor independent of in-plane rotation, a dominant direction is assigned "
  "to every point. Haar wavelet responses of side 4s in x and y are computed at sample points "
  "within a radius of 6s, weighted by a Gaussian with σ = 2s, and plotted as 2-D vectors. A "
  "wedge of angle π/3 is swept around the origin; for each position of the wedge the vectors "
  "inside it are added, and the direction of the longest sum becomes the orientation. U-SURF "
  "skips this step and assumes the image is upright.")

H("2.4 Descriptor", 2)
P("A square window of side 20s, centred on the point and turned to its orientation, is divided "
  "into a 4×4 grid of cells. Inside each cell, 5×5 Haar responses (side 2s) are taken, "
  "rotated into the window's own frame, weighted by a Gaussian with σ = 3.3s, and summarised by "
  "four numbers: Σdx, Σdy, Σ|dx| and Σ|dy|. The 16 cells give 64 values, and the "
  "vector is scaled to unit length so that a uniform change of contrast does not affect it. The "
  "extended version (SURF-128) keeps separate sums of dx and |dx| for dy < 0 and dy ≥ 0, and "
  "likewise for dy, doubling the length to 128.")

H("2.5 Matching", 2)
P("Descriptors are compared by Euclidean distance. A point is only compared with points that "
  "have the same Laplacian sign, since a bright blob can never correspond to a dark one. A match "
  "is accepted when the nearest neighbour is clearly closer than the second nearest (distance "
  "ratio below 0.8).")

# ---------------------------------------------------------- implementation
H("3. Implementation")
P("The code is organised as a small Python package with no compiled extensions. The structure "
  "follows the paper's own decomposition so that each module can be read next to the "
  "corresponding section above.")
table(["Module", "Responsibility", "Key functions"], [
    ["surf/integral.py", "Integral image, clipped box sums, Haar wavelets",
     "integral_image, box_sum, haar_x, haar_y"],
    ["surf/detector.py", "Box-filter Hessian, scale space, NMS, interpolation",
     "hessian_layer, octave_filter_sizes, fast_hessian"],
    ["surf/descriptor.py", "Orientation, SURF-64, SURF-128, U-SURF",
     "assign_orientations, compute_descriptors"],
    ["surf/matching.py", "Sign-aware nearest neighbour + ratio test", "match_descriptors"],
    ["surf/__init__.py", "SURF class bundling all settings", "SURF.detect_and_compute"],
    ["experiments/", "Test images, warps, metrics, baselines, plots", "run_experiments.py"],
    ["tests/test_surf.py", "8 unit tests", "pytest"],
], "Code organisation.")

H("3.1 Design decisions", 2)
bullets([
    ("Vectorisation instead of loops. ", "Python loops over pixels would be thousands of times "
     "slower than the paper's C++ code. The box-sum helper therefore accepts whole arrays of "
     "rectangle corners: a full Hessian layer is eight array look-ups into the integral image, "
     "and the 109 orientation samples and 400 descriptor samples of every keypoint are evaluated "
     "in a single batch."),
    ("Odd lobe sizes. ", "All filter sizes have the form 6k + 3, so the lobe width L/3 is always "
     "odd and every filter has an exact centre pixel. The code relies on this to place the lobes "
     "symmetrically."),
    ("Sampling step. ", "The paper starts the first octave at a sampling step of 2 pixels to save "
     "time. I use a step of 1 in the first octave (doubling per octave) because localisation "
     "accuracy matters for the evaluation, and the step is a constructor parameter."),
    ("Border handling. ", "A candidate is accepted only if the largest filter used in its 3×3×3 "
     "comparison fits completely inside the image. Descriptor windows that cross the border are "
     "still computed, with outside pixels treated as zero."),
    ("Intensity scale. ", "Images are converted to grey values in [0, 1]. The detection "
     "threshold therefore has a different numeric value from OpenCV's (which uses 0–255); "
     "0.0002–0.0004 gives several hundred points on a 512×512 photograph."),
    ("Orientation search. ", "The π/3 wedge is evaluated at 42 evenly spaced angles, with "
     "angular differences wrapped to (−π, π] so that wedges straddling the ±π "
     "boundary are handled correctly."),
])

H("3.2 Verification", 2)
P("Before running any experiment, the building blocks were tested against answers known in "
  "advance. All eight tests pass.")
bullets([
    "Box sums agree with direct NumPy summation for 50 random rectangles, and rectangles that "
    "leave the image are clipped correctly.",
    "Haar responses have the right sign on a step edge and are zero along the edge direction.",
    "The filter sizes for the first three octaves equal those listed in the paper.",
    "A synthetic Gaussian blob of standard deviation 6 px is detected within 1.5 px of its "
    "centre at a scale between 4 and 9, with Laplacian sign −1 for a bright blob and +1 for a "
    "dark one.",
    "Descriptors have length 64 or 128 and unit norm.",
    "After an exact 90° rotation, more than 85 % of the matches land within 2 px of the "
    "true position.",
    "Matching a set of descriptors with itself returns the identity, and the Laplacian test "
    "halves the number of comparisons when half the points have each sign.",
])
figure(os.path.join(FIG, "e0_keypoints_camera.png"),
       "The 300 strongest SURF points on the ‘camera’ image. Circle radius is 2.5s, the line "
       "shows the assigned orientation, cyan marks dark-on-bright blobs (positive Laplacian) "
       "and orange bright-on-dark ones.", 10)

# --------------------------------------------------------- experiments ---
H("4. Experimental setup")
P("The paper evaluates on the Oxford affine-covariant benchmark sequences and on a museum object "
  "recognition set. Neither was reachable from the sandboxed environment used for this work, so "
  "the evaluation was rebuilt around ground truth that can be generated exactly:")
bullets([
    ("Images. ", "Four standard photographs bundled with scikit-image: camera (512×512), "
     "astronaut (512×512), coffee (400×600) and rocket (427×640), converted to grey."),
    ("Distortions. ", "Each image is warped with a known homography or degraded photometrically: "
     "rotation 0–180°, scaling ×0.5–×2, perspective tilt of increasing strength, "
     "Gaussian blur with σ up to 4 px, additive Gaussian noise with standard deviation up to 30 grey "
     "levels, and contrast changes from ×0.5 to ×1.6."),
    ("Real pair. ", "The Middlebury ‘motorcycle’ stereo pair distributed with scikit-image, which "
     "comes with a ground-truth disparity map for the left view."),
    ("Baselines. ", "OpenCV 4 SIFT and ORB, each limited to the same number of points as SURF "
     "(1000) for the robustness tests."),
    ("Machine. ", "A 4-core cloud container without a GPU; Python 3.13, NumPy 2."),
])
P("Three measurements are used:")
bullets([
    ("Repeatability: ", "the share of points that are detected again within 2.5 px of their "
     "projected position, counted only in the region visible in both images and measured in the "
     "lower-resolution frame. This is a simplified form of the overlap-error criterion of "
     "Mikolajczyk et al. used in the paper."),
    ("Correct matches and precision: ", "a match passing the 0.8 ratio test is correct if the "
     "ground-truth homography maps the first point within 3 px of the second. Precision is the "
     "share of accepted matches that are correct."),
    ("Run time: ", "median of three runs, measured per stage."),
])

# ------------------------------------------------------------- results ---
H("5. Results")

H("5.1 Box filters versus Gaussian derivatives", 2)
t_box = np.array(box["t_box"]) * 1000
t_g = np.array(box["t_gauss"]) * 1000
figure(os.path.join(FIG, "e1_box_vs_gaussian.png"),
       "Left: time to compute one full-resolution Hessian layer on the 512×512 image. Right: "
       "Pearson correlation between the box-filter and Gaussian det(H) maps.")
P(f"The left plot shows the property that motivates the whole design. The cost of a box-filter "
  f"layer stays flat ({t_box.min():.0f}–{t_box.max():.0f} ms) from L = 9 to L = 99, whereas "
  f"the Gaussian layer grows from {t_g[0]:.0f} ms to {t_g.max():.0f} ms because its kernel "
  f"widens with σ. The Gaussian code is SciPy's compiled C routine while the box filter is "
  f"NumPy indexing, which is why the Gaussian is faster at small sizes; what matters is the shape "
  f"of the two curves, and they cross at about L = 51. In a compiled implementation the box "
  f"filter's constant would be far smaller.")
P(f"The two determinant maps are strongly but not perfectly related (correlation "
  f"{min(box['corr']):.2f}–{max(box['corr']):.2f}). The approximation keeps the location of "
  f"blob centres but distorts the response between them, which is acceptable because only the "
  f"local maxima are used.")

H("5.2 Speed", 2)
rows = []
for name, v in tim.items():
    s = v["stages"]
    total = s["integral"] + s["detect"] + s["orient"] + s["desc64"]
    up = s["integral"] + s["detect"] + s["desc_upright"]
    s128 = s["integral"] + s["detect"] + s["orient"] + s["desc128"]
    rows.append([name, v["points"], ms(s["detect"]), ms(s["orient"]), ms(s["desc64"]),
                 ms(up), ms(total), ms(s128), ms(v["opencv"]["SIFT"]["time"])])
table(["Image", "Points", "Detect", "Orient.", "Desc. 64", "U-SURF total", "SURF total",
       "SURF-128 total", "OpenCV SIFT"], rows,
      "Run time per stage in milliseconds (median of 3 runs).")
mean_det = np.mean([v["stages"]["detect"] for v in tim.values()])
mean_or = np.mean([v["stages"]["orient"] for v in tim.values()])
mean_d = np.mean([v["stages"]["desc64"] for v in tim.values()])
P(f"Averaged over the four images, detection takes {ms(mean_det)} ms, orientation "
  f"{ms(mean_or)} ms and the 64-D descriptor {ms(mean_d)} ms. Skipping orientation (U-SURF) "
  f"removes the second-largest stage, and SURF-128 costs only a little more than SURF-64, both "
  f"in line with the ordering reported in the paper (U-SURF < SURF < SURF-128). Building the "
  f"integral image is negligible (about 4 ms).")
P("In absolute terms this NumPy code is roughly 20 to 35 times slower than OpenCV's compiled "
  "SIFT, so the paper's “three times faster than SIFT” result cannot be checked by comparing "
  "these two numbers: the gap is dominated by the language, not the algorithm. The fair "
  "same-language evidence for the speed argument is Section 5.1 and the stage ordering above.")

H("5.3 Repeatability of the detector", 2)
figure(os.path.join(FIG, "e3_repeatability.png"),
       "Repeatability of the Fast-Hessian detector compared with SIFT's difference-of-Gaussians "
       "detector and ORB's FAST corners, averaged over four images.")
kinds = ["rotation", "scale", "viewpoint", "blur", "noise", "brightness"]
rows = [[k] + [f"{mean_over(m, k, 'rep'):.2f}" for m in ("SURF", "SIFT", "ORB")] for k in kinds]
table(["Distortion", "Fast-Hessian (SURF)", "DoG (SIFT)", "FAST (ORB)"], rows,
      "Mean repeatability over all levels of each distortion.")
P("The Fast-Hessian detector is clearly more stable than SIFT's detector under blur and noise, "
  "slightly better under scale change, and comparable under perspective and contrast change. This is "
  "consistent with the paper's finding that Fast-Hessian is at least as repeatable as "
  "Hessian-Laplace and DoG while being cheaper. SIFT's detector is more repeatable under "
  "rotation; the box filters are axis-aligned, so their response to a structure rotated by 45° "
  "differs slightly from the response to the original. ORB's FAST corner detector scores highest "
  "on this point-distance measure; corners are sharply localised, whereas blob centres at "
  "coarse scales are harder to pin down to within 2.5 px.")

H("5.4 Descriptor matching", 2)
figure(os.path.join(FIG, "e4_correct_matches.png"),
       "Number of correct matches (mean over four images) for each distortion and strength.")
figure(os.path.join(FIG, "e4_precision.png"),
       "Precision of the accepted matches (ratio test 0.8).")
rows = []
for m in ("SURF", "U-SURF", "SURF-128", "SIFT", "ORB"):
    rows.append([m] + [f"{mean_over(m, k, 'precision'):.2f}" for k in kinds])
table(["Method"] + [k.capitalize() for k in kinds], rows,
      "Mean match precision per distortion family.")
r30 = lv["rotation"].index(30)
P(f"Several clear patterns emerge.")
bullets([
    ("Orientation does its job. ", f"With 30° of rotation, U-SURF finds only "
     f"{rob['U-SURF']['rotation']['correct'][r30]:.0f} correct matches per image against "
     f"{rob['SURF']['rotation']['correct'][r30]:.0f} for SURF. Without any rotation, U-SURF is "
     f"slightly better than SURF on scale, perspective, blur and noise, exactly as the paper "
     f"argues: an orientation estimate adds noise when it is not needed."),
    ("Rotation by multiples of 90° is easy, 45° is hard. ", "SURF precision is about 0.9 at "
     "90° and 180° but only 0.65–0.7 between them, while SIFT stays above 0.9 throughout. Both "
     "the box filters and the Haar wavelets are aligned with the pixel grid, and descriptor "
     "samples are taken at rounded pixel positions, so a diagonal rotation changes the responses "
     "more than a quarter turn does. This weakness of SURF is also widely reported in later "
     "comparisons."),
    ("SURF-128 was not better than SURF-64 here. ", "The paper reports SURF-128 as the most "
     "accurate variant in its recognition test. In these geometric tests the longer descriptor "
     "accepts fewer matches with similar or lower precision. A likely reason is that splitting the "
     "sums by sign spreads the same evidence over more bins, which helps to separate many "
     "different objects (the paper's recognition task) more than it helps to match one view of a "
     "scene to a distorted copy."),
    ("Blur, noise and contrast. ", "SURF gives more correct matches than SIFT under strong blur "
     "and under noise, because its detector keeps finding the same points; SIFT's matches remain "
     "more precise. Unit-length normalisation makes all SURF variants nearly insensitive to the "
     "contrast changes."),
    ("Overall gap to SIFT. ", "In precision, OpenCV SIFT is ahead of this SURF implementation in "
     "most tests. Part of the gap comes from localisation: points found in the coarser octaves "
     "(sampling step 4 or 8 px) are interpolated less accurately, and the fixed 3 px tolerance "
     "counts them as wrong even when the match is to the right structure."),
])

H("5.5 Effect of the Laplacian sign", 2)
rows = []
for e in lap:
    w, wo = e["with_sign"], e["without_sign"]
    rows.append([e["image"], f"{wo['comparisons']:,}", f"{w['comparisons']:,}",
                 f"{100 * w['comparisons'] / wo['comparisons']:.0f} %",
                 f"{wo['correct']} / {wo['precision']:.2f}", f"{w['correct']} / {w['precision']:.2f}"])
table(["Image", "Comparisons (no sign)", "Comparisons (sign)", "Ratio",
       "Correct / precision (no sign)", "Correct / precision (sign)"], rows,
      "Matching with and without the Laplacian-sign test (30° rotation).")
P("About half of all points are bright blobs and half are dark, so restricting comparisons to "
  "points of the same sign cuts the number of distance computations roughly in half. The number "
  "of correct matches and the precision are unchanged or marginally better, because the pairs "
  "that are skipped could only ever have produced wrong matches. This reproduces the paper's "
  "claim that the sign is a free speed-up.")

H("5.6 Application: image registration", 2)
rows = [[e["image"], e["matches"], e["inliers"], e["true_correct"],
         f"{e['corner_error_px']:.2f}"] for e in reg]
table(["Image", "Matches", "RANSAC inliers", "Truly correct", "Mean corner error (px)"], rows,
      "Recovering a combined perspective + rotation + scale + contrast change with RANSAC.")
P(f"For a practical end-to-end check, each image was warped with a strong combined distortion "
  f"(perspective, 20° rotation, 0.8× scale and a contrast change) and the homography was "
  f"estimated from SURF matches with RANSAC. In every case the recovered transformation places "
  f"the image corners within {max(e['corner_error_px'] for e in reg):.1f} px of their true "
  f"position, and the number of RANSAC inliers closely tracks the number of truly correct "
  f"matches, so the outliers left by the ratio test are easy to reject.")
figure(os.path.join(FIG, "e6_matches_astronaut.png"),
       "A random sample of SURF matches between the original and the distorted astronaut image. "
       "Green: correct according to the true homography; red: incorrect.", 15)

H("5.7 Real image pair", 2)
rows = []
for m in ("U-SURF", "SURF", "SURF-128", "SIFT", "ORB"):
    if m in ste:
        e = ste[m]
        rows.append([m, e["matches"], e["checked"], e["correct"], f"{e['precision']:.2f}"])
table(["Method", "Matches", "With ground truth", "Correct", "Precision"], rows,
      "Matching the Middlebury motorcycle stereo pair (1000 points per image).")
P("On real photographs taken from two positions, the ranking is similar to the synthetic tests. "
  "Because the two cameras are level, U-SURF delivers the largest number of correct matches of "
  "the SURF variants, which is exactly the situation for which the paper recommends it. SURF-128 "
  "gives the highest SURF precision on this pair, the one case in which the longer descriptor "
  "paid off.")
figure(os.path.join(FIG, "e7_stereo_usurf.png"),
       "U-SURF matches on the motorcycle stereo pair, checked against the ground-truth "
       "disparity (green correct, red incorrect).", 15)

# ---------------------------------------------------------- discussion ---
H("6. Discussion")
table(["Claim in the paper", "Outcome in this study"], [
    ["Box filters on an integral image cost the same at every scale",
     "Confirmed (Figure 2): flat cost from L = 9 to L = 99."],
    ["Fast-Hessian is as repeatable as slower detectors",
     "Confirmed against DoG for scale, blur, noise and contrast; weaker for 45° rotation."],
    ["Orientation assignment gives rotation invariance",
     "Confirmed: U-SURF collapses beyond about 15°, SURF does not."],
    ["U-SURF is faster and better when images are upright",
     "Confirmed on synthetic tests and on the real stereo pair."],
    ["Laplacian sign speeds up matching without loss",
     "Confirmed: about 50 % fewer comparisons, identical accuracy."],
    ["SURF-128 is the most distinctive variant",
     "Only partly: better on the stereo pair, not on the geometric tests."],
    ["SURF is several times faster than SIFT",
     "Not testable here: Python vs. compiled C++ dominates the comparison."],
], "Summary of the paper's claims against the evidence gathered here.")
P("The study also highlights two practical lessons. First, approximations that look crude on "
  "paper, such as replacing a smooth Gaussian kernel with three rectangles, can be very effective "
  "when the downstream step only needs the location of extrema. Second, the speed of SURF is a "
  "property of the algorithm combined with careful low-level engineering; a high-level language "
  "reproduces the first but not the second.")

H("7. Limitations and possible extensions")
bullets([
    "The evaluation uses synthetic distortions of four images and one real pair, not the Oxford "
    "sequences used in the paper, so the numbers are not directly comparable with the paper's "
    "tables.",
    "Repeatability is measured by point distance, not by the elliptical region-overlap error of "
    "the original benchmark.",
    "Haar responses and descriptor samples are taken at the nearest whole pixel; bilinear "
    "sampling would probably narrow the gap to SIFT at 45° rotation.",
    "The run time could be reduced substantially with Numba or a small C extension, which would "
    "allow a fair speed comparison with SIFT.",
    "SURF ignores colour and offers only scale and rotation invariance, not full affine "
    "invariance; these limits of the method itself also apply here.",
])

H("8. Conclusion")
P("A complete SURF pipeline was implemented from scratch, verified with unit tests and evaluated "
  "under controlled and real conditions. The implementation reproduces the paper's main "
  "technical ideas and most of its qualitative conclusions: constant-cost filtering through the "
  "integral image, a detector that is robust to blur, noise and scale changes, rotation "
  "invariance through orientation assignment, the advantage of U-SURF for upright images, and "
  "a free factor-of-two saving in matching from the Laplacian sign. The descriptor is less "
  "precise than SIFT under diagonal rotations, and the extended 128-D variant did not "
  "consistently help. Overall, the experiments support the paper's position that SURF offers a "
  "good balance between speed and robustness, while showing where that balance tips.")

H("References")
for ref in [
    "H. Bay, T. Tuytelaars and L. Van Gool. SURF: Speeded Up Robust Features. ECCV 2006, LNCS 3951, pp. 404–417.",
    "H. Bay, A. Ess, T. Tuytelaars and L. Van Gool. Speeded-Up Robust Features (SURF). Computer Vision and Image Understanding 110(3), 2008, pp. 346–359.",
    "D. G. Lowe. Distinctive image features from scale-invariant keypoints. International Journal of Computer Vision 60(2), 2004, pp. 91–110.",
    "P. Viola and M. Jones. Rapid object detection using a boosted cascade of simple features. CVPR 2001.",
    "K. Mikolajczyk and C. Schmid. A performance evaluation of local descriptors. IEEE TPAMI 27(10), 2005, pp. 1615–1630.",
    "E. Rublee, V. Rabaud, K. Konolige and G. Bradski. ORB: an efficient alternative to SIFT or SURF. ICCV 2011.",
    "D. Scharstein et al. High-resolution stereo datasets with subpixel-accurate ground truth. GCPR 2014 (Middlebury motorcycle pair).",
]:
    doc.add_paragraph(ref, style="List Number")

H("Appendix: running the code")
P("pip install -r requirements.txt\npython -m pytest -q tests\npython experiments/run_experiments.py\n"
  "python report/build_report.py", italic=True)
P("The experiment script writes every number used in this report to results/results.json and "
  "every figure to results/figures/, so the report can be regenerated exactly.")

doc.save(OUT)
print("saved", OUT)
