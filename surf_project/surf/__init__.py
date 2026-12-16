"""A from-scratch NumPy implementation of SURF (Bay, Tuytelaars, Van Gool).

Typical use::

    from surf import SURF
    surf = SURF(threshold=0.0004)
    keypoints, descriptors = surf.detect_and_compute(image)
"""
import numpy as np

from .integral import integral_image, to_gray_float, box_sum, haar_x, haar_y
from .detector import Keypoint, fast_hessian, hessian_layer, octave_filter_sizes
from .descriptor import assign_orientations, compute_descriptors
from .matching import match_descriptors

__all__ = [
    "SURF", "Keypoint", "integral_image", "to_gray_float", "box_sum", "haar_x",
    "haar_y", "fast_hessian", "hessian_layer", "octave_filter_sizes",
    "assign_orientations", "compute_descriptors", "match_descriptors",
]


class SURF:
    """Convenience wrapper bundling detector + descriptor settings.

    upright=True gives U-SURF (no orientation step), extended=True gives
    SURF-128.
    """

    def __init__(self, threshold=0.0004, octaves=4, layers=4, init_step=1,
                 upright=False, extended=False, max_points=None):
        self.threshold = threshold
        self.octaves = octaves
        self.layers = layers
        self.init_step = init_step
        self.upright = upright
        self.extended = extended
        self.max_points = max_points

    @property
    def name(self):
        if self.upright:
            return "U-SURF" + ("-128" if self.extended else "")
        return "SURF-128" if self.extended else "SURF"

    def detect(self, image):
        ii = integral_image(to_gray_float(image))
        return fast_hessian(ii, self.threshold, self.octaves, self.layers,
                            self.init_step, max_points=self.max_points)

    def detect_and_compute(self, image):
        ii = integral_image(to_gray_float(image))
        kps = fast_hessian(ii, self.threshold, self.octaves, self.layers,
                           self.init_step, max_points=self.max_points)
        if not self.upright:
            assign_orientations(ii, kps)
        desc = compute_descriptors(ii, kps, extended=self.extended, upright=self.upright)
        return kps, desc

    @staticmethod
    def signs(keypoints):
        return np.array([kp.laplacian for kp in keypoints], dtype=np.int8)
