"""Checks for the parts that are easy to get subtly wrong. Run: python -m tests.test_postprocess (or pytest)"""

import math

import numpy as np

from lungmate.postprocess import VIEWS, cancer_metrics, fuse


def test_fusion_averages_views_and_drops_lone_boxes():
    boxes = [[10, 10, 50, 50], [12, 10, 52, 50], [11, 11, 51, 51], [200, 200, 240, 240]]
    out = fuse(boxes, [0.9, 0.7, 0.8, 0.9], [1, 1, 1, 1], n_views=4, conf=0.25, iou_thr=0.55)
    assert len(out) == 1  # the lone box at (200, 200) is in 1 of 4 views: 0.9 / 4 < 0.25
    x1, y1, x2, y2, score, cls = out[0]
    assert np.isclose(x1, (10 * 0.9 + 12 * 0.7 + 11 * 0.8) / 2.4)  # score-weighted mean
    assert np.isclose(score, 0.8 * 3 / 4) and cls == 1  # mean score x 3 of 4 views


def test_tta_boxes_map_back_to_the_original_image():
    h, w = 60, 100  # non-square, so a swapped width/height would be caught
    image = np.zeros((h, w), np.uint8)
    image[10:25, 30:70] = 255  # box [30, 10, 70, 25]
    for transform, inverse in VIEWS:
        ys, xs = np.nonzero(transform(image))
        box_in_view = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], dtype=float)
        assert np.allclose(inverse(box_in_view, w, h), [[30, 10, 70, 25]])


def test_cancer_metrics_follow_the_paper_equations():
    px = 1 / 0.026458333  # pixels per cm, so a box of `px` pixels is 1 cm
    m = cancer_metrics([0, 0, 2 * px, px])  # 2 cm x 1 cm
    assert math.isclose(m["diameter_cm"], 2, rel_tol=1e-6)
    assert math.isclose(m["area_cm2"], 2, rel_tol=1e-6)
    assert math.isclose(m["perimeter_cm"], 6, rel_tol=1e-6)
    assert math.isclose(m["volume_cm3"], 4 / 3 * math.pi * 1 * 0.5 * 0.75, rel_tol=1e-6)  # depth = 1.5 cm
    assert math.isclose(m["weight_g"], m["volume_cm3"] * 1.05, rel_tol=1e-6)
    # A square box is a sphere: V = 4/3 * pi * r^3
    assert math.isclose(cancer_metrics([0, 0, px, px])["volume_cm3"], 4 / 3 * math.pi * 0.5**3, rel_tol=1e-6)


if __name__ == "__main__":
    test_fusion_averages_views_and_drops_lone_boxes()
    test_tta_boxes_map_back_to_the_original_image()
    test_cancer_metrics_follow_the_paper_equations()
    print("all checks passed")
