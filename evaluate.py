"""Evaluate trained models on the held-out test split with the metrics of the paper's Table 1.

Usage:
    python evaluate.py                               # baseline and hybrid weights in weights/
    python evaluate.py weights/lungmate-hybrid.pt    # any checkpoints

Each model runs over the test split twice, without and with test-time augmentation (TTA), through
the same `detect` function the GUI uses. The printed Markdown table has:

* mAP@0.5, mAP@0.5:0.95, precision, recall: standard detection metrics, computed with Ultralytics'
  metric code (precision and recall at the confidence that maximises F1).
* Accuracy: share of slices whose most confident detection names the right cancer type. Every slice
  in this dataset has exactly one labelled cancer. A slice without any detection counts as wrong.
* ms / slice: mean end-to-end time of `detect` (pre-processing, network, NMS, TTA fusion), batch 1.

Two more rows per model come from Ultralytics' own validator (`yolo val`) for reference. It keeps up
to one box per cancer type at each position (multi-label NMS), which scores higher than the single
type per box that the app shows, and its time counts only the network. Its second row is on the
validation split, where the paper's Table 1 numbers were measured: the paper's original model
(weights/yolo11s-baseline.pt) gets 90.4% mAP@0.5 there, against 84.0% on the test split.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torchvision.ops import box_iou
from ultralytics import YOLO
from ultralytics.utils.metrics import DetMetrics

from lungmate.postprocess import detect

ROOT = Path(__file__).resolve().parent
IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)


def test_images():
    data = yaml.safe_load((ROOT / "configs/data.yaml").read_text())
    return sorted((ROOT / "configs" / data["test"]).resolve().glob("*.jpg"))


def load_labels(image_path, w, h):
    """YOLO label file of an image -> (L, 5) array of [class, x1, y1, x2, y2] in pixels."""
    label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    c, x, y, bw, bh = np.loadtxt(label_path, ndmin=2).reshape(-1, 5).T
    return np.column_stack([c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h])


def true_positives(pred, gt):
    """(D, 10) bool: is each prediction a true positive at IoU 0.50, 0.55, ..., 0.95?

    COCO rule: predictions are visited from most to least confident. Each one claims the unclaimed
    label of its own class that it overlaps most, if that overlap reaches the IoU threshold.
    """
    tp = np.zeros((len(pred), len(IOU_THRESHOLDS)), bool)
    if not len(pred) or not len(gt):
        return tp
    iou = box_iou(torch.tensor(pred[:, :4], dtype=torch.float64), torch.tensor(gt[:, 1:])).numpy()  # (D, L)
    iou[pred[:, 5, None] != gt[None, :, 0]] = 0  # a prediction can only match a label of its class
    order = np.argsort(-pred[:, 4])
    order = order[iou[order].max(1) >= IOU_THRESHOLDS[0]]  # the rest can never be a true positive
    for j, threshold in enumerate(IOU_THRESHOLDS):
        claimed = np.zeros(len(gt), bool)
        for d in order:
            overlap = np.where(claimed, 0, iou[d])
            best = overlap.argmax()
            if overlap[best] >= threshold:
                tp[d, j] = claimed[best] = True
    return tp


def evaluate(model, images, tta):
    """Returns (Ultralytics DetMetrics, accuracy, ms per slice)."""
    detect(model, cv2.imread(str(images[0])), tta=tta)  # warm-up, so start-up cost is not timed
    stats, hits, seconds = [], 0, 0.0
    for path in images:
        image = cv2.imread(str(path))
        gt = load_labels(path, image.shape[1], image.shape[0])
        start = time.perf_counter()
        pred = detect(model, image, tta=tta, conf=0.001)  # low threshold: AP integrates over all confidences
        seconds += time.perf_counter() - start
        stats.append((true_positives(pred, gt), pred[:, 4], pred[:, 5], gt[:, 0]))
        top_class = pred[pred[:, 4].argmax(), 5] if len(pred) else -1
        hits += top_class == gt[0, 0]  # one labelled cancer per slice
    metrics = DetMetrics(names=model.names)
    metrics.process(*(np.concatenate(s) for s in zip(*stats)))
    return metrics, hits / len(images), 1000 * seconds / len(images)


def row(name, mode, metrics, accuracy, ms):
    """One Markdown table row from an Ultralytics DetMetrics object."""
    precision, recall, map50, map50_95 = metrics.mean_results()
    cells = " | ".join("–" if s is None else f"{100 * s:.1f}%" for s in [map50, map50_95, precision, recall, accuracy])
    per_class = ", ".join(f"{metrics.names[c]} {100 * metrics.class_result(i)[2]:.1f}" for i, c in enumerate(metrics.ap_class_index))
    return f"| {name} | {mode} | {cells} | {per_class} | {ms:.1f} |"


def main():
    weights = sys.argv[1:] or [ROOT / "weights/yolo11s-baseline.pt", ROOT / "weights/lungmate-hybrid.pt"]
    images = test_images()
    rows = []
    for w in weights:
        model, name = YOLO(w), Path(w).stem
        for tta in (False, True):
            rows.append(row(name, "yes" if tta else "no", *evaluate(model, images, tta)))
        # Reference: Ultralytics' own validator. It keeps several cancer types per box (multi-label NMS),
        # which scores higher than the single type per box that the app shows. Its time counts the network only.
        # The validation split is where the paper's numbers were measured.
        for split in ("test", "val"):
            val = model.val(data=str(ROOT / "configs/data.yaml"), split=split, plots=False, project=str(ROOT / "runs"), name="val", exist_ok=True)
            rows.append(row(name, f"no (`yolo val`, {split} split)", val, None, val.speed["inference"]))
    print(f"\nTest split ({len(images)} slices) unless a row says otherwise\n")
    print("| Model | TTA | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | Accuracy | AP@0.5 per class | ms / slice |")
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
