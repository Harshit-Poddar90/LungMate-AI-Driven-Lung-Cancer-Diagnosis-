"""Post-processing (paper Sec. II-C and II-D): test-time augmentation and cancer metrics."""

import math

import numpy as np
import torch
from torchvision.ops import batched_nms, box_iou

PIXEL_TO_CM = 0.026458333  # calibration factor used in the paper (= 2.54 cm / 96 px)
DENSITY = 1.05  # g/cm^3, soft-tissue density used for the weight estimate

# TTA views as (image transform, inverse box mapping). The inverse maps [x1, y1, x2, y2] boxes
# found in the transformed image back onto the original w x h image.
# np.rot90 turns the image 90 degrees counter-clockwise: original (x, y) -> rotated (y, w - x).
VIEWS = (
    (lambda im: im, lambda b, w, h: b),  # original
    (lambda im: im[:, ::-1], lambda b, w, h: np.stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]], 1)),  # h-flip
    (lambda im: im[::-1], lambda b, w, h: np.stack([b[:, 0], h - b[:, 3], b[:, 2], h - b[:, 1]], 1)),  # v-flip
    (np.rot90, lambda b, w, h: np.stack([w - b[:, 3], b[:, 0], w - b[:, 1], b[:, 2]], 1)),  # rotate 90
)


def detect(model, image, tta=True, conf=0.25, iou_thr=0.55):
    """Detect cancers in a BGR image. Returns an (N, 6) array of [x1, y1, x2, y2, confidence, class].

    With tta=True the slice is also run flipped horizontally, flipped vertically and rotated 90 degrees.
    The boxes are mapped back to the original image and fused (see `fuse`).
    """
    h, w = image.shape[:2]
    views = VIEWS if tta else VIEWS[:1]
    results = [r.boxes.cpu().numpy() for r in model.predict([np.ascontiguousarray(t(image)) for t, _ in views], conf=conf, verbose=False)]
    if not tta:
        return np.column_stack([results[0].xyxy, results[0].conf, results[0].cls])
    boxes = np.concatenate([inv(r.xyxy, w, h) for (_, inv), r in zip(views, results)])
    scores = np.concatenate([r.conf for r in results])
    classes = np.concatenate([r.cls for r in results])
    return fuse(boxes, scores, classes, len(views), conf, iou_thr)


def fuse(boxes, scores, classes, n_views, conf, iou_thr):
    """Weighted box fusion: average the predictions of the TTA views.

    NMS picks one representative per object. Every same-class box overlapping it (IoU > iou_thr)
    is a member of that object. The fused box is the score-weighted mean of the members. The fused
    score is the members' mean score times the fraction of views that found the object, so a box
    seen in only one of four views keeps a quarter of its score. Boxes below `conf` are dropped.
    """
    b, s, c = (torch.from_numpy(np.asarray(x, dtype=np.float32)) for x in (boxes, scores, classes))
    keep = batched_nms(b, s, c, iou_thr)
    member = (box_iou(b[keep], b) > iou_thr) & (c[keep, None] == c)
    weight = member * s
    count = member.sum(1)
    fused_box = weight @ b / weight.sum(1, keepdim=True)
    fused_score = weight.sum(1) / count * count.clamp(max=n_views) / n_views
    out = torch.column_stack([fused_box, fused_score, c[keep]]).numpy()
    return out[out[:, 4] >= conf]


def cancer_metrics(box, pixel_to_cm=PIXEL_TO_CM, density=DENSITY):
    """Size estimates from a bounding box [x1, y1, x2, y2] in pixels, paper Eqs. (1)-(6)."""
    w = (box[2] - box[0]) * pixel_to_cm
    h = (box[3] - box[1]) * pixel_to_cm
    depth = (w + h) / 2  # Eq. 4: unseen depth assumed to be the mean of width and height
    volume = 4 / 3 * math.pi * (w / 2) * (h / 2) * (depth / 2)  # Eq. 5: ellipsoid
    return {
        "diameter_cm": max(w, h),  # Eq. 1
        "area_cm2": w * h,  # Eq. 2
        "perimeter_cm": 2 * (w + h),  # Eq. 3
        "volume_cm3": volume,
        "weight_g": volume * density,  # Eq. 6
    }
