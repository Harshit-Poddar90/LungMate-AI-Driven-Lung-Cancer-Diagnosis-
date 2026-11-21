"""Train LungMate on AI-DLQMG with the settings from the paper (Sec. II-C).

Usage:
    python train.py                       # paper settings (batch 16 needs a GPU with 32 GB or more)
    python train.py batch=8 workers=2     # any Ultralytics train argument can be overridden
    python train.py resume=runs/lungmate-hybrid/weights/last.pt
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # no PyPI version check in every dataloader worker
import albumentations as A  # noqa: E402
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data import augment
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import attempt_load_one_weight
from ultralytics.utils import LOGGER
from ultralytics.utils.callbacks import mlflow as mlflow_hook
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.torch_utils import intersect_dicts

import lungmate  # noqa: F401  registers HybridBackbone for the model YAML

ROOT = Path(__file__).resolve().parent

PAPER_SETTINGS = dict(
    epochs=200,
    batch=16,
    imgsz=640,
    optimizer="AdamW",
    lr0=2e-4,
    lrf=0.002,  # Ultralytics semantics: final LR = lr0 * lrf (the paper lists this value as "final: 0.002")
    weight_decay=1e-3,
    fliplr=0.0,  # flips come from the Albumentations pipeline below, not from Ultralytics
    project=str(ROOT / "runs"),
    name="lungmate-hybrid",
)
LABEL_SMOOTHING = 0.1


class PaperAlbumentations(augment.Albumentations):
    """The paper's Albumentations pipeline: flips, rotations, brightness/contrast, noise, motion blur.

    Ultralytics' own Albumentations step applies light filters at p=0.01. This class replaces it.
    Scaling is already done by Ultralytics' random affine step (scale=0.5 by default).
    """

    def __init__(self, p=1.0):
        self.p = p
        self.contains_spatial = True  # tells Ultralytics to transform the boxes together with the image
        self.transform = A.Compose(
            [
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.GaussNoise(std_range=(0.02, 0.06), p=0.2),
                A.MotionBlur(blur_limit=7, p=0.2),
            ],
            bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"]),
        )
        LOGGER.info(f"albumentations (paper): {', '.join(type(t).__name__ for t in self.transform.transforms)}")


# Ultralytics builds its training transforms (including the rebuild for the last 10 no-mosaic
# epochs) from this module-level name, so swapping it here applies the paper pipeline everywhere.
augment.Albumentations = PaperAlbumentations


class SmoothBCE(torch.nn.BCEWithLogitsLoss):
    """BCE with label smoothing on the anchors that are matched to an object: t -> t * (1 - eps) + eps / 2.

    YOLOv11 has no separate objectness output, so a background anchor is trained towards 0 for every
    class. Smoothing those too would teach the model that every location is 5% likely to hold every
    class. As in YOLOv5, only matched anchors (any target > 0) are smoothed.
    """

    def __init__(self, eps):
        super().__init__(reduction="none")
        self.eps = eps

    def forward(self, logits, target):
        matched = target.amax(-1, keepdim=True) > 0
        return super().forward(logits, torch.where(matched, target * (1 - self.eps) + self.eps / 2, target))


def use_label_smoothing(trainer):
    """Apply label smoothing to the classification loss.

    Ultralytics removed its `label_smoothing` argument. Passing it only prints a deprecation
    warning, which is what happened in the original thesis run. This callback swaps the BCE inside
    the detection loss before the first batch.
    """
    trainer.model.criterion = v8DetectionLoss(trainer.model)
    trainer.model.criterion.bce = SmoothBCE(LABEL_SMOOTHING)


class LungMateTrainer(DetectionTrainer):
    """Ultralytics' detection trainer, with the YOLOv11s neck and head starting from COCO weights.

    The paper's run started from Ultralytics' COCO-trained yolo11s.pt (its args.yaml says
    `model: yolo11s.pt`). Here the backbone is the hybrid one, which loads ImageNet weights itself
    (lungmate/model.py). The neck and head are YOLOv11s' own and start from yolo11s.pt as in that run,
    except the last layer of each class branch, which predicts 4 cancer types instead of 80 COCO classes.
    """

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        if weights is None:  # a new run; a resumed run loads its own checkpoint instead
            coco = attempt_load_one_weight(str(ROOT / "yolo11s.pt"))[0].state_dict()  # downloaded if missing
            neck_head = {}
            for key, value in coco.items():  # keys look like "model.13.cv1.conv.weight"
                _, layer, rest = key.split(".", 2)
                if int(layer) >= 11:  # YOLOv11s layers 11-23 are layers 4-16 in configs/yolo11s-hybrid.yaml
                    neck_head[f"model.{int(layer) - 7}.{rest}"] = value
            neck_head = intersect_dicts(neck_head, model.state_dict())  # same name and shape only
            model.load_state_dict(neck_head, strict=False)
            LOGGER.info(f"Neck and head: {len(neck_head)} tensors from COCO-trained yolo11s.pt")
        return model


def main():
    # Ultralytics 8.3.81 starts MLflow whenever it is installed, and newer MLflow releases (3.14 here)
    # reject its './mlruns' file store, which crashes training. The paper does not use MLflow, so its
    # hook is switched off for this process only. Global Ultralytics settings are left unchanged.
    mlflow_hook.callbacks.clear()
    overrides = {k: yaml.safe_load(v) for k, v in (arg.split("=", 1) for arg in sys.argv[1:])}
    # resume=runs/lungmate-hybrid/weights/last.pt continues an interrupted run with the settings saved in it.
    last = overrides.pop("resume", None)
    model = YOLO(last or ROOT / "configs/yolo11s-hybrid.yaml")
    model.add_callback("on_train_start", use_label_smoothing)
    settings = {} if last else dict(data=str(ROOT / "configs/data.yaml"), **PAPER_SETTINGS)
    model.train(trainer=LungMateTrainer, **{**settings, **overrides}, resume=bool(last))


if __name__ == "__main__":  # required on Windows: dataloader workers re-import this file
    main()
