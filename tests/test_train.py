"""Check the label smoothing used in training. Run: python -m tests.test_train (or pytest)"""

import torch

from train import SmoothBCE


def test_label_smoothing_only_touches_matched_anchors():
    logits = torch.zeros(1, 2, 4)  # 1 image, 2 anchors, 4 classes
    target = torch.tensor([[[0.8, 0, 0, 0], [0, 0, 0, 0]]])  # anchor 0 matched to class 0, anchor 1 background
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    loss = SmoothBCE(0.1)(logits, target)
    assert torch.allclose(loss[0, 0], bce(logits[0, 0], torch.tensor([0.8 * 0.9 + 0.05, 0.05, 0.05, 0.05])))
    assert torch.allclose(loss[0, 1], bce(logits[0, 1], target[0, 1]))  # background keeps its 0 targets


if __name__ == "__main__":
    test_label_smoothing_only_touches_matched_anchors()
    print("all checks passed")
