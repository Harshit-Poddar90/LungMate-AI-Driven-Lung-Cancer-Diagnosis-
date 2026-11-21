"""LungMate: AI-driven lung cancer diagnosis with quantitative cancer assessment (IEEE SENNET 2025)."""

from ultralytics.nn import tasks

from .model import HybridBackbone

# The dataset labels cancers with the letters of its source collection (Lung-PET-CT-Dx).
CANCER_TYPES = {
    "A": "Adenocarcinoma",
    "B": "Small cell carcinoma",
    "E": "Large cell carcinoma",
    "G": "Squamous cell carcinoma",
}

# Ultralytics looks up the layer names used in model YAMLs in the globals of ultralytics.nn.tasks.
# Registering the backbone there makes it part of the model definition in
# configs/yolo11s-hybrid.yaml. Because of that, the backbone survives Ultralytics rebuilding the
# model from YAML at the start of .train(). Swapping a layer on an already-built model does not:
# it is silently replaced by the stock layer.
tasks.HybridBackbone = HybridBackbone
