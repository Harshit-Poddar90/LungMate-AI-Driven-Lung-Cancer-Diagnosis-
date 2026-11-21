"""Detect lung cancer in CT slices from the command line and print the size estimates (paper Sec. II-D).

Usage:
    python predict.py docs/samples                    # a folder or a single image
    python predict.py scan.jpg --weights weights/yolo11s-baseline.pt --no-tta

Annotated copies of the images are saved to runs/predict/.
"""

import argparse
from pathlib import Path

import cv2
from ultralytics import YOLO

from lungmate import CANCER_TYPES
from lungmate.postprocess import cancer_metrics, detect

ROOT = Path(__file__).resolve().parent
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    parser = argparse.ArgumentParser(description="LungMate: detect lung cancer in CT slices")
    parser.add_argument("source", type=Path, help="image file or folder of images")
    parser.add_argument("--weights", default=ROOT / "weights/lungmate-hybrid.pt", help="trained checkpoint")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence")
    parser.add_argument("--no-tta", action="store_true", help="skip test-time augmentation (faster)")
    args = parser.parse_args()

    model = YOLO(args.weights)
    out_dir = ROOT / "runs/predict"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in args.source.iterdir() if p.suffix.lower() in IMAGE_TYPES) if args.source.is_dir() else [args.source]
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path.name}: not a readable image, skipped")
            continue
        detections = detect(model, image, tta=not args.no_tta, conf=args.conf)
        if not len(detections):
            print(f"{path.name}: no cancer detected")
        for *box, conf, cls in detections:
            letter = model.names[int(cls)]
            m = cancer_metrics(box)
            print(
                f"{path.name}: {CANCER_TYPES[letter]} ({letter}), confidence {conf:.2f} | "
                f"diameter {m['diameter_cm']:.2f} cm, area {m['area_cm2']:.2f} cm², perimeter {m['perimeter_cm']:.2f} cm, "
                f"volume {m['volume_cm3']:.2f} cm³, weight {m['weight_g']:.2f} g"
            )
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(image, f"{letter} {conf:.2f}", (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.imwrite(str(out_dir / path.name), image)
    print(f"Annotated images: {out_dir}")


if __name__ == "__main__":
    main()
