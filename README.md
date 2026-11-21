# LungMate

**Find lung cancer on a CT slice, name its type and estimate its size, all in one desktop app.**

[![Paper](https://img.shields.io/badge/paper-IEEE%20SENNET%202025-00629B)](https://doi.org/10.1109/SENNET64220.2025.11135937)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB)](https://www.python.org/)
[![PyQt5](https://img.shields.io/badge/GUI-PyQt5-41CD52)](https://pypi.org/project/PyQt5/)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-lightgrey)](LICENSE)

![LungMate detecting cancers on four CT slices](docs/detect.gif)

LungMate draws a box around the cancer on a CT slice, names its type (adenocarcinoma, small cell, large cell or squamous cell carcinoma) and estimates its diameter, area, perimeter, volume and weight. The desktop app shows the original scan and the analysed scan side by side, with image adjustments, ten processing modes and a synchronised zoom. **[Watch the 83-second walkthrough (docs/demo.mp4)](docs/demo.mp4)**: a cursor walks through the app while captions explain each step.

This repository is the code of the paper:

> H. Poddar and Sivakumar R, "LungMate: AI-Driven Lung Cancer Diagnosis with Quantitative Cancer Assessment," *2025 4th International Conference on Sensors and Related Networks (SENNET), Special Focus on Digital Healthcare*, IEEE, 2025, pp. 1–5. [doi:10.1109/SENNET64220.2025.11135937](https://doi.org/10.1109/SENNET64220.2025.11135937)

## Why LungMate

Lung cancer causes more cancer deaths worldwide than any other cancer, and finding it early gives patients the best chance. Conventional diagnosis relies on 3D CT analysis with segmentation: accurate, but slow, expensive and dependent on powerful hardware that many hospitals with limited resources do not have. LungMate takes a lighter path:

* **Single 2D slices instead of a 3D reconstruction.** It needs far less computing than a 3D analysis.
* **Detection, type and size in one step.** One model finds the cancer and names its type; the size estimates follow from its box.
* **A desktop app instead of code.** Clinicians open the slices, compare the result with the original scan and read the measurements, without writing any Python.

## The desktop app

![The LungMate desktop app](docs/app.png)

| Part of the window | What it does | Why it is there |
|---|---|---|
| **Original scan** and **Analysis result** | the slice as loaded, and the same slice with the detected cancers | check what the model found against the raw scan |
| **Cancer metrics** | type and confidence of every detected cancer, with its diameter, area, perimeter, volume and weight ([how they are calculated](#how-the-cancer-metrics-are-calculated)) | the key numbers at a glance, without measuring by hand |
| **Image adjustments** | brightness, contrast, sharpness, median filter size, zoom from 50% to 500% | make faint structures visible |
| **Processing modes** | ten image processing views of the analysed slice | look at the tumour's edges, shape and density separately |
| **Buttons** | previous and next slice, upload scans, show or hide boxes, reset, light or dark theme, export | step through a series, see the tissue under a box, save the result |

**Upload scans** opens one or more CT slices (PNG, JPG or BMP), and **Previous** and **Next** step through them. Each slice is analysed once, when it opens. The box colours follow the paper's Fig. 1: adenocarcinoma red, small cell green, large cell blue and squamous cell golden yellow.

### Ten processing modes

![The ten processing modes](docs/modes.gif)

| Mode | What it shows |
|---|---|
| Grayscale | gray levels only, for example without the colours of a fused PET/CT slice |
| Blur, Median filtering | less noise; median filtering keeps the edges sharp (kernel size from the *Median filter* slider) |
| Canny edge detection, LoG edge detection | the outlines of the tumour and of the structures around it |
| Erosion, Dilation | bright regions shrunk or grown, which shows how thin structures connect |
| Image negative | inverted brightness |
| Thresholding, Adaptive threshold | bright, dense tissue separated from the rest; the adaptive version decides per neighbourhood, so local structure stays visible |

### Adjustments, zoom and themes

![Adjustments, synchronised zoom, boxes and themes](docs/adjust.gif)

The zoom is synchronised: zooming or scrolling one panel moves the other, so the same spot stays side by side. The mouse wheel zooms as well. **Toggle boxes** hides the boxes to show the tissue underneath, **Export** saves the analysed image with all adjustments, and **Reset** sets every slider back.

All recordings above come from the real app, driven by [docs/record_demo.py](docs/record_demo.py) with the hybrid model on the four sample slices in [docs/samples](docs/samples).

## How it works

```mermaid
flowchart LR
    X[CT slice<br/>640 x 640] --> E[EfficientNet-B3<br/>local features]
    X --> S[Swin-T<br/>global context]
    E --> C[CBAM<br/>channel + spatial attention]
    C --> F[concatenate<br/>fully connected fusion<br/>Dropout 0.2]
    S --> F
    F -->|P3, P4, P5| H[YOLOv11s<br/>neck + detection head]
    H --> T[test-time augmentation<br/>+ box fusion]
    T --> D[cancer type, box,<br/>size estimates]
```

### The hybrid model (paper Sec. II-C, Fig. 2)

LungMate is YOLOv11s with its backbone replaced by a hybrid one ([lungmate/model.py](lungmate/model.py)). Two ImageNet-pretrained encoders look at the same slice, and each part has its own job:

| Part | Job | Why this part |
|---|---|---|
| **EfficientNet-B3** | local features: texture and edges | a CNN designed for high accuracy per computation |
| **Swin Transformer (Swin-T)** | global context: where the tumour sits and what surrounds it | attention inside shifted windows covers the whole slice, at a cost that grows only linearly with the image size |
| **CBAM** | re-weights the EfficientNet features, first per channel, then per position | meant to emphasise the tumour and suppress the background |
| **Fusion** | concatenates both feature maps and fuses them with a fully connected layer, followed by Dropout(0.2) | combines detail with context; the dropout counters overfitting |
| **YOLOv11s neck and head** | turn the fused features into boxes, cancer types and confidences | the small YOLOv11 variant, a one-stage detector: everything in a single pass |

Fusion happens at strides 8, 16 and 32, with 256, 256 and 512 channels: exactly what the YOLOv11s neck expects, so the neck and head are used unchanged ([configs/yolo11s-hybrid.yaml](configs/yolo11s-hybrid.yaml)). The model has 42.6 M parameters.

### Test-time augmentation (paper Sec. II-C)

The app looks at every slice four times: as is, flipped horizontally, flipped vertically and rotated by 90°. The boxes are mapped back to the original slice and fused. Boxes of the same type that overlap (IoU > 0.55) are averaged, weighted by confidence, and a box found in one view out of four keeps a quarter of its confidence, so a cancer has to be found from several directions to keep a high confidence ([lungmate/postprocess.py](lungmate/postprocess.py)). `python app.py --no-tta` skips this for speed.

### Training (paper Sec. II-C)

The hybrid model was trained with [train.py](train.py) and the paper's settings:

| Setting | Value |
|---|---|
| Epochs, image size, batch | 200, 640 × 640, 16 |
| Optimizer | AdamW, `lr0=0.0002`, `lrf=0.002`, weight decay 0.001 |
| Label smoothing | 0.1 |
| Augmentation | flips, 90° rotations, brightness and contrast, noise, motion blur (Albumentations), plus Ultralytics' mosaic and scaling |
| Starting weights | backbone: ImageNet; neck and head: COCO-trained YOLOv11s |
| Hardware | one NVIDIA GH200 GPU, 4.6 hours |

The training curves and the exact settings of the run are in [results/lungmate-hybrid](results/lungmate-hybrid).

## How the cancer metrics are calculated

Tumour size is one of the things doctors use to stage a cancer and to follow it over time, and measuring it normally takes a 3D reconstruction. LungMate estimates it from the detected box alone (paper Sec. II-D, `cancer_metrics` in [lungmate/postprocess.py](lungmate/postprocess.py)). The example in every step is the squamous cell carcinoma in the [screenshot above](#the-desktop-app) (`docs/samples/g.jpg`).

**1. Box size in pixels.** The model returns each box as its corners $(x_1, y_1)$ and $(x_2, y_2)$, in pixels of the slice. Its width is $x_2 - x_1$ and its height $y_2 - y_1$.
*Example:* 79.99 px wide and 94.85 px high.

**2. Pixels to centimetres.** Width and height are multiplied by the paper's calibration factor $k$ = 0.026458333 cm per pixel (2.54 cm / 96 pixels).
*Example:* $w$ = 79.99 × 0.026458333 = 2.116 cm and $h$ = 94.85 × 0.026458333 = 2.510 cm.

**3. Size, shape and weight.** Six quantities follow from $w$ and $h$, using the paper's equations (1) to (6):

| Quantity | Formula | Idea | Example |
|---|---|---|---|
| Diameter | $d = \max(w, h)$ | the longer side of the box | max(2.116, 2.510) = **2.51 cm** |
| Area | $A = w \cdot h$ | the area of the box | 2.116 × 2.510 = **5.31 cm²** |
| Perimeter | $P = 2(w + h)$ | the distance around the box | 2 × (2.116 + 2.510) = **9.25 cm** |
| Depth | $t = (w + h) / 2$ | one slice cannot show the depth, so it is taken as the mean of width and height | (2.116 + 2.510) / 2 = 2.313 cm |
| Volume | $V = \frac{4}{3}\pi \cdot \frac{w}{2} \cdot \frac{h}{2} \cdot \frac{t}{2}$ | an ellipsoid with half the width, height and depth as its radii | 4/3 × π × 1.058 × 1.255 × 1.1565 = **6.43 cm³** |
| Weight | $m = 1.05 \cdot V$ | the volume times the density of soft tissue, 1.05 g/cm³ | 1.05 × 6.43 = **6.75 g** |

The bold numbers are what the app's **Cancer metrics** panel shows for this slice. They are estimates from a box, not clinical measurements; see [Limitations](#limitations).

## Quick start

Python 3.11 and an NVIDIA GPU are recommended. The app also runs on a CPU, only slower.

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Run the scripts from the repository root:

```bash
python app.py                    # the desktop app: click "Upload scans" and pick slices, e.g. from docs/samples
python predict.py docs/samples   # the same analysis in the terminal; annotated images go to runs/predict/
```

| Checkpoint | What it is |
|---|---|
| `weights/lungmate-hybrid.pt` | the hybrid model described above, trained with `train.py`. The app runs it by default. |
| `weights/yolo11s-baseline.pt` | the checkpoint of the original thesis run, with which the paper's Table 1 was measured: a plain YOLOv11s. Run the app with it: `python app.py --weights weights/yolo11s-baseline.pt` |

To train or evaluate, download the dataset first (next section):

```bash
python train.py                     # the paper's settings, batch 16: needs a GPU with 32 GB or more
python train.py batch=8 workers=2   # the same weight updates on a 6 GB GPU (see Implementation notes)
python evaluate.py                  # detection metrics of both checkpoints
```

## Dataset

[AI-DLQMG](https://universe.roboflow.com/genova-university-ngc6d/ai-dlqmg) (Roboflow Universe, version 1, CC BY 4.0): 6,789 CT slices from the [Lung-PET-CT-Dx](https://doi.org/10.7937/TCIA.2020.NNC2-0461) collection of The Cancer Imaging Archive, resized to 640 × 640, with one box per cancer. Download the **YOLOv11** export of version 1 and unzip it so that the folders look like `datasets/ai-dlqmg/{train,valid,test}/{images,labels}`.

| Split | Slices | A: adenocarcinoma | B: small cell | E: large cell | G: squamous cell |
|---|---:|---:|---:|---:|---:|
| train | 5,429 | 3,895 | 536 | 23 | 982 |
| valid | 680 | 0 | 186 | 0 | 494 |
| test | 680 | 0 | 190 | 20 | 470 |

The numbers are boxes per class. The split comes with the dataset and is used as is.

## Repository layout

```
├── app.py                    desktop app (PyQt5), paper Sec. III, Figs. 5-6
├── predict.py                the app's analysis on the command line
├── train.py                  training with the paper's settings, Sec. II-C
├── evaluate.py               detection metrics of both checkpoints
├── configs/
│   ├── yolo11s-hybrid.yaml   model: hybrid backbone + YOLOv11s neck and head
│   └── data.yaml             dataset paths and class names
├── lungmate/
│   ├── model.py              EfficientNet-B3 + Swin-T + CBAM backbone, Fig. 2
│   └── postprocess.py        test-time augmentation, box fusion, cancer metrics (Sec. II-D)
├── weights/                  lungmate-hybrid.pt (the app's model), yolo11s-baseline.pt (thesis run)
├── results/                  training curves and settings of both checkpoints
├── tests/                    checks for the parts that are easy to get subtly wrong
└── docs/
    ├── samples/              one CT slice per cancer type
    ├── app.png, *.gif, demo.mp4   the recordings in this README
    └── record_demo.py        records them from the real app
```

## Implementation notes

<details>
<summary>How the paper's design maps to the code, and why (for reviewers)</summary>

* **The backbone is a layer of the model YAML.** Ultralytics rebuilds the model from its YAML file when training starts. A backbone attached to an already-built model is silently replaced by the stock one. `lungmate/__init__.py` registers `HybridBackbone` with the Ultralytics YAML parser, so the hybrid model is what gets trained, saved and loaded.
* **Pretrained weights are loaded inside the backbone,** for the same reason: they survive the rebuild.
* **The neck and head start from COCO-trained YOLOv11s weights.** `train.py` copies them from Ultralytics' `yolo11s.pt`, shifting the layer numbers to the new backbone. Only the last layer of each class branch starts from scratch, because it predicts 4 cancer types instead of 80 COCO classes.
* **The fusion layer is a 1 × 1 convolution.** The paper fuses with a fully connected layer. Applied to every pixel of a feature map, a fully connected layer is a 1 × 1 convolution, and that keeps the spatial layout the detection head needs.
* **Label smoothing is implemented in the loss.** Ultralytics removed its `label_smoothing` argument; passing it only prints a warning. `train.py` swaps the classification BCE for a smoothed one, applied only to anchors matched to a cancer. YOLOv11 has no separate objectness output, so smoothing the background too would teach the model that every position is 5% likely to hold every cancer type.
* **The Albumentations pipeline replaces Ultralytics' built-in one,** which only applies light filters with a 1% chance. Ultralytics' own horizontal flip is turned off so that slices are not flipped twice. Scaling comes from Ultralytics' random affine step.
* **Small GPUs: gradient checkpointing and batch 8.** At 640 × 640 the two encoders store a lot of activations: even batch 8 needs about 12 GB. On GPUs under 32 GB the backbone recomputes them in the backward pass instead (gradient checkpointing), which brings batch 8 down to about 5 GB. Ultralytics accumulates gradients up to a nominal batch of 64 and scales the weight decay to match, so batch 8 gives the same updates as batch 16. Only the BatchNorm statistics see 8 instead of 16 images.
* **Test-time augmentation and box fusion use torchvision's NMS and IoU functions** instead of the `ensemble-boxes` package. That package needs `numba`, which does not support NumPy 2.3.

</details>

## Limitations

* **The size estimates are relative, not clinical.** 0.026458333 cm per pixel is 2.54 cm / 96, the size of a pixel on a 96-DPI screen, not the CT pixel spacing, and the slices were stretched to 640 × 640, which loses the scanner's spacing. Real measurements need the `PixelSpacing` of the original DICOM files. A box is also larger than the cancer itself, and the depth is assumed, not measured.
* **Uneven data.** Large cell carcinoma has 23 training slices, and adenocarcinoma has no validation or test slices.
* **Possible patient overlap between splits.** The dataset has several slices per patient, and the file names do not identify patients, so one patient's slices may be in more than one split.
* This is a research prototype, not a medical device.

## Tests

```bash
python -m tests.test_postprocess   # test-time augmentation box mapping, box fusion, cancer metric equations
python -m tests.test_train         # label smoothing
```

## Citation

```bibtex
@inproceedings{poddar2025lungmate,
  author    = {Poddar, Harshit and R, Sivakumar},
  title     = {{LungMate}: {AI}-Driven Lung Cancer Diagnosis with Quantitative Cancer Assessment},
  booktitle = {2025 4th International Conference on Sensors and Related Networks (SENNET), Special Focus on Digital Healthcare},
  publisher = {IEEE},
  year      = {2025},
  pages     = {1--5},
  doi       = {10.1109/SENNET64220.2025.11135937}
}
```

## License and acknowledgements

The code is released under [AGPL-3.0](LICENSE), the license of [Ultralytics](https://github.com/ultralytics/ultralytics), which it builds on. The backbone uses [timm](https://github.com/huggingface/pytorch-image-models) and its ImageNet weights. The dataset is [AI-DLQMG](https://universe.roboflow.com/genova-university-ngc6d/ai-dlqmg) (CC BY 4.0), built from the Lung-PET-CT-Dx collection: P. Li et al., "A Large-Scale CT and PET/CT Dataset for Lung Cancer Diagnosis," The Cancer Imaging Archive, 2020.

## About this code

This is refactored code: I rewrote my original thesis code approximately, following the paper, so some details differ from the original.
