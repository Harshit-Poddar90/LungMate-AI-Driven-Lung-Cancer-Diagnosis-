"""LungMate desktop app (paper Sec. III, Figs. 5-6).

Open CT slices, detect cancers with the trained model and see each cancer's type and size estimates.
Two synchronised panels show the original scan and the analysed scan. The analysed panel can be
adjusted (brightness, contrast, sharpness, zoom up to 500%) and viewed in ten image processing modes.

Usage:
    python app.py                                             # hybrid model, with TTA
    python app.py --weights weights/yolo11s-baseline.pt --no-tta
"""

import argparse
import sys
from pathlib import Path
from string import Template

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from ultralytics import YOLO

from lungmate import CANCER_TYPES
from lungmate.postprocess import cancer_metrics, detect

ROOT = Path(__file__).resolve().parent
# Box colours of the paper's Fig. 1 (BGR): A red, B green, E blue, G golden yellow
COLORS = {"A": (0, 0, 255), "B": (0, 200, 0), "E": (255, 0, 0), "G": (0, 215, 255)}

STYLE = Template("""
    QWidget { background: $bg; color: $fg; font-family: "Segoe UI"; }
    QGroupBox { border: 1px solid $border; border-radius: 5px; margin-top: 10px; padding-top: 15px; }
    QGroupBox::title { color: $accent; subcontrol-origin: margin; left: 10px; }
    QSlider::groove:horizontal { height: 6px; background: $border; border-radius: 3px; margin: 0 8px; }
    QSlider::handle:horizontal { background: $accent; width: 16px; margin: -6px -8px; border-radius: 8px; }
    QPushButton { background: $button; border: 1px solid $border; border-radius: 4px; padding: 8px; min-width: 100px; }
    QPushButton:hover { background: $hover; }
    QPushButton:pressed { background: $accent; }
    QScrollArea { background: $view; }
""")
THEMES = {
    "dark": dict(bg="#2E2E2E", fg="#FFFFFF", border="#404040", accent="#00B4D8", button="#3A3A3A", hover="#4A4A4A", view="#1A1A1A"),
    "light": dict(bg="#FFFFFF", fg="#000000", border="#CCCCCC", accent="#007BFF", button="#F0F0F0", hover="#E0E0E0", view="#F8F8F8"),
}

ELLIPSE_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def canny(img, _):
    blurred = cv2.GaussianBlur(gray(img), (5, 5), 0)
    median = np.median(blurred)  # thresholds adapt to the slice's brightness
    return 255 - cv2.Canny(blurred, int(0.7 * median), int(min(255, 1.3 * median)))  # dark edges on white


def log_edges(img, _):
    laplacian = cv2.Laplacian(cv2.GaussianBlur(gray(img), (5, 5), 0), cv2.CV_64F)  # Laplacian of Gaussian
    return cv2.normalize(laplacian, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


# The ten processing modes of the paper (Fig. 5). Each takes a BGR image and the median kernel size.
MODES = {
    "Original": lambda img, k: img,
    "Grayscale": lambda img, k: gray(img),
    "Blur": lambda img, k: cv2.GaussianBlur(img, (15, 15), 0),
    "Canny edge detection": canny,
    "Erosion": lambda img, k: cv2.erode(img, ELLIPSE_3X3),
    "Dilation": lambda img, k: cv2.dilate(img, ELLIPSE_3X3),
    "LoG edge detection": log_edges,
    "Image negative": lambda img, k: 255 - img,
    "Median filtering": lambda img, k: cv2.medianBlur(img, k),
    "Thresholding": lambda img, k: cv2.threshold(gray(img), 127, 255, cv2.THRESH_BINARY)[1],
    "Adaptive threshold": lambda img, k: cv2.adaptiveThreshold(gray(img), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2),
}


class ImageView(QScrollArea):
    """Scrollable image panel. Its mouse wheel moves the shared zoom slider, so both panels zoom together."""

    def __init__(self, zoom):
        super().__init__()
        self.zoom = zoom
        self.pixmap = None
        self.label = QLabel(alignment=Qt.AlignCenter)
        self.setWidget(self.label)
        self.setWidgetResizable(True)
        self.setMinimumSize(480, 480)

    def set_image(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        self.pixmap = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888))
        self.apply_zoom()

    def apply_zoom(self):
        if self.pixmap:
            size = self.pixmap.size() * (self.zoom.value() / 100)
            self.label.setPixmap(self.pixmap.scaled(size, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def wheelEvent(self, event):
        self.zoom.setValue(self.zoom.value() + (10 if event.angleDelta().y() > 0 else -10))


class LungMateApp(QWidget):
    def __init__(self, model, tta, conf):
        super().__init__()
        self.model, self.tta, self.conf = model, tta, conf
        self.paths, self.index = [], 0
        self.image = self.analysed = None
        self.detections = np.zeros((0, 6))
        self.show_boxes, self.theme = True, "dark"
        self.setWindowTitle("LungMate: Lung Cancer Analyzer")
        self.setStyleSheet(STYLE.substitute(THEMES[self.theme]))

        # Sliders: (name, minimum, maximum, default)
        self.sliders = {}
        adjustments = QVBoxLayout()
        for name, low, high, default in [
            ("Brightness", -100, 100, 0),
            ("Contrast", -100, 100, 0),
            ("Sharpness", -100, 100, 0),
            ("Median filter", 3, 15, 5),  # kernel size, used by the "Median filtering" mode only
            ("Zoom %", 50, 500, 100),
        ]:
            slider = QSlider(Qt.Horizontal)
            slider.setRange(low, high)
            slider.setValue(default)
            slider.default = default
            value = QLabel(str(default), minimumWidth=30)
            slider.valueChanged.connect(lambda v, label=value: label.setText(str(v)))
            row = QHBoxLayout()
            row.addWidget(QLabel(name, minimumWidth=90))
            row.addWidget(slider)
            row.addWidget(value)
            adjustments.addLayout(row)
            self.sliders[name] = slider
        zoom = self.sliders["Zoom %"]

        self.original_view, self.analysed_view = ImageView(zoom), ImageView(zoom)
        for a, b in [(self.original_view, self.analysed_view), (self.analysed_view, self.original_view)]:
            a.horizontalScrollBar().valueChanged.connect(b.horizontalScrollBar().setValue)
            a.verticalScrollBar().valueChanged.connect(b.verticalScrollBar().setValue)
        for view in (self.original_view, self.analysed_view):
            zoom.valueChanged.connect(view.apply_zoom)

        self.modes = QListWidget()
        self.modes.addItems(list(MODES))
        self.modes.setCurrentRow(0)
        self.metrics = QLabel("Upload CT slices to start.", alignment=Qt.AlignTop)
        self.metrics.setStyleSheet("font-family: Consolas; padding: 8px;")
        self.modes.currentRowChanged.connect(self.redraw)
        for name in ("Brightness", "Contrast", "Sharpness", "Median filter"):
            self.sliders[name].valueChanged.connect(self.redraw)

        buttons = {
            "◀ Previous": lambda: self.open(self.index - 1),
            "Next ▶": lambda: self.open(self.index + 1),
            "Upload scans": self.upload,
            "Toggle boxes": self.toggle_boxes,
            "Reset": self.reset,
            "Light mode": self.toggle_theme,
            "Export": self.export,
        }
        navigation = QHBoxLayout()
        for text, action in buttons.items():
            button = QPushButton(text)
            button.clicked.connect(action)
            navigation.addWidget(button)
            if text == "Light mode":
                self.theme_button = button

        views = QHBoxLayout()
        views.addWidget(group("Original scan", self.original_view))
        views.addWidget(group("Analysis result", self.analysed_view))
        controls = QHBoxLayout()
        controls.addWidget(group("Image adjustments", adjustments), stretch=1)
        controls.addWidget(group("Processing modes", self.modes))
        controls.addWidget(group("Cancer metrics", self.metrics), stretch=1)
        layout = QVBoxLayout(self)
        layout.addLayout(views, stretch=1)
        layout.addLayout(controls)
        layout.addLayout(navigation)

    def upload(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Select CT slices", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if paths:
            self.paths = paths
            self.open(0)

    def open(self, index):
        """Load slice `index` and run the detector on it (once; the adjustments only change the display)."""
        if not 0 <= index < len(self.paths):
            return
        image = cv2.imread(self.paths[index])
        if image is None:
            QMessageBox.warning(self, "Open", f"Could not read {self.paths[index]}")
            return
        self.index, self.image = index, image
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.detections = detect(self.model, image, tta=self.tta, conf=self.conf)
        finally:
            QApplication.restoreOverrideCursor()
        self.setWindowTitle(f"LungMate: {Path(self.paths[index]).name} ({index + 1}/{len(self.paths)})")
        self.metrics.setText("\n\n".join(self.describe(d) for d in self.detections) or "No cancer detected.")
        self.original_view.set_image(self.image)
        self.redraw()

    def describe(self, detection):
        *box, conf, cls = detection
        letter = self.model.names[int(cls)]
        m = cancer_metrics(box)
        return (
            f"Type:      {CANCER_TYPES[letter]} ({letter}), confidence {conf:.2f}\n"
            f"Diameter:  {m['diameter_cm']:.2f} cm\n"
            f"Area:      {m['area_cm2']:.2f} cm²\n"
            f"Perimeter: {m['perimeter_cm']:.2f} cm\n"
            f"Volume:    {m['volume_cm3']:.2f} cm³\n"
            f"Weight:    {m['weight_g']:.2f} g"
        )

    def redraw(self):
        """Apply the adjustments and the processing mode to the slice, then draw the detections."""
        if self.image is None:
            return
        s = {name: slider.value() for name, slider in self.sliders.items()}
        img = cv2.convertScaleAbs(self.image, alpha=(s["Contrast"] + 100) / 100, beta=s["Brightness"])
        amount = s["Sharpness"] / 100  # unsharp masking: > 0 sharpens, < 0 softens
        img = cv2.addWeighted(img, 1 + amount, cv2.GaussianBlur(img, (0, 0), 3), -amount, 0)
        img = MODES[self.modes.currentItem().text()](img, s["Median filter"] | 1)  # median kernel must be odd
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if self.show_boxes:
            for x1, y1, x2, y2, conf, cls in self.detections:
                letter = self.model.names[int(cls)]
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[letter], 2)
                cv2.putText(img, f"{letter} {conf:.2f}", (int(x1), max(int(y1) - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[letter], 2)
        self.analysed = img
        self.analysed_view.set_image(img)

    def toggle_boxes(self):
        self.show_boxes = not self.show_boxes
        self.redraw()

    def reset(self):
        for slider in self.sliders.values():
            slider.setValue(slider.default)
        self.modes.setCurrentRow(0)

    def toggle_theme(self):
        self.theme_button.setText(f"{self.theme.title()} mode")  # offer the theme being left
        self.theme = "light" if self.theme == "dark" else "dark"
        self.setStyleSheet(STYLE.substitute(THEMES[self.theme]))

    def export(self):
        if self.analysed is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save analysed image", "", "Images (*.png *.jpg *.bmp)")
        if path and not cv2.imwrite(path, self.analysed):  # OpenCV images are BGR, which imwrite expects
            QMessageBox.warning(self, "Export", f"Could not save {path}")


def group(title, content):
    """A titled box around a widget or a layout."""
    box = QGroupBox(title)
    if isinstance(content, QWidget):
        layout = QVBoxLayout()
        layout.addWidget(content)
        content = layout
    box.setLayout(content)
    return box


def main():
    parser = argparse.ArgumentParser(description="LungMate desktop app")
    parser.add_argument("--weights", default=ROOT / "weights/lungmate-hybrid.pt", help="trained checkpoint")
    parser.add_argument("--conf", type=float, default=0.25, help="minimum detection confidence")
    parser.add_argument("--no-tta", action="store_true", help="skip test-time augmentation (faster)")
    args, qt_args = parser.parse_known_args()
    app = QApplication([sys.argv[0], *qt_args])
    app.setFont(QFont("Segoe UI", 10))
    window = LungMateApp(YOLO(args.weights), tta=not args.no_tta, conf=args.conf)
    window.showMaximized()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
