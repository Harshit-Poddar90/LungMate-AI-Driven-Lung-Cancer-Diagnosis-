"""Record the README media of the desktop app: a screenshot, three GIFs and a captioned demo video.

The script drives app.py the way a user would. A drawn mouse cursor glides to each control and
clicks it, sliders are dragged step by step, a spotlight marks the part of the window in use, and a
caption under the window explains every step. Nothing is staged: the detections and metrics are
exactly what the app shows for these slices. Only the file dialogs of "Upload scans" and "Export"
cannot be recorded offscreen, so the slices are handed to the app directly and Export is only shown.

    pip install imageio imageio-ffmpeg     # video writer, only needed for this script
    python docs/record_demo.py             # weights/lungmate-hybrid.pt, or pass another checkpoint
"""

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # render the window without showing it
if sys.platform == "win32":  # the offscreen renderer needs to be told where the fonts are
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ["WINDIR"], "Fonts"))

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont  # noqa: E402
from PyQt5.QtCore import QPoint, Qt  # noqa: E402
from PyQt5.QtGui import QFont, QImage  # noqa: E402
from PyQt5.QtWidgets import QApplication, QGroupBox, QPushButton, QStyle, QStyleOptionSlider, QWidget  # noqa: E402
from ultralytics import YOLO  # noqa: E402

DOCS = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS.parent))
from app import LungMateApp  # noqa: E402
from lungmate import CANCER_TYPES  # noqa: E402
from lungmate.postprocess import cancer_metrics  # noqa: E402

FPS = 30
SIZE = (1400, 950)  # window size; with the caption strip the frames are 1400 x 1056 (H.264 wants multiples of 8)
STRIP = 106  # height of the caption strip under the window
ACCENT = (0, 180, 216)  # the app's accent colour (RGB)

MODE_NOTES = {
    "Grayscale": "Gray levels only, for example without the colours of a fused PET/CT slice.",
    "Blur": "A Gaussian blur smooths noise and fine texture.",
    "Canny edge detection": "Thin outlines of the tumour and of the structures around it.",
    "Erosion": "Bright regions shrink, so thin structures disappear.",
    "Dilation": "Bright regions grow, so small gaps close.",
    "LoG edge detection": "Laplacian of Gaussian: edges and blobs in one view.",
    "Image negative": "Inverted brightness: dense tissue turns dark, air turns bright.",
    "Median filtering": "Removes speckle noise but keeps edges sharp. The Median filter slider sets its size.",
    "Thresholding": "Bright, dense tissue in white, everything else in black.",
    "Adaptive threshold": "The threshold is chosen per neighbourhood, so local structure stays visible.",
}
ADJUST_NOTES = {
    "Brightness": "Brightens or darkens the display, to bring out faint structures.",
    "Contrast": "Stretches the gray levels, so the borders between tissues stand out.",
    "Sharpness": "Unsharp masking sharpens edges; negative values soften the slice instead.",
}


def font(size, weight="normal"):
    """Segoe UI where it is installed (Windows), otherwise DejaVu Sans, which comes with matplotlib."""
    path = font_manager.findfont(font_manager.FontProperties(family=["Segoe UI", "DejaVu Sans"], weight=weight))
    return ImageFont.truetype(path, size)


FONTS = {"title": font(28, "bold"), "text": font(21), "brand": font(20, "semibold")}


def smooth(t):
    """Ease in and out (0 -> 1): slow start, slow end."""
    return t * t * (3 - 2 * t)


def cursor_sprite(scale):
    """A white arrow cursor with a black outline and a soft shadow, as RGBA floats. Its tip is at (4, 4)."""
    s = 4 * scale  # drawn 4x larger and shrunk at the end, for smooth edges
    shape = [(0, 0), (0, 17), (4.2, 13), (7.2, 19.6), (9.8, 18.4), (6.9, 12), (12.4, 12)]
    arrow = [(16 + x * s, 16 + y * s) for x, y in shape]
    size = (int(14 * s) + 48, int(22 * s) + 48)
    shadow = Image.new("L", size, 0)
    ImageDraw.Draw(shadow).polygon([(x + 8, y + 12) for x, y in arrow], fill=120)
    sprite = Image.new("RGBA", size, (0, 0, 0, 0))
    sprite.putalpha(shadow.filter(ImageFilter.GaussianBlur(10)))  # a black, blurred copy under the arrow
    ImageDraw.Draw(sprite).polygon(arrow, fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=5)
    return np.asarray(sprite.resize((size[0] // 4, size[1] // 4), Image.LANCZOS)).astype(np.float32) / 255


CURSOR, CURSOR_DOWN = cursor_sprite(1.7), cursor_sprite(1.5)  # normal, and slightly smaller while pressed


def paste(frame, sprite, x, y):
    """Alpha-blend an RGBA sprite onto an RGB frame, with its top-left corner at (x, y)."""
    h, w = sprite.shape[:2]
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    if x0 < x1 and y0 < y1:
        s = sprite[y0 - y : y1 - y, x0 - x : x1 - x]
        frame[y0:y1, x0:x1] = frame[y0:y1, x0:x1] * (1 - s[..., 3:]) + 255 * s[..., :3] * s[..., 3:]


def strip(title, text):
    """The caption under the window: a bold title and one line of explanation."""
    image = Image.new("RGB", (SIZE[0], STRIP), (24, 26, 31))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 7, STRIP), fill=ACCENT)
    draw.text((32, 14), title, font=FONTS["title"], fill="white")
    draw.text((32, 60), text, font=FONTS["text"], fill=(201, 209, 217))
    draw.text((SIZE[0] - 32, STRIP // 2), "LungMate", font=FONTS["brand"], fill=ACCENT, anchor="rm")
    return np.asarray(image)


def card(lines):
    """A full-frame title card over a dark, blurred CT slice. `lines`: (text, font, colour, gap below)."""
    w, h = SIZE[0], SIZE[1] + STRIP
    ct = Image.open(DOCS / "samples/g.jpg").convert("RGB")
    scale = max(w / ct.width, h / ct.height)
    ct = ct.resize((round(ct.width * scale), round(ct.height * scale)), Image.LANCZOS)
    left, top = (ct.width - w) // 2, (ct.height - h) // 2
    image = Image.eval(ct.crop((left, top, left + w, top + h)).filter(ImageFilter.GaussianBlur(14)), lambda v: v * 0.28)
    draw = ImageDraw.Draw(image)
    y = (h - sum(f.size + gap for _, f, _, gap in lines)) // 2
    for text, f, colour, gap in lines:
        draw.text((w // 2, y), text, font=f, fill=colour, anchor="mt")
        y += f.size + gap
    return np.asarray(image)


def point(window, widget, x=None, y=None):
    """A point inside a widget, (x, y) or its centre, in window coordinates."""
    c = widget.rect().center()
    p = widget.mapTo(window, QPoint(c.x() if x is None else int(x), c.y() if y is None else int(y)))
    return p.x(), p.y()


def rect(window, widget):
    """A widget's rectangle in window coordinates: x, y, width, height."""
    p = widget.mapTo(window, QPoint(0, 0))
    return p.x(), p.y(), widget.width(), widget.height()


def slider_handle(window, slider):
    """The centre of a slider's handle, in window coordinates."""
    option = QStyleOptionSlider()
    slider.initStyleOption(option)
    handle = slider.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, slider)
    return point(window, slider, handle.center().x(), handle.center().y())


def list_row(window, modes, row):
    """A point on one row of the processing mode list, after scrolling the row into view."""
    modes.scrollToItem(modes.item(row))
    r = modes.visualItemRect(modes.item(row))
    p = modes.viewport().mapTo(window, QPoint(r.left() + 70, r.center().y()))
    return p.x(), p.y()


def slice_point(window, view, x, y):
    """Where pixel (x, y) of the slice is drawn in a panel, in window coordinates."""
    label, zoom = view.label, view.zoom.value() / 100
    offset_x = max(0, (label.width() - label.pixmap().width()) // 2)  # the image is centred in its panel
    offset_y = max(0, (label.height() - label.pixmap().height()) // 2)
    return point(window, label, offset_x + x * zoom, offset_y + y * zoom)


class Recorder:
    """Writes the demo video frame by frame: the app window, a drawn cursor, a spotlight and a caption."""

    def __init__(self, window, writer):
        self.window, self.writer, self.frames = window, writer, 0
        self.cursor = np.array([SIZE[0] * 0.55, SIZE[1] * 0.45])
        self.pressed = self.busy = False
        self.hovered = None
        self.ripples = []  # click rings: [x, y, frames since the click]
        self.spots, self.spot, self.spot_goal = [], 0.0, 0.0  # spotlight rectangles, strength now, strength wanted
        self.blank = self.caption = self.old_caption = strip("", "")
        self.fade = 1.0  # caption change: the old caption fades out until 0.5, the new one fades in until 1
        self.spin = 0  # angle of the busy indicator
        self.clips = {"detect": [], "modes": [], "adjust": []}  # keyframes of the README GIFs
        self.grab()

    def grab(self):
        """Take a new picture of the window, after the app has changed."""
        QApplication.processEvents()
        image = self.window.grab().toImage().convertToFormat(QImage.Format_RGB888)
        bits = image.constBits()
        bits.setsize(image.byteCount())
        rows = np.frombuffer(bits, np.uint8).reshape(image.height(), image.bytesPerLine())
        self.base = rows[:, : image.width() * 3].reshape(image.height(), image.width(), 3).copy()

    def shown_caption(self):
        """The caption on screen. The old text fades out before the new one fades in, so they never overlap."""
        if self.fade >= 1:
            return self.caption
        if self.fade < 0.5:
            return cv2.addWeighted(self.blank, 2 * self.fade, self.old_caption, 1 - 2 * self.fade, 0)
        return cv2.addWeighted(self.caption, 2 * self.fade - 1, self.blank, 2 - 2 * self.fade, 0)

    def compose(self):
        """The current video frame: window, spotlight, click rings, cursor and caption."""
        frame = self.base.copy()
        if self.spot > 0:  # dim everything but the spotlight rectangles, and outline them
            mask = np.full(frame.shape[:2], 1 - 0.6 * self.spot, np.float32)
            for x, y, w, h in self.spots:
                mask[y : y + h, x : x + w] = 1
            frame = (frame * mask[..., None]).astype(np.uint8)
            outlined = frame.copy()
            for x, y, w, h in self.spots:
                cv2.rectangle(outlined, (x - 3, y - 3), (x + w + 2, y + h + 2), ACCENT, 3, cv2.LINE_AA)
            frame = cv2.addWeighted(outlined, self.spot, frame, 1 - self.spot, 0)
        for x, y, age in self.ripples:  # a ring that grows and fades after each click
            ring = frame.copy()
            cv2.circle(ring, (int(x), int(y)), int(8 + 2.2 * age), ACCENT, 3, cv2.LINE_AA)
            frame = cv2.addWeighted(ring, 1 - age / 12, frame, age / 12, 0)
        x, y = self.cursor.astype(int)
        if self.busy:  # the app shows a wait cursor while the model runs
            cv2.ellipse(frame, (x + 26, y + 30), (9, 9), self.spin, 0, 270, ACCENT, 3, cv2.LINE_AA)
        paste(frame, CURSOR_DOWN if self.pressed else CURSOR, x - 4, y - 4)
        return np.vstack([frame, self.shown_caption()])

    def write(self, frame):
        self.writer.append_data(frame)
        self.frames += 1

    def step(self, frames=1):
        """Write frames, advancing the animations by one frame each."""
        for _ in range(frames):
            self.write(self.compose())
            self.ripples = [[x, y, age + 1] for x, y, age in self.ripples if age < 11]
            self.spot += float(np.clip(self.spot_goal - self.spot, -1 / 8, 1 / 8))
            self.fade = min(1.0, self.fade + 1 / 10)
            self.spin = (self.spin + 15) % 360

    def hold(self, seconds):
        self.step(round(seconds * FPS))

    def show(self, image, seconds):
        """A still image, such as a title card."""
        for _ in range(round(seconds * FPS)):
            self.write(image)

    def crossfade(self, a, b, seconds=0.6):
        n = round(seconds * FPS)
        for i in range(1, n + 1):
            self.write(cv2.addWeighted(b, i / n, a, 1 - i / n, 0))

    def say(self, title, text=""):
        """Change the caption, with a short fade."""
        self.old_caption, self.caption, self.fade = self.shown_caption(), strip(title, text), 0.0

    def spotlight(self, *widgets):
        """Dim the window except these widgets. Without widgets, the spotlight fades out."""
        if widgets:
            self.spots = [rect(self.window, w) for w in widgets]
        self.spot_goal = 1.0 if widgets else 0.0

    def hover(self, widget):
        """Show a button in its hover state, as if the mouse were over it (None: no button)."""
        if self.hovered is not None:
            self.hovered.setAttribute(Qt.WA_UnderMouse, False)
            self.hovered.update()
        self.hovered = widget if isinstance(widget, QPushButton) else None
        if self.hovered is not None:
            self.hovered.setAttribute(Qt.WA_UnderMouse, True)
            self.hovered.update()
        self.grab()

    def move(self, target, seconds=None):
        """Glide the cursor to a point along a slight arc, easing in and out."""
        self.hover(None)
        start, end = self.cursor.copy(), np.array(target, float)
        distance = float(np.linalg.norm(end - start))
        frames = max(1, round((seconds or min(1.0, 0.35 + distance / 1800)) * FPS))
        normal = np.array([start[1] - end[1], end[0] - start[0]]) / max(distance, 1)
        for i in range(1, frames + 1):
            e = smooth(i / frames)
            self.cursor = start + (end - start) * e + normal * math.sin(math.pi * e) * 0.08 * distance
            self.step()

    def point_at(self, target, seconds=None):
        """Move to a widget's centre or to a point (x, y). A button under the cursor lights up."""
        if isinstance(target, QWidget):
            self.move(point(self.window, target), seconds)
            self.hover(target)
        else:
            self.move(target, seconds)

    def click(self, target, action=None):
        """Point at a target and click it. `action` replaces a button's own click (file dialogs)."""
        self.point_at(target)
        button = target if isinstance(target, QPushButton) else None
        self.ripples.append([*self.cursor, 0])
        self.pressed = True
        if button:
            button.setDown(True)
            self.grab()
        self.step(5)
        self.pressed = False
        if button:
            button.setDown(False)
        (action or button.click)()
        self.grab()
        self.step(3)

    def drag(self, slider, value, seconds=1.2, then=None):
        """Drag a slider's handle to `value`, redrawing the app at every step. `then` runs after each step."""
        self.point_at(slider_handle(self.window, slider))
        self.ripples.append([*self.cursor, 0])
        self.pressed = True
        start, frames = slider.value(), round(seconds * FPS)
        for i in range(1, frames + 1):
            slider.setValue(round(start + (value - start) * smooth(i / frames)))
            if then:
                then()
            self.grab()
            self.cursor = np.array(slider_handle(self.window, slider), float)
            self.step()
        self.pressed = False
        self.step(4)

    def analyse(self, action, seconds=0.7):
        """Show the busy indicator, then run `action` (opening a slice runs the model)."""
        self.busy = True
        self.step(round(seconds * FPS))
        action()
        self.busy = False
        self.grab()

    def circle(self, centre, radius, seconds=1.4):
        """Circle a spot with the cursor, as when showing someone something on a screen."""
        cx, cy = centre
        self.move((cx + radius, cy), 0.5)
        frames = round(seconds * FPS)
        for i in range(1, frames + 1):
            angle = 2 * math.pi * smooth(i / frames)
            self.cursor = np.array([cx + radius * math.cos(angle), cy + radius * math.sin(angle)])
            self.step()

    def keyframe(self, clip, seconds):
        """Keep the current frame for a README GIF, where it is shown for `seconds`."""
        self.clips[clip].append((self.compose(), seconds))


def save_gif(path, frames, width=800):
    images = [Image.fromarray(f).resize((width, round(f.shape[0] * width / f.shape[1])), Image.LANCZOS) for f, _ in frames]
    durations = [round(1000 * seconds) for _, seconds in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0, optimize=True)


def main():
    weights = sys.argv[1] if len(sys.argv) > 1 else DOCS.parent / "weights/lungmate-hybrid.pt"
    app = QApplication([])
    app.setFont(QFont("Segoe UI", 10))
    window = LungMateApp(YOLO(weights), tta=True, conf=0.25)
    window.resize(*SIZE)
    window.show()
    paths = [str(p) for p in sorted((DOCS / "samples").glob("*.jpg"))]
    buttons = {b.text(): b for b in window.findChildren(QPushButton)}
    groups = {g.title(): g for g in window.findChildren(QGroupBox)}
    modes, sliders = window.modes, window.sliders

    def found():
        """Caption for the slice on screen, from the app's own detections."""
        title = f"Slice {window.index + 1} of {len(paths)}"
        if not len(window.detections):
            return title, "No cancer detected on this slice."
        *box, conf, cls = window.detections[0]
        letter = window.model.names[int(cls)]
        m = cancer_metrics(box)
        return f"{title}: {CANCER_TYPES[letter]} ({letter})", (
            f"Confidence {conf:.2f}. About {m['diameter_cm']:.1f} cm across, {m['volume_cm3']:.1f} cm³, {m['weight_g']:.1f} g."
        )

    big, medium, small = font(110, "bold"), font(32), font(23)
    intro = card([
        ("LungMate", big, "white", 26),
        ("AI-driven lung cancer diagnosis with quantitative cancer assessment", medium, (225, 230, 235), 40),
        ("EfficientNet-B3 + Swin-T + CBAM backbone  ·  YOLOv11s detector  ·  PyQt5 desktop app", small, ACCENT, 16),
        ("A walkthrough of the desktop app", small, (165, 170, 175), 0),
    ])
    outro = card([
        ("LungMate", big, "white", 26),
        ("Find the cancer  ·  name its type  ·  estimate its size", medium, (225, 230, 235), 40),
        ("H. Poddar and Sivakumar R, IEEE SENNET 2025  ·  doi:10.1109/SENNET64220.2025.11135937", small, ACCENT, 16),
        ("A research prototype, not a medical device", small, (165, 170, 175), 0),
    ])

    with imageio.get_writer(DOCS / "demo.mp4", fps=FPS, codec="libx264", quality=6, macro_block_size=8) as writer:  # < 10 MB: GitHub's limit for videos in a README
        r = Recorder(window, writer)
        r.show(intro, 3.0)
        r.say("The LungMate desktop app", "Everything happens in one window. First, open some CT slices.")
        r.crossfade(intro, r.compose())
        r.hold(1.2)

        # 1. Upload: each slice is analysed as it opens
        r.say("Upload scans", "Opens one or more CT slices (PNG, JPG or BMP). Each slice is analysed when it opens.")
        r.click(buttons["Upload scans"], action=lambda: setattr(window, "paths", paths))
        r.say("Analysing", "The model looks at the slice four times (as is, flipped twice, rotated) and fuses what it finds.")
        r.analyse(lambda: window.open(0), 1.2)
        r.say(*found())
        r.hold(2.2)
        r.keyframe("detect", 2.5)
        r.say("Original scan and analysis result", "Left: the slice as loaded. Right: the same slice with what the model found.")
        r.spotlight(groups["Original scan"], groups["Analysis result"])
        r.hold(2.5)
        x1, y1, x2, y2 = window.detections[0][:4]
        r.say("The detected cancer", "The box colour shows the type: adenocarcinoma red, small cell green, large cell blue, squamous cell yellow.")
        r.spotlight(groups["Analysis result"])
        r.circle(slice_point(window, window.analysed_view, (x1 + x2) / 2, (y1 + y2) / 2), 0.8 * max(x2 - x1, y2 - y1))
        r.hold(0.8)
        r.say("Cancer metrics", "Type, confidence and size estimates from the box: diameter, area, perimeter, volume and weight.")
        r.spotlight(groups["Cancer metrics"])
        r.point_at(point(window, window.metrics, 230, 60))
        r.hold(3.0)
        r.spotlight()

        # 2. The other slices
        r.say("Next slice", "Previous and Next step through the uploaded slices.")
        for i in range(1, len(paths)):
            r.click(buttons["Next ▶"], action=lambda: None)
            r.analyse(lambda i=i: window.open(i), 0.5)
            r.say(*found())
            r.hold(2.4)
            r.keyframe("detect", 2.5)
        r.hover(None)  # the screenshot shows the app without a highlighted button
        cv2.imwrite(str(DOCS / "app.png"), cv2.cvtColor(r.base, cv2.COLOR_RGB2BGR))

        # 3. The ten processing modes
        r.say("Ten processing modes", "Different views of the same slice show the tumour's edges, shape and density.")
        r.spotlight(groups["Processing modes"], groups["Analysis result"])
        r.point_at(list_row(window, modes, 0))
        r.hold(1.2)
        r.keyframe("modes", 1.2)
        for row in range(1, modes.count()):
            r.click(list_row(window, modes, row), action=lambda row=row: modes.setCurrentRow(row))
            name = modes.item(row).text()
            r.say(name, MODE_NOTES[name])
            r.hold(1.4)
            r.keyframe("modes", 1.2)
        r.click(list_row(window, modes, 0), action=lambda: modes.setCurrentRow(0))
        r.spotlight()

        # 4. Image adjustments
        r.say("Image adjustments", "They change only the display: the detection and the metrics stay the same.")
        r.spotlight(groups["Image adjustments"], groups["Analysis result"])
        r.hold(1.0)
        for name, value in [("Brightness", 45), ("Contrast", 50), ("Sharpness", 90)]:
            r.say(name, ADJUST_NOTES[name])
            r.drag(sliders[name], value)
            r.hold(0.8)
            r.keyframe("adjust", 1.2)
        r.say("Reset", "Sets every slider and the processing mode back to their defaults.")
        r.click(buttons["Reset"])
        r.hold(1.0)
        r.spotlight()

        # 5. Synchronised zoom, centred on the cancer of the last slice
        x1, y1, x2, y2 = window.detections[0][:4]

        def follow_cancer():
            QApplication.processEvents()  # let the panels update their scroll ranges first
            zoom, view = sliders["Zoom %"].value() / 100, window.original_view  # the other panel follows
            view.horizontalScrollBar().setValue(int((x1 + x2) / 2 * zoom - view.viewport().width() / 2))
            view.verticalScrollBar().setValue(int((y1 + y2) / 2 * zoom - view.viewport().height() / 2))

        r.say("Synchronised zoom", "Up to 500%. Both panels zoom and scroll together, so the same spot stays side by side.")
        r.drag(sliders["Zoom %"], 300, 2.4, then=follow_cancer)
        r.hold(1.5)
        r.keyframe("adjust", 1.5)

        # 6. Boxes, reset, theme and export
        r.say("Toggle boxes", "Hides the boxes to show the tissue underneath.")
        r.click(buttons["Toggle boxes"])
        r.hold(1.6)
        r.keyframe("adjust", 1.2)
        r.say("Toggle boxes", "And shows them again.")
        r.click(buttons["Toggle boxes"])
        r.hold(1.0)
        r.say("Reset", "Back to 100% zoom.")
        r.click(buttons["Reset"])
        r.hold(1.0)
        r.say("Light and dark themes", "Switch between a dark and a light theme for comfortable viewing.")
        theme = buttons["Light mode"]
        r.click(theme)
        r.hold(1.8)
        r.keyframe("adjust", 2.0)
        r.click(theme)  # its label now says "Dark mode"
        r.hold(0.8)
        r.say("Export", "Saves the analysed image with all adjustments, for reports and documentation.")
        r.point_at(buttons["Export"])
        r.hold(2.2)
        r.crossfade(r.compose(), outro)
        r.show(outro, 3.5)

    for name, frames in r.clips.items():
        save_gif(DOCS / f"{name}.gif", frames)
    print(f"saved app.png, detect.gif, modes.gif, adjust.gif and demo.mp4 ({r.frames / FPS:.0f} s) to {DOCS}")


if __name__ == "__main__":
    main()
