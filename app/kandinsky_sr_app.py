"""Kandinsky SR: a local Mac app for Kandinsky ImageSR 2.0.

Native Qt window, offline, Apple GPU (Metal / MPS).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# Offline: never call Hugging Face over the network. Ops that Metal does not cover fall back to the CPU.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, Qt, QThread, QUrl, Signal, Slot
from PySide6.QtGui import (
    QAction,
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QImage,
    QImageReader,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "imagesr-bf16"
ICON_PATH = ROOT / "app" / "icon.png"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}
OUTPUT_SUBFOLDER = "Kandinsky SR"
WEBP_MAX_SIDE = 16383

QImageReader.setAllocationLimit(0)  # no cap, for very large images


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

PENDING, RUNNING, DONE, FAILED, CANCELLED = "pending", "running", "done", "failed", "cancelled"
STATUS_LABEL = {PENDING: "", RUNNING: "running", DONE: "done", FAILED: "error", CANCELLED: "cancelled"}
STATUS_COLOR = {PENDING: "#8a8f98", RUNNING: "#e8c547", DONE: "#5fd39a", FAILED: "#ff6b6b", CANCELLED: "#8a8f98"}


@dataclass
class Job:
    path: Path
    width: int
    height: int
    status: str = PENDING
    output: Path | None = None
    error: str = ""
    seconds: float = 0.0
    item: QListWidgetItem | None = field(default=None, repr=False)


@dataclass
class RunSettings:
    scale: int
    creativity: int
    out_format: str  # png | tif | jpg | webp
    out_dir: Path | None  # None = subfolder next to the original


def natural_key(path: Path) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def collect_images(paths: list[Path]) -> list[Path]:
    found: list[Path] = []
    for path in paths:
        if path.is_dir():
            found += sorted(
                (p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")),
                key=natural_key,
            )
        elif path.suffix.lower() in IMAGE_EXTS:
            found.append(path)
    return found


def output_path_for(job: Job, settings: RunSettings) -> Path:
    folder = settings.out_dir or (job.path.parent / OUTPUT_SUBFOLDER)
    suffix = {"png": ".png", "tif": ".tif", "jpg": ".jpg", "webp": ".webp"}[settings.out_format]
    return folder / f"{job.path.stem}_x{settings.scale}{suffix}"


def fmt_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d}"


# ---------------------------------------------------------------------------
# Engine (separate thread)
# ---------------------------------------------------------------------------


class Cancelled(Exception):
    pass


class Engine(QObject):
    model_loading = Signal(str)
    model_ready = Signal(str)
    model_failed = Signal(str)
    job_started = Signal(int)
    job_progress = Signal(int, int, int, float)  # index, tile, total, elapsed seconds
    job_done = Signal(int, str, object, float)  # index, output path, QImage, seconds
    job_failed = Signal(int, str)
    job_cancelled = Signal(int)
    batch_finished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.pipe = None
        self.device = None
        self.cancel_event = threading.Event()

    @Slot()
    def load(self) -> None:
        try:
            self.model_loading.emit("Loading libraries…")
            import torch

            from kandinsky_image_sr import KandinskyImageSRPipeline

            if not (MODEL_DIR / "model_index.json").exists():
                raise FileNotFoundError(f"Model not found in {MODEL_DIR}")
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
                label = "Apple GPU (Metal)"
            else:
                self.device = torch.device("cpu")
                label = "CPU (Metal unavailable)"
            self.model_loading.emit("Loading the model into memory…")
            pipe = KandinskyImageSRPipeline.from_pretrained(
                str(MODEL_DIR), dtype=torch.bfloat16, local_files_only=True
            ).to(self.device)
            pipe.set_progress_bar_config(disable=True) if hasattr(pipe, "set_progress_bar_config") else None
            self._install_progress_hook(pipe)
            self.pipe = pipe
            self.model_ready.emit(label)
        except Exception as exc:  # noqa: BLE001
            self.model_failed.emit(f"{type(exc).__name__}: {exc}")

    def _install_progress_hook(self, pipe) -> None:
        original = pipe._tile_predictions
        engine = self

        def tracked(chunks, *args, **kwargs):
            chunks = list(chunks)
            total = len(chunks)
            engine._tile_total = total
            engine._progress(0, total)
            for done, item in enumerate(original(iter(chunks), *args, **kwargs), start=1):
                engine._progress(done, total)
                yield item

        pipe._tile_predictions = tracked

    def _progress(self, done: int, total: int) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()
        self.job_progress.emit(self._current_index, done, total, time.perf_counter() - self._job_start)

    @Slot(list, object)
    def run_batch(self, jobs: list[tuple[int, str, str]], settings: RunSettings) -> None:
        import torch
        from PIL import Image

        from kandinsky_image_sr.png import save_png

        self.cancel_event.clear()
        for index, source, target in jobs:
            if self.cancel_event.is_set():
                self.job_cancelled.emit(index)
                continue
            self._current_index = index
            self._job_start = time.perf_counter()
            self.job_started.emit(index)
            try:
                torch.manual_seed(0)  # same result from one image to the next (useful for sequences)
                with torch.inference_mode():
                    result = self.pipe(source, upscale_factor=settings.scale, creativity=settings.creativity)
                image: Image.Image = result.images[0]
                out = Path(target)
                out.parent.mkdir(parents=True, exist_ok=True)
                if settings.out_format == "png":
                    save_png(image, out)
                elif settings.out_format == "tif":
                    image.save(out, compression="tiff_lzw")
                elif settings.out_format == "webp":
                    if max(image.size) > WEBP_MAX_SIDE:
                        # WebP is capped at 16,383 px per side: switch to PNG rather than fail.
                        out = out.with_suffix(".png")
                        save_png(image, out)
                    else:
                        image.save(out, "WEBP", quality=95, method=4)
                else:
                    image.save(out, quality=95, subsampling=0)
                rgb = image.convert("RGB")
                qimage = QImage(rgb.tobytes(), rgb.width, rgb.height, 3 * rgb.width, QImage.Format.Format_RGB888).copy()
                self.job_done.emit(index, str(out), qimage, time.perf_counter() - self._job_start)
            except Cancelled:
                self.job_cancelled.emit(index)
            except Exception as exc:  # noqa: BLE001
                self.job_failed.emit(index, f"{type(exc).__name__}: {exc}")
            finally:
                if self.device is not None and self.device.type == "mps":
                    torch.mps.empty_cache()
        self.batch_finished.emit()


# ---------------------------------------------------------------------------
# Before / after comparator
# ---------------------------------------------------------------------------


class CompareView(QWidget):
    """Before / after with a draggable split, wheel zoom and hand panning."""

    files_dropped = Signal(list)
    split_changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setMinimumSize(480, 360)
        self.before: QPixmap | None = None
        self.after: QPixmap | None = None
        self.split = 0.5
        self.mode = "split"  # split | before | after
        self.scale = 1.0
        self.offset = QPointF(0, 0)
        self._drag: str | None = None
        self._last = QPointF()
        self._drop_hover = False
        self.placeholder = "Drop images or a folder here"

    # --- content -----------------------------------------------------------
    def set_images(self, before: QPixmap | None, after: QPixmap | None, keep_view: bool = False) -> None:
        self.before, self.after = before, after
        if not keep_view:
            self.fit()
        self.update()

    def set_split(self, value: float) -> None:
        self.split = min(max(value, 0.0), 1.0)
        self.update()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.update()

    def reference_size(self) -> tuple[float, float]:
        ref = self.after or self.before
        return (ref.width(), ref.height()) if ref else (1.0, 1.0)

    def fit(self) -> None:
        w, h = self.reference_size()
        margin = 24
        self.scale = min((self.width() - 2 * margin) / w, (self.height() - 2 * margin) / h)
        self.scale = max(self.scale, 1e-3)
        self.offset = QPointF((self.width() - w * self.scale) / 2, (self.height() - h * self.scale) / 2)
        self.update()

    def actual_pixels(self, anchor: QPointF | None = None) -> None:
        self._zoom_to(1.0, anchor or QPointF(self.width() / 2, self.height() / 2))

    def _zoom_to(self, new_scale: float, anchor: QPointF) -> None:
        new_scale = min(max(new_scale, 0.02), 32.0)
        image_point = (anchor - self.offset) / self.scale
        self.scale = new_scale
        self.offset = anchor - image_point * self.scale
        self.update()

    # --- drawing -----------------------------------------------------------
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0e0f11"))
        if self.before is None:
            self._paint_placeholder(painter)
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self.scale < 2.0)
        w, h = self.reference_size()
        target = QRectF(self.offset.x(), self.offset.y(), w * self.scale, h * self.scale)

        if self.after is None:
            self._draw(painter, self.before, target, QRectF(self.rect()))
        elif self.mode in ("before", "after"):
            showing_before = self.mode == "before"
            self._draw(painter, self.before if showing_before else self.after, target, QRectF(self.rect()))
            self._chip(painter, "BEFORE" if showing_before else "AFTER", QPointF(14, 14), align_right=False)
        else:
            split_x = self.split * self.width()
            left = QRectF(0, 0, split_x, self.height())
            right = QRectF(split_x, 0, self.width() - split_x, self.height())
            self._draw(painter, self.before, target, left)
            self._draw(painter, self.after, target, right)
            # split line
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
            painter.drawLine(QPointF(split_x, 0), QPointF(split_x, self.height()))
            knob = QRectF(split_x - 14, self.height() / 2 - 14, 28, 28)
            painter.setBrush(QColor("#f4f4f5"))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(knob)
            painter.setPen(QPen(QColor("#111"), 1.6))
            cy = knob.center().y()
            for sign in (-1, 1):
                tip = split_x + sign * 8  # arrows pointing outwards: ◀ ▶
                painter.drawLine(QPointF(tip, cy), QPointF(tip - sign * 4, cy - 4))
                painter.drawLine(QPointF(tip, cy), QPointF(tip - sign * 4, cy + 4))
            self._chip(painter, "BEFORE", QPointF(14, 14), align_right=False)
            self._chip(painter, "AFTER", QPointF(self.width() - 14, 14), align_right=True)

        zoom_text = f"{self.scale * 100:.0f}%"
        self._chip(painter, zoom_text, QPointF(self.width() - 14, self.height() - 38), align_right=True)

    def _draw(self, painter: QPainter, pixmap: QPixmap, target: QRectF, clip: QRectF) -> None:
        visible = target.intersected(clip)
        if visible.isEmpty():
            return
        sx = pixmap.width() / target.width()
        sy = pixmap.height() / target.height()
        source = QRectF(
            (visible.left() - target.left()) * sx,
            (visible.top() - target.top()) * sy,
            visible.width() * sx,
            visible.height() * sy,
        )
        painter.drawPixmap(visible, pixmap, source)

    def _chip(self, painter: QPainter, text: str, pos: QPointF, align_right: bool) -> None:
        font = QFont(self.font())
        font.setPointSizeF(10)
        font.setWeight(QFont.Weight.DemiBold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        painter.setFont(font)
        width = painter.fontMetrics().horizontalAdvance(text) + 18
        rect = QRectF(pos.x() - width if align_right else pos.x(), pos.y(), width, 24)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 160))
        painter.drawRoundedRect(rect, 12, 12)
        painter.setPen(QColor("#f4f4f5"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def _paint_placeholder(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        box = QRectF(self.rect()).adjusted(28, 28, -28, -28)
        path = QPainterPath()
        path.addRoundedRect(box, 18, 18)
        color = QColor("#7c8cff") if self._drop_hover else QColor("#3a3d44")
        pen = QPen(color, 1.5, Qt.PenStyle.DashLine)
        pen.setDashPattern([6, 6])
        painter.setPen(pen)
        painter.setBrush(QColor(124, 140, 255, 18) if self._drop_hover else Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.setPen(QColor("#c9ccd3"))
        font = QFont(self.font())
        font.setPointSizeF(15)
        painter.setFont(font)
        painter.drawText(box.adjusted(0, -16, 0, -16), Qt.AlignmentFlag.AlignCenter, self.placeholder)
        font.setPointSizeF(11)
        painter.setFont(font)
        painter.setPen(QColor("#6b707a"))
        painter.drawText(
            box.adjusted(0, 26, 0, 26), Qt.AlignmentFlag.AlignCenter, "PNG · JPEG · TIFF · WebP · a folder = a sequence"
        )

    # --- interaction -------------------------------------------------------
    def _near_split(self, pos: QPointF) -> bool:
        return self.after is not None and self.mode == "split" and abs(pos.x() - self.split * self.width()) < 12

    def mousePressEvent(self, event) -> None:
        pos = event.position()
        if event.button() == Qt.MouseButton.LeftButton and self.before is not None:
            self._drag = "split" if self._near_split(pos) else "pan"
            self._last = pos
            if self._drag == "pan":
                self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        if self._drag == "split":
            self.set_split(pos.x() / max(self.width(), 1))
            self.split_changed.emit(self.split)
        elif self._drag == "pan":
            self.offset += pos - self._last
            self._last = pos
            self.update()
        elif self._near_split(pos):
            self.setCursor(Qt.CursorShape.SplitHCursor)
        elif self.before is not None:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def mouseReleaseEvent(self, _event) -> None:
        self._drag = None
        self.setCursor(Qt.CursorShape.OpenHandCursor if self.before is not None else Qt.CursorShape.ArrowCursor)

    def mouseDoubleClickEvent(self, event) -> None:
        if self.before is None:
            return
        if abs(self.scale - 1.0) < 1e-3:
            self.fit()
        else:
            self.actual_pixels(event.position())

    def wheelEvent(self, event) -> None:
        if self.before is None:
            return
        pixel = event.pixelDelta()
        if not pixel.isNull() and not (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            # Trackpad: two fingers = pan, pinch = zoom (handled by the native gesture event).
            self.offset += QPointF(pixel.x(), pixel.y())
            self.update()
            return
        steps = event.angleDelta().y() / 120.0
        self._zoom_to(self.scale * (1.15**steps), event.position())

    def event(self, event) -> bool:
        if event.type() == event.Type.NativeGesture and self.before is not None:
            if event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
                self._zoom_to(self.scale * (1.0 + event.value()), event.position())
                return True
            if event.gestureType() == Qt.NativeGestureType.SmartZoomNativeGesture:
                self.mouseDoubleClickEvent(event)
                return True
        return super().event(event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.before is None:
            return
        old = event.oldSize()
        if old.width() > 0:
            self.offset += QPointF((self.width() - old.width()) / 2, (self.height() - old.height()) / 2)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            self._drop_hover = True
            self.update()
            event.acceptProposedAction()

    def dragLeaveEvent(self, _event) -> None:
        self._drop_hover = False
        self.update()

    def dropEvent(self, event) -> None:
        self._drop_hover = False
        self.update()
        self.files_dropped.emit([Path(url.toLocalFile()) for url in event.mimeData().urls() if url.isLocalFile()])


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------


STYLE = """
QMainWindow, QWidget#sidebar { background: #16171a; }
QWidget { color: #e6e7ea; font-size: 13px; }
QLabel#title { font-size: 17px; font-weight: 600; }
QLabel#section { color: #8a8f98; font-size: 11px; font-weight: 600; letter-spacing: 1px; }
QLabel#muted { color: #8a8f98; }
QLabel#status { color: #b8bcc4; }
QListWidget { background: #0e0f11; border: 1px solid #26282d; border-radius: 10px; padding: 4px; outline: none; }
QListWidget::item { padding: 6px 8px; border-radius: 7px; }
QListWidget::item:selected { background: #262a36; color: #ffffff; }
QPushButton { background: #23252a; border: 1px solid #30333a; border-radius: 8px; padding: 7px 12px; }
QPushButton:hover { background: #2b2e35; }
QPushButton:disabled { color: #5a5e66; background: #1c1d21; border-color: #24262b; }
QPushButton#seg { border-radius: 0; padding: 8px 0; font-weight: 600; }
QPushButton#seg:checked { background: #e6e7ea; color: #111214; border-color: #e6e7ea; }
QPushButton#segL { border-top-left-radius: 8px; border-bottom-left-radius: 8px; }
QPushButton#segR { border-top-right-radius: 8px; border-bottom-right-radius: 8px; }
QPushButton#primary { background: #7c8cff; color: #0b0c10; border: none; font-weight: 700; padding: 10px; font-size: 14px; }
QPushButton#primary:hover { background: #95a2ff; }
QPushButton#primary:disabled { background: #2a2d3a; color: #5d6170; }
QPushButton#danger { background: #3a2226; border-color: #5a2c33; color: #ffb3b3; }
QComboBox { background: #23252a; border: 1px solid #30333a; border-radius: 8px; padding: 6px 10px; }
QComboBox QAbstractItemView { background: #23252a; selection-background-color: #34384a; }
QSlider::groove:horizontal { height: 4px; background: #30333a; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #7c8cff; border-radius: 2px; }
QSlider::handle:horizontal { background: #f4f4f5; width: 16px; height: 16px; margin: -6px 0; border-radius: 8px; }
QSlider::handle:horizontal:disabled { background: #5a5e66; }
QProgressBar { background: #23252a; border: none; border-radius: 3px; height: 6px; }
QProgressBar::chunk { background: #7c8cff; border-radius: 3px; }
QFrame#line { background: #26282d; max-height: 1px; }
QWidget#comparebar { background: #16171a; border-top: 1px solid #26282d; }
QLabel:disabled { color: #4a4e56; }
"""


class MainWindow(QMainWindow):
    start_batch = Signal(list, object)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Kandinsky SR")
        self.resize(1360, 860)
        self.settings = QSettings("KandinskySR", "KandinskySR")
        self.jobs: list[Job] = []
        self.model_ready = False
        self.running = False
        self.custom_out_dir: Path | None = None
        self.batch_start = 0.0
        self.batch_total = 0
        self.batch_done = 0

        self.view = CompareView()
        self.view.files_dropped.connect(self.add_paths)
        self.setCentralWidget(self._build_body())
        self._build_menu()
        self._restore_settings()

        self.thread = QThread(self)
        self.engine = Engine()
        self.engine.moveToThread(self.thread)
        self.thread.started.connect(self.engine.load)
        self.engine.model_loading.connect(lambda text: self.status.setText(text))
        self.engine.model_ready.connect(self.on_model_ready)
        self.engine.model_failed.connect(self.on_model_failed)
        self.engine.job_started.connect(self.on_job_started)
        self.engine.job_progress.connect(self.on_job_progress)
        self.engine.job_done.connect(self.on_job_done)
        self.engine.job_failed.connect(self.on_job_failed)
        self.engine.job_cancelled.connect(self.on_job_cancelled)
        self.engine.batch_finished.connect(self.on_batch_finished)
        self.start_batch.connect(self.engine.run_batch)
        self.thread.start()
        self.refresh_controls()
        self.refresh_compare_bar()

    # --- construction --------------------------------------------------------
    def _build_body(self) -> QWidget:
        body = QWidget()
        layout = QHBoxLayout(body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        stage = QWidget()
        stage_col = QVBoxLayout(stage)
        stage_col.setContentsMargins(0, 0, 0, 0)
        stage_col.setSpacing(0)
        stage_col.addWidget(self.view, 1)
        stage_col.addWidget(self._build_compare_bar())
        layout.addWidget(stage, 1)
        layout.addWidget(self._build_sidebar())
        return body

    def _build_compare_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("comparebar")
        bar.setFixedHeight(56)
        row = QHBoxLayout(bar)
        row.setContentsMargins(16, 10, 16, 10)
        row.setSpacing(12)

        modes = QHBoxLayout()
        modes.setSpacing(0)
        self.mode_group = QButtonGroup(self)
        for i, (key, text) in enumerate((("before", "Before"), ("split", "Split"), ("after", "After"))):
            button = QPushButton(text)
            button.setCheckable(True)
            button.setObjectName("seg")
            button.setFixedWidth(78)
            if i == 0:
                button.setStyleSheet("border-top-left-radius:8px;border-bottom-left-radius:8px;")
            if i == 2:
                button.setStyleSheet("border-top-right-radius:8px;border-bottom-right-radius:8px;")
            button.setProperty("mode", key)
            self.mode_group.addButton(button, i)
            modes.addWidget(button)
        self.mode_group.button(1).setChecked(True)
        self.mode_group.idClicked.connect(self.on_compare_mode)
        row.addLayout(modes)

        before_lbl = QLabel("Before")
        before_lbl.setObjectName("muted")
        self.split_slider = QSlider(Qt.Orientation.Horizontal)
        self.split_slider.setRange(0, 1000)
        self.split_slider.setValue(500)
        self.split_slider.valueChanged.connect(lambda v: self.view.set_split(v / 1000))
        self.view.split_changed.connect(self._sync_split_slider)
        after_lbl = QLabel("After")
        after_lbl.setObjectName("muted")
        row.addWidget(before_lbl)
        row.addWidget(self.split_slider, 1)
        row.addWidget(after_lbl)

        fit_btn = QPushButton("Fit")
        fit_btn.clicked.connect(self.view.fit)
        px_btn = QPushButton("100%")
        px_btn.clicked.connect(lambda: self.view.actual_pixels())
        row.addWidget(fit_btn)
        row.addWidget(px_btn)
        self.compare_hint = QLabel("Comparison available after rendering")
        self.compare_hint.setObjectName("muted")
        row.addWidget(self.compare_hint)
        self.compare_controls = [*self.mode_group.buttons(), self.split_slider, before_lbl, after_lbl]
        return bar

    def _pick_mode(self, index: int) -> None:
        if self.view.after is None:
            return
        self.mode_group.button(index).setChecked(True)
        self.on_compare_mode(index)

    def _sync_split_slider(self, value: float) -> None:
        self.split_slider.blockSignals(True)
        self.split_slider.setValue(int(value * 1000))
        self.split_slider.blockSignals(False)

    def on_compare_mode(self, index: int) -> None:
        mode = self.mode_group.button(index).property("mode")
        self.view.set_mode(mode)
        self.split_slider.setEnabled(mode == "split" and self.view.after is not None)

    def refresh_compare_bar(self) -> None:
        has_after = self.view.after is not None
        for widget in self.compare_controls:
            widget.setEnabled(has_after)
        if has_after:
            self.on_compare_mode(self.mode_group.checkedId())
        self.compare_hint.setVisible(not has_after)

    def _section(self, text: str) -> QLabel:
        label = QLabel(text.upper())
        label.setObjectName("section")
        return label

    def _line(self) -> QFrame:
        line = QFrame()
        line.setObjectName("line")
        return line

    def _build_sidebar(self) -> QWidget:
        side = QWidget()
        side.setObjectName("sidebar")
        side.setFixedWidth(340)
        col = QVBoxLayout(side)
        col.setContentsMargins(20, 22, 20, 20)
        col.setSpacing(10)

        title = QLabel("Kandinsky SR")
        title.setObjectName("title")
        col.addWidget(title)
        self.device_label = QLabel("Getting ready…")
        self.device_label.setObjectName("muted")
        col.addWidget(self.device_label)
        col.addSpacing(6)

        # Queue
        head = QHBoxLayout()
        head.addWidget(self._section("Images"))
        head.addStretch(1)
        self.count_label = QLabel("")
        self.count_label.setObjectName("muted")
        head.addWidget(self.count_label)
        col.addLayout(head)
        self.queue = QListWidget()
        self.queue.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.queue.currentRowChanged.connect(self.show_job)
        self.queue.setMinimumHeight(160)
        col.addWidget(self.queue, 1)
        row = QHBoxLayout()
        self.add_btn = QPushButton("Add…")
        self.add_btn.clicked.connect(self.pick_files)
        self.remove_btn = QPushButton("Remove")
        self.remove_btn.clicked.connect(self.remove_selected)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear_jobs)
        for button in (self.add_btn, self.remove_btn, self.clear_btn):
            row.addWidget(button)
        col.addLayout(row)

        col.addSpacing(8)
        col.addWidget(self._line())
        col.addSpacing(4)

        # Scale
        col.addWidget(self._section("Upscale"))
        seg = QHBoxLayout()
        seg.setSpacing(0)
        self.scale_group = QButtonGroup(self)
        for i, (scale, text) in enumerate(((1, "×1  clean"), (2, "×2"), (4, "×4"))):
            button = QPushButton(text)
            button.setCheckable(True)
            button.setObjectName("seg")
            if i == 0:
                button.setStyleSheet("border-top-left-radius:8px;border-bottom-left-radius:8px;")
            if i == 2:
                button.setStyleSheet("border-top-right-radius:8px;border-bottom-right-radius:8px;")
            self.scale_group.addButton(button, scale)
            seg.addWidget(button)
        self.scale_group.idToggled.connect(lambda *_: self.on_settings_changed())
        col.addLayout(seg)
        self.scale_hint = QLabel("")
        self.scale_hint.setObjectName("muted")
        self.scale_hint.setWordWrap(True)
        col.addWidget(self.scale_hint)

        col.addSpacing(6)
        crea_head = QHBoxLayout()
        crea_head.addWidget(self._section("Creativity"))
        crea_head.addStretch(1)
        self.crea_value = QLabel("4")
        crea_head.addWidget(self.crea_value)
        col.addLayout(crea_head)
        self.crea = QSlider(Qt.Orientation.Horizontal)
        self.crea.setRange(0, 8)
        self.crea.setPageStep(1)
        self.crea.setValue(4)
        self.crea.valueChanged.connect(lambda *_: self.on_settings_changed())
        col.addWidget(self.crea)
        ends = QHBoxLayout()
        faithful = QLabel("faithful · text, logos")
        faithful.setObjectName("muted")
        creative = QLabel("invents detail")
        creative.setObjectName("muted")
        ends.addWidget(faithful)
        ends.addStretch(1)
        ends.addWidget(creative)
        col.addLayout(ends)

        col.addSpacing(6)
        col.addWidget(self._section("Output"))
        out_row = QHBoxLayout()
        self.out_mode = QComboBox()
        self.out_mode.addItems(["Next to the original", "Choose a folder…"])
        self.out_mode.activated.connect(self.on_out_mode)
        self.out_format = QComboBox()
        self.out_format.addItem("PNG", "png")
        self.out_format.addItem("TIFF", "tif")
        self.out_format.addItem("JPEG", "jpg")
        self.out_format.addItem("WebP", "webp")
        self.out_format.setFixedWidth(86)
        out_row.addWidget(self.out_mode, 1)
        out_row.addWidget(self.out_format)
        col.addLayout(out_row)
        self.out_label = QLabel("")
        self.out_label.setObjectName("muted")
        self.out_label.setWordWrap(True)
        col.addWidget(self.out_label)

        col.addSpacing(10)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        col.addWidget(self.progress)
        self.status = QLabel("Loading…")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        col.addWidget(self.status)

        actions = QHBoxLayout()
        self.go_btn = QPushButton("Run")
        self.go_btn.setObjectName("primary")
        self.go_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("danger")
        self.stop_btn.clicked.connect(self.cancel)
        actions.addWidget(self.go_btn, 1)
        actions.addWidget(self.stop_btn)
        col.addLayout(actions)
        self.reveal_btn = QPushButton("Show in Finder")
        self.reveal_btn.clicked.connect(self.reveal_output)
        col.addWidget(self.reveal_btn)
        return side

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        open_action = QAction("Add Images…", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.pick_files)
        file_menu.addAction(open_action)
        folder_action = QAction("Add Folder…", self)
        folder_action.setShortcut(QKeySequence("Ctrl+Shift+O"))
        folder_action.triggered.connect(self.pick_folder)
        file_menu.addAction(folder_action)
        run_action = QAction("Run", self)
        run_action.setShortcut(QKeySequence("Ctrl+Return"))
        run_action.triggered.connect(self.start)
        file_menu.addAction(run_action)

        view_menu = self.menuBar().addMenu("View")
        fit_action = QAction("Fit to Window", self)
        fit_action.setShortcut(QKeySequence("Ctrl+0"))
        fit_action.triggered.connect(self.view.fit)
        view_menu.addAction(fit_action)
        px_action = QAction("Actual Size (100%)", self)
        px_action.setShortcut(QKeySequence("Ctrl+1"))
        px_action.triggered.connect(lambda: self.view.actual_pixels())
        view_menu.addAction(px_action)
        view_menu.addSeparator()
        for index, (label, key) in enumerate((("Before", "B"), ("Split", "S"), ("After", "A"))):
            action = QAction(label, self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda _=False, i=index: self._pick_mode(i))
            view_menu.addAction(action)

    # --- settings ------------------------------------------------------------
    def _restore_settings(self) -> None:
        scale = int(self.settings.value("scale", 2))
        (self.scale_group.button(scale) or self.scale_group.button(2)).setChecked(True)
        self.crea.setValue(int(self.settings.value("creativity", 4)))
        fmt_index = self.out_format.findData(self.settings.value("format", "png"))
        self.out_format.setCurrentIndex(max(fmt_index, 0))
        saved_dir = self.settings.value("out_dir", "")
        if saved_dir and Path(saved_dir).is_dir():
            self.custom_out_dir = Path(saved_dir)
            self.out_mode.setCurrentIndex(int(self.settings.value("out_mode", 0)))
        self.out_format.currentIndexChanged.connect(lambda *_: self.on_settings_changed())
        self.on_settings_changed()

    def current_settings(self) -> RunSettings:
        out_dir = self.custom_out_dir if self.out_mode.currentIndex() == 1 else None
        return RunSettings(
            scale=self.scale_group.checkedId(),
            creativity=self.crea.value(),
            out_format=self.out_format.currentData(),
            out_dir=out_dir,
        )

    def on_settings_changed(self) -> None:
        settings = self.current_settings()
        self.crea_value.setText(str(settings.creativity))
        hints = {
            1: "Same size, cleaner and sharper.",
            2: "Doubles the width and height.",
            4: "Quadruples the width and height. The slowest.",
        }
        self.scale_hint.setText(hints.get(settings.scale, ""))
        if settings.out_dir:
            self.out_label.setText(str(settings.out_dir))
        else:
            self.out_label.setText(f"…/{OUTPUT_SUBFOLDER}/name_x{settings.scale}.{settings.out_format}")
        self.settings.setValue("scale", settings.scale)
        self.settings.setValue("creativity", settings.creativity)
        self.settings.setValue("format", settings.out_format)
        self.settings.setValue("out_mode", self.out_mode.currentIndex())
        for job in self.jobs:
            self.refresh_item(job)

    def on_out_mode(self, index: int) -> None:
        if index == 1:
            folder = QFileDialog.getExistingDirectory(self, "Output folder", str(self.custom_out_dir or Path.home()))
            if folder:
                self.custom_out_dir = Path(folder)
                self.settings.setValue("out_dir", folder)
            elif self.custom_out_dir is None:
                self.out_mode.setCurrentIndex(0)
        self.on_settings_changed()

    # --- queue ---------------------------------------------------------------
    def pick_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add images",
            str(self.settings.value("last_dir", str(Path.home()))),
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.webp *.bmp)",
        )
        if files:
            self.settings.setValue("last_dir", str(Path(files[0]).parent))
            self.add_paths([Path(f) for f in files])

    def pick_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Add a folder (sequence)", str(self.settings.value("last_dir", str(Path.home())))
        )
        if folder:
            self.settings.setValue("last_dir", folder)
            self.add_paths([Path(folder)])

    @Slot(list)
    def add_paths(self, paths: list[Path]) -> None:
        known = {job.path for job in self.jobs}
        first_new = len(self.jobs)
        for path in collect_images(paths):
            if path in known or OUTPUT_SUBFOLDER in path.parts:
                continue
            reader = QImageReader(str(path))
            size = reader.size()
            if not size.isValid():
                continue
            job = Job(path=path, width=size.width(), height=size.height())
            job.item = QListWidgetItem()
            self.queue.addItem(job.item)
            self.jobs.append(job)
            self.refresh_item(job)
        if len(self.jobs) > first_new:
            self.queue.setCurrentRow(first_new)
        self.refresh_controls()

    def refresh_item(self, job: Job) -> None:
        if job.item is None:
            return
        scale = self.scale_group.checkedId()
        size = f"{job.width}×{job.height} → {job.width * scale}×{job.height * scale}"
        status = STATUS_LABEL[job.status]
        if job.status == DONE and job.seconds:
            status = f"done · {fmt_duration(job.seconds)}"
        job.item.setText(f"{job.path.name}\n{size}{'  ·  ' + status if status else ''}")
        job.item.setForeground(QColor("#e6e7ea" if job.status in (PENDING, DONE) else STATUS_COLOR[job.status]))
        job.item.setToolTip(job.error or str(job.path))

    def remove_selected(self) -> None:
        if self.running:
            return
        rows = sorted({self.queue.row(item) for item in self.queue.selectedItems()}, reverse=True)
        for row in rows:
            self.queue.takeItem(row)
            del self.jobs[row]
        if not self.jobs:
            self.view.set_images(None, None)
        self.refresh_compare_bar()
        self.refresh_controls()

    def clear_jobs(self) -> None:
        if self.running:
            return
        self.queue.clear()
        self.jobs.clear()
        self.view.set_images(None, None)
        self.refresh_compare_bar()
        self.refresh_controls()

    def show_job(self, row: int) -> None:
        if not 0 <= row < len(self.jobs):
            return
        job = self.jobs[row]
        before = QPixmap(str(job.path))
        after = QPixmap(str(job.output)) if job.status == DONE and job.output and job.output.exists() else None
        self.view.set_images(before, after)
        self.refresh_compare_bar()

    # --- processing -----------------------------------------------------------
    def start(self) -> None:
        if not self.model_ready or self.running:
            return
        settings = self.current_settings()
        todo = []
        for index, job in enumerate(self.jobs):
            if job.status == DONE and job.output == output_path_for(job, settings):
                continue
            job.status, job.error = PENDING, ""
            self.refresh_item(job)
            todo.append((index, str(job.path), str(output_path_for(job, settings))))
        if not todo:
            self.status.setText("Everything is already done with these settings.")
            return
        self.running = True
        self.batch_total, self.batch_done = len(todo), 0
        self.batch_start = time.perf_counter()
        self.progress.setValue(0)
        self.refresh_controls()
        self.start_batch.emit(todo, settings)

    def cancel(self) -> None:
        if self.running:
            self.engine.cancel_event.set()
            self.status.setText("Stopping after the current tile…")

    @Slot(int)
    def on_job_started(self, index: int) -> None:
        job = self.jobs[index]
        job.status = RUNNING
        self.refresh_item(job)
        self.queue.setCurrentRow(index)

    @Slot(int, int, int, float)
    def on_job_progress(self, index: int, done: int, total: int, elapsed: float) -> None:
        fraction = (self.batch_done + (done / total if total else 0)) / max(self.batch_total, 1)
        self.progress.setValue(int(fraction * 1000))
        text = f"Image {self.batch_done + 1}/{self.batch_total} · tile {done}/{total}"
        if done > 0:
            per_tile = elapsed / done
            remaining = per_tile * (total - done)
            text += f" · ~{fmt_duration(remaining)} left"
        self.status.setText(text)

    @Slot(int, str, object, float)
    def on_job_done(self, index: int, output: str, image: QImage, seconds: float) -> None:
        job = self.jobs[index]
        job.status, job.output, job.seconds = DONE, Path(output), seconds
        self.batch_done += 1
        self.refresh_item(job)
        if self.queue.currentRow() == index:
            self.view.set_images(QPixmap(str(job.path)), QPixmap.fromImage(image))
            self.refresh_compare_bar()

    @Slot(int, str)
    def on_job_failed(self, index: int, message: str) -> None:
        job = self.jobs[index]
        job.status, job.error = FAILED, message
        self.batch_done += 1
        self.refresh_item(job)

    @Slot(int)
    def on_job_cancelled(self, index: int) -> None:
        job = self.jobs[index]
        job.status = CANCELLED
        self.refresh_item(job)

    @Slot()
    def on_batch_finished(self) -> None:
        self.running = False
        elapsed = time.perf_counter() - self.batch_start
        failed = [job for job in self.jobs if job.status == FAILED]
        done = sum(job.status == DONE for job in self.jobs)
        if self.engine.cancel_event.is_set():
            self.status.setText(f"Stopped. {done} image(s) done.")
        elif failed:
            self.status.setText(f"Finished with {len(failed)} error(s). Hover over the image for details.")
            QMessageBox.warning(self, "Kandinsky SR", f"{failed[0].path.name}\n\n{failed[0].error}")
        else:
            self.status.setText(f"Done in {fmt_duration(elapsed)}.")
            self.progress.setValue(1000)
        self.refresh_controls()

    def reveal_output(self) -> None:
        row = self.queue.currentRow()
        job = self.jobs[row] if 0 <= row < len(self.jobs) else None
        if job and job.output and job.output.exists():
            subprocess.run(["open", "-R", str(job.output)], check=False)
            return
        settings = self.current_settings()
        folder = settings.out_dir or (job.path.parent / OUTPUT_SUBFOLDER if job else None)
        if folder and folder.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    # --- state ------------------------------------------------------------------
    @Slot(str)
    def on_model_ready(self, label: str) -> None:
        self.model_ready = True
        self.device_label.setText(f"Ready · {label} · offline")
        self.status.setText("Drop images, pick the settings, then Run.")
        self.refresh_controls()

    @Slot(str)
    def on_model_failed(self, message: str) -> None:
        self.device_label.setText("Model not loaded")
        self.status.setText(message)
        QMessageBox.critical(self, "Kandinsky SR", f"Could not load the model.\n\n{message}")

    def refresh_controls(self) -> None:
        has_jobs = bool(self.jobs)
        self.go_btn.setEnabled(self.model_ready and has_jobs and not self.running)
        self.stop_btn.setVisible(self.running)
        for widget in (self.remove_btn, self.clear_btn, self.out_mode, self.out_format, self.crea):
            widget.setEnabled(not self.running)
        for button in self.scale_group.buttons():
            button.setEnabled(not self.running)
        self.count_label.setText(f"{len(self.jobs)}" if has_jobs else "")
        self.reveal_btn.setEnabled(has_jobs)

    def closeEvent(self, event) -> None:
        if self.running:
            answer = QMessageBox.question(self, "Kandinsky SR", "A render is in progress. Quit anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.engine.cancel_event.set()
        self.thread.quit()
        self.thread.wait(3000)
        event.accept()


class App(QApplication):
    """Receives files opened from the Finder ("Open With", or dropped on the Dock icon)."""

    def __init__(self, argv: list[str]) -> None:
        super().__init__(argv)
        self.window: MainWindow | None = None
        self.pending: list[Path] = []

    def event(self, event) -> bool:
        if event.type() == event.Type.FileOpen:
            path = Path(event.file())
            if self.window is not None:
                self.window.add_paths([path])
            else:
                self.pending.append(path)
            return True
        return super().event(event)


def set_macos_app_name(name: str) -> None:
    """The process is Python: rename the bundle so the menu bar shows "Kandinsky SR"."""
    try:
        from Foundation import NSBundle

        info = NSBundle.mainBundle().localizedInfoDictionary() or NSBundle.mainBundle().infoDictionary()
        if info is not None:
            info["CFBundleName"] = name
    except Exception:  # noqa: BLE001
        pass


def main() -> int:
    set_macos_app_name("Kandinsky SR")
    QApplication.setApplicationName("Kandinsky SR")
    QApplication.setApplicationDisplayName("Kandinsky SR")
    app = App(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    if ICON_PATH.exists():
        app.setWindowIcon(QIcon(str(ICON_PATH)))
    window = MainWindow()
    app.window = window
    window.show()
    extra = app.pending + [Path(arg) for arg in sys.argv[1:] if Path(arg).exists()]
    if extra:
        window.add_paths(extra)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
