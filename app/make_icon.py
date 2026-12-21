"""Generates icon.png (1024) + KandinskySR.icns: half pixelated → half smooth."""

import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient

HERE = Path(__file__).resolve().parent


def draw(size: int = 1024) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 1024
    tile = QRectF(100 * s, 100 * s, 824 * s, 824 * s)  # macOS icon grid
    clip = QPainterPath()
    clip.addRoundedRect(tile, 185 * s, 185 * s)
    bg = QLinearGradient(tile.topLeft(), tile.bottomRight())
    bg.setColorAt(0, QColor("#1d1f27"))
    bg.setColorAt(1, QColor("#0b0c10"))
    p.fillPath(clip, bg)
    p.setClipPath(clip)

    # "Image" disc: violet → orange gradient
    disc = QRectF(262 * s, 262 * s, 500 * s, 500 * s)
    grad = QLinearGradient(disc.topLeft(), disc.bottomRight())
    grad.setColorAt(0.0, QColor("#7c8cff"))
    grad.setColorAt(0.55, QColor("#c46cff"))
    grad.setColorAt(1.0, QColor("#ff9a5a"))
    mid = 512 * s

    # Left half: pixelated version (blocks)
    block = 62.5 * s
    p.save()
    p.setClipRect(QRectF(0, 0, mid, size), Qt.ClipOperation.IntersectClip)
    small = QImage(8, 8, QImage.Format.Format_ARGB32)
    small.fill(Qt.GlobalColor.transparent)
    sp = QPainter(small)
    sp.setRenderHint(QPainter.RenderHint.Antialiasing)
    g2 = QLinearGradient(QPointF(0, 0), QPointF(8, 8))
    for stop, color in ((0.0, "#7c8cff"), (0.55, "#c46cff"), (1.0, "#ff9a5a")):
        g2.setColorAt(stop, QColor(color))
    sp.setBrush(g2)
    sp.setPen(Qt.PenStyle.NoPen)
    sp.drawEllipse(QRectF(0, 0, 8, 8))
    sp.end()
    for y in range(8):
        for x in range(8):
            c = QColor(small.pixelColor(x, y))
            if c.alpha() < 40:
                continue
            c.setAlpha(255)
            r = QRectF(disc.left() + x * block + 3 * s, disc.top() + y * block + 3 * s, block - 6 * s, block - 6 * s)
            p.fillRect(r, c)
    p.restore()

    # Right half: smooth version + highlight
    p.save()
    p.setClipRect(QRectF(mid, 0, size - mid, size), Qt.ClipOperation.IntersectClip)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(grad)
    p.drawEllipse(disc)
    shine = QRadialGradient(QPointF(640 * s, 380 * s), 220 * s)
    shine.setColorAt(0, QColor(255, 255, 255, 110))
    shine.setColorAt(1, QColor(255, 255, 255, 0))
    p.setBrush(shine)
    p.drawEllipse(disc)
    p.restore()

    # Split line
    p.setPen(QPen(QColor(255, 255, 255, 235), 10 * s))
    p.drawLine(QPointF(mid, 190 * s), QPointF(mid, 834 * s))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#f4f4f5"))
    p.drawEllipse(QPointF(mid, mid), 40 * s, 40 * s)
    p.end()
    return img


def main() -> None:
    QGuiApplication(sys.argv)
    base = draw(1024)
    base.save(str(HERE / "icon.png"))
    iconset = HERE / "KandinskySR.iconset"
    iconset.mkdir(exist_ok=True)
    for pt in (16, 32, 128, 256, 512):
        for mult in (1, 2):
            px = pt * mult
            name = f"icon_{pt}x{pt}{'@2x' if mult == 2 else ''}.png"
            base.scaled(px, px, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).save(
                str(iconset / name)
            )
    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(HERE / "KandinskySR.icns")], check=True)


if __name__ == "__main__":
    main()
