"""Small CPU-only inference backend for the table detector and glyph classifier."""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage

SYMBOLS = "0123456789TJQKAshdc?"
CLASSES = ("seat", "stack", "dealer", "pot", "card", "back", "action", "bet")


class Box(NamedTuple):
    kind: str
    x: float
    y: float
    w: float
    h: float
    score: float


@lru_cache(maxsize=2)
def weights(name):
    path = Path(__file__).parent / "data" / (name + ".npz")
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def conv(x, params, i, stride):
    w, b = params[f"w{i}"], params[f"b{i}"]
    pad = w.shape[-1] // 2
    if pad:
        x = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    z = np.lib.stride_tricks.sliding_window_view(x, w.shape[-2:], axis=(0, 1))[::stride, ::stride]
    return z.reshape(*z.shape[:2], -1) @ w.reshape(len(b), -1).T + b


def glyph_input(gray):
    g = gray.astype(np.float32)
    g /= max(0.01, float(g.max()))
    y, x = np.nonzero(g > 0.43)
    if not len(x):
        return np.zeros((20, 16), np.float32)
    g = g[y.min() : y.max() + 1, x.min() : x.max() + 1]
    h, w = g.shape
    return ndimage.zoom(g, (20 / h, 16 / w), order=1)


def classify(gray):
    params = weights("table_glyphs")
    if params is None or not gray.size:
        return "?", 0.0
    x = glyph_input(gray)[:, :, None]
    for i in range(2):
        x = np.maximum(0, conv(x, params, i, 2))
    logits = params["w2"] @ x.transpose(2, 0, 1).ravel() + params["b2"]
    index = int(logits.argmax())
    return SYMBOLS[index], float(1 / np.exp(logits - logits[index]).sum())


def detect(rgb):
    """Anchor-free YOLO head. Each 8 px cell predicts presence and xywh for each class."""
    params = weights("table_yolo")
    if params is None:
        return []
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    from .vision import qimage_to_array

    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    frame = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    small = frame.scaled(
        320, 184, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
    )
    x = qimage_to_array(small).astype(np.float32) / 255
    for i in range(5):
        x = np.maximum(0, conv(x, params, i, 2 if i < 3 else 1))
    output = conv(x, params, 5, 1).reshape(23, 40, len(CLASSES), 5)
    boxes = []
    for row, col, k in np.argwhere(output[:, :, :, 0] > 0):
        logit, dx, dy, lw, lh = output[row, col, k].astype(float)
        bw, bh = np.exp(np.clip([lw, lh], -3, 3)) * 16
        boxes.append(
            Box(
                CLASSES[k],
                (col + dx) * w / 40,
                (row + dy) * h / 23,
                bw * w / 320,
                bh * h / 184,
                1 / (1 + np.exp(-logit)),
            )
        )
    keep = []
    for b in sorted(boxes, key=lambda box: -box.score):
        if not any(
            a.kind == b.kind and abs(a.x - b.x) < 0.55 * a.w and abs(a.y - b.y) < 0.55 * a.h for a in keep
        ):
            keep.append(b)
    return keep
