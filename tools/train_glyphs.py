"""Train a CNN on real table indices and amounts, augmented with Qt text."""

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from PySide6.QtGui import QGuiApplication
from scipy import ndimage
from torch import nn
from torch.nn import functional as F
from train_table import OUT, ROOT, TRAIN, cards, files

sys.path.insert(0, str(ROOT))
from poker_coach import vision
from poker_coach.table_net import SYMBOLS, glyph_input

POTS = [
    350,
    1072,
    5245,
    2740,
    13088,
    3638,
    3449,
    283,
    3402,
    3450,
    28491,
    350,
    1050,
    2050,
    600,
    1600,
    600,
    250,
]
STACKS = [
    11152,
    11052,
    None,
    16142,
    3676,
    15404,
    None,
    None,
    9200,
    None,
    None,
    11152,
    9900,
    9200,
    11152,
    9850,
    9050,
    12742,
]


def real(folder):
    for i, p in enumerate(files(folder)[: len(TRAIN)]):
        a = np.asarray(Image.open(p).convert("RGB"))
        for card, x, y in cards(i):
            g = 1 - a[y : y + 65, x + 3 : x + 29].min(2) / 255.0
            yield card[0], g[3:37]
            yield card[1], g[37:64, :23]
        for num, crop in [(POTS[i], a[317:352, 870:1050, 0]), (STACKS[i], a[780:810, 845:1000, 1])]:
            if num is None:
                continue
            boxes = sorted(
                (x.start, y, x)
                for y, x in ndimage.find_objects(ndimage.label(crop > 145)[0])
                if y.stop - y.start >= 13
            )
            for digit, (_, y, x) in zip(str(num), boxes[-len(str(num)) :], strict=True):
                yield digit, crop[y, x] / 255.0


def train(folder):
    torch.manual_seed(19)
    random.seed(19)
    rng = np.random.default_rng(19)
    samples = []

    def add(label, g, count):
        y, x = np.nonzero(g > 0.3)
        if not len(x):
            return
        g = g[y.min() : y.max() + 1, x.min() : x.max() + 1]
        for _ in range(count):
            scale = random.uniform(0.45, 1.3)
            z = ndimage.zoom(g, scale, order=1)
            if min(z.shape) < 3:
                continue
            z = ndimage.gaussian_filter(z, random.uniform(0, 0.8))
            z = z + rng.normal(0, 0.035, z.shape)
            samples.append((glyph_input(z), SYMBOLS.index(label)))

    for label, g in real(folder):
        add(label, g, 55)
    for family in vision.TEMPLATE_FONTS + ["Liberation Sans", "Noto Sans"]:
        for bold in (True, False):
            for label in SYMBOLS[:-1] + "10PBabColR":
                text = vision.SYMBOLS.get(label, label)
                for px in (11, 16, 24, 33):
                    add(
                        label if label in SYMBOLS else "?",
                        vision._render(vision._text(text, family, bold, px)),
                        6,
                    )
            add("T", vision._render(vision._text("10", family, bold, 26)), 25)
    x, y = zip(*samples)
    x, y = torch.tensor(np.stack(x))[:, None], torch.tensor(y)
    model = nn.Sequential(
        nn.Conv2d(1, 12, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(12, 24, 3, 2, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(480, len(SYMBOLS)),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=0.004)
    for epoch in range(16):
        for ids in torch.randperm(len(x)).split(128):
            loss = F.cross_entropy(model(x[ids]), y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(epoch, len(x), loss.item(), flush=True)
    data = {}
    for i, layer in enumerate([model[0], model[2], model[5]]):
        data[f"w{i}"] = layer.weight.detach().numpy()
        data[f"b{i}"] = layer.bias.detach().numpy()
    np.savez_compressed(OUT / "table_glyphs.npz", **data)


if __name__ == "__main__":
    app = QGuiApplication([])
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    train(parser.parse_args().folder)
