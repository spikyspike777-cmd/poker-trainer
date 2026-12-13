"""Train a small single-scale YOLO-style detector on annotated PokerStars windows."""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "poker_coach/data"
# Source and license in tools/table_data.md. File order is lexicographic.
TRAIN = [
    ("7h3h", ""),
    ("2dJc", "KdQcJs"),
    ("", "Ah8d8h2h8c"),
    ("", "QdQhTc3dAs"),
    ("", "KdAd7cAh4h"),
    ("", "AdKhJc5c7s"),
    ("", "3s4dTh6hAs"),
    ("", "9c3h8s"),
    ("7h3c", "8d6h5sTc9d"),
    ("", ""),
    ("", "5s7s4h"),
    ("8h2d", ""),
    ("4dTh", ""),
    ("8c6s", ""),
    ("9d5s", ""),
    ("2hAs", ""),
    ("KhAc", ""),
    ("", ""),
]
DEALER = [1, 6, 1, 2, 4, 0, 8, 2, 3, 6, 7, 5, 7, 8, 0, 8, 7, 5]
BUTTON = [
    (836, 661),
    (603, 539),
    (512, 393),
    (678, 301),
    (913, 235),
    (1205, 262),
    (1358, 339),
    (1405, 535),
    (1233, 610),
]
SEAT = [
    (960, 770),
    (529, 675),
    (382, 465),
    (444, 261),
    (715, 161),
    (1204, 161),
    (1477, 261),
    (1539, 465),
    (1392, 675),
]
BETS = [
    [(825, 276), (1111, 248), (1267, 307), (1196, 573)],
    [(699, 574), (1195, 573), (1320, 500)],
    [],
    [],
    [],
    [],
    [],
    [],
    [],
    [(882, 277), (1059, 248), (576, 340), (603, 499), (920, 628), (697, 573), (1142, 574), (1326, 500)],
    [(831, 276), (1111, 247), (1268, 500), (1096, 575)],
    [(1273, 308), (1325, 498), (603, 499), (1196, 573)],
    [(1111, 248), (1267, 307), (576, 339), (698, 573), (1152, 575), (922, 629)],
    [(831, 276), (1267, 307), (686, 500), (1112, 574), (964, 630)],
    [(832, 276), (1267, 307), (1326, 498), (698, 573), (1197, 573), (923, 629)],
    [(1224, 308), (577, 340), (1278, 499), (698, 573), (1152, 574), (916, 629)],
    [(1111, 248), (576, 339), (602, 499), (698, 573), (1197, 573), (923, 629)],
    [(1273, 308), (1321, 498)],
]
ACTIONS = {0, 1, 11, 12, 13, 15, 16}
CLASSES = ("seat", "stack", "dealer", "pot", "card", "back", "action", "bet")


def files(folder):
    paths = sorted((folder / "images/default/full-images").glob("*.png"))
    assert len(paths) == 24
    return paths + [folder / "images/newAlbum/game16.png"]


def cards(i):
    for text, xs, y in [(TRAIN[i][0], (866, 962), 658), (TRAIN[i][1], (712, 813, 914, 1015, 1117), 357)]:
        for j in range(len(text) // 2):
            yield text[2 * j : 2 * j + 2], xs[j], y
    if i == 8:
        yield "8s", 1111, 49
        yield "6d", 1207, 49


def labels(i, a):
    yield "pot", 960, 337, 140, 31
    yield "dealer", *BUTTON[DEALER[i]], 46, 39
    for j, (x, y) in enumerate(SEAT):
        yield "seat", x, y, 290, 96
        sx = x + (35 if j >= 5 else -35)
        yield "stack", sx, y + 23, 144, 29
        if (
            a[y - 75 : y - 57, x - 65 : x + 65, 0].mean() > 115
            and a[y - 75 : y - 57, x - 65 : x + 65, 1].mean() < 110
        ):
            yield "back", x, y - 66, 188, 38
    for _, x, y in cards(i):
        h = 129 if y == 357 else 65
        yield "card", x + 46, y + h / 2, 92, h
    if i in ACTIONS:
        for x in (1116, 1436, 1752):
            yield "action", x, 994, 302, 90
    for x, y in BETS[i]:
        yield "bet", x, y, 110, 36


def examples(folder):
    dataset = []
    for i, path in enumerate(files(folder)[: len(TRAIN)]):
        img = Image.open(path).convert("RGB")
        boxes = list(labels(i, np.asarray(img)))
        for _ in range(20):
            w, h = random.randrange(252, 347), random.randrange(148, 196)
            x, y = (
                random.randrange(min(0, 320 - w), max(0, 320 - w) + 1),
                random.randrange(min(0, 184 - h), max(0, 184 - h) + 1),
            )
            frame = Image.new("RGB", (320, 184), (30, 30, 30))
            frame.paste(img.resize((w, h), Image.Resampling.BILINEAR), (x, y))
            target = np.zeros((len(CLASSES), 5, 23, 40), np.float32)
            for name, cx, cy, bw, bh in boxes:
                u, v = (cx * w / 1920 + x) / 8, (cy * h / 1080 + y) / 8
                if 0 <= u < 40 and 0 <= v < 23:
                    target[CLASSES.index(name), :, int(v), int(u)] = [
                        1,
                        u % 1,
                        v % 1,
                        np.log(bw * w / 1920 / 16),
                        np.log(bh * h / 1080 / 16),
                    ]
            dataset.append((np.asarray(frame), target))
    x, y = zip(*dataset)
    return torch.tensor(np.stack(x)).permute(0, 3, 1, 2).float() / 255, torch.tensor(np.stack(y))


def train(folder):
    torch.manual_seed(7)
    random.seed(7)
    fit(*examples(folder))


def fit(x, y, *, epochs=32, milestones=(22, 28), output="table_yolo.npz"):
    """Train a detector on pre-sized windows and per-cell targets."""
    layers = []
    c = 3
    for channels, stride in [(12, 2), (20, 2), (32, 2), (40, 1), (40, 1)]:
        layers += [nn.Conv2d(c, channels, 3, stride, 1, bias=False), nn.BatchNorm2d(channels), nn.ReLU()]
        c = channels
    model = nn.Sequential(*layers, nn.Conv2d(c, len(CLASSES) * 5, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for epoch in range(epochs):
        if epoch in milestones:
            optimizer.param_groups[0]["lr"] *= 0.25
        for ids in torch.randperm(len(x)).split(12):
            batch = x[ids].float()
            if x.dtype == torch.uint8:
                batch /= 255
            batch = batch * (0.78 + 0.44 * torch.rand(len(ids), 3, 1, 1))
            pred = model(batch).reshape_as(y[ids])
            target = y[ids]
            obj = target[:, :, 0]
            logits = pred[:, :, 0]
            focal = (logits.sigmoid() - obj).square()
            cls = F.binary_cross_entropy_with_logits(logits, obj, reduction="none") * focal
            reg = F.smooth_l1_loss(pred[:, :, 1:], target[:, :, 1:], reduction="none").sum(2)
            loss = (cls * (1 + obj * 4) + reg * obj * 3).sum() / obj.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch == epochs - 1 or epoch % 2 == 1:
            print(epoch, loss.item(), flush=True)
            model.eval()
            data = {}
            for i in range(6):
                layer = (
                    nn.utils.fusion.fuse_conv_bn_eval(model[i * 3], model[i * 3 + 1]) if i < 5 else model[-1]
                )
                data[f"w{i}"] = layer.weight.detach().numpy()
                data[f"b{i}"] = layer.bias.detach().numpy()
            if epoch == epochs - 1:
                np.savez_compressed(OUT / output, **data)
            model.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    train(parser.parse_args().folder)
