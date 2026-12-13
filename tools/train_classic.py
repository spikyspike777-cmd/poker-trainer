"""Train a dedicated detector and card CNN on deduplicated PokerStars six-seat tables."""

import argparse
import json
import random
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from prepare_classic import split
from torch import nn
from torch.nn import functional as F
from train_table import CLASSES, OUT, fit

DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]


def examples(work):
    rows = [json.loads(line) for line in (work / "labels.jsonl").read_text().splitlines()]
    frames = []
    targets = []
    indices = []
    for row in rows:
        path = work / "samples" / row["file"]
        if row["split"] != "train" or split(path) != "train":
            continue
        a = cv.imread(str(path))
        for card, x, y in row["cards"]:
            indices.append((a[y : y + 52, x : x + 26, ::-1].copy(), DECK.index(card)))
        w, h = random.randint(252, 347), random.randint(148, 196)
        dx = random.randint(min(0, 320 - w), max(0, 320 - w))
        dy = random.randint(min(0, 184 - h), max(0, 184 - h))
        small = cv.resize(a, (w, h), interpolation=cv.INTER_AREA)
        frame = cv.warpAffine(
            small, np.float32([[1, 0, dx], [0, 1, dy]]), (320, 184), borderValue=(30, 30, 30)
        )
        frames.append(frame[:, :, ::-1])
        target = np.zeros((len(CLASSES), 5, 23, 40), np.float32)
        for name, cx, cy, bw, bh in row["boxes"]:
            u, v = (cx * w / 1303 + dx) / 8, (cy * h / 931 + dy) / 8
            if 0 <= u < 40 and 0 <= v < 23:
                target[CLASSES.index(name), :, int(v), int(u)] = [
                    1,
                    u % 1,
                    v % 1,
                    np.log(bw * w / 1303 / 16),
                    np.log(bh * h / 931 / 16),
                ]
        targets.append(target)
    print("training", len(frames), "frames", len(indices), "indices", flush=True)
    return (
        torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2),
        torch.from_numpy(np.stack(targets)),
        indices,
    )


def align_indices(indices):
    """Correct noisy template labels by aligning each training crop to robust class medians."""

    def normalize(batch):
        x = batch.reshape(len(batch), -1).astype(np.float32)
        x -= x.mean(1, keepdims=True)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1)

    crops = np.stack([a for a, _ in indices])
    labels = np.array([i for _, i in indices])
    if len(np.unique(labels)) != len(DECK):
        raise ValueError("Incomplete training deck")
    medians = np.array([np.median(crops[labels == i], 0) for i in range(len(DECK))])
    refs = normalize(medians[:, 7:45, 3:22])
    scores = np.stack(
        [normalize(crops[:, 7 + j : 45 + j, 3 + i : 22 + i]) @ refs.T for j in (-1, 0, 1) for i in (-1, 0, 1)]
    ).max(0)
    guesses = scores.argmax(1)
    good = scores.max(1) > 0.85
    print("relabeled", int(((labels != guesses) & good).sum()), flush=True)
    return list(zip(crops, np.where(good, guesses, labels))), refs


def train_cards(indices):
    torch.manual_seed(21)
    indices, refs = align_indices(indices)
    # Confidence filtering is uneven across glyphs. Give rare cards at least 160
    # independently augmented views per epoch, without touching validation or test.
    by_card = [[] for _ in DECK]
    for crop, label in indices:
        by_card[label].append(crop)
    if not all(by_card):
        raise ValueError("Incomplete training deck")
    balanced = [
        (crops[j % len(crops)], label)
        for label, crops in enumerate(by_card)
        for j in range(max(160, len(crops)))
    ]
    raw, labels = zip(*balanced)
    images = torch.from_numpy(np.stack(raw)).permute(0, 3, 1, 2).float() / 255
    labels = torch.tensor(labels)
    assert len(labels.unique()) == 52
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(16, 24, 3, 2, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(24 * 7 * 4, 52),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    for epoch in range(14):
        if epoch == 10:
            optimizer.param_groups[0]["lr"] = 0.001
        correct = 0
        for ids in torch.randperm(len(labels)).split(128):
            batch = images[ids]
            theta = torch.eye(2, 3)[None].repeat(len(ids), 1, 1)
            theta[:, 0, 2] = torch.rand(len(ids)) * 0.24 - 0.12
            theta[:, 1, 2] = torch.rand(len(ids)) * 0.15 - 0.075
            theta[:, :, :2] *= 0.92 + 0.16 * torch.rand(len(ids), 2, 1)
            grid = F.affine_grid(theta, (len(ids), 3, 28, 16), align_corners=False)
            batch = F.grid_sample(batch, grid, padding_mode="border", align_corners=False)
            batch = (
                batch * (0.85 + 0.30 * torch.rand(len(ids), 3, 1, 1)) + 0.035 * torch.randn_like(batch)
            ).clamp(0, 1)
            pred = model(1 - batch)
            loss = F.cross_entropy(pred, labels[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += int((pred.argmax(1) == labels[ids]).sum())
        print(epoch, correct / len(labels), flush=True)
    data = {"deck": np.array(DECK), "refs": refs.astype(np.float16)}
    for i, layer in enumerate([model[0], model[2], model[5]]):
        data[f"w{i}"] = layer.weight.detach().numpy()
        data[f"b{i}"] = layer.bias.detach().numpy()
    np.savez_compressed(OUT / "classic_cards.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    random.seed(17)
    frames, targets, indices = examples(args.work)
    train_cards(indices)
    torch.manual_seed(17)
    fit(frames, targets, epochs=8, milestones=(5, 7), output="classic_detector.npz")
