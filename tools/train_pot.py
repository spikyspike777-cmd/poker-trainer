"""Fit digit centroids to bright pot labels on the six-seat training tables."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

# Timestamp, digit index and human label of the closest example for each visual cluster.
SEEDS = [
    ("20170319120536", 2, "3"),
    ("20170319114019", 1, "0"),
    ("20170319094204", 1, "1"),
    ("20170319145709", 2, "2"),
    ("20170319105420", 2, "0"),
    ("20170319114019", 2, "8"),
    ("20170319145431", 2, "4"),
    ("20170319150951", 2, "5"),
    ("20170319114307", 2, "6"),
    ("20170319121834", 2, "7"),
    ("20170319094204", 2, "9"),
    ("20170319091945", 1, "2"),
    ("20170319150951", 1, "0"),
    ("20170319145431", 0, "0"),
    ("20170319113623", 1, "0"),
    ("20170319094655", 2, "1"),
    ("20170319092531", 2, "5"),
    ("20170319094252", 1, "3"),
    ("20170319145709", 1, "1"),
    ("20170319114019", 0, "0"),
]


def samples(path):
    g = cv.imread(str(path))[300:333, 580:726, 1]
    boxes = sorted(
        [
            tuple(b[:4])
            for b in cv.connectedComponentsWithStats((g > 175).astype("uint8"))[2][1:]
            if 10 <= b[3] <= 19
        ]
    )
    if len(boxes) < 5 or boxes[3][3] < 17:
        return []
    return [cv.resize(g[y : y + h, x : x + w], (12, 18)) for x, y, w, h in boxes[4:]]


def train(work):
    rows = [json.loads(line) for line in (work / "labels.jsonl").read_text().splitlines()]
    files = {r["file"].split(".")[1]: work / "samples" / r["file"] for r in rows if r["split"] == "train"}
    refs = np.array([samples(files[t])[i] for t, i, _ in SEEDS], dtype=np.float32)
    labels = np.array([d for _, _, d in SEEDS])
    crops = np.array(
        [crop for path in list(files.values())[:600] for crop in samples(path)], dtype=np.float32
    )
    for _ in range(3):
        distances = ((crops[:, None] - refs) ** 2).mean((2, 3))
        best = distances.argmin(1)
        for i in range(len(refs)):
            cluster = crops[(best == i) & (distances[:, i] < 1300)]
            if len(cluster):
                refs[i] = cluster.mean(0)
    out = Path(__file__).resolve().parents[1] / "poker_coach/data/classic_pot.npz"
    np.savez_compressed(out, labels=labels, refs=refs)
    print(len(crops), len(refs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    train(parser.parse_args().work)
