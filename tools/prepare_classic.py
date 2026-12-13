"""Extract and weakly label the public six-seat PokerStars archive. No network access."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

SHA256 = "87fed0a59499e6ec2dd61a48a8045faefb3cb96c9863cdea6a5871bc138bbaf4"
# Seat center, stack center, button center, left edge and top of the exposed pair.
LAYOUT = [
    (1136, 274, 1168, 291, 1019, 338, 1058, 169),
    (1136, 553, 1168, 570, 963, 543, 1058, 448),
    (652, 709, 685, 726, 763, 602, 571, 603),
    (173, 553, 141, 570, 338, 543, 93, 448),
    (173, 274, 141, 291, 298, 330, 93, 169),
    (651, 168, 618, 185, 555, 244, 571, 72),
]


def split(path):
    name = path.name.split(".")[3]
    if name == "Mrkos III":
        return "test"
    if name in ("Gersuind", "Nihal II"):
        return "validation"
    return "train"


def unpack(repo, folder):
    import py7zr

    archive = repo / "client/data/samples.7z"
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Expected the pinned PyPokerBot archive")
    with py7zr.SevenZipFile(archive) as z:
        names = z.getnames()
        if len(names) != 7299 or any(
            n != "samples" and not re.fullmatch(r"samples/[^/\\]+\.jpg", n) for n in names
        ):
            raise ValueError("Unexpected archive members")
        z.extractall(folder)


def normalize(a):
    a = a.astype(np.float32).reshape(len(a), -1)
    a -= a.mean(1, keepdims=True)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1)


def templates(repo):
    files = sorted((repo / "client/data/template").glob("?[shdc].JPG"))
    if len(files) != 52:
        raise ValueError("Missing card labels")
    return [p.stem for p in files], normalize(np.stack([cv.imread(str(p))[:38, :21] for p in files]))


def annotate(a, bank):
    # Match the source's labeled glyphs with small translations. Reject ties, fades and animations.
    labels, ref = bank
    boxes = []
    cards = []
    backs = []
    buttons = []

    def face(x, y, board):
        if (a[y + 5 : y + 48, x + 2 : x + 23].min(2) > 185).mean() < 0.36:
            return False
        candidates = np.stack(
            [a[y + j : y + j + 38, x + i : x + i + 21] for j in (5, 6, 7, 8) for i in (0, 1, 2, 3)]
        )
        scores = (normalize(candidates) @ ref.T).max(0)
        first, second = np.argsort(scores)[-2:][::-1]
        if scores[first] < 0.84 or scores[first] - scores[second] < 0.025:
            return False
        height = 103 if board else 58
        boxes.append(("card", x + 36, y + height / 2, 73, height))
        cards.append((labels[first], x, y))
        return True

    for j, (sx, sy, tx, ty, dx, dy, x, y) in enumerate(LAYOUT):
        marker = a[dy - 10 : dy + 10, dx - 13 : dx + 13]
        if cv.countNonZero(cv.inRange(marker, (0, 0, 145), (90, 90, 255))) > 80:
            boxes.append(("dealer", dx, dy, 39, 33))
            buttons.append(j)
        # Exclude vacant seats. The player panel has a thin horizontal separator.
        if a[sy - 10 : sy + 10, tx - 55 : tx + 55, 1].mean(1).max() > 65:
            boxes.extend([("seat", sx, sy, 251, 75), ("stack", tx, ty, 110, 24)])
        red = a[y + 24 : y + 52, x + 9 : x + 65]
        if (
            cv.countNonZero(cv.inRange(red, (30, 30, 110), (145, 145, 230))) > 950
            and red[:, :, 2].mean() > red[:, :, 1].mean() + 40
        ):
            boxes.append(("back", sx, sy - 60, 160, 40))
            backs.append(j)
        else:
            left = face(x, y, False)
            right = face(x + 78, y, False)
            if left != right:
                return None
    community = 0
    for x in (453, 534, 615, 696, 778):
        if face(x, 349, True):
            community += 1
        elif (a[360:423, x + 3 : x + 65].min(2) > 185).mean() > 0.4:
            return None
    if len(buttons) != 1 or community not in (0, 3, 4, 5) or len({c[0] for c in cards}) != len(cards):
        return None
    pot = a[306:330, 585:719, 1]
    if (pot > 170).sum() < 90:
        return None
    boxes.append(("pot", 652, 317, 135, 28))
    # A coarse fingerprint absorbs JPEG noise in repeated captures.
    amount = np.packbits(cv.resize(pot, (32, 6), interpolation=cv.INTER_AREA) > 157).tobytes()
    key = (tuple(cards), tuple(backs), buttons[0], amount)
    return key, {"boxes": boxes, "cards": cards}


def prepare(repo, folder, out):
    cv.setNumThreads(1)
    bank = templates(repo)
    files = sorted(folder.glob("*.jpg"))
    if len(files) != 7298:
        raise ValueError("Incomplete samples folder")
    seen = set()
    stats = Counter()
    # Reserve collisions for test / validation, never train on the same state.
    with out.open("w") as stream:
        for path in sorted(files, key=lambda p: ["test", "validation", "train"].index(split(p))):
            a = cv.imread(str(path))
            if a is None or a.shape != (931, 1303, 3):
                stats["size"] += 1
                continue
            result = annotate(a, bank)
            if not result:
                stats["rejected"] += 1
                continue
            key, record = result
            if key in seen:
                stats["repeat"] += 1
                continue
            seen.add(key)
            stats[split(path)] += 1
            stream.write(json.dumps(dict(file=path.name, split=split(path), **record)) + "\n")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    args.work.mkdir(exist_ok=True, parents=True)
    if not (args.work / "samples").exists():
        unpack(args.repo, args.work)
    prepare(args.repo, args.work / "samples", args.work / "labels.jsonl")
