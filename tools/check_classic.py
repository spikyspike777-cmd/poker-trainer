"""Audit a frozen random sample and measure agreement with separate weak labels."""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2 as cv
from PySide6.QtGui import QGuiApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from poker_coach import vision

# Human transcription from raw windows, before filtering animations and uncertain labels.
# Each entry is (board in screen order, pot in cents). None means no visible amount.
AUDIT = [
    ("9s8s5s", 13),
    ("", 6),
    ("", 3),
    ("3h6h7c", 11),
    ("", 5),
    ("", None),
    ("3hTd6h", 19),
    ("3cAs3dTdJs", 8),
    ("Jd3s8hQh", 9),
    ("AsTd6s", 24),
    ("JsJd4c", 11),
    ("", 3),
    ("", 9),
    ("", 11),
    ("2c5dQsAh", 23),
    ("", 3),
    ("4c8s6c8h", 39),
    ("", 7),
    ("", 16),
    ("", 3),
    ("4hTh2s", 11),
    ("Ah2d4h4d", 77),
    ("", 7),
    ("Jh5c8dKs", 10),
    ("Jd3s8hQh2c", 20),
    ("Qs6cJcTc", 13),
    ("Qd5hQc", 7),
    ("7h7s3s", 5),
    ("", 11),
    ("", 5),
    ("7dAs4c", 7),
    ("2d4h8h", 6),
    ("", 3),
    ("", 9),
    ("", 3),
    ("", 3),
    ("", 3),
    ("3s4hTs6sTd", 29),
    ("Js6s4d", 4),
    ("Kc4sQs7s4c", 19),
    ("JhAd6d8d", 4),
    ("2c8dTh5h", 22),
    ("6dKd3d", 6),
    ("", 9),
    ("", 1),
    ("", 3),
    ("KsQs8d", 8),
    ("", 3),
]


# Second manual sample, disjoint from the development audit.
SECOND = [
    ("", 3),
    ("Js2h9s9h", 9),
    ("AsTd6sQsQh", 54),
    ("AdKsQc9hTs", 9),
    ("ThTd6h8hQs", 25),
    ("9h8h4cAc", 10),
    ("", 3),
    ("5h4d4s8dTs", 15),
    ("", 11),
    ("9h4s7h6h", 13),
    ("4dAsKs", 12),
    ("4h4cTh8c3d", 5),
    ("Tc9cQs7c8h", 14),
    ("Ac6c5c", 17),
    ("7c5h8c", 10),
    ("2c9cTs6s7h", 29),
    ("3cThTcJc", 30),
    ("2hQhJh2sAh", 9),
    ("", None),
    ("", 3),
    ("2d5d7s", 8),
    ("2h7h6h7d", 5),
    ("", None),
    ("6cAh5c", 12),
    ("", 7),
    ("", 10),
    ("2d5hQc7s", 13),
    ("Ac6h8sTh7h", 45),
    ("", 6),
    ("Jh5c8d", 6),
    ("ThTd6h8hQs", 33),
    ("", 7),
    ("As9d8d6d", 10),
    ("8h9c6c", 16),
    ("8c9h5s", 8),
    ("5d8h9d8c", 12),
    ("", 3),
    ("7c5h8c", 12),
    ("6c9dQcTs", 15),
    ("6c9dQcTs9s", 19),
    ("6d8c9s4dAd", 35),
    ("", 3),
    ("4h7hThTs", 5),
    ("2hQhJh", 9),
    ("Qs4dQdQh", 13),
    ("2h3c5c8s5h", 47),
    ("", 3),
    ("", 3),
    ("", 6),
    ("Kh8dQs", 8),
    ("", None),
    ("4c8s6c8h", 31),
    ("Ah9dJd", 19),
    ("", 7),
    ("", 10),
    ("", 7),
    ("7h7s3s5c", 5),
    ("9c4cTs2d", 13),
    ("", None),
    ("", 7),
]


# Final manually transcribed windows after freezing the model. A single exposed
# card during the flop animation counts as a mismatch if the board is left empty.
FINAL = [
    ("3h4dJs", 4),
    ("", 3),
    ("5hAc8h", 8),
    ("2s6hTs8c", 24),
    ("6hJs5h", 4),
    ("", 3),
    ("9h7sKs6dJc", 48),
    ("", 7),
    ("", 5),
    ("3h6c4h8hQc", 23),
    ("", 7),
    ("7sQdKs2s", 19),
    ("", 7),
    ("Ah9dJd2d", 27),
    ("", None),
    ("9d9hJs", 9),
    ("3c", 11),
    ("", 4),
    ("", 6),
    ("2c9cTs6s", 25),
    ("", 5),
    ("Js9d3c3s", 10),
    ("", 3),
    ("", None),
    ("", 16),
    ("", 7),
    ("6d6sAh", 8),
    ("8d6cKs", 8),
    ("", 3),
    ("6c8sAd", 8),
    ("", 3),
    ("", 10),
    ("4d8s5hTd", 11),
    ("", 6),
    ("", 3),
    ("", 3),
    ("", 7),
    ("Kd4h7d7h", 17),
    ("TdJcAs", 12),
    ("Tc9cQs7c", 14),
    ("3h8sJh7d6d", 35),
    ("4h4cTh8c3d", 5),
    ("", 3),
    ("2d4h8h", 4),
    ("", 7),
    ("", 7),
    ("", 3),
    ("", 3),
]


def audit(work, ocr, split):
    files = sorted((work / "samples").glob("*.Mrkos III.Table.jpg"))
    if len(files) != 1116:
        raise ValueError("Incomplete table")
    totals = Counter()
    used = set()
    for name, seed, labels in [("audit", 310, AUDIT), ("second", 921, SECOND), ("final", 7281, FINAL)]:
        sample = random.Random(seed).sample([p for p in files if p not in used], len(labels))
        if split == name:
            break
        used.update(sample)
    for i, (p, (board, cents)) in enumerate(zip(sample, labels, strict=True)):
        r = vision.read(cv.imread(str(p))[:, :, ::-1].copy(), ocr=ocr)
        got = "".join(r.board)
        value = None if cents is None else cents / 100
        totals["frames"] += 1
        totals["profile"] += r.observer
        totals["board"] += got == board
        totals["nonempty"] += bool(board)
        totals["correct_nonempty"] += bool(board) and got == board
        totals["pot"] += value == r.pot
        totals["wrong_amount"] += r.pot is not None and value != r.pot
        if got != board or value != r.pot:
            print(i, got, r.pot, "expected", board, value)
    print(totals)


def evaluate(work, split):
    totals = Counter()
    for row in map(json.loads, (work / "labels.jsonl").read_text().splitlines()):
        if row["split"] != split:
            continue
        rgb = cv.imread(str(work / "samples" / row["file"]))[:, :, ::-1].copy()
        r = vision.read(rgb, ocr=False)
        truth = [card for card, x, y in row["cards"] if y == 349]
        totals["frames"] += 1
        totals["profile"] += r.observer
        totals["board"] += r.board == truth
        totals["nonempty"] += bool(truth)
        totals["correct_nonempty"] += bool(truth) and r.board == truth
        totals["cards"] += len(row["cards"])
        totals["read"] += len(r.cards)
        totals["matched"] += sum(
            any(
                c.card == card and abs(c.blob_box[0] - x) < 10 and abs(c.blob_box[1] - y) < 10
                for c in r.cards
            )
            for card, x, y in row["cards"]
        )
        totals["auto_hero"] += bool(r.hero)
    print(totals)


if __name__ == "__main__":
    if "--manifest" in sys.argv:
        from frame_audit import main as frame_main
        sys.exit(frame_main())
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--split", choices=["validation", "test", "audit", "second", "final"], default="final"
    )
    parser.add_argument("--ocr", action="store_true")
    args = parser.parse_args()
    app = QGuiApplication.instance() or QGuiApplication([])
    cv.setNumThreads(1)
    if args.split in ("audit", "second", "final"):
        audit(args.work, args.ocr, args.split)
    else:
        evaluate(args.work, args.split)
