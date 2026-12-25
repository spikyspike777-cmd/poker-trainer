"""Reproduce the real screenshot regression checks without distributing the screenshots."""

import sys
from collections import Counter
from math import hypot
from pathlib import Path

from PySide6.QtGui import QGuiApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from poker_coach import vision
from poker_coach.state import parse_cards

# Hand, board, pot, chips behind, enabled call/check, big blind, seat with the button
CASES = [
    ("As5d", "", 0.13, 0.98, 0.03, 0.02, (1539, 465)),
    ("5dJh", "AhTs6h6d8c", 567, 9900, None, 100, (529, 675)),
    ("TdQs", "3h7h7sQc4d", 850, 12102, None, 100, (1392, 675)),
    ("7hJs", "7sTc5h", 1561, 9350, 900, 100, (529, 675)),
    ("5c5h", "Jd7s2sAs", 1559, 9600, 0, 100, (1204, 161)),
    ("5h3s", "", 450, 8700, None, 100, (960, 770)),
    ("3hQc", "", 0.03, 0.98, None, 0.02, (715, 161)),
]


def main(folder, resized=False):
    _app = QGuiApplication.instance() or QGuiApplication([])
    paths = sorted((folder / "images/default/full-images").glob("*.png"))[18:] + [
        folder / "images/newAlbum/game16.png"
    ]
    totals = Counter()
    for path, (hand, board, pot, stack, call, bb, (x, y)) in zip(paths, CASES, strict=True):
        r = vision.read_file(str(path))
        dealer = [s for s in r.seats if s.dealer]
        fields = {
            "hero": sorted(r.hero) == sorted(parse_cards(hand)),
            "board": r.board == parse_cards(board),
            "pot": r.pot == pot,
            "stack": r.stack == stack,
            "call": r.to_call == call,
            "blind": r.blind == bb,
            "dealer": len(dealer) == 1 and hypot(dealer[0].x - x, dealer[0].y - y) < 75,
        }
        if resized:
            import numpy as np
            from PIL import Image

            source = Image.open(path).convert("RGB")
            for width in (1600, 1280, 960):
                rgb = np.asarray(source.resize((width, width * 9 // 16)))
                small = vision.read(rgb, ocr=False)
                fields[f"cards_{width}"] = sorted(small.hero) == sorted(
                    parse_cards(hand)
                ) and small.board == parse_cards(board)
        print(path.name, "mismatches:", [k for k, v in fields.items() if not v], flush=True)
        totals.update(fields)
    print(len(paths), dict(totals))
    return int(any(n != len(paths) for n in totals.values()))


if __name__ == "__main__":
    import argparse
    if "--manifest" in sys.argv:
        from frame_audit import main as frame_main
        sys.exit(frame_main())

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--resized", action="store_true")
    args = parser.parse_args()
    sys.exit(main(args.folder, args.resized))
