"""Distil opening frequencies for both positions from generated river subgames."""

import argparse
import random

import numpy as np
import torch
from torch import nn

from solver_audit import cases, RustCFR
from poker_coach.solver.warm import features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=7091)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    teacher = RustCFR(bet_sizes=(0.33, 0.75, 1.25), iterations=72, max_raises=1)
    teacher.dcfr = teacher.alternate = True
    xs, ys = [], []
    for k, (b, h, v, hw, vw, pot, _) in enumerate(cases(5, args.count, args.seed)):
        spr = rng.choice([1.0, 2.0, 3.0, 5.0, 8.0, 12.0])
        hands, weights = [h[:16], v[:16]], [hw[:16], vw[:16]]
        xs.extend(features(b, hands, weights, spr))
        for seat in (0, 1):
            _, freq, *_ = teacher.inspect(
                b, *hands, *weights, pot, pot * spr, seat, [(1, 0.0)] if seat else []
            )
            ys.append(1 - np.asarray(freq[0]))
        if (k + 1) % 500 == 0:
            print("solved", k + 1, flush=True)
    # Split by complete boards, keeping both players and all hands together.
    n = int(0.9 * args.count) * 32
    x = torch.tensor(np.concatenate(xs), dtype=torch.float32)
    y = torch.tensor(np.concatenate(ys), dtype=torch.float32).reshape(-1, 1)
    net = nn.Sequential(
        nn.Linear(x.size(1), 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1), nn.Sigmoid()
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.004)
    for _ in range(25):
        for i in torch.randperm(n).split(1024):
            loss = nn.functional.mse_loss(net(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        rmse = lambda p: float((p - y[n:]).square().mean().sqrt())
        print("rows", n, len(y) - n, "RMSE", rmse(net(x[n:])), "constant", rmse(y[:n].mean()))
        np.savez_compressed(
            args.out,
            **{
                key: (param.T if param.ndim == 2 else param).numpy()
                for key, param in zip(("w1", "b1", "w2", "b2", "w3", "b3"), net.parameters(), strict=True)
            },
        )


if __name__ == "__main__":
    main()
