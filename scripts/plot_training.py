#!/usr/bin/env python
"""Plot the DQN training curves of all seeds from the saved training logs in docs/logs/.

The agent-training run was split in two (seeds 0-3, then seed 4), so the curves are rebuilt from the
text logs rather than from one in-memory history.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SEED = re.compile(r"\[seed (\d+)\] Double DQN")
ROW = re.compile(r"dqn ep\s+(\d+)\s+eps ([\d.]+)\s+return ([+-][\d.]+)\s+gain/oracle ([\d.]+)")


def parse(paths) -> dict[int, list[tuple[int, float, float]]]:
    curves: dict[int, list] = {}
    seed = None
    for p in paths:
        for line in Path(p).read_text(encoding="utf-8", errors="replace").splitlines():
            m = SEED.search(line)
            if m:
                seed = int(m.group(1))
                curves[seed] = []
                continue
            m = ROW.search(line)
            if m and seed is not None:
                curves[seed].append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
    return curves


def main() -> int:
    logs = sorted((ROOT / "docs" / "logs").glob("train_agents*.log"))
    if not logs:
        print("no docs/logs/train_agents*.log found")
        return 1
    curves = parse(logs)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for s, rows in sorted(curves.items()):
        ep = [r[0] for r in rows]
        ax[0].plot(ep, [r[2] for r in rows], marker="o", ms=3, label=f"seed {s}")
        ax[1].plot(ep, [r[1] for r in rows], marker="o", ms=3, label=f"seed {s}")
    ax[0].axvline(900, color="grey", ls=":", lw=0.8)
    ax[0].text(910, 0.05, "exploration reaches\nits floor (eps 0.05)", fontsize=7, color="grey")
    ax[0].set(xlabel="training episode", ylabel="gain recovered / oracle gain", ylim=(0, 1),
              title="DQN: share of the oracle's gain (training episodes, with exploration)")
    ax[1].set(xlabel="training episode", ylabel="mean episode return", title="DQN: mean episode return")
    ax[0].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    out = ROOT / "docs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "training_curves.png", dpi=110)
    final = {s: rows[-1][2] for s, rows in curves.items() if rows}
    print("final gain/oracle per seed (training, eps 0.05):", {s: round(v, 3) for s, v in sorted(final.items())},
          f"mean {np.mean(list(final.values())):.3f}")
    print(f"wrote {out / 'training_curves.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
