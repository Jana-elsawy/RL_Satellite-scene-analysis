"""Figures for docs/report/final_report.html, drawn from the saved result files (no retraining)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent
rep = json.loads((root / "models/rgb/report.json").read_text())
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C_COARSE, C_FINE = "#9bb7d4", "#1f4e8c"

# 1. IoU coarse vs fine per category (photo pipeline)
cats = ["urban", "vegetation", "water", "bare"]
coarse = [rep["iou"][c]["coarse"] for c in cats]
fine = [rep["iou"][c]["fine"] for c in cats]
fig, ax = plt.subplots(figsize=(7, 3.4))
x = range(len(cats)); w = 0.36
b1 = ax.bar([i - w / 2 for i in x], coarse, w, color=C_COARSE, label="coarse model (cheap)")
b2 = ax.bar([i + w / 2 for i in x], fine, w, color=C_FINE, label="fine model (full detail)")
for bars in (b1, b2):
    for r in bars:
        ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.2f}", ha="center", fontsize=9)
ax.set_xticks(list(x)); ax.set_xticklabels(cats); ax.set_ylim(0, 0.95); ax.set_ylabel("IoU (higher is better)")
ax.set_title("Picture demo: how well each model finds each category")
ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
ax.yaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(out / "fig_rgb_iou.png", dpi=170); plt.close(fig)

# 2. Share of the coarse->fine gap recovered, built-up test numbers (budget 10/25/50 %)
m = json.loads((root / "docs/results/metrics.json").read_text())
coarse_f1 = m["reference"]["coarse_only"]["f1"]; full_f1 = m["reference"]["full_scan"]["f1"]
pols = [("random", "random", "#8a8a8a"), ("uncertainty", "uncertainty ranking", "#c0392b"), ("dqn", "Double DQN", "#1f4e8c")]
fig, ax = plt.subplots(figsize=(7, 3.4))
bud = ["0.1", "0.25", "0.5"]
for key, label, col in pols:
    ys = [100 * (m["summary"][key][b]["f1"][0] - coarse_f1) / (full_f1 - coarse_f1) for b in bud]
    ax.plot([10, 25, 50], ys, marker="o", color=col, lw=2, label=label)
    ax.text(50.8, ys[-1], f"{ys[-1]:.0f}%", color="#333", va="center", fontsize=9)
ax.plot([0, 100], [0, 100], color="#cccccc", lw=1, ls="--")
ax.set_xlim(0, 58); ax.set_ylim(0, 75)
ax.set_xlabel("share of tiles sent to the fine model (%)"); ax.set_ylabel("share of the possible gain recovered (%)")
ax.set_title("Built-up test result: the DQN is no better than a simple ranking")
ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.yaxis.grid(True, color="#e5e5e5"); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(out / "fig_gap_recovered.png", dpi=170); plt.close(fig)
print("ok")
