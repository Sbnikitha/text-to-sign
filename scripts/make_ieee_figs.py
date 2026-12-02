"""Generate IEEE paper figures (NPU latency, ASL verification, pipeline)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "submission" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

# ---- Fig 2: NPU latency ----
labels = ["Torch\nCPU", "ORT\nCPU", "Torch\nGPU", "NPU\n(maccel)"]
means = [44.69, 75.44, 3.96, 7.38]
colors = ["#64748b", "#94a3b8", "#0369a1", "#0f766e"]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
bars = ax.bar(labels, means, color=colors, edgecolor="white")
ax.set_ylabel("Mean latency (ms)")
ax.set_title("pose_to_rgb latency (warmup 10 / runs 50)")
for b, v in zip(bars, means):
    ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
ax.set_ylim(0, 85)
fig.tight_layout()
fig.savefig(FIG / "fig_npu_latency.png", dpi=300)
fig.savefig(FIG / "fig_npu_latency.pdf")
plt.close()

# ---- Fig 3: ASL verification ----
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.4))
cats = ["Anim.\nsame pose", "Photoreal\nsame pose*"]
vals = [30, 12]
tot = [30, 12]
ax1.barh(cats, vals, color=["#0f766e", "#134e4a"])
for i, (v, t) in enumerate(zip(vals, tot)):
    ax1.text(v + 0.5, i, f"{v}/{t}", va="center", fontsize=9)
ax1.set_xlim(0, 35)
ax1.set_xlabel("Sentences")
ax1.set_title("Same-keypoints identity")

ax2.bar(["Pass", "Fail", "No heur."], [25, 7, 40], color=["#10b981", "#ef4444", "#cbd5e1"])
for i, v in enumerate([25, 7, 40]):
    ax2.text(i, v + 1, str(v), ha="center", fontsize=9)
ax2.set_ylabel("Gloss checks")
ax2.set_title("ASL heuristic")
fig.tight_layout()
fig.savefig(FIG / "fig_asl_verify.png", dpi=300)
fig.savefig(FIG / "fig_asl_verify.pdf")
plt.close()

# ---- Fig 1: pipeline ----
fig, ax = plt.subplots(figsize=(7.0, 1.6))
ax.axis("off")
boxes = [
    ("English\nsentence", "#f1f5f9"),
    ("Gloss\nTransformer", "#fef3c7"),
    ("Progressive\nTransformer", "#dcfce7"),
    ("(T,137,2)\npose", "#dbeafe"),
    ("Skeleton · Animated\n· Photoreal", "#fce7f3"),
]
xs = np.linspace(0.02, 0.98, len(boxes))
for i, (txt, c) in enumerate(boxes):
    w = 0.16
    rect = mpatches.FancyBboxPatch((xs[i]-w/2, 0.25), w, 0.5, boxstyle="round,pad=0.02",
                                   facecolor=c, edgecolor="#0f766e", linewidth=1.2)
    ax.add_patch(rect)
    ax.text(xs[i], 0.5, txt, ha="center", va="center", fontsize=8, weight="bold")
    if i < len(boxes)-1:
        ax.annotate("", xy=(xs[i+1]-w/2-0.01, 0.5), xytext=(xs[i]+w/2+0.01, 0.5),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
ax.text(0.5, 0.05, "One pose tensor drives all three videos (locked keypoints)", ha="center", fontsize=8, style="italic")
fig.tight_layout()
fig.savefig(FIG / "fig_pipeline.png", dpi=300)
fig.savefig(FIG / "fig_pipeline.pdf")
plt.close()

print("Wrote", list(FIG.glob("*")))
