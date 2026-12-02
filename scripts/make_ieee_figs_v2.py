import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "submission" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

# NPU latency (lab host, pose_to_rgb)
labels = ["Torch\nCPU", "ORT\nCPU", "Torch\nGPU\nRTX 5080", "NPU\nMobilint"]
means = [44.69, 75.44, 3.96, 7.38]
colors = ["#64748b", "#94a3b8", "#0369a1", "#0f766e"]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
bars = ax.bar(labels, means, color=colors, edgecolor="white")
ax.set_ylabel("Mean latency (ms)")
ax.set_title("pose_to_rgb: CPU / GPU / NPU (warmup 10, runs 50)")
for b, v in zip(bars, means):
    ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
ax.set_ylim(0, 85)
fig.tight_layout()
fig.savefig(FIG / "fig_npu_latency.png", dpi=300); fig.savefig(FIG / "fig_npu_latency.pdf"); plt.close()

# Designed-sign verification: 80/80 pass, 528 placeholder labelled
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.4))
ax1.bar(["Designed\nsigns pass", "Designed\nsigns fail"], [80, 0], color=["#10b981", "#ef4444"])
ax1.set_ylabel("Signs")
ax1.set_title("80 dictionary signs\n(unit test)")
for i, v in enumerate([80, 0]):
    ax1.text(i, v + 2, str(v), ha="center", fontsize=9)
ax1.set_ylim(0, 90)
ax2.bar(["Designed\n(well)", "Placeholder\n(labelled)"], [80, 528], color=["#0f766e", "#cbd5e1"])
ax2.set_title("605 glosses:\ncoverage")
for i, v in enumerate([80, 528]):
    ax2.text(i, v + 12, str(v), ha="center", fontsize=9)
ax2.set_ylim(0, 600)
fig.tight_layout()
fig.savefig(FIG / "fig_signs.png", dpi=300); fig.savefig(FIG / "fig_signs.pdf"); plt.close()

# Pipeline with 4 videos
fig, ax = plt.subplots(figsize=(7.0, 1.7))
ax.axis("off")
boxes = [
    ("English", "#f1f5f9"),
    ("Gloss router\n+ Transformer", "#fef3c7"),
    ("Progressive\nTransformer", "#dcfce7"),
    ("(T,137,2)\npose", "#dbeafe"),
    ("Keypoints · Heatmap\nAnimated · Photoreal", "#fce7f3"),
]
xs = np.linspace(0.03, 0.97, len(boxes))
for i, (txt, c) in enumerate(boxes):
    w = 0.17
    rect = mpatches.FancyBboxPatch((xs[i]-w/2, 0.22), w, 0.55, boxstyle="round,pad=0.02",
                                   facecolor=c, edgecolor="#0f766e", linewidth=1.2)
    ax.add_patch(rect)
    ax.text(xs[i], 0.5, txt, ha="center", va="center", fontsize=8, weight="bold")
    if i < len(boxes)-1:
        ax.annotate("", xy=(xs[i+1]-w/2-0.01, 0.5), xytext=(xs[i]+w/2+0.01, 0.5),
                    arrowprops=dict(arrowstyle="->", lw=1.5))
ax.text(0.5, 0.05, "One pose tensor drives all four videos (locked keypoints)  ·  80 designed signs  ·  NPU: Pose-to-RGB MXQ", ha="center", fontsize=8, style="italic")
fig.tight_layout()
fig.savefig(FIG / "fig_pipeline.png", dpi=300); fig.savefig(FIG / "fig_pipeline.pdf"); plt.close()

# Copy real montages
for src, dst in [
    (ROOT / "outputs/pipeline_flow/_all_signs_montage.png", FIG / "fig_all_signs.png"),
    (ROOT / "outputs/pipeline_flow/_chk_montage.png", FIG / "fig_kp_vs_unet.png"),
]:
    if src.exists():
        shutil.copy2(src, dst); print("copied", dst)
print("done", sorted(p.name for p in FIG.glob("*")))
