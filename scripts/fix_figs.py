import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

FIG = Path("submission/figures")
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})

# NPU latency, short title
labels = ["Torch\nCPU", "ORT\nCPU", "Torch GPU\nRTX 5080", "NPU\nMobilint"]
means = [44.69, 75.44, 3.96, 7.38]
colors = ["#64748b", "#94a3b8", "#0369a1", "#0f766e"]
fig, ax = plt.subplots(figsize=(3.5, 2.6))
bars = ax.bar(labels, means, color=colors, edgecolor="white")
ax.set_ylabel("Mean latency (ms)")
ax.set_title("pose_to_rgb latency")
for b, v in zip(bars, means):
    ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
ax.set_ylim(0, 85)
fig.tight_layout()
fig.savefig(FIG / "fig_npu_latency.png", dpi=300); fig.savefig(FIG / "fig_npu_latency.pdf"); plt.close()

# Signs, short labels
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.4))
ax1.bar(["Pass", "Fail"], [80, 0], color=["#10b981", "#ef4444"])
ax1.set_ylabel("Signs")
ax1.set_title("80 signs: unit test")
ax1.text(0, 82, "80", ha="center", fontsize=9)
ax1.text(1, 2, "0", ha="center", fontsize=9)
ax1.set_ylim(0, 90)
ax2.bar(["Designed", "Placeholder"], [80, 528], color=["#0f766e", "#cbd5e1"])
ax2.set_title("605 glosses")
ax2.text(0, 92, "80", ha="center", fontsize=9)
ax2.text(1, 540, "528", ha="center", fontsize=9)
ax2.set_ylim(0, 600)
fig.tight_layout()
fig.savefig(FIG / "fig_signs.png", dpi=300); fig.savefig(FIG / "fig_signs.pdf"); plt.close()
print("fixed")
