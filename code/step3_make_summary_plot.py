# -*- coding: utf-8 -*-
"""收尾：读取带噪/去噪 × A/B 四份结果 json，画并排对照图 results/summary_comparison.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

F = {
    "A_noise": "step2_noisy_full.json",
    "B_noise": "step2b_subject_split_full.json",
    "A_denoise": "step3_denoised_A_full.json",
    "B_denoise": "step3_denoised_B_full.json",
}
D = {k: json.load(open(os.path.join(RES, v), encoding="utf-8")) for k, v in F.items()}


def pooled(d):
    tot = {k: sum(f[k] for f in d["folds"]) for k in ["tn", "fp", "fn", "tp"]}
    acc = (tot["tp"] + tot["tn"]) / sum(tot.values())
    sen = tot["tp"] / (tot["tp"] + tot["fn"])
    spec = tot["tn"] / (tot["tn"] + tot["fp"])
    ppv = tot["tp"] / (tot["tp"] + tot["fp"])
    return acc, sen, spec, ppv, tot


M = {k: pooled(v) for k, v in D.items()}
baseline = (M["B_noise"][4]["tp"] + M["B_noise"][4]["fn"]) / sum(M["B_noise"][4].values())
paper_noise, paper_denoise = 0.9353, 0.9522

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.6), gridspec_kw={"width_ratios": [1.55, 1]})

# ---------------- 左图：准确率对照 ----------------
ax = axes[0]
labels = [
    "全猜心梗\n(基线)",
    "B 带噪\n按病人",
    "B 去噪\n按病人",
    "A 带噪\n按心搏",
    "A 去噪\n按心搏",
    "论文\nTable 3",
    "论文\nTable 4",
]
vals = [
    baseline * 100,
    M["B_noise"][0] * 100,
    M["B_denoise"][0] * 100,
    M["A_noise"][0] * 100,
    M["A_denoise"][0] * 100,
    paper_noise * 100,
    paper_denoise * 100,
]
colors = ["#9aa0a6", "#3b82f6", "#93c5fd", "#14b8a6", "#5eead4", "#f59e0b", "#fcd34d"]
hatches = ["", "", "//", "", "//", "", "//"]
bars = ax.bar(labels, vals, color=colors, width=0.64, edgecolor="#4b5563", linewidth=0.6)
for b, h in zip(bars, hatches):
    b.set_hatch(h)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
ax.set_ylim(70, 105)
ax.set_ylabel("准确率 (%)", fontsize=11)
ax.set_title("准确率对照（合并混淆矩阵 / 论文报告值）", fontsize=12)
ax.axhline(baseline * 100, color="#6b7280", ls="--", lw=1, alpha=0.8)
ax.axhline(paper_noise * 100, color="#f59e0b", ls=":", lw=1, alpha=0.8)
ax.grid(axis="y", alpha=0.25)
ax.tick_params(labelsize=8.5)
legend_items = [
    Patch(facecolor="#3b82f6", label="本复现：按病人（严格）"),
    Patch(facecolor="#14b8a6", label="本复现：按心搏（论文口径）"),
    Patch(facecolor="#f59e0b", label="论文报告"),
    Patch(facecolor="#9aa0a6", label="多数类基线"),
    Patch(facecolor="white", edgecolor="#4b5563", hatch="//", label="斜线 = 去噪版"),
]
ax.legend(handles=legend_items, fontsize=7.8, loc="lower right", ncol=2, framealpha=0.92)

# ---------------- 右图：四个实验的 SEN / SPEC / PPV ----------------
ax = axes[1]
metrics = ["SEN\n抓出心梗", "SPEC\n放行健康", "PPV\n判为心梗里真心梗"]
keys = ["A_noise", "A_denoise", "B_noise", "B_denoise"]
names = ["A 带噪", "A 去噪", "B 带噪", "B 去噪"]
cols = ["#14b8a6", "#5eead4", "#3b82f6", "#93c5fd"]
hatch = ["", "//", "", "//"]
x = np.arange(3)
w = 0.2
for i, (k, name, c, h) in enumerate(zip(keys, names, cols, hatch)):
    acc, sen, spec, ppv, tot = M[k]
    ys = [sen * 100, spec * 100, ppv * 100]
    xs = x + (i - 1.5) * w
    bars = ax.bar(xs, ys, w, label=name, color=c, edgecolor="#4b5563", linewidth=0.5)
    for b in bars:
        b.set_hatch(h)
    for xi, yi in zip(xs, ys):
        ax.text(xi, yi + 1.2, f"{yi:.0f}", ha="center", va="bottom", fontsize=6.8)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=9)
ax.set_ylim(0, 118)
ax.set_ylabel("百分比 (%)", fontsize=11)
ax.set_title("四个实验的三项指标（带噪 vs 去噪）", fontsize=12)
ax.legend(fontsize=8, loc="lower right", ncol=2)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
out = os.path.join(RES, "summary_comparison.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print("saved:", out)
for k in keys:
    acc, sen, spec, ppv, tot = M[k]
    print(f"{k}: acc {acc*100:.2f} SEN {sen*100:.2f} SPEC {spec*100:.2f} PPV {ppv*100:.2f} {tot}")
print(f"baseline {baseline*100:.2f} | paper noisy {paper_noise*100:.2f} | paper denoised {paper_denoise*100:.2f}")
