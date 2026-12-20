# -*- coding: utf-8 -*-
"""第 3 步（收尾）：读取两份结果 json，画并排对照图 results/summary_comparison.png"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")

A = json.load(open(os.path.join(RES, "step2_noisy_full.json"), encoding="utf-8"))
B = json.load(open(os.path.join(RES, "step2b_subject_split_full.json"), encoding="utf-8"))


def pooled(d):
    tot = {k: sum(f[k] for f in d["folds"]) for k in ["tn", "fp", "fn", "tp"]}
    acc = (tot["tp"] + tot["tn"]) / sum(tot.values())
    sen = tot["tp"] / (tot["tp"] + tot["fn"])
    spec = tot["tn"] / (tot["tn"] + tot["fp"])
    return acc, sen, spec, tot


accA, senA, specA, totA = pooled(A)
accB, senB, specB, totB = pooled(B)
baseline = (totB["tp"] + totB["fn"]) / sum(totB.values())      # 全猜心梗基线
paper = 0.9353
paper_denoise = 0.9522

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})

# 左图：准确率对照
ax = axes[0]
labels = ["全猜心梗\n(基线)", "按病人划分\n(本复现 B)", "论文报告\n(带噪, Table 3)", "按心搏随机\n(本复现 A)"]
vals = [baseline * 100, accB * 100, paper * 100, accA * 100]
colors = ["#9aa0a6", "#3b82f6", "#f59e0b", "#14b8a6"]
bars = ax.bar(labels, vals, color=colors, width=0.62)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", va="bottom", fontsize=10)
ax.set_ylim(70, 105)
ax.set_ylabel("准确率 (%)", fontsize=11)
ax.set_title("准确率对照（合并混淆矩阵 / 论文报告值）", fontsize=12)
ax.axhline(paper, color="#f59e0b", ls="--", lw=1, alpha=0.7)
ax.grid(axis="y", alpha=0.25)
ax.tick_params(labelsize=9)

# 右图：A vs B 的 SEN / SPEC / PPV
ax = axes[1]
x = np.arange(3)
w = 0.34
m = ["抓出心梗 SEN", "放行健康 SPEC", "PPV"]
a_vals = [senA * 100, specA * 100, totA["tp"] / (totA["tp"] + totA["fp"]) * 100]
b_vals = [senB * 100, specB * 100, totB["tp"] / (totB["tp"] + totB["fp"]) * 100]
b1 = ax.bar(x - w / 2, a_vals, w, label="A 按心搏随机", color="#14b8a6")
b2 = ax.bar(x + w / 2, b_vals, w, label="B 按病人划分", color="#3b82f6")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5)
ax.set_xticks(x)
ax.set_xticklabels(m, fontsize=10)
ax.set_ylim(0, 115)
ax.set_ylabel("百分比 (%)", fontsize=11)
ax.set_title("同一模型，两种划分下的三项指标", fontsize=12)
ax.legend(fontsize=9, loc="upper right")
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
out = os.path.join(RES, "summary_comparison.png")
fig.savefig(out, dpi=170, bbox_inches="tight")
print("saved:", out)
print(f"baseline {baseline*100:.2f} | B acc {accB*100:.2f} | paper {paper*100:.2f} | A acc {accA*100:.2f}")
print(f"A SEN {senA*100:.2f} SPEC {specA*100:.2f} | B SEN {senB*100:.2f} SPEC {specB*100:.2f}")
