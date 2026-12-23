# -*- coding: utf-8 -*-
"""生成 README 用图：混淆矩阵 + 架构图（英文标注，避免中文字体问题）"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("docs", exist_ok=True)

# ---- 1. 混淆矩阵（随机森林测试集真实数据）----
cm = np.array([[7, 0, 1],
               [0, 8, 0],
               [1, 0, 7]])
labels = ["breath_normal", "cough", "snore"]
fig, ax = plt.subplots(figsize=(4.6, 4.2))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(3)); ax.set_yticks(range(3))
ax.set_xticklabels(labels, rotation=20)
ax.set_yticklabels(labels)
for i in range(3):
    for j in range(3):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=15,
                color="white" if cm[i, j] > 4 else "#333333")
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("RandomForest · test set (macro-F1 0.92)", fontsize=11)
fig.colorbar(im, ax=ax, shrink=0.85)
fig.tight_layout()
fig.savefig("docs/confusion_matrix.png", dpi=150)
plt.close(fig)

# ---- 2. 架构流程图 ----
fig, ax = plt.subplots(figsize=(10.5, 2.6))
ax.set_xlim(0, 10.7); ax.set_ylim(0, 4); ax.axis("off")
boxes = [
    (0.2,  "Audio input\n(.wav)", "#dbeafe"),
    (1.7,  "Preprocess\nresample 16 kHz", "#dbeafe"),
    (3.2,  "MFCC features\n(82-dim)", "#dbeafe"),
    (4.7,  "SVM /\nRandomForest", "#dcfce7"),
    (6.2,  "Flask API\nPOST /predict", "#fef9c3"),
    (7.7,  "Streamlit UI\n+ LLM advice", "#fef9c3"),
    (9.0,  "User", "#e2e8f0"),
]
w = 1.15; h = 1.5
for i, (x, text, color) in enumerate(boxes):
    cx = x + w / 2
    ax.add_patch(plt.Rectangle((x, 1.25), w, h, facecolor=color,
                               edgecolor="#334155", linewidth=1.2))
    ax.text(cx, 2.0, text, ha="center", va="center", fontsize=8.5)
    if i < len(boxes) - 1:
        nx = boxes[i + 1][0]
        ax.annotate("", xy=(nx, 2.0), xytext=(x + w, 2.0),
                    arrowprops=dict(arrowstyle="->", color="#334155", lw=1.3))
fig.tight_layout()
fig.savefig("docs/architecture.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("saved: docs/confusion_matrix.png, docs/architecture.png")
