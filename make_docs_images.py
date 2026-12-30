# -*- coding: utf-8 -*-
"""生成 README 用图：混淆矩阵 + 系统架构图（英文标注，避免中文字体问题）"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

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

# ---- 2. 系统架构图 ----
fig, ax = plt.subplots(figsize=(13, 7.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")


def box(x, y, w, h, title, body, color, title_size=9.5, body_size=7.8):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2",
                           facecolor=color, edgecolor="#334155", linewidth=1.2)
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h - 1.3, title, ha="center", va="top", fontsize=title_size, weight="bold")
        ax.text(x + w / 2, y + h - 4.2, body, ha="center", va="top", fontsize=body_size, linespacing=1.5)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_size, weight="bold", linespacing=1.5)


def arrow(x1, y1, x2, y2, style="->", color="#334155", lw=1.4, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls))


# Row 1: client / edge
box(1, 49, 11, 9.5, "User\nBrowser", "", "#e2e8f0")
box(16, 49, 29, 9.5, "React + Vite SPA",
    "upload / audio preview / waveform\nwindow timeline / history / advice", "#dbeafe")
box(49, 49, 27, 9.5, "Nginx (reverse proxy)",
    "static assets + gzip cache\nlimit_req 10 r/s · 20 MB body limit", "#fef9c3")
box(80, 49, 19, 9.5, "Docker Compose",
    "web + api + worker + redis\nshared volume for SQLite", "#f1f5f9", title_size=9, body_size=7.4)

# Row 2: API
box(16, 33, 60, 11.5, "Flask API (gunicorn, 2 workers x 4 threads)",
    "POST /predict · POST /predict/async · GET /tasks/{id} · POST /feedback · POST /advice\n"
    "GET /health · /models · /history · /metrics\n"
    "file validation · CORS allowlist · Flask-Limiter · request-id JSON access log · unified error codes",
    "#dcfce7", title_size=10, body_size=7.8)

# Row 3: services
box(2, 16, 30, 11.5, "Model Registry",
    "RF / SVM baseline (82-d MFCC stats)\nSmallCNN (log-mel 64x126, 60.8k params)\nsliding-window inference + confidence threshold",
    "#ffedd5")
box(35, 16, 20, 11.5, "Celery worker",
    "async long-audio inference\nsame image as API\nmax 2 concurrent jobs", "#ffedd5", title_size=9.2, body_size=7.5)
box(58, 16, 14, 11.5, "Redis 7",
    "broker + result backend\nrate-limit storage", "#fee2e2", title_size=9.2, body_size=7.4)
box(75, 16, 23, 11.5, "SQLite / PostgreSQL",
    "analysis_records (SQLAlchemy)\nfeedback labels + metrics\nno raw audio stored", "#ede9fe", title_size=9.2, body_size=7.5)

# Row 4: offline
box(2, 1.5, 45, 10.5, "Training, evaluation & explainability",
    "train.py: MFCC + SVM / RandomForest baseline (results.txt, meta.json)\n"
    "deep/train_cnn.py: SmallCNN + augmentation + 5-fold CV + Grad-CAM\n"
    "deep/pretrained.py: frozen ResNet18 (ImageNet) transfer\n"
    "identical 80/20 split & CV folds for fair comparison",
    "#e0e7ff", title_size=9.2, body_size=7.5)
box(50, 1.5, 48, 10.5, "LLM advice module  (called by POST /advice)",
    "TF-IDF retrieval over curated pediatric breath-care knowledge base (K1-K9)\n"
    "prompt guardrails (no diagnosis / banned-claim filter) -> DeepSeek API\n"
    "fallback: rule template · citations + fixed disclaimer",
    "#ccfbf1", title_size=9.2, body_size=7.5)

# Arrows
arrow(12.3, 53.7, 15.6, 53.7)
arrow(45.3, 53.7, 48.6, 53.7)
arrow(62.5, 48.6, 62.5, 44.8)          # nginx -> api

arrow(30, 32.6, 17, 27.8)              # api -> registry
arrow(46, 32.6, 45, 27.8)              # api -> celery
arrow(62, 32.6, 65, 27.8)              # api -> redis
arrow(74, 32.6, 84, 27.8)              # api -> db
arrow(55.3, 21.7, 57.6, 21.7, style="<->")  # celery <-> redis
arrow(17, 12.4, 17, 15.7, ls="--", color="#4f46e5")  # training -> registry (dashed)

ax.text(50, 61.0, "Breath-sound full-stack architecture (FastAPI-style REST on Flask, sliding-window inference, async queue, RAG advice)",
        ha="center", va="center", fontsize=11, weight="bold")
ax.text(50, 0.0, "Docker Compose: web (Nginx, :8080) -> api (:5000) -> redis / worker ; volume shared by api + worker for SQLite & uploads",
        ha="center", va="bottom", fontsize=7.6, color="#475569")

fig.tight_layout()
fig.savefig("docs/architecture.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("saved: docs/confusion_matrix.png, docs/architecture.png")
