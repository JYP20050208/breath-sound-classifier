# -*- coding: utf-8 -*-
"""Grad-CAM 可解释性可视化：每个类别取一个测试片段，叠加注意力热力图到 log-mel 频谱。

用法: python -m deep.explain --data_dir data_real --out docs/gradcam.png
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.audio_io import load_audio  # noqa: E402
from core.config import load_settings  # noqa: E402
from core.models import ModelRegistry  # noqa: E402
from deep.cnn import CROP_SAMPLES, SR, prepare_input  # noqa: E402
from deep.dataset import list_samples, split_train_test  # noqa: E402
from deep.gradcam import grad_cam  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data_real")
    ap.add_argument("--out", default="docs/gradcam.png")
    args = ap.parse_args()

    classes, paths, labels = list_samples(args.data_dir)
    kept = []
    for p, lab in zip(paths, labels):
        y, _ = load_audio(p, sr=SR)
        if len(y) >= SR * 0.5:
            kept.append((p, int(lab), y))
    ys = np.asarray([k[1] for k in kept])
    _train_idx, test_idx = split_train_test(ys)
    test_idx = np.asarray(test_idx)

    registry = ModelRegistry(load_settings().model_dir)
    model = registry.get("cnn")
    net, mean, std = model.net, model._mean, model._std
    dur = CROP_SAMPLES / SR

    fig, axes = plt.subplots(len(classes), 2, figsize=(11, 2.9 * len(classes)))
    for row, cls_i in enumerate(range(len(classes))):
        idx = next(i for i in test_idx if ys[i] == cls_i)
        path, true_label, audio = kept[idx]
        x = prepare_input(audio, SR, mean, std)
        cam, probs, pred = grad_cam(net, x)
        mel_db = x[0, 0].numpy() * std + mean
        extent = [0, dur, 0, mel_db.shape[0]]

        ax_left, ax_right = axes[row]
        ax_left.imshow(mel_db, aspect="auto", origin="lower", cmap="magma", extent=extent)
        ax_left.set_title(f"输入 log-mel（{os.path.basename(path)}，真实：{classes[cls_i]}）", fontsize=10)
        ax_left.set_xlabel("时间 (s)")
        ax_left.set_ylabel("mel 频带")

        ax_right.imshow(mel_db, aspect="auto", origin="lower", cmap="gray", extent=extent)
        ax_right.imshow(cam, aspect="auto", origin="lower", cmap="jet", alpha=0.45, extent=extent)
        ax_right.set_title(
            f"Grad-CAM 注意力（预测：{classes[pred]} {probs[pred]:.0%}）", fontsize=10)
        ax_right.set_xlabel("时间 (s)")

    fig.suptitle("小 CNN 的 Grad-CAM 可解释性：高亮对分类判断贡献最大的时间-频率区域", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"[完成] 已保存 {args.out}")


if __name__ == "__main__":
    main()
