# -*- coding: utf-8 -*-
"""数据集清单与划分：与 train.py 基线模型保持完全一致的样本顺序与 train/test 划分。"""
from __future__ import annotations

import os

import numpy as np
from sklearn.model_selection import train_test_split

AUDIO_EXTS = (".wav", ".mp3", ".flac", ".ogg")


def list_samples(data_dir: str):
    """按「类别文件夹排序 → 文件名排序」返回 (classes, paths, labels)，并在 load 时丢弃 <0.5s 的片段。"""
    classes = sorted(c for c in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, c)))
    paths, labels = [], []
    for label, cls in enumerate(classes):
        folder = os.path.join(data_dir, cls)
        for fn in sorted(os.listdir(folder)):
            if fn.lower().endswith(AUDIO_EXTS):
                paths.append(os.path.join(folder, fn))
                labels.append(label)
    return classes, paths, np.asarray(labels)


def split_train_test(labels: np.ndarray):
    """与 train.py 相同的 80/20 分层划分（random_state=42）。"""
    idx = np.arange(len(labels))
    return train_test_split(idx, test_size=0.2, stratify=labels, random_state=42)
