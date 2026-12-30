# -*- coding: utf-8 -*-
"""手工特征提取：MFCC 统计特征 + 能量 + 过零率（82 维），供 SVM / 随机森林基线使用。"""
from __future__ import annotations

import librosa
import numpy as np

SR = 16000


def extract_features(y, sr: int = SR) -> np.ndarray:
    """提取 MFCC 统计特征（均值/标准差 + 一阶差分统计）+ 能量 + 过零率，共 82 维"""
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    mfcc_delta = librosa.feature.delta(mfcc)
    feats = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        mfcc_delta.mean(axis=1), mfcc_delta.std(axis=1),
        [np.sqrt(np.mean(y ** 2))],
        [np.mean(librosa.feature.zero_crossing_rate(y)[0])],
    ])
    return feats.astype(np.float32)
