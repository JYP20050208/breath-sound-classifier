# -*- coding: utf-8 -*-
"""滑窗推理：把长录音切成固定长度窗口逐窗分类，再按概率平均聚合为整段结论。"""
from __future__ import annotations

import numpy as np

from .features import SR


def window_starts(n_samples: int, win: int, hop: int) -> list[int]:
    """返回每个窗口的起始采样点；末尾不足一窗时补一个贴尾窗口，保证整段被覆盖。"""
    if n_samples <= win:
        return [0]
    starts = list(range(0, n_samples - win + 1, hop))
    if starts[-1] + win < n_samples:
        starts.append(n_samples - win)
    return starts


def sliding_window_predict(audio, model, classes, window_sec: float = 5.0,
                           hop_sec: float = 2.5, sr: int = SR,
                           threshold: float = 0.6) -> dict:
    n = len(audio)
    win = min(int(round(window_sec * sr)), n)
    hop = max(1, int(round(hop_sec * sr)))
    starts = window_starts(n, win, hop)

    windows, probs_list = [], []
    for i, start in enumerate(starts):
        seg = audio[start:start + win]
        probs = np.asarray(model.predict_proba(seg, sr), dtype=float)
        probs_list.append(probs)
        idx = int(np.argmax(probs))
        windows.append({
            "index": i,
            "start_sec": round(start / sr, 3),
            "end_sec": round((start + win) / sr, 3),
            "prediction": classes[idx],
            "confidence": round(float(probs[idx]), 4),
        })

    mean_probs = np.stack(probs_list).mean(axis=0)
    idx = int(np.argmax(mean_probs))
    confidence = float(mean_probs[idx])
    votes = {c: 0 for c in classes}
    for w in windows:
        votes[w["prediction"]] += 1

    return {
        "prediction": classes[idx],
        "confidence": round(confidence, 4),
        "low_confidence": confidence < threshold,
        "probabilities": {c: round(float(p), 4) for c, p in zip(classes, mean_probs)},
        "windows": windows,
        "window_votes": votes,
        "segment": {
            "window_sec": round(win / sr, 3),
            "hop_sec": round(hop / sr, 3),
            "count": len(windows),
        },
    }
