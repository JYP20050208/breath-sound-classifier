# -*- coding: utf-8 -*-
"""log-mel 频谱 + 轻量 CNN（约 5 万参数，纯 CPU 可训练/推理）"""
from __future__ import annotations

import librosa
import numpy as np
import torch
import torch.nn as nn

SR = 16000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 256
CROP_SEC = 2.0
CROP_SAMPLES = int(SR * CROP_SEC)
CROP_FRAMES = 1 + CROP_SAMPLES // HOP_LENGTH


def log_mel(y, sr: int = SR, n_mels: int = N_MELS, n_fft: int = N_FFT,
            hop_length: int = HOP_LENGTH) -> np.ndarray:
    """功率 mel 频谱转 dB（ref=np.max, top_db=80），返回 (n_mels, T) float32。"""
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=2.0)
    return librosa.power_to_db(S, ref=np.max, top_db=80.0).astype(np.float32)


def prepare_input(audio, sr: int = SR, mean: float = 0.0, std: float = 1.0) -> torch.Tensor:
    """把任意长度音频变成模型输入 (1, 1, n_mels, CROP_FRAMES)：过长取中心裁剪，过短尾部补零。"""
    y = np.asarray(audio, dtype=np.float32)
    n = len(y)
    if n >= CROP_SAMPLES:
        start = (n - CROP_SAMPLES) // 2
        y = y[start:start + CROP_SAMPLES]
    else:
        y = np.pad(y, (0, CROP_SAMPLES - n))
    mel = log_mel(y, sr)
    mel = (mel - mean) / max(std, 1e-6)
    return torch.from_numpy(mel)[None, None, :, :]


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 3, n_mels: int = N_MELS):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_classes),
        )
        self.meta = {}

    def forward(self, x):
        return self.head(self.features(x))

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def load(cls, path) -> "SmallCNN":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = cls(n_classes=len(ckpt["classes"]), n_mels=ckpt.get("n_mels", N_MELS))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        model.meta = ckpt
        return model
