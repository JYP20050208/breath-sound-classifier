# -*- coding: utf-8 -*-
"""模型注册表：统一管理基线模型（SVM / 随机森林）与深度模型（log-mel 小 CNN）。

所有模型暴露同一个接口：predict_proba(audio, sr) -> 概率向量（顺序与 classes 一致）。
"""
from __future__ import annotations

import importlib.util
import json
import threading
from pathlib import Path

import joblib
import numpy as np

from .errors import ServiceError
from .features import SR, extract_features

BASELINE_FILES = {"rf": "model_randomforest.joblib", "svm": "model_svm.joblib"}


class BaselineModel:
    kind = "baseline"
    default_window_sec = 5.0
    default_hop_sec = 2.5

    def __init__(self, name, version, classes, scaler, clf, metrics=None):
        self.name = name
        self.version = version
        self.classes = list(classes)
        self.scaler = scaler
        self.clf = clf
        self.metrics = dict(metrics or {})

    def predict_proba(self, audio, sr: int = SR) -> np.ndarray:
        x = self.scaler.transform(extract_features(audio, sr)[None, :])
        return np.asarray(self.clf.predict_proba(x)[0], dtype=float)


class CnnModel:
    kind = "cnn"
    default_window_sec = 2.0
    default_hop_sec = 1.0

    def __init__(self, name, version, classes, path, metrics=None):
        import torch  # 延迟导入：没装 torch 或没有 cnn.pt 时基线接口不受影响

        from deep.cnn import SmallCNN, prepare_input

        self.name = name
        self.version = version
        self.classes = list(classes)
        self.metrics = dict(metrics or {})
        self._torch = torch
        self._prepare_input = prepare_input
        self.net = SmallCNN.load(path)
        self.net.eval()
        self._mean = float(self.net.meta.get("mean", 0.0))
        self._std = float(self.net.meta.get("std", 1.0))

    def predict_proba(self, audio, sr: int = SR) -> np.ndarray:
        x = self._prepare_input(audio, sr, mean=self._mean, std=self._std)
        with self._torch.no_grad():
            logits = self.net(x)
            probs = self._torch.softmax(logits, dim=1)[0]
        return probs.cpu().numpy().astype(float)


class ModelRegistry:
    def __init__(self, model_dir):
        self.model_dir = Path(model_dir)
        pipeline_path = self.model_dir / "pipeline.joblib"
        if not pipeline_path.exists():
            raise FileNotFoundError(f"缺少模型文件: {pipeline_path}")
        pipeline = joblib.load(pipeline_path)
        self.classes = list(pipeline["classes"])
        self.scaler = pipeline["scaler"]
        meta_path = self.model_dir / "meta.json"
        self.meta = json.loads(meta_path.read_text("utf-8")) if meta_path.exists() else {}
        self.version = self.meta.get("version", "unknown")
        self._cache = {}
        self._lock = threading.Lock()

    def _cnn_file(self) -> Path:
        info = self.meta.get("models", {}).get("cnn", {})
        return self.model_dir / info.get("file", "cnn.pt")

    def available_names(self) -> list[str]:
        names = [n for n, f in BASELINE_FILES.items() if (self.model_dir / f).exists()]
        if self._cnn_file().exists() and importlib.util.find_spec("torch") is not None:
            names.append("cnn")
        return names

    def default_name(self, preferred: str | None = None) -> str:
        names = self.available_names()
        for candidate in (preferred, self.meta.get("default"), "rf", "svm", "cnn"):
            if candidate and candidate in names:
                return candidate
        return names[0]

    def get(self, name: str | None = None):
        names = self.available_names()
        name = name or self.default_name()
        if name not in names:
            raise ServiceError(
                "unknown_model",
                f"未知模型 '{name}'，可用模型: {', '.join(names)}",
                400,
            )
        with self._lock:
            if name not in self._cache:
                info = self.meta.get("models", {}).get(name, {})
                if name == "cnn":
                    model = CnnModel(name, self.version, self.classes, self._cnn_file(), info)
                else:
                    fname = info.get("file", BASELINE_FILES[name])
                    clf = joblib.load(self.model_dir / fname)
                    model = BaselineModel(name, self.version, self.classes, self.scaler, clf, info)
                self._cache[name] = model
            return self._cache[name]

    def describe(self, preferred: str | None = None) -> list[dict]:
        default = self.default_name(preferred)
        out = []
        for name in self.available_names():
            info = dict(self.meta.get("models", {}).get(name, {}))
            out.append({
                "name": name,
                "kind": "cnn" if name == "cnn" else "baseline",
                "version": self.version,
                "default": name == default,
                "metrics": {k: v for k, v in info.items() if k != "file"},
            })
        return out
