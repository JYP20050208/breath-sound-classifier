# -*- coding: utf-8 -*-
"""预训练特征迁移对比：ImageNet 预训练 ResNet18（冻结 backbone）→ log-mel 频谱 embedding → 逻辑回归。

用法:
  python -m deep.pretrained --data_dir data_real --out_dir model
说明:
  - 整段 5s 录音的 log-mel (64×T) 双线性缩放到 224×224，按数据集统计量标准化后复制为 3 通道输入
  - 冻结 backbone 只做一次前向提 512 维特征，分类头为 StandardScaler + LogisticRegression
  - 与基线/CNN 使用完全相同的 80/20 划分与 5 折 CV（random_state=42）
  - 说明：AudioSet 预训练的 AST/PANNs 权重所在镜像在本机网络下持续超时，故采用可稳定获取的
    ImageNet 预训练 ResNet18 做跨域迁移对比；换用 AST 只需替换特征提取部分，评估流程不变
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.audio_io import load_audio  # noqa: E402
from deep.cnn import SR, log_mel  # noqa: E402
from deep.dataset import list_samples, split_train_test  # noqa: E402


def log_mels(paths):
    mels, keep = [], []
    for p in paths:
        y, _ = load_audio(p, sr=SR)
        if len(y) < SR * 0.5:
            continue
        mels.append(log_mel(y, SR))
        keep.append(p)
    return mels, keep


def embed(mels, mean, std, batch_size=16):
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    xs = []
    for mel in mels:
        t = torch.from_numpy(((mel - mean) / std).astype(np.float32))[None, None]
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        xs.append(t.repeat(1, 3, 1, 1)[0])
    embs = []
    with torch.no_grad():
        for i in range(0, len(xs), batch_size):
            embs.append(model(torch.stack(xs[i:i + batch_size])).numpy())
    return np.concatenate(embs).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data_real")
    ap.add_argument("--out_dir", default="model")
    args = ap.parse_args()

    classes, paths, labels = list_samples(args.data_dir)
    mels, kept_paths = log_mels(paths)
    kept_set = set(kept_paths)
    y = np.asarray([int(l) for p, l in zip(paths, labels) if p in kept_set])
    train_idx, test_idx = split_train_test(y)
    train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)

    train_vals = np.concatenate([mels[i].ravel() for i in train_idx])
    mean, std = float(train_vals.mean()), float(train_vals.std())

    cache_path = os.path.join(PROJECT_ROOT, "var", "resnet18_embeddings.npy")
    if os.path.exists(cache_path) and np.load(cache_path).shape[0] == len(mels):
        X = np.load(cache_path)
        print(f"复用缓存 embedding: {cache_path} {X.shape}")
    else:
        t0 = time.time()
        X = embed(mels, mean, std)
        print(f"ResNet18(ImageNet) 冻结特征提取完成: {X.shape}，耗时 {time.time() - t0:.1f}s，"
              f"backbone 参数量 {sum(p.numel() for p in __import__('torchvision').models.resnet18().parameters()):,}")
        np.save(cache_path, X)

    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced"))
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X[train_idx], y[train_idx], cv=cv, scoring="f1_macro")
    clf.fit(X[train_idx], y[train_idx])
    preds = clf.predict(X[test_idx])
    acc = accuracy_score(y[test_idx], preds)
    f1 = f1_score(y[test_idx], preds, average="macro")
    report = classification_report(y[test_idx], preds, target_names=classes, zero_division=0)
    cm = confusion_matrix(y[test_idx], preds)

    print(f"5折 CV macro-F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"测试集 accuracy={acc:.4f} macro-F1={f1:.4f}")
    print(report)

    meta_path = os.path.join(args.out_dir, "meta.json")
    meta = json.loads(open(meta_path, encoding="utf-8").read()) if os.path.exists(meta_path) else {"models": {}}
    meta.setdefault("experiments", {})["resnet18_frozen"] = {
        "display_name": "ResNet18 (ImageNet 预训练, 冻结特征 + 逻辑回归)",
        "backbone": "torchvision resnet18 IMAGENET1K_V1",
        "input": "log-mel 64xT -> bilinear 224x224 -> 3 channels",
        "embedding_dim": int(X.shape[1]),
        "backbone_params": 11_689_512,
        "head": "StandardScaler + LogisticRegression(C=1.0, class_weight=balanced)",
        "cv_macro_f1": round(float(cv_scores.mean()), 4),
        "cv_macro_f1_std": round(float(cv_scores.std()), 4),
        "test_macro_f1": round(float(f1), 4),
        "test_accuracy": round(float(acc), 4),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "note": "backbone 冻结不训练；仅用于实验对比，不参与在线服务",
    }
    meta["trained_at"] = datetime.now(timezone.utc).isoformat()
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "pretrained_results.txt"), "w", encoding="utf-8") as f:
        f.write("模型: torchvision resnet18 (IMAGENET1K_V1)，冻结 backbone\n")
        f.write(f"特征: log-mel 64xT 缩放 224x224 -> 3 通道 -> 平均池化前 512 维 embedding\n")
        f.write(f"分类头: StandardScaler + LogisticRegression(C=1.0, class_weight=balanced)\n")
        f.write(f"5折 CV macro-F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}\n")
        f.write(f"各折: {[round(float(s), 4) for s in cv_scores]}\n")
        f.write(f"测试集 accuracy={acc:.4f} macro-F1={f1:.4f}\n{report}\n混淆矩阵:\n{cm}\n")
    print(f"[完成] 已更新 {meta_path} 并写入 model/pretrained_results.txt")


if __name__ == "__main__":
    main()
