# -*- coding: utf-8 -*-
"""训练 log-mel 小 CNN，并与基线（MFCC + SVM/随机森林）在同一划分上对比。

用法:
  python -m deep.train_cnn --data_dir data_real --out_dir model --epochs 25
评估口径与 train.py 对齐：
  - 同样的 80/20 分层划分（random_state=42）与同样的 5 折 CV（只在训练集内）
  - 推理走生产同款滑窗（2s 窗 / 1s 步长，均值聚合），指标是片段级 macro-F1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from core.audio_io import load_audio  # noqa: E402
from core.sliding import sliding_window_predict  # noqa: E402
from deep.cnn import (CROP_FRAMES, CROP_SAMPLES, HOP_LENGTH, N_FFT, N_MELS, SR,  # noqa: E402
                      SmallCNN, log_mel, prepare_input)
from deep.dataset import list_samples, split_train_test  # noqa: E402

WINDOW_SEC = 2.0
HOP_SEC = 1.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_clips(data_dir: str):
    classes, paths, labels = list_samples(data_dir)
    audios, mels, ys = [], [], []
    for p, lab in zip(paths, labels):
        y, sr = load_audio(p)
        if len(y) < SR * 0.5:
            continue
        audios.append(y.astype(np.float32))
        mels.append(log_mel(y, sr))
        ys.append(int(lab))
    return classes, audios, mels, np.asarray(ys)


def sample_crop(mel: np.ndarray, rng: np.random.Generator, augment: bool = True) -> np.ndarray:
    T = mel.shape[1]
    if T >= CROP_FRAMES:
        start = int(rng.integers(0, T - CROP_FRAMES + 1))
        crop = mel[:, start:start + CROP_FRAMES].copy()
    else:
        crop = np.pad(mel, ((0, 0), (0, CROP_FRAMES - T)), mode="edge")
    if augment:
        crop += rng.uniform(-3.0, 3.0)                                   # 增益扰动
        crop += rng.normal(0.0, rng.uniform(0.0, 0.8), crop.shape).astype(np.float32)  # 噪声注入
        f = int(rng.integers(1, 9))                                       # SpecAugment: 频带掩码
        f0 = int(rng.integers(0, N_MELS - f + 1))
        crop[f0:f0 + f, :] = -80.0
        t = int(rng.integers(1, 21))                                      # SpecAugment: 时间掩码
        t0 = int(rng.integers(0, CROP_FRAMES - t + 1))
        crop[:, t0:t0 + t] = -80.0
    return crop


def train_model(mels, labels, train_idx, n_classes, epochs, mean, std, seed,
                batch_size=32, crops_per_clip=4, lr=1e-3, mixup=True):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = SmallCNN(n_classes=n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * max(1, (len(train_idx) * crops_per_clip + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1))
    model.train()
    for _epoch in range(epochs):
        order = np.repeat(train_idx, crops_per_clip)
        rng.shuffle(order)
        for bi in range(0, len(order), batch_size):
            batch = order[bi:bi + batch_size]
            xs = np.stack([sample_crop(mels[i], rng) for i in batch])
            ys = np.asarray([labels[i] for i in batch], dtype=np.int64)
            x = torch.from_numpy(((xs - mean) / std).astype(np.float32))[:, None]
            yt = torch.from_numpy(ys)
            if mixup and len(batch) > 1 and rng.random() < 0.5:
                lam = float(rng.beta(0.4, 0.4))
                perm = torch.randperm(x.size(0))
                logits = model(lam * x + (1 - lam) * x[perm])
                loss = lam * F.cross_entropy(logits, yt) + (1 - lam) * F.cross_entropy(logits, yt[perm])
            else:
                loss = F.cross_entropy(model(x), yt)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model


class _Adapter:
    """把 torch 模型包装成 core.sliding 需要的 predict_proba(audio, sr) 接口。"""

    def __init__(self, net, mean, std):
        self.net, self.mean, self.std = net, mean, std

    def predict_proba(self, audio, sr=SR):
        with torch.no_grad():
            return torch.softmax(self.net(prepare_input(audio, sr, self.mean, self.std)), dim=1)[0].numpy()


def predict_clips(net, audios, idxs, classes, mean, std, collect_windows=False):
    adapter = _Adapter(net, mean, std)
    preds, windows = [], []
    for i in idxs:
        out = sliding_window_predict(audios[i], adapter, classes, window_sec=WINDOW_SEC,
                                     hop_sec=HOP_SEC, sr=SR)
        preds.append(classes.index(out["prediction"]))
        if collect_windows:
            for w in out["windows"]:
                windows.append((w["prediction"], w["confidence"]))
    return np.asarray(preds), windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data_real")
    ap.add_argument("--out_dir", default="model")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--crops", type=int, default=4, help="每个训练片段每轮随机裁剪次数")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip_cv", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    classes, audios, mels, y = load_clips(args.data_dir)
    train_idx, test_idx = split_train_test(y)
    train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)
    print(f"样本 {len(y)} | 训练 {len(train_idx)} | 测试 {len(test_idx)} | 类别 {classes}")

    train_mels = np.concatenate([mels[i].ravel() for i in train_idx])
    mean, std = float(train_mels.mean()), float(train_mels.std())
    print(f"log-mel 归一化: mean={mean:.3f} std={std:.3f} | 输入裁剪 {CROP_SAMPLES / SR:.1f}s = {CROP_FRAMES} 帧")

    # ---- 5 折交叉验证（只在训练集内，按片段分层，与基线同 random_state）
    cv_mean = cv_std = None
    fold_lines = []
    if not args.skip_cv:
        cv = StratifiedKFold(args.folds, shuffle=True, random_state=42)
        fold_scores = []
        for k, (tr_sub, va_sub) in enumerate(cv.split(train_idx, y[train_idx])):
            t0 = time.time()
            net = train_model(mels, y, train_idx[tr_sub], len(classes), args.epochs,
                              mean, std, seed=args.seed + k, crops_per_clip=args.crops)
            preds, _ = predict_clips(net, audios, train_idx[va_sub], classes, mean, std)
            f1 = f1_score(y[train_idx[va_sub]], preds, average="macro")
            fold_scores.append(f1)
            line = f"fold {k + 1}: macro-F1={f1:.4f} ({time.time() - t0:.1f}s)"
            print(line)
            fold_lines.append(line)
        cv_mean, cv_std = float(np.mean(fold_scores)), float(np.std(fold_scores))
        print(f"5折 CV macro-F1: {cv_mean:.4f} ± {cv_std:.4f}")

    # ---- 最终模型：全训练集训练，留出测试集评估
    t0 = time.time()
    net = train_model(mels, y, train_idx, len(classes), args.epochs,
                      mean, std, seed=args.seed, crops_per_clip=args.crops)
    train_sec = time.time() - t0
    t_inf = time.time()
    test_preds, _ = predict_clips(net, audios, test_idx, classes, mean, std)
    inf_ms_per_clip = (time.time() - t_inf) * 1000 / max(len(test_idx), 1)
    acc = accuracy_score(y[test_idx], test_preds)
    f1 = f1_score(y[test_idx], test_preds, average="macro")
    report = classification_report(y[test_idx], test_preds, target_names=classes, zero_division=0)
    cm = confusion_matrix(y[test_idx], test_preds)
    n_params = net.count_params()
    print(f"测试集 accuracy={acc:.4f} macro-F1={f1:.4f} | 参数 {n_params:,} | 训练 {train_sec:.1f}s | 推理 {inf_ms_per_clip:.0f}ms/片段")
    print(report)

    # ---- 保存 checkpoint 与 meta.json
    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "cnn.pt")
    torch.save({
        "state_dict": net.state_dict(),
        "classes": classes,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "sample_rate": SR,
        "crop_samples": CROP_SAMPLES,
        "crop_frames": CROP_FRAMES,
        "mean": mean,
        "std": std,
        "epochs": args.epochs,
        "seed": args.seed,
    }, ckpt_path)

    meta_path = os.path.join(args.out_dir, "meta.json")
    meta = json.loads(open(meta_path, encoding="utf-8").read()) if os.path.exists(meta_path) else {"models": {}}
    meta.setdefault("models", {})["cnn"] = {
        "display_name": "SmallCNN (log-mel)",
        "file": "cnn.pt",
        "cv_macro_f1": None if cv_mean is None else round(cv_mean, 4),
        "cv_macro_f1_std": None if cv_std is None else round(cv_std, 4),
        "test_macro_f1": round(float(f1), 4),
        "test_accuracy": round(float(acc), 4),
        "params": int(n_params),
        "window_sec": WINDOW_SEC,
        "hop_sec": HOP_SEC,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "augment": "random crop + gain + noise + SpecAugment + mixup",
        "infer_ms_per_clip": round(float(inf_ms_per_clip), 1),
    }
    meta["version"] = "1.2.0"
    meta["trained_at"] = datetime.now(timezone.utc).isoformat()
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "cnn_results.txt"), "w", encoding="utf-8") as f:
        f.write(f"样本 {len(y)} | 训练 {len(train_idx)} | 测试 {len(test_idx)} | 类别 {classes}\n")
        f.write(f"模型 SmallCNN 参数量 {n_params:,} | 输入 log-mel {N_MELS}x{CROP_FRAMES} ({CROP_SAMPLES / SR:.1f}s)\n")
        f.write(f"增强: 随机裁剪 + 增益扰动 ±3dB + 噪声注入 + SpecAugment + Mixup(0.4)\n")
        f.write("5折交叉验证(训练集内, 片段级 macro-F1):\n" + "\n".join(fold_lines) + "\n")
        if cv_mean is not None:
            f.write(f"CV macro-F1: {cv_mean:.4f} ± {cv_std:.4f}\n")
        f.write(f"\n测试集 accuracy={acc:.4f} macro-F1={f1:.4f}\n{report}\n混淆矩阵:\n{cm}\n")
        f.write(f"\n训练耗时 {train_sec:.1f}s, 推理 {inf_ms_per_clip:.0f}ms/片段\n")
        f.write(f"总耗时 {time.time() - t_start:.1f}s\n")
    print(f"[完成] 已保存 {ckpt_path} 并更新 {meta_path}")


if __name__ == "__main__":
    main()
