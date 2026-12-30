# -*- coding: utf-8 -*-
"""基线模型训练：MFCC 特征 + SVM / 随机森林 对比实验

用法（二选一）：
  1) 合成演示数据（无需下载任何数据集，3 分钟跑通全流程）:
       python train.py --synth
  2) 真实数据（目录结构: data/<类别名>/*.wav）:
       python train.py --data_dir data_real
      （用 prepare_esc50.py 从 ESC-50 生成 data_real 目录）

输出（model/ 目录）：
  model_svm.joblib / model_randomforest.joblib   训练好的模型
  pipeline.joblib                                scaler + 类别名
  meta.json                                      版本、指标、文件映射（模型注册表读取）
  results.txt                                    评估结果（简历里 F1 就从这里抄）
"""
import argparse
import json
import os
import sys
import wave
from datetime import datetime, timezone

import joblib
import numpy as np

try:
    import librosa
except ImportError:
    sys.exit("缺少 librosa，请先运行: pip install librosa")

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from core.features import SR, extract_features

MODEL_VERSION = "1.1.0"
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------- 合成演示数据

def _write_wav(path, y, sr):
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def make_synth_dataset(out_dir, n_per_class=30, dur=2.0):
    """生成三类合成音频：cough（咳嗽）/ snore（打鼾）/ breath_normal（正常呼吸）"""
    for cls in ("cough", "snore", "breath_normal"):
        d = os.path.join(out_dir, cls)
        os.makedirs(d, exist_ok=True)
    t = np.arange(int(SR * dur)) / SR
    for cls in ("cough", "snore", "breath_normal"):
        for i in range(n_per_class):
            if cls == "cough":   # 短促爆发 + 快速衰减，模拟咳嗽
                y = (np.sin(2 * np.pi * 300 * t) * np.exp(-30 * t)
                     + 0.3 * np.sin(2 * np.pi * 900 * t) * np.exp(-60 * t))
                y *= (RNG.random(len(t)) > 0.2)
                y += 0.05 * RNG.standard_normal(len(t))
            elif cls == "snore":  # 低频 + 缓慢幅度调制，模拟鼾声
                y = np.sin(2 * np.pi * 120 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.8 * t))
                y += 0.05 * RNG.standard_normal(len(t))
            else:                 # 平滑正弦 + 噪声，模拟平稳呼吸
                y = 0.5 * np.sin(2 * np.pi * 180 * t) + 0.15 * RNG.standard_normal(len(t))
                y = np.convolve(y, np.ones(160) / 160, mode="same")
            y = y / np.max(np.abs(y)) * 0.9
            _write_wav(os.path.join(out_dir, cls, f"{i:03d}.wav"), y, SR)
    print(f"[合成数据] 已生成 {n_per_class * 3} 个 wav 到 {out_dir}")


# ---------------------------------------------------------------- 数据加载

def load_dataset(data_dir):
    X, y, names = [], [], []
    classes = sorted(c for c in os.listdir(data_dir)
                     if os.path.isdir(os.path.join(data_dir, c)))
    for label, cls in enumerate(classes):
        folder = os.path.join(data_dir, cls)
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
                continue
            path = os.path.join(folder, fn)
            audio, sr = librosa.load(path, sr=SR, mono=True)
            if len(audio) < SR * 0.5:      # 丢弃过短片段
                continue
            X.append(extract_features(audio, sr))
            y.append(label)
            names.append(f"{cls}/{fn}")
    return np.array(X), np.array(y), classes, names


# ---------------------------------------------------------------- 训练与评估

def _build_models():
    # sklearn 1.9+ 弃用 SVC(probability=True)，改用 CalibratedClassifierCV 提供概率输出
    return {
        "svm": ("SVM", "model_svm.joblib", CalibratedClassifierCV(
            SVC(kernel="rbf", C=1.0, gamma="scale",
                class_weight="balanced", random_state=42),
            ensemble=False, cv=3)),
        "rf": ("RandomForest", "model_randomforest.joblib", RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data", help="真实数据目录（类别子文件夹）")
    ap.add_argument("--synth", action="store_true", help="生成合成演示数据并训练")
    ap.add_argument("--out_dir", default="model", help="模型输出目录")
    args = ap.parse_args()

    if args.synth:
        make_synth_dataset(args.data_dir)

    X, y, classes, names = load_dataset(args.data_dir)
    if len(classes) < 2:
        sys.exit("至少需要 2 个类别的数据")
    print(f"共 {len(y)} 个样本, {len(classes)} 个类别: {classes}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X_train)
    Xt, Xv = scaler.transform(X_train), scaler.transform(X_test)

    os.makedirs(args.out_dir, exist_ok=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    lines = [f"样本数: {len(y)}  类别: {classes}\n"]
    meta_models = {}
    for key, (display, fname, model) in _build_models().items():
        model.fit(Xt, y_train)
        cv_f1 = cross_val_score(model, Xt, y_train, cv=cv, scoring="f1_macro").mean()
        pred = model.predict(Xv)
        f1 = f1_score(y_test, pred, average="macro")
        acc = accuracy_score(y_test, pred)
        joblib.dump(model, os.path.join(args.out_dir, fname))
        meta_models[key] = {
            "display_name": display,
            "file": fname,
            "cv_macro_f1": round(float(cv_f1), 4),
            "test_macro_f1": round(float(f1), 4),
            "test_accuracy": round(float(acc), 4),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
        }
        block = (f"\n===== {display} =====\n"
                 f"5折交叉验证 macro-F1: {cv_f1:.4f}\n"
                 f"测试集  accuracy: {acc:.4f}  macro-F1: {f1:.4f}\n"
                 f"{classification_report(y_test, pred, target_names=classes, zero_division=0)}\n"
                 f"混淆矩阵:\n{confusion_matrix(y_test, pred)}\n")
        print(block)
        lines.append(block)

    joblib.dump({"scaler": scaler, "classes": classes},
                os.path.join(args.out_dir, "pipeline.joblib"))

    best = max(meta_models, key=lambda k: (meta_models[k]["test_macro_f1"], meta_models[k]["cv_macro_f1"]))
    meta_path = os.path.join(args.out_dir, "meta.json")
    meta = {}
    if os.path.exists(meta_path):
        meta = json.loads(open(meta_path, encoding="utf-8").read())
    meta.setdefault("models", {}).update(meta_models)
    meta.update({
        "version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "classes": classes,
        "default": best,
        "dataset": {"data_dir": args.data_dir, "n_samples": int(len(y))},
    })
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(os.path.join(args.out_dir, "results.txt"), "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"[完成] 模型、meta.json 与结果已保存到 {args.out_dir}/ ，默认模型: {best}")


if __name__ == "__main__":
    main()
