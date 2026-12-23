# -*- coding: utf-8 -*-
"""命令行单文件推理: python predict.py <音频路径>"""
import os
import sys

import joblib
import librosa
import numpy as np

from train import extract_features

def main():
    if len(sys.argv) < 2:
        sys.exit("用法: python predict.py <音频路径>")
    path = sys.argv[1]
    audio, sr = librosa.load(path, sr=16000, mono=True)
    p = joblib.load(os.path.join("model", "pipeline.joblib"))
    svm = joblib.load(os.path.join("model", "model_svm.joblib"))
    x = p["scaler"].transform(extract_features(audio, sr)[None, :])
    probs = svm.predict_proba(x)[0]
    for c, pr in sorted(zip(p["classes"], probs), key=lambda t: -t[1]):
        print(f"{c:<16} {pr:.1%}")
    print("预测结果:", p["classes"][int(probs.argmax())])

if __name__ == "__main__":
    main()
