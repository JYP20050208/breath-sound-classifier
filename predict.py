# -*- coding: utf-8 -*-
"""命令行单文件推理: python predict.py <音频路径> [--model rf|svm|cnn]"""
import argparse
import sys

from core.audio_io import load_audio
from core.config import load_settings
from core.models import ModelRegistry
from core.sliding import sliding_window_predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="音频文件路径")
    ap.add_argument("--model", default=None, help="模型名：rf / svm / cnn（默认读取 meta.json）")
    ap.add_argument("--window_sec", type=float, default=None)
    ap.add_argument("--hop_sec", type=float, default=None)
    args = ap.parse_args()

    settings = load_settings()
    registry = ModelRegistry(settings.model_dir)
    model = registry.get(args.model or settings.default_model)
    audio, sr = load_audio(args.path)
    out = sliding_window_predict(
        audio, model, registry.classes,
        window_sec=settings.window_sec if args.window_sec is None else args.window_sec,
        hop_sec=settings.hop_sec if args.hop_sec is None else args.hop_sec,
        sr=sr, threshold=settings.confidence_threshold,
    )
    for c, pr in sorted(out["probabilities"].items(), key=lambda t: -t[1]):
        print(f"{c:<16} {pr:.1%}")
    print(f"预测结果: {out['prediction']}（{model.name}，{len(out['windows'])} 个窗口，窗口投票 {out['window_votes']}）")
    if out["low_confidence"]:
        sys.exit(f"置信度 {out['confidence']:.0%} 低于阈值 {settings.confidence_threshold:.0%}，建议人工复核")


if __name__ == "__main__":
    main()
