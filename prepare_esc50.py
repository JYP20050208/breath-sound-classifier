# -*- coding: utf-8 -*-
"""把 ESC-50 数据集整理成 train.py 需要的"类别子文件夹"结构

用法:
  1. 下载 ESC-50: https://github.com/karolpiczak/ESC-50（master.zip 约 600MB）
  2. 解压，目录里应有 audio/*.wav 和 meta/esc50.csv
  3. 运行: python prepare_esc50.py <ESC-50目录> --out data
     （默认抽取 cough / snoring / breathing 三类；可加 --all 用全部 50 类）
"""
import argparse
import os
import shutil
import csv

CLASS_MAP = {
    "coughing": "cough",
    "snoring": "snore",
    "breathing": "breath_normal",
}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("esc50_dir", help="ESC-50 解压目录（含 audio/ 和 meta/）")
    ap.add_argument("--out", default="data")
    ap.add_argument("--all", action="store_true", help="使用全部 50 类")
    args = ap.parse_args()

    meta = os.path.join(args.esc50_dir, "meta", "esc50.csv")
    if not os.path.exists(meta):
        raise SystemExit(f"找不到 {meta}，请检查目录")

    copied = 0
    with open(meta, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            category = row["category"]
            if not args.all and category not in CLASS_MAP:
                continue
            cls = CLASS_MAP.get(category, category)
            d = os.path.join(args.out, cls)
            os.makedirs(d, exist_ok=True)
            src = os.path.join(args.esc50_dir, "audio", row["filename"])
            if os.path.exists(src):
                shutil.copy(src, os.path.join(d, row["filename"]))
                copied += 1
    print(f"已整理 {copied} 个音频到 {args.out}/")
    print("接下来运行: python train.py --data_dir", args.out)

if __name__ == "__main__":
    main()
