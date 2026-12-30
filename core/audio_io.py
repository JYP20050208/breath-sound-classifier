# -*- coding: utf-8 -*-
"""音频加载：多后端兼容（librosa/soundfile → ffmpeg 子进程转码 → audioread 兜底）

解决 Streamlit Cloud / Docker 上 m4a/aac/微信语音等格式无法解码的问题。
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import librosa
import numpy as np


def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _load_with_ffmpeg(path: str, sr: int = 16000):
    """用 ffmpeg 把任意格式转成 16kHz 单声道 wav 再交给 librosa"""
    ffmpeg = _ffmpeg_exe()
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        out_wav = tmp.name
    try:
        proc = subprocess.run(
            [ffmpeg, "-y", "-i", path, "-f", "wav", "-ar", str(sr),
             "-ac", "1", "-vn", out_wav],
            capture_output=True, text=True, timeout=120)
        if proc.returncode != 0 or not os.path.exists(out_wav) \
                or os.path.getsize(out_wav) < 100:
            raise ValueError("ffmpeg 转码失败: " + proc.stderr[-400:])
        y, _ = librosa.load(out_wav, sr=sr, mono=True)
        return y, sr
    finally:
        if os.path.exists(out_wav):
            os.unlink(out_wav)


def load_audio(path: str, sr: int = 16000):
    """加载音频并重采样到 sr（单声道）。支持 wav/mp3/flac/ogg/m4a/aac 等格式。"""
    try:
        return librosa.load(path, sr=sr, mono=True)
    except Exception:
        pass
    try:
        return _load_with_ffmpeg(path, sr)
    except Exception as e1:
        try:
            import audioread
            with audioread.audio_open(path) as f:
                native_sr = f.samplerate
                chunks = [np.frombuffer(buf, np.int16).astype(np.float32) / 32768.0
                          for buf in f]
            if not chunks:
                raise ValueError("音频内容为空")
            y = np.concatenate(chunks)
            if native_sr and native_sr != sr:
                y = librosa.resample(y, orig_sr=native_sr, target_sr=sr)
            return y, sr
        except Exception as e2:
            hint = ""
            if "WinError 2" in str(e1) or "No module named 'audioread'" in str(e2):
                hint = "\n[本地运行提示] 请先安装解码组件: pip install imageio-ffmpeg audioread"
            raise ValueError(
                "无法解析该音频（支持 wav/mp3/flac/ogg/m4a/aac）。"
                "微信语音请先'收藏→转存为文件'或换系统录音机重新录制。" + hint +
                f"\nffmpeg: {e1}\naudioread: {e2}")
