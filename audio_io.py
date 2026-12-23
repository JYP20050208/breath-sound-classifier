# -*- coding: utf-8 -*-
"""音频加载：多后端兼容（soundfile → audioread/ffmpeg）

解决 Streamlit Cloud 上 m4a/aac 等格式无法解码的问题。
"""
import os

import numpy as np
import librosa

def _ensure_ffmpeg():
    """imageio-ffmpeg 自带静态 ffmpeg，设置 FFMPEG_PATH 供 audioread 使用"""
    try:
        import imageio_ffmpeg
        os.environ.setdefault("FFMPEG_PATH", imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass

def load_audio(path, sr=16000):
    """加载音频并重采样到 sr（单声道）。支持 wav/mp3/flac/ogg/m4a/aac 等常见格式。"""
    _ensure_ffmpeg()
    # 首选 soundfile/librosa（wav/flac/ogg/mp3）
    try:
        return librosa.load(path, sr=sr, mono=True)
    except Exception:
        pass
    # 回退 audioread + ffmpeg（m4a/aac 等）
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
    except Exception as e:
        raise ValueError(
            f"无法解析该音频（支持 wav/mp3/flac/ogg/m4a/aac）。"
            f"若仍失败，请用微信/QQ 重新导出音频后再试。原始错误: {e}")
