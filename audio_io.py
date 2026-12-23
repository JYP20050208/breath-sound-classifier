# -*- coding: utf-8 -*-
"""音频加载：多后端兼容（soundfile → audioread → ffmpeg 子进程转码）

解决 Streamlit Cloud 上 m4a/aac/微信语音等格式无法解码的问题。
"""
import os
import subprocess
import tempfile

import numpy as np
import librosa

def _ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"

def _load_with_ffmpeg(path, sr=16000):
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

def diagnostics():
    """环境自检：返回各音频解码后端的可用状态（用于云端排障）"""
    import platform
    import sys
    lines = [f"Python {sys.version.split()[0]} ｜ {platform.platform()}"]
    try:
        import librosa
        lines.append(f"librosa {librosa.__version__}: OK")
    except Exception as e:
        lines.append(f"librosa: FAIL - {e!r}")
    try:
        import imageio_ffmpeg
        p = imageio_ffmpeg.get_ffmpeg_exe()
        lines.append(f"imageio_ffmpeg: OK -> {p} (存在={os.path.exists(p)})")
    except Exception as e:
        lines.append(f"imageio_ffmpeg: FAIL - {e!r}")
    try:
        import audioread
        lines.append("audioread: OK")
    except Exception as e:
        lines.append(f"audioread: FAIL - {e!r}")
    try:
        import soundfile
        lines.append(f"soundfile {soundfile.__version__}: OK")
    except Exception as e:
        lines.append(f"soundfile: FAIL - {e!r}")
    return "\n".join(lines)


def load_audio(path, sr=16000):
    """加载音频并重采样到 sr（单声道）。支持 wav/mp3/flac/ogg/m4a/aac 等格式。"""
    # 1) soundfile/librosa（wav/flac/ogg 等）
    try:
        return librosa.load(path, sr=sr, mono=True)
    except Exception:
        pass
    # 2) ffmpeg 子进程转码（m4a/aac/微信语音等，兼容性最强）
    try:
        return _load_with_ffmpeg(path, sr)
    except Exception as e1:
        # 3) audioread 兜底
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
                f"\nsoundfile: {type(e1).__name__}\nffmpeg: {e1}\naudioread: {e2}")
