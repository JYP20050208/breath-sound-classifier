# -*- coding: utf-8 -*-
import numpy as np
import soundfile as sf

from conftest import wav_bytes
from core.audio_io import load_audio
from core.features import SR, extract_features
from core.sliding import sliding_window_predict, window_starts


def test_extract_features_shape_and_finite():
    rng = np.random.default_rng(0)
    y = 0.3 * rng.standard_normal(SR * 2)
    feats = extract_features(y, SR)
    assert feats.shape == (82,)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()


def test_load_audio_from_wav_bytes(tmp_path):
    p = tmp_path / "a.wav"
    p.write_bytes(wav_bytes(duration=2.0))
    y, sr = load_audio(str(p))
    assert sr == SR
    assert y.ndim == 1
    assert abs(len(y) - 2 * SR) < 10


def test_load_audio_resamples_and_downmixes(tmp_path):
    p = tmp_path / "stereo.wav"
    sr = 44100
    y = np.zeros((sr, 2))
    sf.write(str(p), y, sr)
    out, out_sr = load_audio(str(p))
    assert out_sr == SR
    assert out.ndim == 1
    assert abs(len(out) - SR) < 50


def test_window_starts_short_audio():
    assert window_starts(100, 32000, 16000) == [0]


def test_window_starts_covers_tail():
    win, hop = 5 * SR, int(2.5 * SR)
    n = int(12.0 * SR)
    starts = window_starts(n, win, hop)
    assert starts == [0, int(2.5 * SR), int(5.0 * SR), int(7.0 * SR)]
    assert starts[-1] + win == n
    # 不整除时补一个贴尾窗口
    n2 = int(12.3 * SR)
    starts2 = window_starts(n2, win, hop)
    assert starts2[-1] + win == n2


class _SeqModel:
    def __init__(self, probs_list):
        self.probs_list = probs_list
        self.calls = 0

    def predict_proba(self, audio, sr):
        p = self.probs_list[min(self.calls, len(self.probs_list) - 1)]
        self.calls += 1
        return np.array(p)


def test_sliding_window_mean_aggregation():
    classes = ["a", "b"]
    model = _SeqModel([[0.9, 0.1], [0.3, 0.7], [0.2, 0.8]])
    audio = np.zeros(int(10.0 * SR), dtype=np.float32)
    out = sliding_window_predict(audio, model, classes, window_sec=5.0, hop_sec=2.5,
                                 sr=SR, threshold=0.6)
    assert [w["start_sec"] for w in out["windows"]] == [0.0, 2.5, 5.0]
    assert out["windows"][0]["prediction"] == "a"
    assert out["window_votes"] == {"a": 1, "b": 2}
    # 概率平均: a=(0.9+0.3+0.2)/3=0.4667, b=(0.1+0.7+0.8)/3=0.5333
    assert out["prediction"] == "b"
    assert out["probabilities"]["b"] == 0.5333 or abs(out["probabilities"]["b"] - 0.5333) < 1e-3
    assert out["confidence"] == round((0.1 + 0.7 + 0.8) / 3, 4)
    assert out["low_confidence"] is True
    assert out["segment"]["count"] == 3


def test_sliding_window_short_audio_uses_single_window():
    classes = ["a", "b"]
    model = _SeqModel([[0.1, 0.9]])
    audio = np.zeros(SR, dtype=np.float32)
    out = sliding_window_predict(audio, model, classes, window_sec=5.0, hop_sec=2.5,
                                 sr=SR, threshold=0.6)
    assert len(out["windows"]) == 1
    assert out["windows"][0]["start_sec"] == 0.0
    assert out["windows"][0]["end_sec"] == 1.0
    assert out["prediction"] == "b"
    assert out["low_confidence"] is False
