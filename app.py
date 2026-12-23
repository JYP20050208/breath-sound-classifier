# -*- coding: utf-8 -*-
"""Flask 推理服务（全栈 demo 的后端）

启动: python app.py
接口:
  GET  /health   健康检查
  POST /predict  上传音频（表单字段 file），返回分类结果 JSON
"""
import os
import tempfile

import joblib
import numpy as np
from flask import Flask, jsonify, request

from train import extract_features
from audio_io import load_audio

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
app = Flask(__name__)
_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        p = joblib.load(os.path.join(MODEL_DIR, "pipeline.joblib"))
        p["svm"] = joblib.load(os.path.join(MODEL_DIR, "model_svm.joblib"))
        _pipeline = p
    return _pipeline

@app.get("/health")
def health():
    return {"status": "ok", "classes": get_pipeline()["classes"]}

@app.post("/predict")
def predict():
    f = request.files.get("file")
    if f is None:
        return jsonify({"error": "缺少 file 字段"}), 400
    ext = os.path.splitext(f.filename or "")[1].lower() or ".wav"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        f.save(tmp.name)
        tmp_path = tmp.name
    try:
        audio, sr = load_audio(tmp_path)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    finally:
        os.unlink(tmp_path)
    if len(audio) < 16000 * 0.5:
        return jsonify({"error": "音频太短，请上传 0.5 秒以上录音"}), 400

    p = get_pipeline()
    x = p["scaler"].transform(extract_features(audio, sr)[None, :])
    probs = p["svm"].predict_proba(x)[0]
    idx = int(np.argmax(probs))
    return jsonify({
        "prediction": p["classes"][idx],
        "confidence": round(float(probs[idx]), 4),
        "probabilities": {c: round(float(pr), 4)
                          for c, pr in zip(p["classes"], probs)},
    })

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
