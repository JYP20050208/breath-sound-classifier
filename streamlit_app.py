# -*- coding: utf-8 -*-
"""Streamlit 快速演示页（保留为本地快测 / Streamlit Cloud 部署入口）

启动: streamlit run streamlit_app.py
说明: 正式的 React 前端在 frontend/ 目录；本页默认本地加载模型推理（方便 Streamlit Cloud），
     也可切到"调用 Flask API"演示前后端分离。
"""
import os
import tempfile

import streamlit as st

from core.audio_io import load_audio
from core.config import load_settings
from core.models import ModelRegistry
from core.sliding import sliding_window_predict


@st.cache_resource
def load_registry():
    return ModelRegistry(load_settings().model_dir)


def advice(cls: str, confidence: float = None) -> str:
    """规则版健康建议；配置 LLM_API_KEY（Streamlit secrets 或环境变量）后自动接入大模型"""
    tpl = {
        "cough": "检测到咳嗽声偏多：建议保持室内湿度、睡前少量温水；若持续超过 1 周请就医。",
        "snore": "检测到打鼾：建议侧卧睡眠；长期打鼾伴呼吸暂停需尽早就诊评估。",
        "breath_normal": "呼吸平稳，未发现明显异常。",
    }
    note = tpl.get(cls, "请咨询专业医生。")
    key = os.environ.get("LLM_API_KEY")
    try:
        key = st.secrets.get("LLM_API_KEY") or key
    except Exception:
        pass
    if key:
        try:
            import requests
            conf = f"，模型置信度 {confidence:.0%}" if confidence is not None else ""
            r = requests.post(
                "https://api.deepseek.com/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": "deepseek-chat",
                    "messages": [
                        {"role": "system",
                         "content": "你是儿童健康助手。基于睡眠声音监测结果，给出 3 条温和的中医调护建议，100 字以内，结尾附一句就医提醒。不要做诊断。"},
                        {"role": "user",
                         "content": f"监测分类结果: {cls}{conf}"},
                    ],
                    "max_tokens": 200,
                },
                timeout=15,
            )
            r.raise_for_status()
            note += "\n\nAI 建议:\n" + r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            note += f"\n\n（大模型调用失败: {type(e).__name__}，已回退规则建议）"
    return note


st.set_page_config(page_title="儿童睡眠呼吸音监测", page_icon="🩺")
st.title("🩺 儿童睡眠呼吸音监测 demo")
st.caption("咳嗽 / 打鼾 / 正常呼吸 三分类（滑窗 MFCC 特征 + 随机森林/SVM）｜ 基于大创项目方案独立实现")

with st.sidebar:
    st.header("推理方式")
    mode = st.radio(
        "模型服务",
        ["本地模型（默认）", "调用 Flask API"],
        help="本地：前端直接加载模型文件推理；API：前端请求 Flask 服务，演示前后端分离架构")
    api_url = st.text_input("Flask 地址", "http://127.0.0.1:5000")
    st.caption("提示：选 Flask API 前，先在终端运行 python app.py")

up = st.file_uploader("上传一段睡眠/呼吸录音", type=["wav", "mp3", "flac", "ogg", "m4a", "aac"])
if up is not None:
    st.audio(up)
    if mode == "调用 Flask API":
        try:
            import requests
            r = requests.post(
                api_url.rstrip("/") + "/predict",
                files={"file": (up.name, up.getbuffer(), up.type)},
                timeout=60)
            data = r.json()
            if "error" in data:
                st.error("接口返回错误: " + data["error"]["message"])
                st.stop()
            result = data
        except Exception as e:
            st.error(f"无法连接 Flask 服务（{e}）。请先运行 python app.py，或切回本地模型。")
            st.stop()
    else:
        ext = os.path.splitext(up.name)[1].lower() or ".wav"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(up.getbuffer())
            tmp_path = tmp.name
        try:
            audio, sr = load_audio(tmp_path)
        except ValueError as e:
            st.error(str(e))
            st.stop()
        finally:
            os.unlink(tmp_path)
        settings = load_settings()
        registry = load_registry()
        model = registry.get(settings.default_model)
        result = sliding_window_predict(
            audio, model, registry.classes,
            window_sec=settings.window_sec, hop_sec=settings.hop_sec, sr=sr,
            threshold=settings.confidence_threshold)

    classes = load_registry().classes
    probs = [result["probabilities"].get(c, 0.0) for c in classes]
    order = sorted(range(len(classes)), key=lambda i: -probs[i])

    st.subheader("分类结果")
    for i in order:
        st.progress(float(probs[i]), text=f"{classes[i]}  {probs[i]:.1%}")
    if result.get("low_confidence"):
        st.warning(result.get("message") or "置信度偏低，建议人工复核")
    windows = result.get("windows") or []
    if len(windows) > 1:
        with st.expander(f"逐窗结果（共 {len(windows)} 窗）"):
            for w in windows:
                st.write(f"{w['start_sec']:.1f}s–{w['end_sec']:.1f}s：{w['prediction']}（{w['confidence']:.0%}）")
    st.info(advice(result["prediction"], float(result["confidence"])))
