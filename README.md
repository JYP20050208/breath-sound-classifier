# 呼吸音分类全栈 Demo（儿童睡眠呼吸音监测）

> 基于省级大创项目《儿童鼻炎睡眠监测管家》技术方案的独立实现：对睡眠呼吸音进行 **咳嗽 / 打鼾 / 正常呼吸** 三分类，配套 Flask 推理接口、Streamlit 前端与可选的大模型健康建议模块。

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

## 功能特性

<img src="docs/demo.png" alt="demo" width="600">

- 🎙️ **音频分类**：librosa 提取 MFCC 统计特征（82 维），SVM 与随机森林对比实验，ESC-50 真实数据测试集 macro-F1 **0.92**
- 🌐 **推理接口**：Flask 提供 `POST /predict`，上传音频返回类别与置信度
- 🖥️ **Web 前端**：Streamlit 上传页面，实时显示分类概率与健康建议
- 🤖 **大模型集成**：设置 `LLM_API_KEY` 后自动调用大模型 API 生成个性化调护建议（未设置时回退规则模板）

## 系统架构

<img src="docs/architecture.png" alt="architecture" width="800">

## 结果

| 模型 | 5 折交叉验证 macro-F1 | 测试集 accuracy | 测试集 macro-F1 |
|---|---|---|---|
| RandomForest | 0.83 | 0.92 | **0.92** |
| SVM（RBF，经概率校准） | 0.83 | 0.88 | 0.88 |

<img src="docs/confusion_matrix.png" alt="confusion matrix" width="480">

> 完整评估记录见 `model/results.txt`（复现训练后自动生成）。

## 目录结构

```
├── train.py            # 特征提取 + 训练 + 评估（含合成数据模式）
├── app.py              # Flask 推理服务
├── streamlit_app.py    # Streamlit 前端
├── predict.py          # 命令行单文件推理
├── prepare_esc50.py    # ESC-50 数据集整理脚本
├── make_docs_images.py # 生成 docs/ 下的图表
├── model/              # 训练产物（模型 + results.txt，已随仓库提供）
├── docs/               # 架构图与混淆矩阵
└── requirements.txt
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 训练

**方式 A：合成演示数据（无需下载数据集，验证流程用）**

```bash
python train.py --synth
```

> ⚠️ 合成数据过于理想，F1 会接近 1.0，仅用于验证代码流程，**不代表真实效果**。

**方式 B：ESC-50 真实数据（仓库中的模型由此训练）**

```bash
# 下载 ESC-50（https://github.com/karolpiczak/ESC-50）并解压后：
python prepare_esc50.py <ESC-50目录> --out data_real
python train.py --data_dir data_real
```

### 3. 推理

```bash
python predict.py data_real/cough/1-19111-A-24.wav
```

### 4. 启动服务

```bash
# Flask 接口（http://127.0.0.1:5000）
python app.py
curl.exe -F "file=@data_real/cough/1-19111-A-24.wav" http://127.0.0.1:5000/predict

# Web 界面
streamlit run streamlit_app.py
```

## API 文档

| 接口 | 方法 | 说明 |
|---|---|---|
| `/health` | GET | 健康检查，返回可用类别 |
| `/predict` | POST | 表单字段 `file` 上传音频，返回 JSON |

响应示例：

```json
{"confidence": 0.948, "prediction": "cough",
 "probabilities": {"breath_normal": 0.046, "cough": 0.948, "snore": 0.006}}
```

## 部署

- **Streamlit Community Cloud**（免费）：推送本仓库后，在 share.streamlit.io 选择仓库与 `streamlit_app.py` 即可获得在线链接；`LLM_API_KEY` 通过 App secrets 配置。
- **Docker**：

```bash
docker build -t breath-sound-demo .
docker run -p 5000:5000 breath-sound-demo
```

## 数据集与许可

- 训练数据：ESC-50（`coughing` / `snoring` / `breathing` 三类），其原始授权为 CC BY-NC 3.0，仅用于学术与研究，**未随仓库分发**。
- 本项目代码采用 MIT 许可。

## 技术栈

Python · librosa · scikit-learn · Flask · Streamlit · joblib · Docker
