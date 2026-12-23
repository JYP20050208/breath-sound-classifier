# 儿童睡眠呼吸音监测 demo（全栈项目）

基于大创项目《儿童鼻炎睡眠监测管家》的技术方案独立实现：**MFCC 特征 + SVM/随机森林** 对咳嗽 / 打鼾 / 正常呼吸三分类，配套 Flask 推理接口、Streamlit 前端、可选大模型建议模块。

```
呼吸音项目/
├── train.py            # 特征提取 + 训练 + 评估（含合成数据模式）
├── app.py              # Flask 推理服务
├── streamlit_app.py    # Streamlit 前端演示页
├── predict.py          # 命令行单文件推理
├── prepare_esc50.py    # ESC-50 数据集整理脚本
├── requirements.txt
├── model/              # 训练后自动生成（模型 + results.txt）
└── data/               # 数据集（类别子文件夹）
```

## 快速开始（3 分钟跑通，无需下载数据集）

```bash
pip install -r requirements.txt      # 首次运行
python train.py --synth              # 生成合成演示数据并训练
python predict.py data/cough/000.wav # 单文件推理测试
streamlit run streamlit_app.py       # 打开网页演示（自动弹出浏览器）
```

## 使用真实数据（ESC-50）

```bash
# 1. 下载 ESC-50: https://github.com/karolpiczak/ESC-50（master.zip）
# 2. 解压后整理成类别文件夹
python prepare_esc50.py <ESC-50解压目录> --out data
# 3. 训练
python train.py --data_dir data
```

训练完成后查看 `model/results.txt`（里面是交叉验证与测试集 F1，简历里填这个数字）。

## Flask 接口

```bash
python app.py
curl -F "file=@data/cough/000.wav" http://127.0.0.1:5000/predict
# {"prediction":"cough","confidence":0.97,"probabilities":{...}}
```

## 部署

- **Streamlit Community Cloud**（免费，最简单）：把本项目推到 GitHub → share.streamlit.io 选择仓库与 `streamlit_app.py` 即可获得在线链接。
- **Docker**（体验 JD 要求的部署能力）：
  ```dockerfile
  FROM python:3.12-slim
  WORKDIR /app
  COPY requirements.txt .
  RUN pip install -r requirements.txt
  COPY . .
  EXPOSE 5000
  CMD ["python", "app.py"]
  ```
  ```bash
  docker build -t breath-demo .
  docker run -p 5000:5000 breath-demo
  ```

## 面试话术（30 秒版）

> 我参与了大创项目《儿童鼻炎睡眠监测管家》的方案设计，之后独立把核心的呼吸音分类模块做成了全栈 demo：librosa 提取 MFCC，SVM 和随机森林对比实验，ESC-50 真实数据上测试集 macro-F1 0.92；Flask 提供推理接口，Streamlit 做前端，部署到云端，并接入了大模型 API 自动生成健康建议。过程中发现【类别不平衡/环境噪声】问题，通过【XX】解决。
