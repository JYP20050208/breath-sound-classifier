# 呼吸音分类全栈系统（儿童睡眠呼吸音监测）

> 基于省级大创项目《儿童鼻炎睡眠监测管家》技术方案的独立实现：对睡眠呼吸音做 **咳嗽 / 打鼾 / 正常呼吸** 三分类。
> 覆盖 **全栈工程 + 深度学习 + 音频信号处理**：React 前端、Flask REST API、Redis/Celery 异步队列、Nginx 反向代理、Docker Compose 部署、SQLite 历史与反馈、滑窗长音频推理，以及 MFCC 基线 / log-mel 小 CNN / 预训练 ResNet18 迁移三路模型对比与 Grad-CAM 可解释性。

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-37%20passed-brightgreen)](#测试)

---

## 功能特性

- **长音频滑窗推理**：按窗口切片逐窗分类，再按概率平均聚合为整段结论；返回逐窗时间轴，前端在波形上按类别着色高亮
- **多模型注册表**：`rf`（默认）/ `svm` 基线、`cnn`（log-mel 小 CNN）通过统一接口切换，每个模型自带推荐窗口
- **置信度拒识**：最高概率低于阈值（默认 0.6）返回 `low_confidence=true` 与"建议人工复核"提示，避免医疗场景强行下结论
- **完整 API 防护**：文件扩展名/大小/时长校验、统一错误码、CORS 白名单、Flask-Limiter 限流、请求 ID + 结构化访问日志
- **数据持久化**：SQLite（SQLAlchemy 2.x，可切 PostgreSQL）保存分析记录；人工反馈按钮 + `/metrics` 聚合指标；不保存原始音频
- **异步任务**：`POST /predict/async` → Celery worker 后台推理 → `GET /tasks/{id}` 轮询，Redis 作为 broker / 结果后端 / 限流存储
- **RAG 健康建议**：TF-IDF 检索自整理儿科呼吸调护知识库（K1–K9）→ DeepSeek 生成 3 条调护建议，带引用编号与固定免责声明，输出护栏过滤诊断性措辞，无 key 时回退规则模板
- **可解释性**：Grad-CAM 热力图叠加在 log-mel 频谱上，定位触发判断的时间-频率区域

## 系统架构

![architecture](docs/architecture.png)

前端界面（React + Vite）：波形按窗口类别着色、逐窗时间轴、置信度条、低置信度提示、历史记录与人工反馈。

![frontend](docs/demo_frontend.jpg)

## 模型与实验结果

统一评估口径：ESC-50 三类共 120 条 5 秒片段（每类 40 条），同一 80/20 分层划分（96 训练 / 24 测试，`random_state=42`），同一 5 折交叉验证（只在训练集内）。

| 模型 | 输入 / 特征 | 参数量 | 5 折 CV macro-F1 | 测试集 acc | 测试集 macro-F1 |
|---|---|---|---|---|---|
| SVM（RBF，概率校准） | 82 维 MFCC 统计特征 | — | 0.8325 | 0.8750 | 0.8750 |
| RandomForest（默认） | 82 维 MFCC 统计特征 | 200 棵树 | 0.8319 | **0.9167** | **0.9167** |
| SmallCNN（从零训练） | log-mel 64×126（2s 窗） | 60,771 | 0.7658 ± 0.0994 | 0.7917 | 0.7937 |
| ResNet18 冻结特征 + 逻辑回归 | log-mel → 224×224，512 维 embedding | 11.69M（冻结） | **0.8404 ± 0.0665** | **0.9167** | **0.9167** |

![confusion matrix](docs/confusion_matrix.png)

**实验结论（如实记录）**

1. **小样本（96 条训练）下，从零训练的 CNN 不如手工特征 + 树模型**：CV 0.766 ± 0.099，且各折方差大（0.61–0.89），说明 60k 参数的卷积网络在百条级数据上仍欠拟合/易受划分影响。
2. **预训练迁移最稳**：ImageNet 预训练 ResNet18 冻结特征 + 线性分类头拿到最高 CV（0.840 ± 0.067），与随机森林测试集持平；仅需提取 120 条片段的 512 维特征（CPU 约 12s），是继续迭代的首选方向。
3. **训练/推理分布一致很重要**：基线模型在整段 5s 片段上训练，直接改用 2s 窗口推理准确率从 0.98 掉到 0.86；因此基线默认窗口设为 5s/2.5s，CNN 在 2s 随机裁剪上训练、按 2s/1s 滑窗推理。
4. 测试集仅 24 条（错 1 条 = 4.2 个百分点），单次测试集 F1 波动很大，**简历与汇报以 5 折 CV 为主指标**。

**关于预训练的说明**：原计划使用 AudioSet 预训练的 AST / PANNs，但本机网络下其权重所在存储节点持续超时无法下载，故改用可稳定获取的 ImageNet 预训练 ResNet18 做跨域迁移对比；评估流程与数据划分完全一致，换用 AST 只需替换 `deep/pretrained.py` 的特征提取部分。

### 可解释性（Grad-CAM）

![gradcam](docs/gradcam.png)

高亮区域与咳嗽的爆发式能量团、打鼾的低频带对应；第三行是一个真实误判样本（打鼾被判为正常呼吸 50%），注意力落在片段前 0.3s，说明模型只看到了局部平稳段——这类可视化有助于发现模型的"捷径"。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements-dev.txt          # API / 基线 / 测试 / Streamlit
pip install -r requirements-deep.txt        # 可选：小 CNN 训练与在线推理（torch CPU 即可）
pip install torchvision                     # 可选：仅 deep/pretrained.py 迁移实验需要
```

音频解码兜底依赖 `imageio-ffmpeg`（已随依赖安装）；Docker 镜像内置系统 `ffmpeg`。

### 2. 准备数据与训练

```bash
# 方式 A：真实数据（仓库不分发 ESC-50，需自行下载后整理；本文档全部指标由此得到）
python prepare_esc50.py <ESC-50目录> --out data_real
python train.py --data_dir data_real                     # 基线 SVM / RF → model/ + meta.json + results.txt
python -m deep.train_cnn --data_dir data_real --out_dir model   # 小 CNN（含 5 折 CV）→ model/cnn.pt
python -m deep.pretrained --data_dir data_real --out_dir model  # 冻结 ResNet18 迁移实验
python -m deep.explain --data_dir data_real --out docs/gradcam.png  # Grad-CAM 可视化

# 方式 B：合成数据只验证流程（F1 接近 1.0，不代表真实效果）
python train.py --synth
```

### 3. 启动后端与前端（本地开发）

```bash
python app.py                 # Flask API → http://127.0.0.1:5000
cd frontend
npm install && npm run dev    # React + Vite → http://127.0.0.1:5173（已配置代理到 5000）
```

Streamlit 版本保留为本地快测 / Streamlit Cloud 入口：`streamlit run streamlit_app.py`。

### 4. 测试

```bash
pytest tests -q               # 37 passed：特征 / 音频解码 / 滑窗 / 全部 API 行为 / 限流 / 异步任务 / RAG 与护栏
```

## API 文档

统一错误格式：`{"error": {"code": "...", "message": "..."}, "request_id": "..."}`，响应头带 `X-Request-Id`。

| 接口 | 方法 | 说明 |
|---|---|---|
| `/` | GET | 服务信息与接口列表 |
| `/health` | GET | 健康检查：类别、默认模型、可用模型、数据库、队列状态 |
| `/models` | GET | 可用模型、版本与离线指标（CV / 测试集 / 参数量） |
| `/predict` | POST | 同步推理：multipart 字段 `file`，可选 `model`、`window_sec`、`hop_sec` |
| `/predict/async` | POST | 异步推理（需 Redis + worker）：保存上传文件入队，返回 `202` + `task_id` |
| `/tasks/{id}` | GET | 查询异步任务：`pending / running / done / failed` |
| `/history` | GET | 分析历史（`limit` 1–100，`offset`） |
| `/feedback` | POST | 人工反馈：`{"record_id", "correct": bool[, "corrected_label"]}` |
| `/metrics` | GET | 聚合指标：调用量、类别分布、低置信度占比、平均耗时、反馈准确率 |
| `/advice` | POST | 健康调护建议：`{"record_id"}` 或 `{"prediction", "confidence"}` |

**`POST /predict` 示例**

```bash
curl.exe -F "file=@sample.wav" -F "model=cnn" http://127.0.0.1:5000/predict
```

```json
{
  "record_id": "977c0e84...",
  "filename": "sample.wav",
  "duration_sec": 6.0,
  "prediction": "snore",
  "confidence": 0.81,
  "low_confidence": false,
  "probabilities": {"breath_normal": 0.17, "cough": 0.02, "snore": 0.81},
  "windows": [
    {"index": 0, "start_sec": 0.0, "end_sec": 2.0, "prediction": "snore", "confidence": 0.83},
    {"index": 1, "start_sec": 1.0, "end_sec": 3.0, "prediction": "snore", "confidence": 0.81}
  ],
  "window_votes": {"breath_normal": 0, "cough": 0, "snore": 5},
  "segment": {"window_sec": 2.0, "hop_sec": 1.0, "count": 5},
  "model": {"name": "cnn", "kind": "cnn", "version": "1.2.0"},
  "latency_ms": 412.5,
  "request_id": "6c822f10e0fb"
}
```

低置信度时额外返回 `message` 字段。错误码：`missing_file` / `empty_file` / `unsupported_format` / `file_too_large`(413) / `invalid_audio` / `audio_too_short` / `audio_too_long` / `unknown_model` / `invalid_parameter` / `rate_limited`(429) / `async_unavailable`(503) / `record_not_found`(404) / `internal_error`(500)。

**`POST /advice` 示例**

```json
{
  "advice": "1. 保持室内湿度50%~60%，少量多次饮温水。[K1]\n2. ...\n\n以上内容仅供健康参考，不构成医疗诊断...",
  "source": "llm",
  "llm_status": "ok",
  "references": [{"id": "K2", "title": "儿童咳嗽的就医信号", "source": "中国儿童咳嗽诊断与治疗临床实践指南（2021版）要点", "score": 0.41}],
  "disclaimer": "以上内容仅供健康参考..."
}
```

- 检索：`knowledge/pediatric_breath_care.json`（9 条自整理条目，每条带来源），TF-IDF 字符 n-gram + 按类别标签过滤
- 护栏：只把分类结果/置信度/检索片段传给 LLM；输出含"确诊/诊断为/患有/治愈率"等诊断性措辞直接拦截并回退规则模板；始终追加固定免责声明
- 未设置 `BREATH_LLM_API_KEY`（或 `LLM_API_KEY`）时 `source=rule`；已用真实 DeepSeek 在线验证 `source=llm`

## 部署（Docker Compose）

```bash
docker compose up --build
```

| 服务 | 镜像/构建 | 端口 | 作用 |
|---|---|---|---|
| `web` | `deploy/nginx/Dockerfile`（Node 24 构建前端 → Nginx 1.27） | `8080:80` | 静态资源 + `/api` 反向代理 + Nginx 限流（10 r/s，突发 20）+ 20MB 上传上限 |
| `api` | 根目录 `Dockerfile`（python:3.11-slim + ffmpeg + gunicorn 2×4 + torch CPU） | `5000:5000` | Flask API，接入 Redis 限流与异步队列 |
| `worker` | 同一镜像 | — | `celery -A core.tasks:celery worker --concurrency=2` |
| `redis` | `redis:7-alpine` | — | Celery broker / 结果后端 / 限流存储 |

访问 `http://localhost:8080`。`api` 与 `worker` 共享 `breath-data` 卷存放 SQLite 与异步任务的上传文件（任务完成即删除）。

> 本地 Windows 直连运行无需 Redis：异步接口返回 `503 async_unavailable`，其余功能不受影响。

### 环境变量

见 [.env.example](.env.example)，全部以 `BREATH_` 为前缀：数据目录、数据库 URL、Redis URL、默认模型、置信度阈值、窗口参数、上传大小/时长上限、CORS 白名单、限流、LLM key/地址/模型。

## 目录结构

```
├── app.py                     # Flask API 工厂（中间件 / 校验 / 错误码 / 路由）
├── train.py                   # 基线：MFCC 特征 + SVM / 随机森林
├── predict.py                 # 命令行单文件推理（支持 --model）
├── streamlit_app.py           # Streamlit 快测 / Streamlit Cloud 入口
├── core/
│   ├── config.py              # 环境变量配置
│   ├── features.py            # 82 维 MFCC 统计特征
│   ├── audio_io.py            # 多后端音频解码（librosa → ffmpeg → audioread）
│   ├── models.py              # 模型注册表（rf / svm / cnn 统一 predict_proba）
│   ├── sliding.py             # 滑窗切分与概率平均聚合
│   ├── db.py                  # SQLAlchemy 模型（analysis_records）
│   ├── services.py            # 推理 / 历史 / 反馈 / 指标
│   ├── tasks.py               # Celery 应用与异步推理任务
│   ├── advice.py              # 轻量 RAG + LLM + 护栏
│   └── errors.py              # ServiceError
├── deep/
│   ├── cnn.py                 # log-mel 频谱 + SmallCNN（60,771 参数）
│   ├── dataset.py             # 与基线一致的样本顺序和划分
│   ├── train_cnn.py           # 训练 + 增强 + 5 折 CV + 测试评估
│   ├── pretrained.py          # 冻结 ResNet18 迁移对比
│   ├── gradcam.py             # Grad-CAM 实现
│   └── explain.py             # Grad-CAM 可视化输出 docs/gradcam.png
├── knowledge/                 # 调护知识库（K1–K9，带来源）
├── model/                     # 训练产物：RF / SVM / CNN / meta.json / 结果记录
├── frontend/                  # React 19 + Vite 7 前端
├── deploy/nginx/              # Nginx 配置与前端构建镜像
├── tests/                     # pytest（37 项）
├── docs/                      # 架构图、混淆矩阵、Grad-CAM、demo 截图
├── Dockerfile / docker-compose.yml / .dockerignore
└── requirements*.txt / .env.example / .github/workflows/ci.yml
```

## 数据集与许可

- 训练数据：ESC-50（`coughing` / `snoring` / `breathing` 三类，每类 40 条），原始授权为 CC BY-NC 3.0，仅用于学术研究，**未随仓库分发**；`data/`、`data_real/`、`esc50_dir/` 均已 gitignore
- 本项目代码采用 MIT 许可，见 [LICENSE](LICENSE)

## 设计取舍与诚实边界

- **数据规模**：120 条片段、24 条测试集只能验证流程与对比方法，不能证明临床可用；问卷与简历均应引用 5 折 CV 并注明样本量
- **多分类单标签**：整段录音只给一个主类别 + 逐窗时间轴，不是事件检测/分割；同一段录音里同时有咳嗽与打鼾时只会输出聚合后的主类别
- **短窗口精度**：基线模型在 5s 片段上训练，用户手动传入 `window_sec=2` 时精度会下降；小 CNN 原生支持 2s 窗口
- **CNN 未占优**：如实记录从零训练 CNN 的劣势，把"迁移学习 + 数据扩充"作为下一步，而不是隐藏结果
- **医疗边界**：全部输出附免责声明，不构成诊断；低置信度主动提示人工复核
- **隐私**：原始音频仅存在于请求级临时文件（异步任务完成后立即删除），数据库只存元数据与结果
- **异步与强一致**：SQLite 在 API 与 worker 共享卷上并发写入，适合单机 demo；生产应换 PostgreSQL 并引入真正的迁移与备份

## 技术栈

Python · Flask · Flask-Limiter · Flask-CORS · SQLAlchemy · SQLite/PostgreSQL · Celery · Redis · Nginx · Docker Compose · PyTorch · torchvision · librosa · scikit-learn · React 19 · Vite 7 · Streamlit（快测）
