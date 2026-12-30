# -*- coding: utf-8 -*-
import io

from conftest import upload, wav_bytes
from core.config import load_settings
from core.services import InferenceService
from core.tasks import create_celery
from app import create_app

CLASSES = {"breath_normal", "cough", "snore"}


# ------------------------------------------------------------------ 基础信息
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    j = r.get_json()
    assert j["status"] == "ok"
    assert set(j["classes"]) == CLASSES
    assert j["default_model"] == "rf"
    assert j["db"] == "ok"
    assert j["queue"] == "disabled"
    names = [m["name"] for m in j["models"]]
    assert {"rf", "svm"} <= set(names)
    assert names[0] == "rf"
    default = next(m for m in j["models"] if m["default"])
    assert default["name"] == "rf"


def test_models_and_index(client):
    r = client.get("/models")
    assert r.get_json()["default"] == "rf"
    for m in r.get_json()["models"]:
        assert m["version"] != "unknown"
        assert "cv_macro_f1" in m["metrics"]
    assert client.get("/").get_json()["service"] == "breath-sound-api"


def test_request_id_header_and_json(client):
    r = client.get("/health")
    assert r.headers.get("X-Request-Id")


# ------------------------------------------------------------------ 推理
def test_predict_short_clip_single_window(client):
    r = client.post("/predict", **upload(wav_bytes(5.0)))
    assert r.status_code == 200
    j = r.get_json()
    assert j["prediction"] in CLASSES
    assert 0 <= j["confidence"] <= 1
    assert set(j["probabilities"]) == CLASSES
    assert abs(sum(j["probabilities"].values()) - 1.0) < 0.02
    assert len(j["windows"]) == 1
    assert j["model"]["name"] == "rf"
    assert j["model"]["version"] != "unknown"
    assert j["latency_ms"] > 0
    assert j["request_id"] == r.headers["X-Request-Id"]


def test_predict_long_clip_sliding_windows(client):
    r = client.post("/predict", **upload(wav_bytes(12.0)))
    assert r.status_code == 200
    j = r.get_json()
    assert [w["start_sec"] for w in j["windows"]] == [0.0, 2.5, 5.0, 7.0]
    assert len(j["window_votes"]) == 3
    assert set(j["window_votes"].values()) and sum(j["window_votes"].values()) == 4


def test_predict_model_selection_and_window_params(client):
    r = client.post("/predict", **upload(wav_bytes(5.0), model="svm", window_sec=2.0, hop_sec=1.0))
    assert r.status_code == 200
    j = r.get_json()
    assert j["model"]["name"] == "svm"
    assert len(j["windows"]) == 4
    assert j["windows"][0]["end_sec"] == 2.0


def test_predict_low_confidence_flag(client):
    # 低阈值设置下不应报低置信度
    r = client.post("/predict", **upload(wav_bytes(5.0, noise=5.0)))  # 接近白噪声
    assert r.status_code == 200
    j = r.get_json()
    assert "low_confidence" in j
    if j["low_confidence"]:
        assert "message" in j


def test_predict_cnn_model_if_available(client):
    models = [m["name"] for m in client.get("/models").get_json()["models"]]
    if "cnn" not in models:
        import pytest
        pytest.skip("当前环境没有 torch 或 model/cnn.pt")
    r = client.post("/predict", **upload(wav_bytes(5.0), model="cnn"))
    assert r.status_code == 200
    j = r.get_json()
    assert j["model"]["name"] == "cnn"
    assert j["model"]["kind"] == "cnn"
    assert j["prediction"] in CLASSES
    # CNN 默认 2s 窗 / 1s 步长：5s 片段应切出 4 个窗口
    assert [w["start_sec"] for w in j["windows"]] == [0.0, 1.0, 2.0, 3.0]
    assert j["segment"]["window_sec"] == 2.0


# ------------------------------------------------------------------ 输入校验
def test_predict_missing_and_empty_file(client):
    r = client.post("/predict", data={}, content_type="multipart/form-data")
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "missing_file"

    r = client.post("/predict", **upload(b"", filename="empty.wav"))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "empty_file"


def test_predict_unsupported_format(client):
    r = client.post("/predict", **upload(b"hello", filename="a.exe"))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "unsupported_format"


def test_predict_corrupt_audio(client):
    r = client.post("/predict", **upload(b"not a wav file" * 100, filename="bad.wav"))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "invalid_audio"


def test_predict_too_short(client):
    r = client.post("/predict", **upload(wav_bytes(0.2)))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "audio_too_short"


def test_predict_too_long(client):
    r = client.post("/predict", **upload(wav_bytes(6.0), window_sec=2.0, hop_sec=1.0))
    assert r.status_code == 200
    # 修改上限后同一段音频被拒绝
    s = load_settings(data_dir=client.application.config["SETTINGS"].data_dir,
                      max_duration_sec=3.0, rate_limit="1000 per minute",
                      predict_rate_limit="1000 per minute", log_level="WARNING")
    small = create_app(settings=s)
    r = small.test_client().post("/predict", **upload(wav_bytes(5.0)))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "audio_too_long"


def test_predict_invalid_parameters(client):
    r = client.post("/predict", **upload(wav_bytes(5.0), model="nope"))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "unknown_model"

    r = client.post("/predict", **upload(wav_bytes(5.0), window_sec="abc"))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "invalid_parameter"

    r = client.post("/predict", **upload(wav_bytes(5.0), window_sec=2.0, hop_sec=3.0))
    assert r.status_code == 400
    assert r.get_json()["error"]["code"] == "invalid_parameter"


def test_predict_file_too_large(tmp_path):
    s = load_settings(data_dir=tmp_path / "s2", max_upload_mb=1,
                      rate_limit="1000 per minute", predict_rate_limit="1000 per minute",
                      log_level="WARNING")
    small = create_app(settings=s).test_client()
    r = small.post("/predict", **upload(b"x" * (1024 * 1024 + 10), filename="big.wav"))
    assert r.status_code == 413
    assert r.get_json()["error"]["code"] == "file_too_large"


def test_unknown_route_and_method(client):
    r = client.get("/nope")
    assert r.status_code == 404
    assert r.get_json()["error"]["code"] == "not_found"

    r = client.get("/predict")
    assert r.status_code == 405
    assert r.get_json()["error"]["code"] == "method_not_allowed"


# ------------------------------------------------------------------ 历史 / 反馈 / 指标
def test_history_feedback_metrics_flow(client):
    ids = []
    for _ in range(3):
        r = client.post("/predict", **upload(wav_bytes(5.0)))
        assert r.status_code == 200
        ids.append(r.get_json()["record_id"])

    h = client.get("/history").get_json()
    assert h["total"] == 3
    assert len(h["items"]) == 3
    assert h["items"][0]["record_id"] == ids[-1]

    h2 = client.get("/history?limit=2&offset=1").get_json()
    assert len(h2["items"]) == 2
    assert h2["items"][0]["record_id"] == ids[1]

    for bad in ("limit=0", "limit=101", "offset=-1", "limit=abc"):
        r = client.get(f"/history?{bad}")
        assert r.status_code == 400
        assert r.get_json()["error"]["code"] == "invalid_parameter"

    r = client.post("/feedback", json={"record_id": ids[0], "correct": True})
    assert r.status_code == 200
    assert r.get_json()["feedback"]["correct"] is True

    r = client.post("/feedback", json={"record_id": ids[1], "correct": False, "corrected_label": "snore"})
    assert r.status_code == 200
    assert r.get_json()["feedback"]["corrected_label"] == "snore"

    # 错误参数
    assert client.post("/feedback", json={"record_id": ids[0], "correct": "yes"}).status_code == 400
    assert client.post("/feedback", json={"record_id": ids[1], "correct": False, "corrected_label": "xx"}).status_code == 400
    assert client.post("/feedback", json={"record_id": "missing", "correct": True}).status_code == 404
    assert client.post("/feedback", data="notjson", content_type="application/json").status_code == 400

    m = client.get("/metrics").get_json()
    assert m["total_predictions"] == 3
    assert sum(m["by_class"].values()) == 3
    assert m["feedback"]["total"] == 2
    assert m["feedback"]["correct"] == 1
    assert m["feedback"]["accuracy"] == 0.5
    assert m["avg_latency_ms"] > 0


# ------------------------------------------------------------------ 异步任务
def test_async_predict_eager(client, settings):
    r = client.post("/predict/async", **upload(wav_bytes(5.0)))
    assert r.status_code == 202
    j = r.get_json()
    assert j["status"] == "queued"
    task_id = j["task_id"]

    r = client.get(f"/tasks/{task_id}")
    assert r.status_code == 200
    t = r.get_json()
    assert t["status"] == "done"
    assert t["result"]["prediction"] in CLASSES
    # worker 执行后上传的临时文件已清理
    assert not list(settings.uploads_dir.iterdir())
    # 结果落库
    assert client.get("/history").get_json()["total"] == 1


def test_async_predict_error_inside_task(client):
    r = client.post("/predict/async", **upload(b"broken" * 50, filename="bad.wav"))
    assert r.status_code == 202
    task_id = r.get_json()["task_id"]
    t = client.get(f"/tasks/{task_id}").get_json()
    assert t["status"] == "done"
    assert t["result"]["error"]["code"] == "invalid_audio"
    assert not list(client.application.config["SETTINGS"].uploads_dir.iterdir())


def test_async_unavailable_without_redis(settings, service):
    celery, task = create_celery(settings, service=service)
    celery.conf.task_always_eager = False
    app = create_app(settings=settings, service=service, celery_bundle=(celery, task))
    r = app.test_client().post("/predict/async", **upload(wav_bytes(5.0)))
    assert r.status_code == 503
    assert r.get_json()["error"]["code"] == "async_unavailable"


def test_task_pending_status(client, celery_bundle):
    celery, _ = celery_bundle
    t = client.get("/tasks/nonexistent-task-id").get_json()
    assert t["task_id"] == "nonexistent-task-id"
    assert t["status"] in ("pending", "running", "failed")


# ------------------------------------------------------------------ 限流
def test_rate_limit_on_predict(tmp_path):
    s = load_settings(data_dir=tmp_path / "rl", rate_limit="1000 per minute",
                      predict_rate_limit="2 per minute", log_level="WARNING")
    c = create_app(settings=s).test_client()
    data = wav_bytes(5.0)
    assert c.post("/predict", **upload(data)).status_code == 200
    assert c.post("/predict", **upload(data)).status_code == 200
    r = c.post("/predict", **upload(data))
    assert r.status_code == 429
    assert r.get_json()["error"]["code"] == "rate_limited"
    # /health 不受限流影响
    assert c.get("/health").status_code == 200
