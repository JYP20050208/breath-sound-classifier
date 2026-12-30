# -*- coding: utf-8 -*-
"""Flask 推理服务（全栈 demo 的后端）

启动: python app.py   （生产环境用 gunicorn -w 2 -b 0.0.0.0:5000 app:app）
接口:
  GET  /                服务信息
  GET  /health          健康检查（模型、数据库、队列状态）
  GET  /models          可用模型与指标
  POST /predict         同步推理：multipart 上传 file，可选 model/window_sec/hop_sec
  POST /predict/async   异步推理（需 Redis + Celery worker），返回 task_id
  GET  /tasks/<id>      查询异步任务状态与结果
  GET  /history         分析历史（limit/offset）
  POST /feedback        人工反馈（record_id, correct[, corrected_label]）
  GET  /metrics         聚合指标（调用量、类别分布、低置信度占比、反馈准确率）
  POST /advice          健康调护建议：轻量 RAG 检索 + LLM + 护栏（无 key 回退规则模板）
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from flask import Flask, g, jsonify, request
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from sqlalchemy import text
from werkzeug.exceptions import HTTPException

from core.advice import AdviceService
from core.config import load_settings
from core.errors import ServiceError
from core.services import InferenceService
from core.tasks import create_celery

ALLOWED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
MAX_FILENAME_LEN = 120
logger = logging.getLogger("breath.access")


def _error(code: str, message: str, status: int):
    resp = jsonify({
        "error": {"code": code, "message": message},
        "request_id": getattr(g, "request_id", None),
    })
    resp.status_code = status
    return resp


def _clean_filename(raw: str | None) -> str:
    name = Path((raw or "").replace("\\", "/")).name.strip()
    return name[:MAX_FILENAME_LEN]


def _parse_float(raw, name: str):
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        raise ServiceError("invalid_parameter", f"{name} 必须是数字", 400)


def create_app(settings=None, service: InferenceService | None = None,
               celery_bundle=None, advice_service: AdviceService | None = None) -> Flask:
    settings = settings or load_settings()
    if not logging.getLogger().handlers:
        logging.basicConfig(level=settings.log_level, format="%(message)s")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    app.config["SETTINGS"] = settings
    app.json.ensure_ascii = False

    service = service or InferenceService(settings)
    celery, predict_file_task = celery_bundle or create_celery(settings)
    advice_service = advice_service or AdviceService()

    CORS(app, resources={r"/*": {"origins": list(settings.cors_origins)}})
    limiter = Limiter(
        key_func=get_remote_address,
        app=app,
        storage_uri=settings.redis_url or "memory://",
        default_limits=[settings.rate_limit],
        headers_enabled=True,
    )

    # ------------------------------------------------------------ 中间件
    @app.before_request
    def _before():
        g.request_id = uuid.uuid4().hex[:12]
        g.start_time = time.perf_counter()

    @app.after_request
    def _after(resp):
        start = getattr(g, "start_time", None)
        latency_ms = round((time.perf_counter() - start) * 1000, 2) if start else None
        resp.headers["X-Request-Id"] = getattr(g, "request_id", "-")
        logger.info(json.dumps({
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "request_id": getattr(g, "request_id", "-"),
            "method": request.method,
            "path": request.path,
            "status": resp.status_code,
            "latency_ms": latency_ms,
            "remote_addr": request.remote_addr,
        }, ensure_ascii=False))
        return resp

    # ------------------------------------------------------------ 错误处理
    @app.errorhandler(ServiceError)
    def _on_service_error(e: ServiceError):
        return _error(e.code, e.message, e.status)

    @app.errorhandler(413)
    def _on_too_large(e):
        return _error("file_too_large", f"文件超过 {settings.max_upload_mb}MB 上限", 413)

    @app.errorhandler(429)
    def _on_rate_limited(e):
        return _error("rate_limited", "请求过于频繁，请稍后再试", 429)

    @app.errorhandler(Exception)
    def _on_unhandled(e):
        if isinstance(e, HTTPException):
            code = (e.name or "http_error").lower().replace(" ", "_")
            return _error(code, e.description or "请求错误", e.code or 500)
        logger.exception("unhandled error request_id=%s", getattr(g, "request_id", "-"))
        return _error("internal_error", "服务器内部错误，请稍后重试", 500)

    # ------------------------------------------------------------ 基础信息
    @app.get("/")
    def index():
        return jsonify({
            "service": "breath-sound-api",
            "endpoints": ["/health", "/models", "/predict", "/predict/async",
                          "/tasks/<id>", "/history", "/feedback", "/metrics", "/advice"],
        })

    @app.get("/health")
    @limiter.exempt
    def health():
        try:
            with service.Session() as session:
                session.execute(text("SELECT 1"))
            db_status = "ok"
        except Exception:
            db_status = "error"
        return jsonify({
            "status": "ok",
            "classes": service.registry.classes,
            "default_model": service.registry.default_name(settings.default_model),
            "models": service.registry.describe(settings.default_model),
            "db": db_status,
            "queue": "redis" if settings.redis_url else "disabled",
        })

    @app.get("/models")
    def models():
        return jsonify({
            "models": service.registry.describe(settings.default_model),
            "default": service.registry.default_name(settings.default_model),
        })

    # ------------------------------------------------------------ 推理
    def _save_temp_upload(file_storage) -> tuple[str, str, str]:
        if file_storage is None or not file_storage.filename:
            raise ServiceError("missing_file", "缺少 file 字段，请用 multipart/form-data 上传音频", 400)
        filename = _clean_filename(file_storage.filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise ServiceError(
                "unsupported_format",
                f"不支持的音频格式 {ext or '(无扩展名)'}，支持: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
                400,
            )
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            file_storage.save(tmp.name)
            tmp_path = tmp.name
        if os.path.getsize(tmp_path) == 0:
            os.unlink(tmp_path)
            raise ServiceError("empty_file", "上传的文件是空的", 400)
        return filename, ext, tmp_path

    def _read_predict_params():
        model_name = request.form.get("model") or None
        window_sec = _parse_float(request.form.get("window_sec"), "window_sec")
        hop_sec = _parse_float(request.form.get("hop_sec"), "hop_sec")
        return model_name, window_sec, hop_sec

    @app.post("/predict")
    @limiter.limit(settings.predict_rate_limit)
    def predict():
        filename, ext, tmp_path = _save_temp_upload(request.files.get("file"))
        model_name, window_sec, hop_sec = _read_predict_params()
        try:
            result = service.predict_file(tmp_path, filename=filename, model_name=model_name,
                                          window_sec=window_sec, hop_sec=hop_sec)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
        result["request_id"] = g.request_id
        return jsonify(result)

    @app.post("/predict/async")
    @limiter.limit(settings.predict_rate_limit)
    def predict_async():
        if not settings.redis_url and not celery.conf.task_always_eager:
            raise ServiceError(
                "async_unavailable",
                "未配置 Redis 任务队列（BREATH_REDIS_URL），请改用同步接口 POST /predict",
                503,
            )
        filename, ext, tmp_path = _save_temp_upload(request.files.get("file"))
        model_name, window_sec, hop_sec = _read_predict_params()
        task_id = uuid.uuid4().hex
        upload_path = settings.uploads_dir / f"{task_id}{ext}"
        # /tmp 与挂载卷 /app/var 可能不在同一文件系统，rename 会报 EXDEV
        shutil.move(tmp_path, upload_path)
        try:
            async_result = predict_file_task.delay(
                str(upload_path), filename=filename, model_name=model_name,
                window_sec=window_sec, hop_sec=hop_sec,
            )
        except Exception as e:
            if upload_path.exists():
                upload_path.unlink()
            raise ServiceError("queue_unavailable", f"任务队列不可用: {e}", 503)
        return jsonify({
            "task_id": async_result.id,
            "status": "queued",
            "status_url": f"/tasks/{async_result.id}",
            "request_id": g.request_id,
        }), 202

    @app.get("/tasks/<task_id>")
    def task_status(task_id: str):
        async_result = celery.AsyncResult(task_id)
        state = async_result.state
        payload = {"task_id": task_id, "request_id": g.request_id}
        if state in ("PENDING", "RECEIVED", "STARTED", "RETRY"):
            payload["status"] = "pending" if state != "STARTED" else "running"
            return jsonify(payload)
        if state == "SUCCESS":
            value = async_result.result
            if value.get("ok"):
                payload["status"] = "done"
                payload["result"] = value["result"]
            else:
                payload["status"] = "done"
                payload["result"] = {"error": value.get("error", {"code": "unknown", "message": "未知错误"})}
            return jsonify(payload)
        if state == "FAILURE":
            payload["status"] = "failed"
            payload["result"] = {"error": {"code": "task_failed", "message": str(async_result.result)}}
            return jsonify(payload)
        payload["status"] = state.lower()
        return jsonify(payload)

    # ------------------------------------------------------------ 历史 / 反馈 / 指标
    @app.get("/history")
    def history():
        try:
            limit = int(request.args.get("limit", 20))
            offset = int(request.args.get("offset", 0))
        except ValueError:
            raise ServiceError("invalid_parameter", "limit/offset 必须是整数", 400)
        if not 1 <= limit <= 100 or offset < 0:
            raise ServiceError("invalid_parameter", "limit 需在 1~100，offset 需 >= 0", 400)
        data = service.history(limit=limit, offset=offset)
        data["request_id"] = g.request_id
        return jsonify(data)

    @app.post("/feedback")
    def feedback():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ServiceError("invalid_json", "请求体必须是 JSON 对象", 400)
        record_id = data.get("record_id")
        if not record_id or not isinstance(record_id, str):
            raise ServiceError("invalid_parameter", "缺少 record_id", 400)
        result = service.feedback(record_id, data.get("correct"), data.get("corrected_label"))
        result["request_id"] = g.request_id
        return jsonify(result)

    @app.get("/metrics")
    def metrics():
        data = service.metrics()
        data["request_id"] = g.request_id
        return jsonify(data)

    # ------------------------------------------------------------ 健康建议（RAG + 护栏）
    @app.post("/advice")
    def advice():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ServiceError("invalid_json", "请求体必须是 JSON 对象", 400)
        record_id = data.get("record_id")
        if record_id:
            if not isinstance(record_id, str):
                raise ServiceError("invalid_parameter", "record_id 必须是字符串", 400)
            record = service.get_record(record_id)
            prediction, confidence, low = record["prediction"], record["confidence"], record["low_confidence"]
        else:
            prediction = data.get("prediction")
            if prediction not in service.registry.classes:
                raise ServiceError(
                    "invalid_parameter",
                    f"prediction 必须是 {service.registry.classes} 之一，或提供 record_id",
                    400,
                )
            try:
                confidence = float(data.get("confidence", 0.0) or 0.0)
            except (TypeError, ValueError):
                raise ServiceError("invalid_parameter", "confidence 必须是数字", 400)
            low = confidence < settings.confidence_threshold
        out = advice_service.generate(prediction, confidence, low)
        out["request_id"] = g.request_id
        return jsonify(out)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host=os.environ.get("BREATH_HOST", "127.0.0.1"),
            port=int(os.environ.get("PORT", 5000)), debug=False)
