# -*- coding: utf-8 -*-
"""Celery 异步任务：长音频推理放到 worker 进程，Redis 作为 broker 与结果后端。

Worker 启动（容器内）：celery -A core.tasks:celery worker --loglevel=info
未配置 BREATH_REDIS_URL 时 broker 退回内存，仅用于本地导入与测试（eager 模式）。
"""
from __future__ import annotations

import os

from celery import Celery

from .config import load_settings
from .errors import ServiceError
from .services import InferenceService

_service: InferenceService | None = None


def get_service() -> InferenceService:
    global _service
    if _service is None:
        _service = InferenceService(load_settings())
    return _service


def create_celery(settings, service: InferenceService | None = None):
    celery = Celery(
        "breath",
        broker=settings.redis_url or "memory://",
        backend=settings.redis_url or "cache+memory://",
    )
    celery.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        task_track_started=True,
        task_time_limit=900,
        result_expires=3600,
        broker_connection_retry_on_startup=True,
    )

    @celery.task(name="breath.predict_file", bind=True)
    def predict_file(self, path, filename="", model_name=None, window_sec=None, hop_sec=None):
        svc = service or get_service()
        try:
            result = svc.predict_file(path, filename=filename, model_name=model_name,
                                      window_sec=window_sec, hop_sec=hop_sec)
            return {"ok": True, "result": result}
        except ServiceError as e:
            return {"ok": False, "error": {"code": e.code, "message": e.message}}
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    return celery, predict_file


celery, predict_file = create_celery(load_settings())
