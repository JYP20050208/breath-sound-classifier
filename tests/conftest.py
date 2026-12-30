# -*- coding: utf-8 -*-
import io
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app  # noqa: E402
from core.advice import AdviceService  # noqa: E402
from core.config import load_settings  # noqa: E402
from core.services import InferenceService  # noqa: E402
from core.tasks import create_celery  # noqa: E402


def wav_bytes(duration=5.0, sr=16000, freq=200.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration * sr)) / sr
    y = 0.6 * np.sin(2 * np.pi * freq * t) + noise * rng.standard_normal(len(t))
    pcm = (np.clip(y, -1, 1) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def upload(data: bytes, filename="sample.wav", **form):
    payload = {"file": (io.BytesIO(data), filename)}
    payload.update({k: str(v) for k, v in form.items()})
    return {"data": payload, "content_type": "multipart/form-data"}


@pytest.fixture()
def settings(tmp_path):
    return load_settings(
        data_dir=tmp_path,
        rate_limit="10000 per minute",
        predict_rate_limit="10000 per minute",
        log_level="WARNING",
    )


@pytest.fixture()
def service(settings):
    return InferenceService(settings)


@pytest.fixture()
def celery_bundle(settings, service):
    celery, task = create_celery(settings, service=service)
    celery.conf.task_always_eager = True
    celery.conf.task_store_eager_result = True
    return celery, task


@pytest.fixture()
def app(settings, service, celery_bundle):
    app = create_app(settings=settings, service=service, celery_bundle=celery_bundle,
                     advice_service=AdviceService(api_key=""))
    app.config["TESTING"] = True
    return app


@pytest.fixture()
def client(app):
    return app.test_client()
