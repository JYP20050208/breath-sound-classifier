# -*- coding: utf-8 -*-
"""运行配置：全部来自环境变量，测试可用关键字参数覆盖。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass
class Settings:
    model_dir: Path = BASE_DIR / "model"
    data_dir: Path = BASE_DIR / "var"
    db_url: str = ""
    redis_url: str = ""
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    confidence_threshold: float = 0.6
    max_upload_mb: int = 20
    max_duration_sec: float = 300.0
    min_duration_sec: float = 0.5
    window_sec: float = 5.0
    hop_sec: float = 2.5
    default_model: str = "rf"
    rate_limit: str = "60 per minute"
    predict_rate_limit: str = "30 per minute"
    log_level: str = "INFO"
    uploads_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.model_dir = Path(self.model_dir)
        self.data_dir = Path(self.data_dir)
        if not self.db_url:
            self.db_url = f"sqlite:///{self.data_dir / 'breath.db'}"
        self.uploads_dir = self.data_dir / "uploads"


def load_settings(**overrides) -> Settings:
    settings = Settings(
        model_dir=Path(os.environ.get("BREATH_MODEL_DIR", BASE_DIR / "model")),
        data_dir=Path(os.environ.get("BREATH_DATA_DIR", BASE_DIR / "var")),
        db_url=os.environ.get("BREATH_DB_URL", ""),
        redis_url=os.environ.get("BREATH_REDIS_URL", ""),
        cors_origins=tuple(
            o.strip()
            for o in os.environ.get(
                "BREATH_CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173",
            ).split(",")
            if o.strip()
        ),
        confidence_threshold=_env_float("BREATH_CONFIDENCE_THRESHOLD", 0.6),
        max_upload_mb=_env_int("BREATH_MAX_UPLOAD_MB", 20),
        max_duration_sec=_env_float("BREATH_MAX_DURATION_SEC", 300.0),
        min_duration_sec=_env_float("BREATH_MIN_DURATION_SEC", 0.5),
        window_sec=_env_float("BREATH_WINDOW_SEC", 5.0),
        hop_sec=_env_float("BREATH_HOP_SEC", 2.5),
        default_model=os.environ.get("BREATH_DEFAULT_MODEL", "rf"),
        rate_limit=os.environ.get("BREATH_RATE_LIMIT", "60 per minute"),
        predict_rate_limit=os.environ.get("BREATH_PREDICT_RATE_LIMIT", "30 per minute"),
        log_level=os.environ.get("BREATH_LOG_LEVEL", "INFO"),
    )
    for key, value in overrides.items():
        if not hasattr(settings, key):
            raise AttributeError(f"未知配置项: {key}")
        setattr(settings, key, value)
    if overrides:
        settings.db_url = "" if "db_url" not in overrides else settings.db_url
        settings.__post_init__()
    return settings
