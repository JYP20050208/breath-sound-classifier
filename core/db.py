# -*- coding: utf-8 -*-
"""数据库层：SQLAlchemy 2.x，默认 SQLite，可通过 BREATH_DB_URL 切到 PostgreSQL。"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class AnalysisRecord(Base):
    """一次分析的结果记录（只存元数据与结果，不存原始音频）。"""

    __tablename__ = "analysis_records"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    filename: Mapped[str] = mapped_column(String(128), default="")
    model_name: Mapped[str] = mapped_column(String(16))
    model_version: Mapped[str] = mapped_column(String(32), default="unknown")
    duration_sec: Mapped[float] = mapped_column(Float)
    prediction: Mapped[str] = mapped_column(String(32), index=True)
    confidence: Mapped[float] = mapped_column(Float)
    low_confidence: Mapped[bool] = mapped_column(Boolean, default=False)
    probabilities: Mapped[dict] = mapped_column(JSON)
    windows: Mapped[list] = mapped_column(JSON)
    latency_ms: Mapped[float] = mapped_column(Float)
    feedback_correct: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    feedback_label: Mapped[str | None] = mapped_column(String(32), nullable=True)
    feedback_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def create_db_engine(db_url: str):
    if db_url.startswith("sqlite"):
        return create_engine(db_url, future=True, connect_args={"check_same_thread": False, "timeout": 30})
    return create_engine(db_url, future=True, pool_pre_ping=True)
