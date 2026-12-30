# -*- coding: utf-8 -*-
"""服务层：推理、历史记录、反馈与指标。API 与 Celery worker 共用这里的逻辑。"""
from __future__ import annotations

import time
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from .audio_io import load_audio
from .db import AnalysisRecord, Base, create_db_engine, utcnow
from .errors import ServiceError
from .models import ModelRegistry
from .sliding import sliding_window_predict


def record_to_dict(r: AnalysisRecord) -> dict:
    return {
        "record_id": r.id,
        "created_at": r.created_at.isoformat() if r.created_at else None,
        "filename": r.filename,
        "duration_sec": r.duration_sec,
        "prediction": r.prediction,
        "confidence": r.confidence,
        "low_confidence": r.low_confidence,
        "probabilities": r.probabilities,
        "windows": r.windows,
        "model": {"name": r.model_name, "version": r.model_version},
        "latency_ms": r.latency_ms,
        "feedback": {
            "correct": r.feedback_correct,
            "corrected_label": r.feedback_label,
            "at": r.feedback_at.isoformat() if r.feedback_at else None,
        },
    }


class InferenceService:
    def __init__(self, settings, registry: ModelRegistry | None = None):
        self.settings = settings
        if str(settings.db_url).startswith("sqlite"):
            settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.registry = registry or ModelRegistry(settings.model_dir)
        self.engine = create_db_engine(settings.db_url)
        Base.metadata.create_all(self.engine)
        self.Session = sessionmaker(bind=self.engine, expire_on_commit=False)

    # ------------------------------------------------------------------ 推理
    def predict_file(self, path: str, filename: str = "", model_name: str | None = None,
                     window_sec: float | None = None, hop_sec: float | None = None,
                     save: bool = True) -> dict:
        t0 = time.perf_counter()
        try:
            audio, sr = load_audio(path)
        except ValueError as e:
            raise ServiceError("invalid_audio", str(e), 400)

        duration = len(audio) / float(sr)
        s = self.settings
        if duration < s.min_duration_sec:
            raise ServiceError(
                "audio_too_short",
                f"音频太短（{duration:.2f}s），请上传 {s.min_duration_sec:g} 秒以上录音",
                400,
            )
        if duration > s.max_duration_sec:
            raise ServiceError(
                "audio_too_long",
                f"音频过长（{duration:.1f}s），当前上限 {s.max_duration_sec:g} 秒",
                400,
            )

        model = self.registry.get(model_name or s.default_model)
        if window_sec is None:
            window_sec = getattr(model, "default_window_sec", s.window_sec)
        else:
            window_sec = float(window_sec)
        if hop_sec is None:
            hop_sec = min(getattr(model, "default_hop_sec", s.hop_sec), window_sec / 2)
        else:
            hop_sec = float(hop_sec)
        if not 0.5 <= window_sec <= 10:
            raise ServiceError("invalid_parameter", "window_sec 需在 0.5~10 秒之间", 400)
        if not 0.1 <= hop_sec <= window_sec:
            raise ServiceError("invalid_parameter", "hop_sec 需在 0.1 秒到 window_sec 之间", 400)

        out = sliding_window_predict(
            audio, model, self.registry.classes,
            window_sec=window_sec, hop_sec=hop_sec, sr=sr,
            threshold=s.confidence_threshold,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        record_id = uuid.uuid4().hex
        created_at = utcnow()

        result = {
            "record_id": record_id,
            "filename": filename,
            "created_at": created_at.isoformat(),
            "duration_sec": round(duration, 3),
            "prediction": out["prediction"],
            "confidence": out["confidence"],
            "low_confidence": out["low_confidence"],
            "probabilities": out["probabilities"],
            "windows": out["windows"],
            "window_votes": out["window_votes"],
            "segment": out["segment"],
            "model": {"name": model.name, "kind": model.kind, "version": model.version},
            "latency_ms": latency_ms,
        }
        if out["low_confidence"]:
            result["message"] = (
                f"置信度 {out['confidence']:.0%} 低于阈值 {s.confidence_threshold:.0%}，"
                "建议人工复核或上传更长、更清晰的录音"
            )

        if save:
            with self.Session() as session:
                session.add(AnalysisRecord(
                    id=record_id,
                    created_at=created_at,
                    filename=filename,
                    model_name=model.name,
                    model_version=model.version,
                    duration_sec=duration,
                    prediction=out["prediction"],
                    confidence=out["confidence"],
                    low_confidence=out["low_confidence"],
                    probabilities=out["probabilities"],
                    windows=out["windows"],
                    latency_ms=latency_ms,
                ))
                session.commit()
        return result

    def get_record(self, record_id: str) -> dict:
        with self.Session() as session:
            record = session.get(AnalysisRecord, record_id)
            if record is None:
                raise ServiceError("record_not_found", f"记录 {record_id} 不存在", 404)
            return record_to_dict(record)

    # ------------------------------------------------------------------ 历史
    def history(self, limit: int = 20, offset: int = 0) -> dict:
        with self.Session() as session:
            total = session.scalar(select(func.count()).select_from(AnalysisRecord)) or 0
            rows = session.scalars(
                select(AnalysisRecord)
                .order_by(AnalysisRecord.created_at.desc(), AnalysisRecord.id.desc())
                .limit(limit).offset(offset)
            ).all()
            return {"items": [record_to_dict(r) for r in rows], "total": total,
                    "limit": limit, "offset": offset}

    # ------------------------------------------------------------------ 反馈
    def feedback(self, record_id: str, correct, corrected_label: str | None = None) -> dict:
        if not isinstance(correct, bool):
            raise ServiceError("invalid_parameter", "correct 必须是布尔值 true/false", 400)
        if corrected_label is not None and corrected_label not in self.registry.classes:
            raise ServiceError(
                "invalid_parameter",
                f"corrected_label 必须是 {self.registry.classes} 之一",
                400,
            )
        with self.Session() as session:
            record = session.get(AnalysisRecord, record_id)
            if record is None:
                raise ServiceError("record_not_found", f"记录 {record_id} 不存在", 404)
            record.feedback_correct = correct
            record.feedback_label = None if correct else corrected_label
            record.feedback_at = utcnow()
            session.commit()
            session.refresh(record)
            return record_to_dict(record)

    # ------------------------------------------------------------------ 指标
    def metrics(self) -> dict:
        with self.Session() as session:
            total = session.scalar(select(func.count()).select_from(AnalysisRecord)) or 0
            by_class = dict(session.execute(
                select(AnalysisRecord.prediction, func.count()).group_by(AnalysisRecord.prediction)
            ).all())
            low = session.scalar(
                select(func.count()).select_from(AnalysisRecord)
                .where(AnalysisRecord.low_confidence.is_(True))
            ) or 0
            avg_lat = session.scalar(select(func.avg(AnalysisRecord.latency_ms))) or 0.0
            fb_total = session.scalar(
                select(func.count()).select_from(AnalysisRecord)
                .where(AnalysisRecord.feedback_correct.is_not(None))
            ) or 0
            fb_correct = session.scalar(
                select(func.count()).select_from(AnalysisRecord)
                .where(AnalysisRecord.feedback_correct.is_(True))
            ) or 0
        return {
            "total_predictions": total,
            "by_class": by_class,
            "low_confidence": low,
            "low_confidence_rate": round(low / total, 4) if total else 0.0,
            "avg_latency_ms": round(float(avg_lat), 2),
            "feedback": {
                "total": fb_total,
                "correct": fb_correct,
                "accuracy": round(fb_correct / fb_total, 4) if fb_total else None,
            },
        }
