from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return str(uuid.uuid4())


class Hospital(Base):
    __tablename__ = "hospitals"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    hospital_code: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    status: Mapped[str] = mapped_column(
        String(32), default="PENDING", nullable=False
    )  # PENDING | APPROVED | ACTIVE | SUSPENDED | REJECTED
    grpc_endpoint: Mapped[str] = mapped_column(String(160), nullable=False)
    modality_mask: Mapped[list[float]] = mapped_column(JSON, default=lambda: [1.0, 1.0, 1.0, 1.0])
    pubkey_hex: Mapped[str | None] = mapped_column(String(128), nullable=True)
    key_file_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    spawn_mode: Mapped[str] = mapped_column(
        String(32), default="LOCAL_MANAGED", nullable=False
    )  # GENESIS | LOCAL_MANAGED | EXTERNAL
    managed_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    credit_score: Mapped[float] = mapped_column(Float, default=100.0, nullable=False)
    data_dir: Mapped[str | None] = mapped_column(String(512), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    users: Mapped[list[User]] = relationship("User", back_populates="hospital")
    cases: Mapped[list[InferenceCase]] = relationship("InferenceCase", back_populates="hospital")
    training_samples: Mapped[list[LocalTrainingSample]] = relationship(
        "LocalTrainingSample", back_populates="hospital"
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    email: Mapped[str] = mapped_column(String(160), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    role: Mapped[str] = mapped_column(
        String(32), default="DOCTOR", nullable=False
    )  # NETWORK_ADMIN | HOSPITAL_ADMIN | DOCTOR
    hospital_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("hospitals.id"), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    hospital: Mapped[Hospital | None] = relationship("Hospital", back_populates="users")


class InferenceCase(Base):
    __tablename__ = "inference_cases"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    hospital_id: Mapped[str] = mapped_column(String(36), ForeignKey("hospitals.id"), index=True, nullable=False)
    created_by: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False)
    case_label: Mapped[str] = mapped_column(String(160), nullable=False)
    patient_ref: Mapped[str | None] = mapped_column(String(120), nullable=True)
    status: Mapped[str] = mapped_column(
        String(32), default="DRAFT", nullable=False
    )  # DRAFT | QUEUED | RUNNING | COMPLETED | FAILED
    progress: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    progress_stage: Mapped[str] = mapped_column(String(64), default="draft", nullable=False)
    progress_message: Mapped[str] = mapped_column(String(256), default="", nullable=False)

    model_round_id: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    model_weight_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    modality_paths: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    modality_mask: Mapped[list[float]] = mapped_column(JSON, default=lambda: [0.0, 0.0, 0.0, 0.0])
    pred_mask_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    metrics_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    hospital: Mapped[Hospital] = relationship("Hospital", back_populates="cases")


class LocalTrainingSample(Base):
    __tablename__ = "local_training_samples"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    hospital_id: Mapped[str] = mapped_column(String(36), ForeignKey("hospitals.id"), index=True, nullable=False)
    source_case_id: Mapped[str | None] = mapped_column(
        String(36), ForeignKey("inference_cases.id"), nullable=True
    )
    label_source: Mapped[str] = mapped_column(String(32), default="UPLOADED_GT", nullable=False)
    gt_mask_path: Mapped[str] = mapped_column(String(512), nullable=False)
    processed_npz_path: Mapped[str] = mapped_column(String(512), nullable=False)
    slice_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tumor_slice_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    modality_mask: Mapped[list[float]] = mapped_column(JSON, default=lambda: [0.0, 0.0, 0.0, 0.0])
    created_by: Mapped[str] = mapped_column(String(36), ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    hospital: Mapped[Hospital] = relationship("Hospital", back_populates="training_samples")


class TrainingRound(Base):
    __tablename__ = "training_rounds"

    round_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(
        String(32), default="TRIGGERED", nullable=False
    )  # TRIGGERED | RUNNING | COMMITTED | FAILED
    agg_method: Mapped[str] = mapped_column(String(32), default="fed_ties", nullable=False)
    zkp_backend: Mapped[str] = mapped_column(String(32), default="fast", nullable=False)
    run_mode: Mapped[str] = mapped_column(String(32), default="simulate", nullable=False)
    local_steps: Mapped[int] = mapped_column(Integer, default=1, nullable=False)

    proposer_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    block_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    global_weight_hash: Mapped[str | None] = mapped_column(String(128), nullable=True)
    participants_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    slash_records_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    credit_scores_json: Mapped[dict[str, float]] = mapped_column(JSON, default=dict)
    new_peers_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)

    triggered_by: Mapped[str | None] = mapped_column(String(36), ForeignKey("users.id"), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    committed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
