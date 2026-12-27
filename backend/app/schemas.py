from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


# ---------- Auth ----------
class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=160)
    role: Literal["HOSPITAL_ADMIN", "DOCTOR"] = "HOSPITAL_ADMIN"
    hospital_id: str | None = None


class LoginRequest(BaseModel):
    email: str
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: str
    full_name: str
    role: str
    hospital_id: str | None = None
    hospital_code: str | None = None
    hospital_name: str | None = None
    is_active: bool
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------- Hospitals & Onboarding ----------
class HospitalRegisterRequest(BaseModel):
    hospital_code: str = Field(..., pattern=r"^[a-z0-9_]{3,48}$")
    name: str = Field(..., min_length=2, max_length=160)
    modality_mask: list[float] = Field(default=[1.0, 1.0, 1.0, 1.0], min_length=4, max_length=4)
    spawn_mode: Literal["LOCAL_MANAGED", "EXTERNAL"] = "LOCAL_MANAGED"
    grpc_endpoint: str | None = None
    notes: str | None = None


class HospitalOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    hospital_code: str
    name: str
    status: str
    grpc_endpoint: str
    modality_mask: list[float]
    pubkey_hex: str | None = None
    spawn_mode: str
    managed_pid: int | None = None
    credit_score: float
    data_dir: str | None = None
    notes: str | None = None
    sample_count: int = 0
    created_at: datetime


class CreateHospitalUserRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(..., min_length=2, max_length=160)
    role: Literal["HOSPITAL_ADMIN", "DOCTOR"] = "DOCTOR"


class NodeConfigBundleOut(BaseModel):
    hospital_code: str
    grpc_endpoint: str
    bootstrap_peer: str
    pubkey_hex: str
    privkey_hex: str
    modality_mask: list[float]
    cli_command: str
    docker_compose_snippet: str


# ---------- Swarm & Ledger ----------
class TriggerRoundRequest(BaseModel):
    agg_method: Literal["fed_ties", "fed_mscr", "opcm", "fedavg", "fedprox"] = "fed_ties"
    zkp_backend: Literal["fast", "ezkl"] = "fast"
    run_mode: Literal["simulate", "deploy"] = "simulate"
    local_steps: int = Field(default=1, ge=1, le=20)
    sim_sleep_seconds: float = Field(default=0.5, ge=0.0, le=30.0)


class LiveNodeStatusOut(BaseModel):
    hospital_code: str
    name: str
    grpc_endpoint: str
    spawn_mode: str
    status: str
    online: bool
    committed_round: int = 0
    current_round: int = 0
    current_view: int = 0
    current_phase: str = "OFFLINE"
    agg_method: str = "fed_ties"
    zkp_backend: str = "fast"
    run_mode: str = "simulate"
    credit_score: float = 100.0
    modality_mask: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    latest_block_hash: str = ""
    latest_global_weight_hash: str = ""
    local_dataset_count: int = 0
    round_in_progress: bool = False
    last_error: str = ""
    bytes_sent: int = 0
    bytes_received: int = 0
    last_train_loss: float = 0.0
    connected_peers: int = 0
    uptime_seconds: float = 0.0


class AdminNodeTelemetryRow(BaseModel):
    hospital_code: str
    name: str
    grpc_endpoint: str
    spawn_mode: str
    online: bool
    connection_status: str
    connected_peers: int
    total_peers: int
    tx_mb: float
    rx_mb: float
    total_bandwidth_mb: float
    committed_round: int
    weight_hash: str
    weight_sync_status: str  # SYNCED | BEHIND | OFFLINE
    last_train_loss: float
    credit_score: float
    current_phase: str
    local_dataset_count: int
    uptime_seconds: float


class AdminRoundMetricRow(BaseModel):
    round_id: int
    agg_method: str
    proposer_id: str
    avg_train_loss: float
    valid_participants: int
    slashed_count: int
    new_peers_count: int
    bytes_exchanged_mb: float
    round_duration_sec: float
    zkp_verified: bool
    zkp_backend: str
    global_weight_hash: str
    block_hash: str
    qc_signatures: int


class AdminNetworkTelemetryOut(BaseModel):
    online_nodes: int
    total_nodes: int
    bft_n: int
    bft_f: int
    quorum_size: int
    latest_committed_round: int
    latest_global_weight_hash: str
    total_network_tx_mb: float
    total_network_rx_mb: float
    inference_service_ok: bool
    inference_device: str
    node_rows: list[AdminNodeTelemetryRow]
    round_rows: list[AdminRoundMetricRow]


class SwarmStatusOut(BaseModel):
    total_registered: int
    online_nodes: int
    bft_n: int
    bft_f: int
    quorum_size: int
    latest_committed_round: int
    latest_block_hash: str
    latest_global_weight_hash: str
    round_in_progress: bool
    inference_service_ok: bool
    inference_device: str
    nodes: list[LiveNodeStatusOut]


class GlobalModelVersionOut(BaseModel):
    round_id: int
    label: str
    agg_method: str
    proposer_id: str
    block_hash: str
    global_weight_hash: str
    participants_count: int
    timestamp: float | None = None


# ---------- Inference Cases & Local Training Pool ----------
class CreateCaseRequest(BaseModel):
    case_label: str = Field(..., min_length=1, max_length=160)
    patient_ref: str | None = Field(default=None, max_length=120)
    model_round_id: int = Field(default=0, ge=0)
    hospital_id: str | None = None


class RunInferenceRequest(BaseModel):
    model_round_id: int | None = Field(default=None, ge=0)
    batch_size: int = Field(default=16, ge=1, le=64)


class InferenceCaseOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    hospital_id: str
    hospital_code: str | None = None
    created_by: str
    case_label: str
    patient_ref: str | None = None
    status: str
    progress: int
    progress_stage: str
    progress_message: str
    model_round_id: int
    model_weight_hash: str | None = None
    available_modalities: list[str] = Field(default_factory=list)
    modality_mask: list[float]
    has_prediction: bool = False
    metrics_json: dict[str, Any] | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class LocalTrainingSampleOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    hospital_id: str
    source_case_id: str | None = None
    label_source: str
    slice_count: int
    tumor_slice_count: int
    modality_mask: list[float]
    created_at: datetime
