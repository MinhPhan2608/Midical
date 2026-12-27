export type UserRole = 'NETWORK_ADMIN' | 'HOSPITAL_ADMIN' | 'DOCTOR'

export interface User {
  id: string
  email: string
  full_name: string
  role: UserRole
  hospital_id: string | null
  hospital_code: string | null
  hospital_name: string | null
  is_active: boolean
  created_at: string
}

export interface TokenResponse {
  access_token: string
  token_type: string
  user: User
}

export interface Hospital {
  id: string
  hospital_code: string
  name: string
  status: 'PENDING' | 'APPROVED' | 'ACTIVE' | 'SUSPENDED' | 'REJECTED'
  grpc_endpoint: string
  modality_mask: number[]
  pubkey_hex: string | null
  spawn_mode: 'GENESIS' | 'LOCAL_MANAGED' | 'EXTERNAL'
  managed_pid: number | null
  credit_score: number
  data_dir: string | null
  notes: string | null
  sample_count: number
  created_at: string
}

export interface NodeConfigBundle {
  hospital_code: string
  grpc_endpoint: string
  bootstrap_peer: string
  pubkey_hex: string
  privkey_hex: string
  modality_mask: number[]
  cli_command: string
  docker_compose_snippet: string
}

export interface LiveNodeStatus {
  hospital_code: string
  name: string
  grpc_endpoint: string
  spawn_mode: string
  status: string
  online: boolean
  committed_round: number
  current_round: number
  current_view: number
  current_phase: string
  agg_method: string
  zkp_backend: string
  run_mode: string
  credit_score: number
  modality_mask: number[]
  latest_block_hash: string
  latest_global_weight_hash: string
  local_dataset_count: number
  round_in_progress: boolean
  last_error: string
  bytes_sent?: number
  bytes_received?: number
  last_train_loss?: number
  connected_peers?: number
  uptime_seconds?: number
}

export interface AdminNodeTelemetryRow {
  hospital_code: string
  name: string
  grpc_endpoint: string
  spawn_mode: string
  online: boolean
  connection_status: string
  connected_peers: number
  total_peers: number
  tx_mb: number
  rx_mb: number
  total_bandwidth_mb: number
  committed_round: number
  weight_hash: string
  weight_sync_status: 'SYNCED' | 'BEHIND' | 'OFFLINE'
  last_train_loss: number
  credit_score: number
  current_phase: string
  local_dataset_count: number
  uptime_seconds: number
}

export interface AdminRoundMetricRow {
  round_id: number
  agg_method: string
  proposer_id: string
  avg_train_loss: number
  valid_participants: number
  slashed_count: number
  new_peers_count: number
  bytes_exchanged_mb: number
  round_duration_sec: number
  zkp_verified: boolean
  zkp_backend: string
  global_weight_hash: string
  block_hash: string
  qc_signatures: number
}

export interface AdminNetworkTelemetry {
  online_nodes: number
  total_nodes: number
  bft_n: number
  bft_f: number
  quorum_size: number
  latest_committed_round: number
  latest_global_weight_hash: string
  total_network_tx_mb: number
  total_network_rx_mb: number
  inference_service_ok: boolean
  inference_device: string
  node_rows: AdminNodeTelemetryRow[]
  round_rows: AdminRoundMetricRow[]
}

export interface SwarmStatus {
  total_registered: number
  online_nodes: number
  bft_n: number
  bft_f: number
  quorum_size: number
  latest_committed_round: number
  latest_block_hash: string
  latest_global_weight_hash: string
  round_in_progress: boolean
  inference_service_ok: boolean
  inference_device: string
  nodes: LiveNodeStatus[]
}

export interface GlobalModelVersion {
  round_id: number
  label: string
  agg_method: string
  proposer_id: string
  block_hash: string
  global_weight_hash: string
  participants_count: number
  timestamp: number | null
}

export interface LedgerBlockData {
  round_id: number
  view_number: number
  prev_block_hash?: string
  proposer_id: string
  agg_method: string
  global_weight_hash: string
  included_commitments: Array<{
    hospital_id: string
    commitment_ci: string
    nonce: string
    view_number?: number
  }>
  slash_records: Array<{
    hospital_id: string
    reason: string
    failed_view?: number
  }>
  credit_scores: Record<string, number>
  leader_window?: string[]
  new_peers?: Array<{
    hospital_id: string
    endpoint: string
    modality_mask: number[]
  }>
  timestamp?: number
}

export interface LedgerRecord {
  block_hash: string
  block: LedgerBlockData
  commit_qc: {
    phase: string
    round_id: number
    view_number: number
    block_hash: string
    signatures: Record<string, string>
  } | null
}

export interface InferenceMetrics {
  round_id: number
  verified_weight_hash: string
  device: string
  modality_mask: number[]
  orig_shape_xyz: number[]
  voxel_spacing_mm: number[]
  wt_cm3: number
  tc_cm3: number
  et_cm3: number
  ed_cm3: number
  nc_cm3: number
  wt_voxels: number
  tc_voxels: number
  et_voxels: number
  total_slices: number
  tumor_slice_range: number[]
  elapsed_seconds: number
}

export interface InferenceCase {
  id: string
  hospital_id: string
  hospital_code: string | null
  created_by: string
  case_label: string
  patient_ref: string | null
  status: 'DRAFT' | 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED'
  progress: number
  progress_stage: string
  progress_message: string
  model_round_id: number
  model_weight_hash: string | null
  available_modalities: string[]
  modality_mask: number[]
  has_prediction: boolean
  metrics_json: InferenceMetrics | null
  error_message: string | null
  created_at: string
  completed_at: string | null
}

export interface LocalTrainingSample {
  id: string
  hospital_id: string
  source_case_id: string | null
  label_source: string
  slice_count: number
  tumor_slice_count: number
  modality_mask: number[]
  created_at: string
}
