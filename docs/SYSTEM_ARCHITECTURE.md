# Tài liệu Kiến trúc & Vận hành Hệ thống Pure-P2P Blockchain Hospital Swarm Learning (`ai-module`)

Tài liệu này mô tả chi tiết thiết kế, luồng xử lý, giao thức đồng thuận **Basic 3-Phase HotStuff BFT**, hệ thống **Zero-Knowledge Proof (Halo2 / EZKL)** cho cả 4 kịch bản tổng hợp trọng số (**OPCM**, **FedAvg**, **FedProx**, **Fed-TIES**), cùng toàn bộ hướng dẫn vận hành và kiểm thử dựa trên mã nguồn thực tế trong `ai-module/`.

> [!NOTE]
> Tài liệu thiết kế khung ban đầu nằm tại [p2p_implementation.md](file:///Users/phanducminh/Doc/SE374/docs/p2p_implementation.md). Tài liệu hiện tại phản ánh chính xác mã nguồn triển khai thực tế của hệ thống Pure-P2P sau khi loại bỏ Tracker trung tâm và bổ sung đầy đủ `FedProx` cùng `Fed-TIES` + `LeaderTIESVerifyCircuit`.

---

## 1. Tổng quan Kiến trúc Hệ thống

Hệ thống thực thi mạng **Swarm Learning phi tập trung hoàn toàn (Zero Central Tracker)** cho bài toán phân đoạn khối u não đa chuỗi xung MRI (`DenseUNet2DFoundation`, 8 kênh đầu vào, 4 lớp phân đoạn), kết hợp:

1. **Tách biệt Mặt phẳng Dữ liệu và Mặt phẳng Điều khiển (Control–Data Plane Separation)**:
   - **Off-chain Data Plane (`gRPC / HTTP2 Streaming`)**: Truyền tải tensor cập nhật $\Delta w_i$ và trọng số toàn cục $W_{\text{global}}^{(r)}$ theo từng chunk `1 MiB` (`CHUNK_SIZE_BYTES = 1048576`), không giới hạn kích thước thông điệp (`grpc.max_send_message_length = -1`, `grpc.max_receive_message_length = -1`), kèm biên nhận không thể chối bỏ **`SignedReceipt`**.
   - **On-chain Control Plane (`Basic 3-Phase HotStuff + Ledger JSONL`)**: Chỉ lưu trữ siêu dữ liệu gọn nhẹ (mã băm `SHA-256` trọng số toàn cục, bằng chứng ZKP $\pi_{\text{aggr}}$, danh sách cam kết `included_commitments`, `slash_records`, `credit_scores`, `leader_window`, và `QuorumCertificate`).
2. **Mạng BFT 4 Bệnh viện Mặc định ($n = 4, f = 1, \text{Quorum} = 2f + 1 = 3$)**:
   - `hospital_brats2020` (`127.0.0.1:50051`, mặt nạ `[1, 1, 1, 1]` — đủ FLAIR, T1, T1ce, T2)
   - `hospital_brats2021` (`127.0.0.1:50052`, mặt nạ `[0, 1, 1, 0]` — thiếu FLAIR & T2)
   - `hospital_brats2022` (`127.0.0.1:50053`, mặt nạ `[1, 0, 1, 1]` — thiếu T1)
   - `hospital_peds_ssa` (`127.0.0.1:50054`, mặt nạ `[1, 1, 1, 0]` — thiếu T2)

```mermaid
flowchart TB
    subgraph Control["On-Chain Control Plane (Basic 3-Phase HotStuff BFT)"]
        HS["BasicHotStuffStateMachine<br/>PREPARE -> PRE_COMMIT -> COMMIT -> DECIDE"]
        ELEC["Weighted Round Robin Election<br/>SHA256 Lottery + Sliding Window"]
        PACE["Pacemaker View-Change<br/>NEW_VIEW & Anti-Censorship PUBLIC_COMMIT"]
        LEDGER["LedgerStorage (ledger.jsonl)<br/>Block + CommitQC"]
    end

    subgraph Crypto["Cryptographic & ZKP Layer"]
        ED["Ed25519 Signatures & SHA-256 Commitments"]
        CZKP["ClientUpdateVerifyCircuit<br/>Anchor + Recon + L2 Bound"]
        LZKP["LeaderAggregationVerifyCircuit<br/>OPCM / FedAvg / FedProx"]
        TZKP["LeaderTIESVerifyCircuit<br/>10-Check Non-Linear Fed-TIES"]
    end

    subgraph Data["Off-Chain Data Plane & ML Engine"]
        GRPC["gRPC / HTTP2 Streaming (1 MiB Chunks)<br/>SubmitClientUpdate & DownloadGlobalWeight"]
        DL["DenseUNet2DFoundation (8-ch, 44.14M params)<br/>Frozen BatchNorm & Frozen ssl_head"]
        AGG["Aggregators: OPCM / FedAvg / FedProx / Fed-TIES"]
    end

    DL -->|"Delta Weights + Modality Mask"| CZKP
    CZKP -->|"Client ZKP + Delta Chunks"| GRPC
    GRPC -->|"SignedReceipt"| PACE
    GRPC -->|"Valid Deltas"| AGG
    AGG -->|"OPCM / FedAvg / FedProx"| LZKP
    AGG -->|"Fed-TIES"| TZKP
    LZKP --> HS
    TZKP --> HS
    ELEC --> HS
    PACE --> HS
    ED --> HS
    HS --> LEDGER
```

### Cấu trúc Runtime trong `ai-module/`

| Thành phần | Tệp tin chính | Vai trò |
| :--- | :--- | :--- |
| **Deep Learning Core** | [denseunet_foundation.py](file:///Users/phanducminh/Doc/SE374/ai-module/dl_core/denseunet_foundation.py) | Kiến trúc `DenseUNet2DFoundation`, training cục bộ (gồm `FedProx`), hash `SHA-256` tất định, serialize & Fiat-Shamir coordinate projection |
| **Merging Engine** | [opcm.py](file:///Users/phanducminh/Doc/SE374/ai-module/dl_core/opcm.py) | `opcm_project_matrix`, `federated_opcm_aggregate`, và bộ điều phối `aggregate_trainable_deltas` (`opcm`, `fedavg`, `fedprox`, `fed_ties`) |
| **Latency Profiler** | [profiler.py](file:///Users/phanducminh/Doc/SE374/ai-module/dl_core/profiler.py) | `DynamicPacingProfiler`, `update_ema_latency` ($\gamma = 0.75$), `calculate_percentile_deadline` ($P_{85}$, $\beta = 0.25$) |
| **Consensus & Ledger** | [block.py](file:///Users/phanducminh/Doc/SE374/ai-module/consensus/block.py), [hotstuff.py](file:///Users/phanducminh/Doc/SE374/ai-module/consensus/hotstuff.py), [election.py](file:///Users/phanducminh/Doc/SE374/ai-module/consensus/election.py), [crypto.py](file:///Users/phanducminh/Doc/SE374/ai-module/consensus/crypto.py), [genesis_init.py](file:///Users/phanducminh/Doc/SE374/ai-module/consensus/genesis_init.py) | `GenesisConfig`, `Block`, `QuorumCertificate`, `LedgerStorage`, `BasicHotStuffStateMachine`, `elect_leader_weighted_round_robin`, Ed25519 domain-separated builders, khởi tạo genesis & keyring |
| **Zero-Knowledge Proofs** | [circuits.py](file:///Users/phanducminh/Doc/SE374/ai-module/zkp/circuits.py), [zkp_manager.py](file:///Users/phanducminh/Doc/SE374/ai-module/zkp/zkp_manager.py) | 3 mạch PyTorch/ONNX/Halo2 (`ClientUpdateVerifyCircuit`, `LeaderAggregationVerifyCircuit`, `LeaderTIESVerifyCircuit`), biên dịch & xác thực BN254 (`backend="ezkl"` và `"fast"`) |
| **P2P gRPC Node & Proto** | [hospital_swarm_node.py](file:///Users/phanducminh/Doc/SE374/ai-module/network/p2p_node/hospital_swarm_node.py), [swarm_fl.proto](file:///Users/phanducminh/Doc/SE374/ai-module/network/protos/swarm_fl.proto) | Vòng đời 5 pha của node bệnh viện (`HospitalSwarmNode`), RPC streaming & HotStuff consensus dispatcher |
| **Khởi chạy & Kiểm thử** | [run_swarm.sh](file:///Users/phanducminh/Doc/SE374/run_swarm.sh), [docker-compose.yaml](file:///Users/phanducminh/Doc/SE374/docker-compose.yaml), [Dockerfile](file:///Users/phanducminh/Doc/SE374/ai-module/Dockerfile), [tests/](file:///Users/phanducminh/Doc/SE374/ai-module/tests) | Script chạy cụm local/Docker và bộ kiểm thử `test_dl_core.py`, `test_swarm_network.py`, `test_e2e_swarm_round.py` |

---

## 2. Kiến trúc Mô hình Y tế & Chuẩn hóa Trọng số (`dl_core`)

### 2.1. `DenseUNet2DFoundation` & Quy tắc bất biến khi train liên viện
- **Cấu hình mặc định** (`build_denseunet_foundation`): `in_channels = 8` (4 kênh MRI `[FLAIR, T1, T1ce, T2]` nhân mặt nạ khả dụng rồi ghép 4 kênh mặt nạ nhị phân `[m_0, m_1, m_2, m_3]`), `num_classes = 4` (`[BG, ET, NC, OE]`), `features = (48, 96, 192, 384)`, `bottleneck = 768`, `dropout = 0.20`, `freeze_bn_stats = True`.
- **Đóng băng BatchNorm & `ssl_head` (`_enforce_frozen_invariants`)**:
  - Phương thức `model.train()` luôn giữ mọi lớp `nn.modules.batchnorm._BatchNorm` ở trạng thái `.eval()` và đặt `requires_grad = False` cho toàn bộ `ssl_head`.
  - Hàm `is_trainable_param_key(key, tensor)` chỉ chấp nhận tensor kiểu floating-point không chứa `running_mean`, `running_var`, `num_batches_tracked`, và không thuộc `ssl_head.`. Nhờ đó, phần đóng băng giữ nguyên bit-identical qua mọi vòng và không tốn băng thông truyền gRPC.

### 2.2. Huấn luyện cục bộ (`train_hospital_local_step`)
- **Chế độ `simulate` / `deploy`**:
  - `simulate`: mô phỏng độ trễ GPU khác nhau giữa các bệnh viện (`sim_sleep_seconds`) và train bằng dữ liệu phantom 8 kênh có cấu trúc theo `hospital_id:round_id`.
  - `deploy`: đọc slice từ `*_image.npy` / `*_seg.npy` trong `data_dir` (fallback về phantom nếu thư mục trống).
- **Proximal Term cho `FedProx`**:
  - Khi `fedprox_mu > 0.0` (chỉ bật khi node chạy `--agg-method fedprox`, mặc định `0.02`), hàm mất mát tại mỗi bước tối ưu `AdamW` (`lr=1e-4`, `weight_decay=1e-4`, `clip_grad_norm_(max_norm=1.0)`) cộng thêm:
    $$\mathcal{L}_{\text{local}} = \text{CrossEntropy}(\hat{y}, y) + \frac{\mu}{2} \sum_{k \in \text{trainable}} \|w_k - w_k^{\text{global}}\|_2^2$$
- **Safety L2 Clipping**: Nếu chuẩn tổng thể $\|\Delta\|_2 > \text{max\_delta\_l2}$ (mặc định bằng $0.6 \sqrt{\tau^2}$ ở node trung thực), delta được co giãn về $0.95 \cdot \text{max\_delta\_l2}$ để tránh vô tình vượt ngưỡng anti-poisoning của ZKP.

### 2.3. Băm Tất định & Chiếu Tọa độ Fiat-Shamir
- **`compute_deterministic_weight_hash(state_dict)`**: Duyệt các key theo thứ tự từ điển tăng dần (`sorted(state_dict.keys())`), đưa vào `SHA-256` gồm: tên key UTF-8, chuỗi tuple kích thước `str(tuple(shape))`, và bytes thô chuẩn little-endian (`<f4` cho float, `<i8` cho int). Đảm bảo hai máy khác kiến trúc/CPU luôn sinh ra cùng một hash `global_weight_hash`.
- **`extract_fiat_shamir_projection(tensor_dict, seed_material, proj_dim)`**:
  - Lấy seed công khai của vòng từ block đã commit liền trước: `seed_material = "FIAT_SHAMIR_PROJ_V1:{prev_block_hash}:{round_id}"`.
  - Ưu tiên lấy tối đa `proj_dim // 2` tọa độ từ các tầng decoder/head (`seg_head`, `dec1`, `dec2`) bằng bộ sinh số giả ngẫu nhiên `np.random.default_rng(sha256_prefix)` và phần còn lại trải đều qua các tensor trainable khác.
  - **Tính chất mật mã then chốt**: Vì phép trích mẫu theo tập chỉ số cố định $S$ ($|S| = \text{proj\_dim}$, mặc định `64` khi deploy / `16` trong E2E test) là phép chiếu tọa độ **không trộn chéo giữa các chiều**:
    1. Với **OPCM / FedAvg / FedProx** (tổng hợp tuyến tính):
       $$\Pi_S\!\left(w_{\text{prev}} + \sum_i \alpha_i d_i\right) = \Pi_S(w_{\text{prev}}) + \sum_i \alpha_i \Pi_S(d_i)$$
    2. Với **Fed-TIES** (Bước 2 bầu dấu & Bước 3 tái chuẩn hóa mẫu số độc lập trên từng tọa độ $j$):
       $$\Pi_S(\Delta_{\text{TIES}}) = \text{TIES\_Step2\_3}\!\left(\{\Pi_S(\text{trim}_i)\}_{i=1}^N,\, \{w_i\}_{i=1}^N\right)$$
       Do đó mọi ràng buộc đại số kiểm chứng trên không gian chiếu $D$-chiều đều khớp chính xác với tính toán trên toàn bộ 44.14M tham số!

---

## 3. Luồng Hoạt động Hệ thống 5 Pha (HotStuff BFT + ZKP)

Mỗi node bệnh viện chạy vòng lặp `HospitalSwarmNode.execute_round(round_id)` qua 5 pha đồng bộ theo từng training round $R$:

```mermaid
sequenceDiagram
    autonumber
    participant C as "Honest Client Hospital"
    participant B as "Other Replicas (f=1)"
    participant L as "Round Leader (V=0)"

    Note over C,L: "Phase 0: SyncBlocks + DownloadGlobalWeight + Weighted Round Robin Election"
    C->>C: "Phase 1: train_hospital_local_step() + generate_client_proof() -> C_i"
    C->>L: "SubmitClientUpdate (gRPC 1 MiB Stream + ClientUpdateMeta + Ed25519 Sig)"
    L->>L: "Verify Sig + C_i + EMA Pacing Update"
    L-->>C: "SignedReceipt (Ed25519 Sig of Leader)"
    C->>B: "Broadcast PUBLIC_COMMIT(round_id, C_i, sha256(zkp)) [Anti-Censorship]"

    Note over L: "Phase 2 Close (All N arrived OR T_collect P85*1.25 expired)"
    L->>L: "Phase 3: verify_client_proof() -> Slash (Poison -20 / BadZKP -15)"
    L->>L: "aggregate_trainable_deltas(opcm|fedavg|fedprox|fed_ties)"
    L->>L: "generate_leader_proof() OR generate_leader_ties_proof() -> Build Block R"

    Note over C,L: "Phase 4: Basic 3-Phase HotStuff"
    L->>B: "PREPARE (Block R)"
    L->>C: "PREPARE (Block R)"
    C->>C: "4-Step Audit (Sig/SafeNode + Leader ZKP + Anti-Censorship + Anti-Framing)"
    C-->>L: "PREPARE_VOTE (Ed25519 Sig)"
    B-->>L: "PREPARE_VOTE (Ed25519 Sig)"
    L->>L: "Quorum 2f+1 -> Form PrepareQC"
    L->>C: "PRE_COMMIT (PrepareQC) [Sets locked_qc]"
    L->>B: "PRE_COMMIT (PrepareQC)"
    C-->>L: "PRE_COMMIT_VOTE"
    B-->>L: "PRE_COMMIT_VOTE"
    L->>L: "Quorum 2f+1 -> Form PreCommitQC"
    L->>C: "COMMIT (PreCommitQC)"
    L->>B: "COMMIT (PreCommitQC)"
    C-->>L: "COMMIT_VOTE"
    B-->>L: "COMMIT_VOTE"
    L->>L: "Quorum 2f+1 -> Form CommitQC"
    L->>C: "DECIDE (Block R + CommitQC)"
    L->>B: "DECIDE (Block R + CommitQC)"

    Note over C,L: "Post-Commit: Append ledger.jsonl + DownloadGlobalWeight(R) + Save global_round_R.pt"
```

### Chi tiết từng Pha

#### Pha 0: Đồng bộ Sổ cái, Kiểm tra Trọng số & Bầu chọn Leader
1. Gọi `_sync_missing_blocks_from_peers()` qua RPC `SyncBlocks` từ round `tip.round_id + 1`. Mỗi bản ghi đồng bộ chỉ được nạp nếu chứa `CommitQC` (`phase == "COMMIT"`) hợp lệ với tối thiểu `quorum` chữ ký Ed25519 và nối tiếp đúng `prev_block_hash`.
2. Reset máy trạng thái `BasicHotStuffStateMachine.reset_for_round(round_id)` (`cur_view = 0`, xoá các QC tạm của vòng trước).
3. Kiểm tra `compute_deterministic_weight_hash(self.current_global_weights) == last_block.global_weight_hash`. Nếu lệch (node tụt hậu/mới khởi động lại), tải lại qua RPC `DownloadGlobalWeight` từ `last_block.proposer_id` (hoặc các peer dự phòng) và kiểm tra lại SHA-256 trước khi ghi nhận.
4. Tính `proj_seed = "FIAT_SHAMIR_PROJ_V1:{last_block.compute_hash()}:{round_id}"` và chiếu `w_prev_proj = extract_fiat_shamir_projection(...)`.
5. **Bầu chọn Leader tất định (`elect_leader_weighted_round_robin`)**: Không cần trao đổi mạng!
   - Tập hợp các node có `credit_scores[nid] > 0`.
   - Tại `round_id == 1, view_number == 0`, chọn `genesis.initial_leader_id` nếu còn credit dương.
   - Ở `view_number == 0` của các vòng sau: loại bỏ các node vừa làm Leader nằm trong `leader_window` (mặc định cửa sổ trượt `leader_window_size = 2`). Nếu tất cả đều nằm trong window thì fallback về toàn bộ `positive_nodes`.
   - Bốc thăm tất định theo trọng số tín nhiệm: mỗi ứng viên có trọng số nguyên $w_i = \max(1, \text{round}(\text{credit}_i \times 100))$, tính vé `int(SHA256(f"{prev_block_hash}:{round_id}:{view_number}"), 16) % sum(w)`.
   - Khi xảy ra View-Change (`view_number > 0`): hàm tái lập lại Leader của tất cả các view thất bại trước đó (`0 .. view_number - 1`) trong cùng round để **loại khỏi danh sách ứng viên**, ngăn Leader lỗi tự bầu lại chính mình.

#### Pha 1: Huấn luyện Cục bộ & Tạo Client ZKP
1. Gọi `train_hospital_local_step(...)` (truyền `fedprox_mu = self.fedprox_mu` nếu `agg_method == "fedprox"`, ngược lại `0.0`).
2. Tính `delta_proj` và `local_proj` dưới cùng `proj_seed`.
3. Tuần tự hóa `delta_sd` thành `delta_bytes` (`serialize_tensor_dict`), sinh `nonce = os.urandom(16).hex()`, tính cryptographic commitment:
   $$C_i = \text{SHA256}(\text{delta\_bytes} \parallel \text{b":"} \parallel \text{nonce})$$
4. Sinh bằng chứng ZKP của client bằng `zkp.generate_client_proof(...)` và cache vào `my_round_update_cache[round_id]` để nếu phải đổi Leader (`V -> V + 1`) thì client **không cần train lại**.

#### Pha 2: Truyền Tải Off-Chain, Cấp `SignedReceipt` & Chống Kiểm duyệt (`PUBLIC_COMMIT`)
1. Client mở stream gRPC `SubmitClientUpdate`: chunk 0 chứa `ClientUpdateMeta` (kèm chữ ký Ed25519 trên `canonical_client_update_msg`, `C_i`, `nonce`, `zkp_proof_client`, `train_seconds`), các chunk sau chứa từng mảnh `1 MiB` của `delta_bytes`.
2. Trên Leader (Server):
   - Từ chối nếu cửa sổ `(round_id, view_number)` đã đóng (`closed_rv`).
   - Kiểm tra chữ ký Ed25519 của client, kiểm tra lại `compute_delta_commitment(raw_delta_bytes, meta.nonce) == meta.commitment_ci`, giải mã `deserialize_tensor_dict`.
   - Cập nhật thời gian kỳ vọng EMA của client: `update_ema_latency(prev_ema, train_seconds, gamma=0.75)`.
   - Ký và trả về **`SignedReceipt`** (`canonical_receipt_msg`, gồm `accepted=True`, `timestamp_ms`, `leader_signature`).
3. Client kiểm tra chữ ký `SignedReceipt` của Leader, lưu vào `hotstuff.my_receipts[(round_id, view_number)]`. Đồng thời (nếu là node trung thực `byzantine_mode == "none"`), broadcast thông điệp gọn nhẹ **`PUBLIC_COMMIT`** (`canonical_public_commit_msg(round_id, hospital_id, C_i, sha256(zkp_bytes))`) tới toàn mạng. Cơ chế này ngăn Leader âm thầm ém biên nhận hoặc vứt bỏ cập nhật của bệnh viện trung thực.
4. Leader đợi đến khi thu đủ tất cả $N$ node hoặc hết ngưỡng thời gian động $T_{\text{collect}} = \max(\text{t\_collect\_default},\, P_{85}(\{\hat{T}_k\}) \times 1.25)$ (khi đã quan sát $\ge 2$ client).

#### Pha 3: Kiểm chứng Client ZKP, Slashing & Tổng hợp Trọng số
1. Với mỗi submission trong `submissions_by_rv[(round_id, view_number)]`, Leader tính `c_delta_proj = extract_fiat_shamir_projection(sub["delta_sd"], proj_seed, proj_dim)` và gọi `zkp.verify_client_proof(...)`.
   - **Nếu đạt**: đưa vào `valid_deltas` và `included_commitments`.
   - **Nếu thất bại**: đưa vào `slash_records` với `reason` (`MODEL_POISONING` hoặc `INVALID_ZKP_OR_REPLAY`) và **bắt buộc đính kèm `evidence`** gồm `view_number`, `base_weight_hash`, `commitment_ci`, `nonce`, và **`client_sig_hex`** gốc do chính client đó ký.
2. Nếu số cập nhật hợp lệ `< quorum` (`< 3` với $n=4$), Leader dừng đề xuất để Pacemaker kích hoạt View-Change.
3. Gọi `aggregate_trainable_deltas(...)` theo `self.agg_method` (`opcm`, `fedavg`, `fedprox`, hoặc `fed_ties`), thu được `new_global_sd`, `eff_deltas`, `agg_weights`, và `agg_stats`.
4. Tính `new_global_hash = compute_deterministic_weight_hash(new_global_sd)`, chiếu `w_next_proj`.
5. Sinh bằng chứng ZKP phía Leader:
   - `fed_ties`: `self.zkp.generate_leader_ties_proof(...)`
   - `opcm` / `fedavg` / `fedprox`: `self.zkp.generate_leader_proof(...)`
6. Tính trạng thái quản trị mới bằng `compute_updated_governance_state(...)` và đóng gói vào `Block`, ký `proposer_sig_hex` trên `block.compute_hash()`.

#### Pha 4: Đồng thuận Basic 3-Phase HotStuff & Pacemaker View-Change
```mermaid
stateDiagram-v2
    [*] --> PREPARE_WAIT: "Leader broadcasts PREPARE(Block R)"
    PREPARE_WAIT --> PRE_COMMIT_WAIT: "2f+1 PREPARE_VOTE -> PrepareQC (locked_qc = PrepareQC)"
    PRE_COMMIT_WAIT --> COMMIT_WAIT: "2f+1 PRE_COMMIT_VOTE -> PreCommitQC"
    COMMIT_WAIT --> DECIDED: "2f+1 COMMIT_VOTE -> CommitQC & Broadcast DECIDE"
    PREPARE_WAIT --> VIEW_CHANGE: "Audit Fails OR Pacemaker Timeout"
    PRE_COMMIT_WAIT --> VIEW_CHANGE: "Pacemaker Timeout"
    COMMIT_WAIT --> VIEW_CHANGE: "Pacemaker Timeout"
    VIEW_CHANGE --> PREPARE_WAIT: "2f+1 NEW_VIEW -> V = V+1 & New Elected Leader"
    DECIDED --> [*]
```

- **Kiểm duyệt Block tại mỗi Replica (`register_and_audit_proposal` — 4 bước bắt buộc trước khi gửi `PREPARE_VOTE`)**:
  1. **Danh tính, Chữ ký, Equivocation & SafeNode**:
     - `block.proposer_id == get_expected_leader(r, v, last_committed_block)` và `block.prev_block_hash == last_committed_block.compute_hash()`.
     - Verify Ed25519 `proposer_sig_hex`.
     - Chống Leader hai mang (**Equivocation**): nếu cùng `(r, v)` đã từng nhận block khác hash, đưa `(r, v)` vào `equivocated_views` và từ chối vĩnh viễn view đó.
     - Luật **SafeNode**: cho phép vote nếu `locked_qc is None`, hoặc block khớp/kế thừa `locked_qc.block_hash`, hoặc `block.high_qc` hợp lệ ($2f+1$ chữ ký) có `view_number > locked_qc.view_number`.
  2. **Kiểm chứng Leader ZKP & Anchor**:
     - Đối chiếu trực tiếp `block.w_prev_proj` với `true_prev_proj` cục bộ mà Replica tự chiếu từ weight Round $R-1$ (sai số $\le 10^{-3}$). Nếu lệch, lập tức kích hoạt View-Change `w_prev_proj_mismatch`.
     - Kiểm tra `len(block.included_commitments) >= quorum`.
     - Gọi `_verify_leader_block_zkp(block)`: buộc `block.agg_method` khớp `self.agg_method`, sau đó xác thực `verify_leader_ties_proof` (nếu `fed_ties`) hoặc `verify_leader_proof` (nếu `opcm`/`fedavg`/`fedprox`).
  3. **Chống Kiểm duyệt (Anti-Censorship Audit)**:
     - Nếu Replica tự giữ `my_receipts[(r, v)]` (`accepted=True`) nhưng tên mình không có trong `included_commitments` lẫn `slash_records` $\Rightarrow$ phát hiện Leader kiểm duyệt!
     - Tương tự, quét `public_commits[r]`: bất kỳ bệnh viện nào đã broadcast `PUBLIC_COMMIT` hợp lệ nhắm tới Leader đó (hoặc rỗng) mà bị bỏ khỏi cả `included_commitments` lẫn `slash_records` $\Rightarrow$ bác bỏ Block ngay lập tức (`CENSORSHIP DETECTED via PUBLIC_COMMIT`) và kích hoạt `NEW_VIEW(v + 1)`.
  4. **Chống Vu khống (Anti-Framing) & Tính Tất định Quản trị**:
     - Xác thực chữ ký Ed25519 gốc của từng client trong `included_commitments`.
     - Với từng bản ghi trong `slash_records`: nếu `reason == "FAULTY_LEADER"` thì kiểm tra `0 <= failed_view < v` và đúng `get_expected_leader(r, failed_view, ...)`; ngược lại (slash client) **bắt buộc verify chữ ký Ed25519 của chính client bị phạt** trên `evidence` để Leader không thể bịa lý do hạ điểm đối thủ.
     - Tự chạy lại `compute_updated_governance_state` và kiểm tra trùng khớp từng điểm `credit_scores` ($\le 10^{-2}$) và `leader_window`.
- **Tiến trình 3-Phase Quorum**:
  - Thu đủ $2f+1$ `PREPARE_VOTE` $\rightarrow$ `PrepareQC` $\rightarrow$ `PRE_COMMIT` (Replica cập nhật `locked_qc = prepare_qc`).
  - Thu đủ $2f+1$ `PRE_COMMIT_VOTE` $\rightarrow$ `PreCommitQC` $\rightarrow$ `COMMIT`.
  - Thu đủ $2f+1$ `COMMIT_VOTE` $\rightarrow$ `CommitQC` $\rightarrow$ `DECIDE`. Toàn mạng ghi `ledger.jsonl`, tải `DownloadGlobalWeight(R)` nếu chưa có, đối chiếu `SHA-256 == blk.global_weight_hash`, và lưu `checkpoints_out/<hospital_id>/global_round_XX.pt`.
- **Pacemaker View-Change**:
  - Kích hoạt khi Replica bác bỏ `PREPARE` hoặc hết timeout `t_collect_default + t_next_view_margin`.
  - Các node broadcast `NEW_VIEW(target_view = v + 1, failed_leader_id, high_qc)`. Khi đủ $2f+1$ `NEW_VIEW` (hoặc quá `1.5s` chờ thêm), node chuyển sang `cur_view = v + 1`. Client gửi lại `my_round_update_cache[round_id]` cho Leader mới mà không cần train lại; Leader mới sẽ tự động gắn `FAULTY_LEADER` cho các view lỗi `0..v-1`.

### Ma trận Quản trị Uy tín & Trừng phạt (`consensus/block.py`)

| Sự kiện | Hằng số trong Code | Biến động Credit | Ghi chú |
| :--- | :--- | :---: | :--- |
| Cập nhật trung thực được đưa vào Block | `REWARD_HONEST_UPDATE` | **+5.0** | Trần tối đa `MAX_CREDIT_SCORE = 250.0` |
| Trễ hạn không nộp kịp (Straggler) | `PENALTY_STRAGGLER` | **-2.0** | Sàn tối thiểu `1.0` để vẫn có thể tham gia lại |
| ZKP client không hợp lệ / Replay / Đổi anchor | `PENALTY_INVALID_ZKP_OR_REPLAY` | **-15.0** | Cần `evidence` có chữ ký client |
| Tấn công đầu độc gradient ($\|\Delta w\|_2^2 > \tau^2$) | `PENALTY_MODEL_POISONING` | **-20.0** | Sàn `0.0`; mất cơ hội nhận thưởng |
| Leader sập, timeout hoặc kiểm duyệt ở View trước | `PENALTY_FAULTY_LEADER` | **-30.0** | Leader view kế tiếp ghi cho mọi `failed_view` |

---

## 4. Cơ chế Zero-Knowledge Proof (Halo2 / EZKL) & Verify cho Từng Kịch bản Tổng hợp

Hệ thống ZKP trong [circuits.py](file:///Users/phanducminh/Doc/SE374/ai-module/zkp/circuits.py) và [zkp_manager.py](file:///Users/phanducminh/Doc/SE374/ai-module/zkp/zkp_manager.py) hỗ trợ 2 backend:
- **`backend="ezkl"` (Production Halo2 KZG-SNARK)**: Export PyTorch sang ONNX (`opset=14`, `dynamo=False`), sinh settings (`input_visibility="private"`, `output_visibility="public"`, `param_visibility="fixed"`, `input_scale=8`, `param_scale=8`, `scale_rebase_multiplier=1`), tự tính `logrows = max(min_logrows, ceil(log2(num_rows + 256)))`, sinh SRS cục bộ `ezkl.gen_srs`, `ezkl.setup`, `ezkl.prove`, `ezkl.verify`.
- **`backend="fast"`**: Đánh giá trực tiếp mạch PyTorch + băm SHA-256 witness commitments để chạy CI cực nhanh với cùng logic kiểm tra ràng buộc.

### 4.1. Cơ chế Giải mã BN254 Chống Giả mạo (`_decode_halo2_felt_hex_to_float`)
- Trong Halo2 / EZKL, mọi trường public outputs chỉ được đọc từ vector mật mã `proof["instances"][0]` (tuyệt đối bỏ qua `pretty_public_inputs` dạng JSON có thể bị sửa ngoài bằng chứng).
- Mỗi phần tử trường hữu hạn trên đường cong BN254 ($p = \text{BN254\_SCALAR\_MODULUS}$) được EZKL lưu theo thứ tự **32-byte little-endian**.
- Hàm `_decode_halo2_felt_hex_to_float` chuyển `bytes.fromhex(...)` theo `byteorder="little"`; nếu `val > p // 2` thì trừ `p` để khôi phục số âm, rồi chia cho $2^{\text{output\_scale}}$ (`output_scale` đọc từ `settings_obj["model_output_scales"][0]`).
- Hàm `_prune_empty_ezkl_cache_dirs()` chạy trước mỗi lần setup để xóa các thư mục con rỗng trong `$EZKL_REPO_PATH/cache/rangecheck_*` (tránh lỗi OS xoá nhầm file tạm trong `/tmp` khiến EZKL không nạp được bảng lookup).

---

### 4.2. Kịch bản 1: Xác thực Client Update (`ClientUpdateVerifyCircuit`)

**Mạch (`ClientUpdateVerifyCircuit`)**:
- **Private Witnesses**: `w_global_proj` $[1, D]$, `delta_w_proj` $[1, D]$, `w_local_proj` $[1, D]$ — giữ bí mật hoàn toàn cập nhật riêng của bệnh viện trong SNARK.
- **Public Outputs** $[1, D + 2]$:
  1. `pub[:D]` = `w_global_proj` (mỏ neo vòng trước)
  2. `pub[D]` = $\text{recon\_sq\_err} = \sum_{j=1}^D (w_{\text{local}, j} - w_{\text{global}, j} - \Delta w_j)^2$
  3. `pub[D+1]` = $\text{delta\_l2\_sq} = \sum_{j=1}^D \Delta w_j^2$

**Quy trình Verify tại Server (Leader) — `verify_client_proof()`**:
1. Kiểm tra domain-separated binding hash: `SHA256(f"CLIENT_BIND:{round_id}:{hospital_id}:{commitment_ci}:{nonce}")` và đúng `backend`, `round_id`.
2. Xác thực SNARK (`ezkl.verify`) và giải mã `pub_out` độ dài $D + 2$ (`tol = 0.08` với `ezkl`, `tol = 1e-3` với `fast`).
3. **Chống Replay / Sai Anchor**: $\max_j |\text{pub}[j] - w_{\text{expected\_global}, j}| \le \text{tol}$. Nếu sai $\rightarrow$ `INVALID_ZKP_OR_REPLAY` (-15).
4. **Tính nhất quán Delta**: $\text{recon\_sq\_err} \le \text{tol}$. Nếu sai $\rightarrow$ `INVALID_ZKP_OR_REPLAY` (-15).
5. **Chống tráo đổi Payload Off-chain (`witness-payload swap`)**: So sánh `delta_l2_sq` giải mã từ proof với $\sum (\text{actual\_delta\_proj})^2$ rút từ `delta_sd` mà client vừa stream qua gRPC (`abs(actual_l2_sq - delta_l2_sq) <= max(tol, 0.05 * max(1.0, actual_l2_sq))`). Nếu lệch $\rightarrow$ `INVALID_ZKP_OR_REPLAY` (-15).
6. **Chống đầu độc mô hình (`Anti-Poisoning`)**: Nếu `delta_l2_sq > tau_sq + tol` (mặc định `tau_sq = 25.0`, hoặc `4.0`..`16.0` trong test) $\rightarrow$ `MODEL_POISONING` (-20).

---

### 4.3. Kịch bản 2: Tổng hợp Tuyến tính — `OPCM`, `FedAvg`, và `FedProx` (`LeaderAggregationVerifyCircuit`)

Cả 3 thuật toán này đều thỏa mãn tính chất **có thể biểu diễn phép cập nhật toàn cục thành một tổ hợp tuyến tính chung** trên không gian tham số:
$$W_{\text{next}} = W_{\text{prev}} + \sum_{i=1}^K \alpha_i \cdot \Delta_{\text{eff}, i}$$

#### Sự khác biệt của 3 thuật toán trước khi đưa vào mạch ZKP:
1. **`FedAvg` (`--agg-method fedavg`)**:
   - Không biến đổi delta cục bộ: $\Delta_{\text{eff}, i} = \Delta w_i$.
   - Trọng số theo điểm tín nhiệm (hoặc đều nếu không truyền credit):
     $$\alpha_i = \frac{\max(1.0, \text{credit}_i)}{\sum_{m=1}^K \max(1.0, \text{credit}_m)}, \quad \sum \alpha_i = 1$$
2. **`FedProx` (`--agg-method fedprox --fedprox-mu 0.02`)**:
   - Khác biệt nằm ở **bên Client (Phase 1)**: bổ sung proximal penalty $\frac{\mu}{2}\|w - w_{\text{global}}\|_2^2$ trong khi tối ưu cục bộ để kìm drift giữa các bệnh viện thiếu modality.
   - Bên **Server/Leader (Phase 3)**: dùng chính công thức credit-weighted FedAvg ($\Delta_{\text{eff}, i} = \Delta w_i$, $\alpha_i$ theo credit) và dùng chung `LeaderAggregationVerifyCircuit`.
3. **`OPCM` (`--agg-method opcm`)**:
   - Bên **Server/Leader (Phase 3)**, duyệt tuần tự từng bệnh viện hợp lệ (theo `valid_order = sorted(valid_deltas.keys())`):
     - Bệnh viện đầu tiên ($i=1$): $\Delta_{\text{eff}, 1} = \Delta w_1$, $U_{\text{accum}} = \Delta w_1$.
     - Bệnh viện thứ $i \ge 2$: với các tensor trọng số 2D/4D có `min(d_out, d_in) >= 4` và không thuộc head (`seg_head`, `head`, `out.conv`), hàm `opcm_project_matrix` tính SVD rút gọn $U \Sigma V^T = U_{\text{accum}}$, lấy hạng $r_\alpha$ tích lũy đủ ngưỡng năng lượng $\alpha = 0.5$, rồi triệt tiêu thành phần giao thoa chéo:
       $$\Delta_{\text{eff}, i} = \Delta w_i - U_{:,:r_\alpha} \operatorname{diag}\!\big(\operatorname{diag}(U_{:,:r_\alpha}^T \Delta w_i V_{:,:r_\alpha})\big) V_{:,:r_\alpha}^T$$
       và cộng dồn $U_{\text{accum}} \leftarrow U_{\text{accum}} + \Delta_{\text{eff}, i}$.
   - Tính hệ số hiệu chuẩn bảo toàn chuẩn: $\lambda_T = \|U_{\text{accum}}\|_2 / \overline{\|\Delta w_i\|_2}$ (fallback $\lambda_T = 1.0, \alpha_i = 1/K$ nếu norm quá nhỏ), đặt $\alpha_i = 1/\lambda_T$ đồng nhất cho mọi client.

#### Mạch `LeaderAggregationVerifyCircuit` & Quy trình Verify tại Replica (`verify_leader_proof`)
- **Private Witnesses** (không làm lộ $\Delta_{\text{eff}, i}$ hay $\alpha_i$ khi dùng SNARK): `w_prev_proj` $[1, D]$, `client_deltas_proj` $[N_{\max}, D]$, `agg_weights` $[1, N_{\max}]$ (các slot trống $\ge K$ điền 0).
- **Tính trong mạch**:
  $$\Delta_{\text{global}} = \text{agg\_weights} \cdot \text{client\_deltas\_proj}, \quad w_{\text{next\_proj}} = w_{\text{prev\_proj}} + \Delta_{\text{global}}, \quad L_i^2 = \sum_{j=1}^D (\text{client\_deltas\_proj}_{i,j})^2$$
- **Public Outputs** $[1, 2D + N_{\max}]$: `[w_prev_proj, w_next_proj, per_client_l2_sq]`.
- **Kiểm tra tại mỗi Replica (`_verify_leader_block_zkp` + `verify_leader_proof`)**:
  1. Khớp `block.agg_method == self.agg_method` (Leader không được đánh tráo thuật toán).
  2. Khớp binding `SHA256(f"LEADER_BIND:{round_id}:{proposer_id}:{global_weight_hash}")`, đúng `backend`, `active_clients == len(included_commitments)`.
  3. Xác thực EZKL KZG-SNARK & kiểm tra khớp `w_prev_proj` ($\le \text{tol}$) lẫn `w_next_proj` ($\le \text{tol}$); kết hợp bước Audit 2b kiểm tra `w_prev_proj` khớp `true_prev_proj` do Replica tự tính từ weight thực của mình.
  4. Với từng slot $i \in [0, N_{\max}-1]$: nếu $i < \text{active\_clients}$ thì $L_i^2 \le \tau^2 + \text{tol}$ (Leader không được nhét gradient vượt ngưỡng $\tau^2$); nếu là slot padding ($i \ge \text{active\_clients}$) thì $|L_i^2| \le \text{tol}$.

---

### 4.4. Kịch bản 3: Tổng hợp Phi tuyến — `Fed-TIES` (`LeaderTIESVerifyCircuit`)

#### Tại sao phải thiết kế lại mạch ZKP riêng cho `Fed-TIES`?
Thuật toán `Fed-TIES` (`aggregate_trainable_deltas(..., method="fed_ties", top_k=0.25)`) thực hiện 3 bước:
1. **Trim (Cắt tỉa)**: Trên từng tensor của client $i$, chỉ giữ lại $k_{\text{keep}} = \max(1, \lfloor |\text{numel}| \cdot k \rfloor)$ phần tử có $|\Delta|$ lớn nhất (`top_k = 0.25`), phần còn lại đặt bằng $0$ $\rightarrow$ thu được $\tilde{\Delta}_{i}$.
2. **Elect Sign (Bầu dấu theo từng tọa độ)**: Với trọng số chuẩn hóa $w_i = \frac{\max(1, \text{credit}_i)}{\sum_m \max(1, \text{credit}_m)}$:
   $$\gamma_j = \operatorname{sign}\!\left(\sum_{i=1}^K w_i \tilde{\Delta}_{i,j}\right) \in \{-1, 0, +1\}$$
3. **Disjoint Merge (Tái chuẩn hóa mẫu số riêng trên từng tọa độ)**:
   $$a_{i,j} = \mathbb{I}\!\big[\operatorname{sign}(\tilde{\Delta}_{i,j}) = \gamma_j \;\land\; \tilde{\Delta}_{i,j} \neq 0\big], \qquad \Delta_{\text{TIES}, j} = \begin{cases} \dfrac{\sum_i w_i a_{i,j} \tilde{\Delta}_{i,j}}{\sum_i w_i a_{i,j}} & \text{nếu } \gamma_j \neq 0 \\ 0 & \text{nếu } \gamma_j = 0 \end{cases}$$

Vì mẫu số $\text{denom}_j = \sum_i w_i a_{i,j}$ và tập người tham gia đồng thuận $a_{i,j}$ **thay đổi độc lập ở từng tọa độ $j$**, nên **không tồn tại** một vector $\alpha \in \mathbb{R}^K$ chung nào để biểu diễn dưới dạng tuyến tính $\alpha \cdot \Delta$ như `LeaderAggregationVerifyCircuit`.

#### Thiết kế đại số của `LeaderTIESVerifyCircuit` (không chia, không lookup vượt chuẩn, `logrows >= 15`)
Mạch nhận 7 private inputs:
- `w_prev_proj` $[1, D]$
- `raw_deltas_proj` $[N_{\max}, D]$ (delta gốc trước khi trim)
- `trimmed_deltas_proj` $[N_{\max}, D]$ (delta sau khi trim $\tilde{\Delta}$)
- `agree_mask` $[N_{\max}, D]$ ($a_{i,j}$)
- `elected_sign` $[1, D]$ ($\gamma_j$)
- `client_weights` $[1, N_{\max}]$ ($w_i$)
- `delta_ties_proj` $[1, D]$ (bước cập nhật $\Delta_{\text{TIES}}$ cam kết bởi Leader)

Dùng hàm trị tuyệt đối mượt bậc 1 thân thiện với Halo2: $\text{abs}(x) = \text{relu}(x) + \text{relu}(-x)$. Mạch tính `per_client_l2_sq` trên `raw_deltas_proj` và **10 tổng kiểm tra đại số (`NUM_CHECKS = 10`, tất cả đều phải $\approx 0$)**:

| Chỉ số | Tên ràng buộc | Biểu thức đại số trong `LeaderTIESVerifyCircuit` | Ý nghĩa mật mã & Tấn công bị chặn |
| :---: | :--- | :--- | :--- |
| `0` | `c_trim` | $\sum_{i,j} \big|\tilde{\Delta}_{i,j} \cdot (\Delta^{\text{raw}}_{i,j} - \tilde{\Delta}_{i,j})\big|$ | Ép $\tilde{\Delta}_{i,j} \in \{0, \Delta^{\text{raw}}_{i,j}\}$ — chặn Leader bịa đặt giá trị ngoài delta client gửi |
| `1` | `c_agree_bin` | $\sum_{i,j} \big|a_{i,j}(1 - a_{i,j})\big|$ | Ép mặt nạ đồng thuận là nhị phân $a_{i,j} \in \{0, 1\}$ |
| `2` | `c_sign_tern` | $\sum_j \big|\,|\gamma_j| (1 - |\gamma_j|)\,\big|$ | Ép dấu bầu chọn chỉ thuộc tập tam giá $\gamma_j \in \{-1, 0, +1\}$ |
| `3` | `c_sign_dir` | $\sum_j \text{relu}\!\big(-(\gamma_j \cdot \sum_i w_i \tilde{\Delta}_{i,j})\big)$ | Chặn lật dấu $\gamma_j$ ngược hướng tổng trọng số ($\gamma_j \cdot \text{weighted\_sum}_j \ge 0$) |
| `4` | `c_sign_zero` | $\sum_j \big|(1 - |\gamma_j|) \cdot \sum_i w_i \tilde{\Delta}_{i,j}\big|$ | Nếu $\gamma_j = 0$ thì tổng có trọng số bắt buộc phải bằng $0$ |
| `5` | `c_agree_omit` | $\sum_{i,j} (1 - a_{i,j}) \cdot \text{relu}(\gamma_j \tilde{\Delta}_{i,j})$ | Chặn Leader cố ý bỏ sót ($a_{i,j}=0$) một client có cập nhật cùng dấu ($\gamma_j \tilde{\Delta}_{i,j} > 0$) |
| `6` | `c_agree_oppose` | $\sum_{i,j} a_{i,j} \cdot \text{relu}(-\gamma_j \tilde{\Delta}_{i,j})$ | Chặn đưa client ngược dấu vào nhóm đồng thuận ($a_{i,j}=1$ khi $\gamma_j \tilde{\Delta}_{i,j} < 0$) |
| `7` | `c_agree_zero_g` | $\sum_{i,j} \big|a_{i,j} (1 - |\gamma_j|)\big|$ | Khi $\gamma_j = 0$, mọi $a_{i,j}$ bắt buộc bằng $0$ |
| `8` | `c_ties_eq` | $\sum_j \big|\text{denom}_j \cdot \Delta_{\text{TIES}, j} - \text{numer}_j\big|$ | **Nhân chéo tránh phép chia** ($\text{denom}_j = \sum_i w_i a_{i,j}$, $\text{numer}_j = \sum_i w_i a_{i,j} \tilde{\Delta}_{i,j}$), ép đúng công thức TIES |
| `9` | `c_ties_zero` | $\sum_j \big|(1 - |\gamma_j|) \cdot \Delta_{\text{TIES}, j}\big|$ | Ép $\Delta_{\text{TIES}, j} = 0$ tại tọa độ triệt tiêu dấu ($\gamma_j = 0$) |

- **Public Outputs** $[1, 2D + 2N_{\max} + 10]$: `[w_prev_proj, w_next_proj, per_client_l2_sq, client_weights, checks]`.
- **Kiểm tra tại mỗi Replica (`verify_leader_ties_proof`)**:
  1. Kiểm tra binding `SHA256(f"LEADER_TIES_BIND:{round_id}:{proposer_id}:{global_weight_hash}")`, `circuit == "leader_ties"`, đúng `backend`, `active_clients`.
  2. Verify EZKL SNARK (`leader_ties_n{N}_d{D}`, tự chọn `logrows >= 15`) và giải mã `pub_out`.
  3. Khớp `w_prev_proj` và `w_next_proj` ($\le \text{tol}$, trong đó `tol = 0.08` với `ezkl`, `1e-3` với `fast`).
  4. Kiểm tra chống đầu độc trên từng `raw_deltas`: `norms_sq[i] <= tau_sq + tol` với $i < \text{active}$, và `abs(norms_sq[i]) <= tol` với slot padding.
  5. Kiểm tra tính hợp lệ của trọng số bệnh viện: `client_weights[i] >= -tol` (không âm), slot padding `== 0`, và $\big|\sum_{i=0}^{\text{active}-1} \text{client\_weights}[i] - 1.0\big| \le \text{tol}$.
  6. Kiểm tra toàn bộ 10 ràng buộc đại số: `abs(c) <= check_tol` với mọi $c \in \text{checks}$ (`check_tol = 0.06` với `ezkl`, `1e-4` với `fast`).

### Bảng so sánh 4 kịch bản tổng hợp trọng số

| Tham số `--agg-method` | Xử lý phía Client | Xử lý phía Leader | Mạch Leader ZKP | Binding Domain |
| :--- | :--- | :--- | :--- | :--- |
| `opcm` *(mặc định)* | CrossEntropy | SVD Orthogonal Projection ($\alpha=0.5$) + $\lambda_T$ scaling | `LeaderAggregationVerifyCircuit` | `LEADER_BIND` |
| `fedavg` | CrossEntropy | Credit-weighted average | `LeaderAggregationVerifyCircuit` | `LEADER_BIND` |
| `fedprox` | CrossEntropy + $\frac{\mu}{2}\|w - w_g\|_2^2$ ($\mu=0.02$) | Credit-weighted average | `LeaderAggregationVerifyCircuit` | `LEADER_BIND` |
| `fed_ties` | CrossEntropy | Top-$k\%$ Trim ($k=0.25$) + Weighted Sign Election + Disjoint Renorm | `LeaderTIESVerifyCircuit` | `LEADER_TIES_BIND` |

---

## 5. Hướng dẫn Chạy Hệ thống & Các Lệnh Kiểm thử (Runbook)

### 5.1. Biến Môi trường Chuẩn
Mọi lệnh Python dùng `.venv` của dự án kết hợp Python 3.12 hệ thống và đặt vùng lưu cache của EZKL vào `/tmp/.ezkl_swarm` để chạy ổn định trên macOS/Docker:

```bash
export PYTHON="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12"
export AI_MODULE="/Users/phanducminh/Doc/SE374/ai-module"
export PYTHONPATH="$AI_MODULE/.venv/lib/python3.12/site-packages:$AI_MODULE:$AI_MODULE/network:$AI_MODULE/network/protos"
export HOME="/tmp"
export EZKL_REPO_PATH="/tmp/.ezkl_swarm"
```

> [!IMPORTANT]
> Nếu chạy trong môi trường sandbox (hạn chế mở socket TCP localhost), các bài test E2E gRPC ([test_e2e_swarm_round.py](file:///Users/phanducminh/Doc/SE374/ai-module/tests/test_e2e_swarm_round.py)) cần quyền bind/kết nối cổng loopback `127.0.0.1:*` để 4 node bệnh viện giao tiếp HTTP/2. Các bài unit test ([test_dl_core.py](file:///Users/phanducminh/Doc/SE374/ai-module/tests/test_dl_core.py), [test_swarm_network.py](file:///Users/phanducminh/Doc/SE374/ai-module/tests/test_swarm_network.py)) chạy không cần mở port mạng.

### 5.2. Các Lệnh Chạy Test

#### 1) Chạy Unit Tests (`dl_core`, `consensus`, và `EZKL` ZKP Circuits — 14 tests)
```bash
HOME=/tmp EZKL_REPO_PATH=/tmp/.ezkl_swarm \
PYTHONPATH="$AI_MODULE/.venv/lib/python3.12/site-packages:$AI_MODULE:$AI_MODULE/network:$AI_MODULE/network/protos" \
"$PYTHON" -m unittest "$AI_MODULE/tests/test_dl_core.py" "$AI_MODULE/tests/test_swarm_network.py" -v
```
**Nội dung kiểm thử đã bao phủ (14/14 passed gần nhất trong 18.37s)**:
- [test_dl_core.py](file:///Users/phanducminh/Doc/SE374/ai-module/tests/test_dl_core.py) (8 tests):
  - `test_opcm_projection_removes_interference`, `test_opcm_project_matrix_3d_and_small_tensors`, `test_federated_opcm_aggregation`: kiểm tra chiếu trực giao SVD và khôi phục tích hợp.
  - `test_denseunet_foundation_frozen_bn_and_ssl_head`: xác minh `running_mean`/`running_var` và `ssl_head` giữ nguyên bit-identical sau khi train cục bộ.
  - `test_fiat_shamir_projection_commutes_with_opcm_and_fedavg`: xác minh sai số giao hoán $\Pi_S$ $< 10^{-5}$.
  - `test_fedprox_local_step_and_aggregation`: xác minh `fedprox_mu=10.0` làm giảm chuẩn dịch chuyển $\|\Delta\|_2$ so với `fedprox_mu=0.0` và aggregate khớp `fedavg`.
  - `test_fed_ties_matches_reference_and_fiat_shamir_projection`: đối chiếu `method="fed_ties"` khớp từng phần tử ($< 10^{-6}$) với công thức notebook tham chiếu và xác minh giao hoán tọa độ cho ZKP.
  - `test_percentile_deadline_and_ema_smoothing`: kiểm tra bộ tính deadline theo phân vị & EMA.
- [test_swarm_network.py](file:///Users/phanducminh/Doc/SE374/ai-module/tests/test_swarm_network.py) (6 tests):
  - `test_ed25519_quorum_certificate_validation`: xác thực `QuorumCertificate` với quorum 3/4 và phát hiện chữ ký hỏng.
  - `test_weighted_round_robin_election_and_view_rotation`: kiểm tra bầu Leader theo window trượt và quay vòng tránh Leader lỗi khi đổi view.
  - `test_slashing_governance_and_anti_framing_audit`: kiểm tra cộng/trừ điểm (`+5`, `-20`) và chặn Leader vu khống client khi thiếu chữ ký `evidence`.
  - `test_ezkl_halo2_snark_client_and_leader_verification`: chạy Halo2 `EZKL` thật cho `ClientUpdateVerifyCircuit` và `LeaderAggregationVerifyCircuit` (chặn `MODEL_POISONING`, `INVALID_ZKP_OR_REPLAY`, và `w_next` giả mạo).
  - `test_ezkl_halo2_snark_leader_ties_verification`: chạy Halo2 `EZKL` thật cho `LeaderTIESVerifyCircuit` (chấp nhận proof trung thực có tọa độ triệt tiêu dấu & slot padding; từ chối 5 dạng gian lận: sửa `w_next`, lật `elected_sign`, bịa `trimmed_deltas`, bỏ sót client đồng thuận trong `agree_mask`, và raw delta vượt `tau_sq`).
  - `test_ledger_sync_export_and_import`: kiểm tra đồng bộ block có kèm `CommitQC`.

#### 2) Chạy End-to-End 4-Node Pure-P2P Swarm Tests (`gRPC` + `HotStuff` + `EZKL` — 5 tests)
```bash
HOME=/tmp EZKL_REPO_PATH=/tmp/.ezkl_swarm \
PYTHONPATH="$AI_MODULE/.venv/lib/python3.12/site-packages:$AI_MODULE:$AI_MODULE/network:$AI_MODULE/network/protos" \
"$PYTHON" -m unittest "$AI_MODULE/tests/test_e2e_swarm_round.py" -v
```
**Nội dung kiểm thử đã bao phủ (5/5 passed gần nhất trong 52.52s)**:
- `test_e2e_4node_multi_round_with_real_ezkl_and_opcm`: 4 node P2P chạy 2 round `opcm` + `EZKL` thật, đối chiếu hash Block 1/2, quay vòng Leader qua sliding window, khớp `global_weight_hash` và điểm `110.0` đồng nhất trên cả 4 node.
- `test_e2e_4node_fedprox_with_real_ezkl`: 4 node P2P chạy 2 round `fedprox` (`mu=0.02`) + `EZKL` thật, đồng thuận Block & weight giống nhau tuyệt đối.
- `test_e2e_4node_fed_ties_with_real_ezkl_and_tamper_rejection`: 4 node P2P chạy 2 round `fed_ties` (`top_k=0.25`) + mạch Halo2 phi tuyến `LeaderTIESVerifyCircuit` thật, sau đó kiểm chứng node audit (`nodes[1]._verify_leader_block_zkp`) từ chối ngay khi bị sửa `w_next_proj` hoặc tráo `agg_method`.
- `test_e2e_byzantine_client_model_poisoning_slashed`: bơm `poison_gradient` vào `hospital_peds_ssa` $\rightarrow$ bị Leader bắt qua ZKP, loại khỏi aggregation, bị phạt `-20` (xuống `80.0`) và gắn `MODEL_POISONING`.
- `test_e2e_byzantine_leader_crash_and_censorship_view_change`: kiểm tra cả 2 kịch bản Leader View 0 sập (`leader_crash`) và Leader kiểm duyệt bỏ rơi node có `SignedReceipt`/`PUBLIC_COMMIT` (`leader_censor`) $\rightarrow$ Pacemaker chuyển sang View 1, Leader mới hoàn tất Block và phạt Leader View 0 `-30` (xuống `70.0`).

#### 3) Chạy Toàn bộ Suite (nếu chạy ở shell thường không chặn loopback port)
```bash
HOME=/tmp EZKL_REPO_PATH=/tmp/.ezkl_swarm \
PYTHONPATH="$AI_MODULE/.venv/lib/python3.12/site-packages:$AI_MODULE:$AI_MODULE/network:$AI_MODULE/network/protos" \
"$PYTHON" -m unittest discover -s "$AI_MODULE/tests" -p "test_*.py" -v
```

### 5.3. Lệnh Khởi chạy Mạng Thực tế (`run_swarm.sh` & `docker-compose.yaml`)

#### Chạy 4 node P2P cục bộ qua `run_swarm.sh`
```bash
# 1. Mặc định: OPCM + EZKL trong 5 rounds (tự khởi tạo genesis & Ed25519 keys)
./run_swarm.sh --rounds 5 --mode simulate --agg-method opcm --zkp-backend ezkl

# 2. Chạy với FedProx (mu=0.02)
./run_swarm.sh --rounds 5 --agg-method fedprox --fedprox-mu 0.02 --zkp-backend ezkl

# 3. Chạy với Fed-TIES (top_k=0.25) + LeaderTIESVerifyCircuit (EZKL)
./run_swarm.sh --rounds 5 --agg-method fed_ties --ties-top-k 0.25 --zkp-backend ezkl

# 4. Giả lập Byzantine Client (poison_gradient) hoặc Byzantine Leader (leader_censor / leader_crash)
./run_swarm.sh --rounds 3 --agg-method fed_ties --byzantine-node hospital_peds_ssa --byzantine-mode poison_gradient
./run_swarm.sh --rounds 3 --byzantine-node hospital_brats2020 --byzantine-mode leader_censor

# 5. Dừng toàn bộ node
./run_swarm.sh stop
```
Kiểm tra danh sách cờ CLI đầy đủ của từng node độc lập:
```bash
PYTHONPATH="$AI_MODULE/.venv/lib/python3.12/site-packages:$AI_MODULE:$AI_MODULE/network:$AI_MODULE/network/protos" \
"$PYTHON" "$AI_MODULE/network/p2p_node/hospital_swarm_node.py" --help
```

#### Chạy cụm container bằng Docker Compose
```bash
# Mặc định (OPCM + EZKL, 10 rounds)
docker compose up --build

# Chạy Docker Compose với Fed-TIES hoặc FedProx qua biến môi trường
AGG_METHOD=fed_ties TIES_TOP_K=0.25 docker compose up --build
AGG_METHOD=fedprox FEDPROX_MU=0.02 docker compose up --build
```

---

## 6. Tổng quan Tài nguyên Nghiên cứu Trong `ai-module/`

Ngoài các module runtime ở trên, `ai-module/` lưu trữ nguyên vẹn các notebook thử nghiệm và bộ trọng số tiền huấn luyện:
- **Checkpoint nền tảng runtime**: [stage2_ft_best.pt](file:///Users/phanducminh/Doc/SE374/ai-module/stage2_ft_best.pt) — trọng số Stage 2 Fine-tuned của `DenseUNet2DFoundation` (8 kênh), được nạp làm trạng thái Genesis Round 0 bởi [genesis_init.py](file:///Users/phanducminh/Doc/SE374/ai-module/consensus/genesis_init.py) và [hospital_swarm_node.py](file:///Users/phanducminh/Doc/SE374/ai-module/network/p2p_node/hospital_swarm_node.py).
- **Trọng số tiền huấn luyện lịch sử (`ai-module/pretrained_models/`)**: Lưu trữ các mô hình baseline 2D/3D giai đoạn đầu (`best_unet2d_30-9.pth`, `best_unet3d_1-10.pth`, `best_keras_unet2d_2-10.keras`, `best_2dunet_4-10.pth`, `best_2dunet_5-10.pth`, `best_2d_densenet_6-10.pth`).
- **Notebooks nghiên cứu (`ai-module/notebooks/`)**:
  - `09_30/` – `10_18/`: Thử nghiệm 2D/3D U-Net, DenseNet baseline và loss Dice-CE (`7_10_dice_ce_50_epochs.ipynb`, `data_preprocess.ipynb`, `Report.ipynb`).
  - `10_22/` – `11_01/`: Thử nghiệm Continual & Federated OPCM trên BrainFM / SwinUNETR và multi-cohort BraTS 2020–2022.
  - `11_18/DenseUNet2D_Foundation.ipynb`: Huấn luyện 2 giai đoạn (Stage 1 SSL + Stage 2 Multi-cohort 8-kênh với dropout modality) tạo ra `stage2_ft_best.pt`.
  - `11_20/` & `11_28/Benchmark_MultiSource_3Hospitals_12Rounds_7Methods.ipynb`: Benchmark 7 phương pháp trên 3 bệnh viện không đồng nhất (trong đó có `FedProx` $\mu=0.02$ và `Fed-TIES` `top_k=0.25` được tích hợp trực tiếp vào `dl_core` và `zkp`).
