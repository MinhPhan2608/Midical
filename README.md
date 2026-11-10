# Decentralized Swarm Learning for Medical Image Segmentation

A decentralized Swarm Learning-like platform engineered for privacy-preserving, cross-institutional brain tumor segmentation (BraTS 2020, 2021, and 2022) using MONAI Foundation Models (SwinUNETR 3D / 2D Dense-UNet) and Orthogonal Projection Continual Merging (OPCM) over pure gRPC peer-to-peer networking.

---

## 1. System Architecture

The repository implements a decentralized, Byzantine-resilient architecture partitioned into three operational tiers:

```
                          ┌────────────────────────┐
                          │   Tracker / Registry   │ (Cold-start barrier,
                          │     (Port :50050)      │  Liveness, SyncState)
                          └───────────┬────────────┘
                                      │ gRPC Manifest
                                      ▼
    ┌─────────────────────────────────┼─────────────────────────────────┐
    │                                 │                                 │
    ▼                                 ▼                                 ▼
┌──────────────────────┐    ┌──────────────────────┐    ┌──────────────────────┐
│ Hospital Node 1      │    │ Hospital Node 2      │    │ Hospital Node 3      │
│ (BraTS 2020, :50051) │    │ (BraTS 2021, :50052) │    │ (BraTS 2022, :50053) │
│                      │    │                      │    │                      │
│ [SwinUNETR Local]    │◄───┼─►[SwinUNETR Local]   │◄───┼─►[SwinUNETR Local]   │
│                      │    │  (Dynamic Pacing)    │    │                      │
└──────────┬───────────┘    └──────────┬───────────┘    └──────────┬───────────┘
           │                           │                           │
           └───────────────────────────┴───────────────────────────┘
                           gRPC Streaming / OPCM Aggregation
                               (Rotational Round Leader)
```

### Core Components:
1. **`ai-module/network/` (Data & Control Plane)**: Pure Python gRPC communication engine. Features deterministic hash-based leader election, cold-start registration barrier, dynamic percentile-based latency pacing, chunked tensor streaming, and local cache autonomous mode.
2. **`ai-module/dl_core/` (Deep Learning Engine)**: PyTorch & MONAI architectures (SwinUNETR 3D Transformer and 2D Dense-UNet), standardized multi-modal MRI preprocessing, and the Orthogonal Projection Continual Merging (OPCM) federated aggregator.
3. **`backend/` & `frontend/`**: Control plane and clinical interface services (WIP).

---

## 2. Key Algorithms & Innovations

### A. Orthogonal Projection for Continual Merging (Federated-OPCM)
Traditional Federated Averaging (FedAvg) suffers from client drift and catastrophic forgetting under severe non-IID cross-hospital distributions. Federated-OPCM neutralizes gradient interference across institutions:
- Each client calculates local parameter update relative to foundation initialization: $\Delta W_k = W_k - \Theta_0$.
- The elected Leader projects client updates onto the orthogonal complement of the accumulated gradient subspace:
  $$U_{\text{accum}} \leftarrow \text{Orthogonalize}(\Delta W_1, \dots, \Delta W_K)$$
  $$\Delta W_{\text{merged}} = \sum_{k=1}^K \text{Project}_{\perp}(U_{\text{accum}}, \Delta W_k)$$
- Guarantees multi-task knowledge retention without requiring hospitals to centralize raw MRI scans.

### B. Deterministic Pseudo-Random Leader Election
Eliminates heavy consensus protocols (Raft/Paxos) by executing deterministic hashing over sorted active nodes:
$$\text{Leader\_Index}_r = \text{SHA256}(r \parallel \text{Seed}) \pmod{K}$$
With `Seed = 7`, round leaders rotate fairly across participating hospital nodes every communication round.

### C. Tracker Cold-Start Registration Barrier (`WAITING_FOR_NODES`)
Prevents startup desynchronization and race conditions when clinical nodes start up at varying speeds:
- **Fast-Path**: If all expected nodes (`--expected-nodes`) register, the barrier unblocks immediately and Round 1 begins in lockstep.
- **Timeout-Path**: If `--cold-start-timeout` (15s) expires, checks Quorum condition ($K_{\text{active}} \ge \lceil K_{\text{expected}} \times q \rceil$ with $q = 0.75$). If met, proceeds with registered nodes; otherwise aborts cleanly with `FAILED_PRECONDITION`.

### D. Percentile Dynamic Latency Pacing (Straggler Mitigation)
Rather than waiting for the slowest client node, the round leader applies adaptive deadlines:
1. Tracks execution history using Exponential Moving Average ($\gamma = 0.75$):
   $$\hat{T}_k^{(r)} = \gamma \hat{T}_k^{(r-1)} + (1 - \gamma) T_{k, \text{observed}}^{(r)}$$
2. Computes quorum deadline (e.g. 75th percentile $P_{75}$) with gRPC network headroom ($\beta = 0.20$):
   $$T_{\text{target}} = \text{Percentile}(\{\hat{T}_k\}, q), \quad T_{\text{deadline}} = T_{\text{target}} \times (1 + \beta_{\text{network}})$$
3. Leader closes registration and executes OPCM aggregation as soon as $T_{\text{deadline}}$ fires and $\ge 75\%$ of participants have submitted weights.

---

## 3. Benchmark & Experimental Results

Evaluated across BraTS 2020, 2021, and 2022 datasets on a pooled multi-institutional validation cohort:

| Architecture | Strategy | WT Dice | TC Dice | ET Dice | Mean Dice |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BrainFM (3D U-Net)** | Continual OPCM (Sequential) | 0.6626 | 0.6708 | 0.5670 | 0.6335 |
| **BrainFM (3D U-Net)** | **Federated-OPCM (15 Rounds)** | **0.8881** | **0.8029** | **0.7398** | **0.8103** |
| **2D Dense-UNet** | Local BraTS2020 | 0.8920 | 0.8410 | 0.7580 | 0.8303 |
| **2D Dense-UNet** | FedAvg (Round 22) | 0.9068 | 0.8742 | 0.7974 | 0.8595 |
| **SwinUNETR 3D** | Local BraTS2020 (12 epochs) | 0.9185 | 0.8379 | 0.7559 | 0.8375 |
| **SwinUNETR 3D** | Local BraTS2021 (12 epochs) | 0.9208 | 0.8350 | 0.7598 | 0.8386 |
| **SwinUNETR 3D** | Local BraTS2022 (12 epochs) | 0.9055 | 0.7821 | 0.7264 | 0.8047 |
| **SwinUNETR 3D** | Continual OPCM (One-shot) | 0.9182 | 0.8166 | 0.7455 | 0.8268 |
| **SwinUNETR 3D** | **Federated-OPCM (Proposed)** | **0.9263** | **0.8682** | **0.7764** | **0.8570** |

*Key Takeaway: Federated-OPCM on SwinUNETR foundation models achieved the highest overall score (0.8570 Mean Dice), outperforming all isolated local hospital training and traditional continual learning without centralization.*

---

## 4. Quick Start (Terminal / P2P Swarm Run)

> [!NOTE]
> No Docker required. The network runs directly as pure Python gRPC background services.

### Automated Run via Shell Script:
```bash
# 1. Clone repository and enter project root
cd /Users/phanducminh/Doc/SE374

# 2. Run automated Swarm network (1 Tracker + 3 Hospital Nodes)
./run_swarm.sh
```

### Monitor Network Logs in Real-Time:
```bash
# Monitor Tracker
tail -f logs/tracker.log

# Monitor all 3 hospital nodes simultaneously
tail -f logs/node_brats2020.log logs/node_brats2021.log logs/node_brats2022.log
```

### Stop Swarm Network:
```bash
./run_swarm.sh stop
# Or press Ctrl-C in the terminal running run_swarm.sh
```

---

## 5. Running Verification & Unit Tests

The test suite covers OPCM tensor projection math, percentile deadline pacing, autonomous state consensus, and cold-start barrier state transitions:

```bash
PYTHONPATH="ai-module/.venv/lib/python3.12/site-packages:ai-module:ai-module/network/protos:ai-module/network/discovery_server:ai-module/network/p2p_node" \
python3 -m unittest ai-module/tests/test_dl_core.py ai-module/tests/test_swarm_network.py -v
```
*(Expected: `Ran 11 tests — OK`)*

---

## 6. Repository Layout

```text
.
├── README.md                             # High-level system architecture & benchmarks
├── run_swarm.sh                          # Automated terminal runner for P2P swarm
├── docs/
│   └── changelog/
│       └── CHANGELOG.md                  # Comprehensive R&D timeline & experiment logs
│
├── ai-module/                            # Deep Learning & P2P Swarm Engine
│   ├── dl_core/                          # PyTorch/MONAI models, OPCM aggregator, loss functions
│   ├── network/                          # Pure gRPC P2P Network
│   │   ├── discovery_server/             # Tracker with cold-start barrier & heartbeat
│   │   ├── p2p_node/                     # Peer node with dynamic pacing & chunk streaming
│   │   └── protos/                       # swarm_v2.proto & generated gRPC stubs
│   ├── notebooks/                        # Research & development Jupyter notebooks
│   │   ├── 09_30 - 10_07/                # 2D/3D U-Net baselines & 2D Dense-UNet adaptation
│   │   ├── 10_18/                        # 3D Patch U-Net baseline
│   │   ├── 10_22 - 10_23/                # Continual OPCM (BrainFM & SwinUNETR)
│   │   ├── 10_26/                        # Multi-dataset FedAvg 2D Dense-UNet
│   │   ├── 11_01/                        # Federated-OPCM (BrainFM & SwinUNETR)
│   │   └── Report.ipynb                  # Centralized benchmark analysis & charts
│   ├── pretrained_models/                # Model checkpoints and benchmark summaries
│   └── tests/                            # Unit tests for dl_core and swarm network
│
├── backend/                              # FastAPI Control Plane (WIP)
└── frontend/                             # ReactJS Clinical UI (WIP)
```

For the complete chronological development history and individual notebook findings, refer to the [Changelog](./docs/changelog/CHANGELOG.md).
