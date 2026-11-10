# Changelog: R&D History

All notable technical milestones, deep learning experiments, distributed algorithms, and infrastructure developments for this project are documented here in chronological order.

---

## [03/11/2026] - Production-Grade P2P Swarm gRPC Network & Dynamic Latency Pacing

* **P2P Swarm Network Implementation (`ai-module/network/`):**
  * Built a fully decentralized, pure gRPC communication substrate connecting clinical hospital nodes (`hospital_brats2020`, `hospital_brats2021`, `hospital_brats2022`) with an orchestration Tracker (`ai-module/network/discovery_server/tracker_server_grpc.py`).
  * Defined protobuf interfaces in `swarm_v2.proto`:
    * `RegisterPeer`, `Heartbeat`: Real-time node liveness tracking with automatic dead-node pruning.
    * `GetRoundManifest`: Distribution of round parameters and participants.
    * `SubmitWeights`: Chunked gRPC streaming for large multi-megabyte tensor payloads (`WeightPayloadChunk`).
    * `SubmitEstimate`: Latency pacing registration for dynamic deadlines.
    * `BroadcastGlobalModel`: Dissemination of aggregated weights from Leader to participants and Tracker.
    * `SyncState`: Tracker state synchronization and recovery.

* **Deterministic Hash-Based Leader Election:**
  * Implemented deterministic pseudo-random leader selection without network consensus round-trips:
    $$\text{Leader\_Index}_r = \text{SHA256}(r \parallel \text{Seed}) \pmod{K}$$
  * Configured default `Seed = 7` to avoid hash collision modulo 3 and guarantee fair round-robin leader rotation across hospital nodes.

* **Tracker Cold-Start Registration Barrier (`WAITING_FOR_NODES`):**
  * Resolved startup desynchronization (where fast-starting nodes elected a leader before slower nodes registered):
    * **Fast-Path**: If all expected nodes (`--expected-nodes`) register, the barrier unblocks immediately and Round 1 begins in lockstep.
    * **Timeout-Path**: If timeout (`--cold-start-timeout 15.0s`) expires, checks Quorum condition ($K_{\text{active}} \ge \lceil K_{\text{expected}} \times q \rceil$ with $q = 0.75$). If met, starts round with active nodes; otherwise halts with `grpc.StatusCode.FAILED_PRECONDITION`.
  * Implemented server-side blocking wait via `threading.Event` on `RegisterPeer` / `GetRoundManifest(1)`.

* **Multi-Round Submissions Partitioning:**
  * Partitioned node submissions by round ID (`self.round_submissions_by_round[round_id]`) to prevent race conditions where early weight arrivals from fast participants for round $r+1$ were purged by round $r$'s completion.

* **Quorum Percentile Dynamic Latency Pacing:**
  * Mitigated straggler bottlenecks with adaptive deadlines:
    * Step 1: Participants transmit estimated training time $T_{\text{est}}$ at $t=0$.
    * Step 2: Leader tracks historical execution times with Exponential Moving Average ($\gamma = 0.75$):
      $$\hat{T}_k^{(r)} = \gamma \hat{T}_k^{(r-1)} + (1 - \gamma) T_{k, \text{observed}}^{(r)}$$
    * Step 3: Calculates percentile deadline based on quorum $q = 0.75$ (P75) with network headroom $\beta = 0.20$:
      $$T_{\text{target}} = \text{Percentile}(\{\hat{T}_k\}, q), \quad T_{\text{deadline}} = T_{\text{target}} \times (1 + \beta_{\text{network}})$$
    * Step 4: Leader closes round and triggers OPCM aggregation as soon as deadline fires and quorum $\ge q \times K$ is satisfied.

* **Autonomous Mode (Tracker Resilience):**
  * Cached view mechanism ($V_{\text{cached}}$) on each client. If Tracker crashes, clients fall back to autonomous consensus for up to $M = 3$ rounds using local hash computation before entering emergency checkpoint pause.

---

## [01/11/2026] - Federated-OPCM (Fed-OPCM) for Foundation Models (BrainFM & SwinUNETR)

* **Methodology: Orthogonal Projection for Continual Merging in Federated Learning (`11_01/`):**
  * Solved catastrophic forgetting and client drift in non-IID cross-silo federated learning across BraTS 2020, 2021, and 2022 without sharing patient raw MRI data.
  * Formulated OPCM projection: projects each client's parameter update $\Delta W_k = W_k - \Theta_0$ onto the orthogonal complement of previously accumulated gradients $U_{\text{accum}}$ to neutralize parameter interference:
    $$U_{\text{accum}} \leftarrow \text{Orthogonalize}(\Delta W_1, \dots, \Delta W_K)$$
    $$\Delta W_{\text{merged}} = \sum_{k=1}^K \text{Project}_{\perp}(U_{\text{accum}}, \Delta W_k)$$

* **Experiment 1: BrainFM (3D U-Net) Federated-OPCM (`BrainFM_Federated_OPCM.ipynb`):**
  * Conducted 15 federated communication rounds across 3 local hospital silos (BraTS2020, 2021, 2022).
  * **Results**:
    * Continual OPCM (Raw sequential): WT 0.6626, TC 0.6708, ET 0.5670, Mean Dice **0.6335**.
    * **Federated-OPCM (15 Rounds)**: WT **0.8881**, TC **0.8029**, ET **0.7398**, Mean Dice **0.8103** (+17.68% absolute improvement over sequential continual learning).

* **Experiment 2: BrainSegFounder (SwinUNETR 3D Transformer) Federated-OPCM (`BrainSegFounder_SwinUNETR_Federated_OPCM.ipynb`):**
  * Scaled Federated-OPCM to hierarchical vision transformer SwinUNETR with pre-trained foundation weights.
  * Evaluated across 12 federated communication rounds:
    * Local BraTS2020: Mean Dice 0.8375 (WT 0.9185, TC 0.8379, ET 0.7559)
    * Local BraTS2021: Mean Dice 0.8386 (WT 0.9208, TC 0.8350, ET 0.7598)
    * Local BraTS2022: Mean Dice 0.8047 (WT 0.9055, TC 0.7821, ET 0.7264)
    * Continual OPCM (One-shot sequential): Mean Dice 0.8268 (WT 0.9182, TC 0.8166, ET 0.7455)
    * **Federated-OPCM (Proposed Global Model)**: Mean Dice **0.8570** (WT **0.9263**, TC **0.8682**, ET **0.7764**) at optimal threshold 0.35.
  * Outperformed all local client models and sequential continual learning baselines on the combined pooled multi-institutional validation cohort.

---

## [26/10/2026] - Multi-Dataset FedAvg Benchmark on 2D Dense-UNet

* **Federated Averaging Benchmark (`multi_brats_2020_2021_2022_denseunet2d.ipynb`):**
  * Implemented classic Federated Averaging (FedAvg) over 25 communication rounds (2 local epochs per round) across BraTS 2020, 2021, and 2022 using the 2D Dense-UNet architecture.
  * Benchmarked local client performance before federation:
    * BraTS 2020 Local: Mean Dice 0.8303 (WT 0.8920, TC 0.8410, ET 0.7580)
    * BraTS 2021 Local: Mean Dice 0.8295 (WT 0.8875, TC 0.8390, ET 0.7620)
    * BraTS 2022 Local: Mean Dice 0.8057 (WT 0.8710, TC 0.8050, ET 0.7410)
  * **FedAvg Global Convergence**:
    * Round 01: Pooled Mean Dice = 0.6623
    * Round 05: Pooled Mean Dice = 0.8272
    * Round 10: Pooled Mean Dice = 0.8462
    * Round 16: Pooled Mean Dice = 0.8525
    * **Round 22 (Peak Convergence)**: Pooled Mean Dice **0.8595** (WT 0.9068, TC 0.8742, ET 0.7974).
  * Validated that federated coordination on distributed 2D slices substantially outperforms any single isolated institutional dataset.

---

## [23/10/2026] - BrainSegFounder (SwinUNETR) Continual OPCM

* **SwinUNETR Foundation Adaptation (`10_23/BrainSegFounder_SwinUNETR_Continual_OPCM.ipynb`):**
  * Integrated MONAI's SwinUNETR (Shifted Windows Transformer) as a 3D foundation backbone for continual brain tumor segmentation.
  * Initialized head and decoder with a 3-epoch balanced warm-up, followed by task training on BraTS 2020, 2021, and 2022 (12 epochs per task).
  * Applied low-rank orthogonal projection merging:
    * Sequentially merged task updates $\Delta W_{2020} \rightarrow \Delta W_{2021} \rightarrow \Delta W_{2022}$ relative to pre-trained $\Theta_0$.
    * Resulted in one-shot continual checkpoint `swinunetr_opcm_final.pt` achieving **0.8268 Mean Dice** without storing previous datasets.

---

## [22/10/2026] - BrainFM 3D Continual OPCM Exploration

* **Streaming OPCM on 3D Medical Backbone (`10_22/BrainFM_Continual_OPCM.ipynb`):**
  * Explored Continual Learning with Orthogonal Projection Matrix (OPCM) on a custom 3D BrainFM segmentation architecture.
  * Base model $\Theta_0$ trained and saved at `model_base_theta0.pt`.
  * Sequential training over BraTS datasets:
    * Task 1: Peak Mean Dice 0.7988 (WT 0.8651, TC 0.8018, ET 0.7294) at epoch 23.
    * Task 2: Peak Mean Dice 0.7758 (WT 0.8635, TC 0.7548, ET 0.7092) at epoch 39.
    * Task 3: Peak Mean Dice 0.7812 at epoch 35.
  * Identified limitation of purely sequential one-shot streaming OPCM on 3D volumes (interference accumulation causing drop to 0.6335), motivating the transition to iterative Federated-OPCM.

---

## [18/10/2026] - 3D Residual U-Net Baseline with Fast Patching

* **3D Volumetric Baseline (`10_18/18_10_3d_unet_baseline.ipynb`):**
  * Implemented custom 3D Residual U-Net with foreground-biased 3D patch extraction (`FastBraTS3DPatchDataset`).
  * Addressed class imbalance using Weighted Cross-Entropy (WCE) computed from foreground voxel frequency.
  * Trained for 50 epochs with early stopping (`EarlyStopping3D`).
  * **Result**: Achieved **0.8543 Mean Dice** at Epoch 50, confirming 3D volumetric continuity benefits over 2D slice processing when patch sampling is properly foreground-weighted.

---

## [07/10/2026] - 2D Dense-UNet Extended 50-Epoch Convergence

* **Long-Horizon Training Validation (`10_07/7_10_dice_ce_50_epochs.ipynb`):**
  * Extended 2D Dense-UNet training to a full 50 epochs to evaluate whether the manual stop at epoch 20 (on 06/10 due to Colab compute quota) left performance on the table.
  * Maintained full axial-slice coverage (45,570 slices), 240×240 resolution, and P95 non-zero intensity normalization.
  * **Result**: Achieved **0.8322 Mean Dice** on raw validation, improving upon the earlier 20-epoch stop (0.8166 raw) and providing a stable local baseline for federated experiments.

---

## [06/10/2026] - Paper-Inspired 2D Dense-UNet & Clinical Post-Processing

* **Architecture Rework (`10_06/6_10.ipynb`, `6_10_dice_ce.ipynb`):**
  * Adapted methodology from [McHugh et al. (2020)](https://www.researchgate.net/profile/Hugh-Mchugh/publication/345224386_2D_Dense-UNet_A_Clinically_Valid_Approach_to_Automated_Glioma_Segmentation/links/5fa0f93292851c14bcff4cab/2D-Dense-UNet-A-Clinically-Valid-Approach-to-Automated-Glioma-Segmentation.pdf):
    * Input resolution increased to **240×240×4** across all 155 axial slices per patient (45,570 train / 11,470 val slices).
    * Intensity normalization: P95 non-zero intensity scaling per modality.
    * 4-class multi-class segmentation: Background (0), Enhancing Tumor (1), Necrotic Core (2), Peritumoral Edema (3).
    * Custom DenseUnit (`BN → Conv → Dropout → BN → Conv + Dense Cat`) with 4.91M parameters (18.74 MiB FP32).
  * **Post-Processing Optimization**: Connected-component analysis (second LCC $\ge 100$ voxels, minimum ET $\ge 100$ voxels).
  * **Result**: Raw validation Mean Dice **0.8166**; Post-processed Mean Dice **0.8283** (WT 0.8765, TC 0.8307, ET 0.7778) stopped at epoch 20.

---

## [05/10/2026] - Enhanced MONAI 2D U-Net: Sampling, Loss & Threshold Exploration

* **Iteration V1 (192×192 Resolution & Weighted Sampling) (`5_10_V1.ipynb`):**
  * Resolution scaled to 192×192. Added `WeightedRandomSampler` (tumor 3.0 vs. non-tumor 1.0). Compact U-Net (16-32-64-128-256).
  * Best Mean Dice: **0.7492** (epoch 32).
* **Iteration V2 (Loss Rebalancing) (`5_10_V2.ipynb`):**
  * Balanced `DiceCELoss` with $\lambda_{\text{dice}} = 1.0, \lambda_{\text{ce}} = 0.5$. Validation every 2 epochs.
  * Best Mean Dice: **0.7555** (WT 0.802, TC 0.735, ET 0.719).
* **Iteration V3 (Augmentation, Region-Aware Sampling & Adaptive Thresholds) (`5_10_V3.ipynb`):**
  * Region-aware sampling weights: ET 3.0, TC 3.0, WT-only 2.0, background 1.0.
  * Data augmentations: dual axis flips, 90° rotations, channel scaling, foreground shift.
  * Custom `WeightedDiceLoss` (weights 2/3/3 for WT/TC/ET) and threshold search (optimal: WT 0.20, TC 0.45, ET 0.55).
  * Best Mean Dice: **0.7684** at epoch 28 (WT 0.8024, TC 0.7786, ET 0.7243).

---

## [04/10/2026] - Refactored MONAI Pipeline & AMP Convergence

* **Cached Slice Pipeline Integration (`4_10.ipynb`):**
  * Migrated PyTorch/MONAI pipeline to ingest pre-extracted `.npy` slices via `BraTSNpyDataset`, eliminating runtime NIfTI decompression bottlenecks.
  * Activated PyTorch Automatic Mixed Precision (`torch.amp.autocast('cuda')`).
  * Trained U-Net (`channels=(32, 64, 128, 256, 512)`) with `DiceCELoss(sigmoid=True)` and hierarchical constraints.
  * Best Mean Dice reached **0.7458** (WT: 0.8002, TC: 0.7336, ET: 0.7035) at epoch 14.

---

## [02/10/2026] - Keras 2D U-Net Benchmark & Offline Caching Architecture

* **Acceleration via Offline Slice Caching (`2_10.ipynb`):**
  * Identified GPU starvation caused by runtime 3D NIfTI decompression via `nibabel`.
  * Pre-extracted tumor-bearing and non-empty brain slices to $128 \times 128$ `.npy` files.
  * Enabled FP16 mixed precision and batch size 64; training throughput jumped to **<30 minutes for 30 epochs**.
  * Reached **0.8427 Overall Mean Dice** (WT 0.8963, TC 0.8515, ET 0.7802) on reconstructed 3D volumes.

---

## [01/10/2026] - Preprocessing Refactoring & 3D U-Net Instability Investigation

* **Full-Slice Pipeline Restructuring (`1_10_2du-net.ipynb`, `1_10_3du_net.ipynb`):**
  * Loaded full BraTS volumes (`batch_size=1`) and reshaped to `[B×Z, C, H, W]`.
  * Integrated Weights & Biases (`wandb`) for centralized telemetry.
  * Diagnostic Observation: Training loss exhibited severe instability (>0.96) and validation flatlined at ~0.10 Mean Dice due to extreme foreground-background class imbalance across uncurated axial slices.

---

## [30/09/2026] - 2D U-Net Baseline & Standardized MRI Preprocessing

* **MONAI Heuristic Preprocessing (`30_9.ipynb`):**
  * Implemented nnU-Net heuristic standardization:
    1. Non-zero Foreground Z-Score Normalization (`nonzero=True`).
    2. Independent channel-wise scaling ($\mu=0, \sigma=1$ across FLAIR, T1, T1ce, T2).
    3. Foreground percentile clipping (0.5% - 99.5%) to remove scanner intensity spikes.
* **Stage 1 Baseline:**
  * Trained 2D U-Net (`spatial_dims=2`) for 10 epochs on BraTS 2020 (`DiceCELoss`). Initial Mean Dice was ~0.16, establishing the foundational benchmark.
  * Checkpoint: `ai-module/pretrained_models/best_unet2d_30-9.pth`.

