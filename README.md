## 1. Overview & Development Philosophy
This repository documents the R&D lifecycle of a decentralized medical imaging platform.

The codebase is strictly modularized into three core components:
1. **`ai-module/`**: The PyTorch/MONAI deep learning engine and the gRPC Data Plane for P2P weight synchronization.
2. **`backend/`**: The FastAPI Control Plane handling medical record management and the P2P Discovery Registry.
3. **`frontend/`**: The ReactJS clinical user interface (WIP).

---

## 2. Dev Process Log

### 30/09/2026 - 2D U-Net Baseline & Standardized Preprocessing
* **Standardized MRI Preprocessing:** 
    * **Methodology Applied:** 
Implemented a data proprocessing pipeline using MONAI, based on the heuristic preprocessing rules established by (Isensee et al,. [2020](https://arxiv.org/pdf/1904.08128)). Because traditional Deep Learning models often fail to generalize across diverse clinical datasets, nnU-Net proves that an adequately designed preprocessing pipeline is strictly more important than architectural variations. The following rules are being applied:

        1. **Non-zero Foreground Z-Score Normalization:** As established by the nnU-Net protocol, MRI lacks a quantitative intensity scale. Applying a global Z-score skews the data due to the massive volume of zero-value background (air) voxels. the mean ($\mu$) and standard deviation ($\sigma$) are calculate within the non-zero brain mask (`nonzero=True`), "ignoring the surrounding zero voxels" as dictated by the paper. 
        2. **Channel-wise Independent Scaling:** Each modality (FLAIR, T1, T1ce, T2) is normalized independently to achieve $\mu = 0, \sigma = 1$, ensuring equal feature weighting at the first convolutional layer.
        3. **Percentile Clipping (0.5% - 99.5%):** Adapted from nnU-Net's outlier handling heuristics. MRI sequences (particularly T1ce) frequently contain extreme outlier pixels (scanner spikes or gadolinium hyperintensities). These outliers are clipped at the 0.5 and 99.5 percentiles of the foreground voxels to prevent them from stretching and destroying the global contrast scale.

    **Impact:** This standardization guarantees that when an uncalibrated clinical node joins the P2P Swarm network, its MRI data distribution will mathematically align with the global model, actively preventing catastrophic forgetting and gradient explosion during Byzantine weight aggregation.

* **Stage 1 Baseline Evaluation (2D U-Net):** Configured and trained a 2D U-Net (`spatial_dims=2`) for 10 epochs on the BraTS 2020 dataset using `DiceCELoss`. 
* **Architectural Findings & Evaluation:** The initial 2D baseline yielded low evaluation metrics (Mean Dice ~0.16). While slice-wise training lacks Z-axis volumetric continuity, these preliminary numbers are insufficient to conclude that 2D U-Net is inherently unsuitable for the task. Further training iterations and architectural refinements are required before reaching a definitive architectural verdict.
* **Checkpoint Saved:** `ai-module/pretrained_models/best_unet2d_30-9.pth`

### 01/10/2026 - Preprocessing Pipeline Refactoring, 3D U-Net Integration & Anomaly Investigation
* **Full-Slice Pipeline Restructuring:**
    * Refactored the data loader pipeline: replaced random slice sampling during training and center-slice evaluation with full 155-slice depth coverage across both training and validation routines.
    * Integrated Weights & Biases (`wandb`) into the training scripts for centralized, reproducible metric and artifact logging across training runs and notebook environments.
    * Implemented and executed a dedicated 3D U-Net training notebook (`spatial_dims=3`) with patch-based volumetric extraction to compare spatial dynamics against the 2D baseline.
* **Diagnostic Observations & Pipeline Discrepancy:**
    * Across extended runs (2D U-Net over 23 epochs; 3D U-Net over 8 epochs), training loss curves exhibited severe instability, oscillating erratically at elevated values (>1.2 - 1.4) without standard convergence decay.
    * Concurrently, validation metrics flatlined at ~0.10 Mean Dice, mirroring results across both 2D and 3D architectures.
* **Checkpoint Saved:** `ai-module/pretrained_models/best-unet3d_1-10.pth`(No changes in the 2du-net best weight)
* **Wandb visualization**: 
![2du-net-1/10](logs_and_benchmark/2du-net_1_10.png)
![3du-net-1/10](logs_and_benchmark/3du-net_1_10.png)
---

## 3. Preprocessing Showcase: Raw vs. Standardized MRI

The following visualization demonstrates the effectiveness of our MONAI-based preprocessing pipeline on a randomly sampled patient (`BraTS20_Training_001`). Notice how the intense scanner spikes in the Raw T1CE image obscure the brain tissue, while the harmonized pipeline sharply defines the enhancing tumor boundaries.

![Multi-Modal MRI Preprocessing Showcase](logs_and_benchmark/monai_preprocessing_all_modalities.png)

---

## 4. Directory Structure

```text
.
├── docker-compose.yaml                   # Unified deployment configuration (WIP)
├── README.md                             # Project documentation and R&D tracking
├── logs_and_benchmark/                   # System logs, metrics, and visual benchmarks
│   └── monai_preprocessing_all_modalities.jpg
│
├── ai-module/                            # [CORE 1] Deep Learning & P2P Swarm Engine
│   ├── requirements.txt
│   ├── configs/                          # Hyperparameter YAML configurations
│   ├── data_splitting/                   # Scripts for Non-IID clinical data sharding
│   ├── dl_core/                          # PyTorch/MONAI architectures, losses, and transforms
│   ├── network/                          # P2P gRPC Data Plane & Discovery Service
│   │   ├── discovery_server/
│   │   ├── p2p_node/
│   │   └── protos/                       # gRPC interface definitions
│   ├── notebooks/                        # Experimental R&D tracking
│   │   └── 30_9.ipynb                    # 2D U-Net Baseline and Preprocessing EDA
│   ├── pretrained_models/                # Model weight checkpoints
│   │   └── best_unet2d_30-9.pth          # Stage 1 Baseline weights
│   └── testing_subjects/                 # Standardized MRI cases for inference testing
│
├── backend/                              # [CORE 2] FastAPI Control Plane (WIP)
│   └── requirements.txt
│
└── frontend/                             # [CORE 3] ReactJS Clinical Viewer (WIP)
```

---