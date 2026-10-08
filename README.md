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

---
### 01/10/2026 - Preprocessing Pipeline Refactoring, 3D U-Net Integration & Anomaly Investigation
* **Full-Slice Pipeline Restructuring:**
    * The `1_10_2du-net` experiment moved away from slice/patch sampling and loaded complete BraTS volumes.
    * Each training volume was loaded with `batch_size=1` and then reshaped from `[B, C, H, W, Z]` into `[B×Z, C, H, W]`, effectively exposing all ~155 axial slices of a patient to the 2D U-Net in one forward/backward pass.
    * Validation similarly evaluated complete volumes by reconstructing the predicted slices along the Z axis.
    * Switch to DiceLoss to check the raw segmentation ability.
    * Integrated Weights & Biases (`wandb`) into the training scripts for centralized, reproducible metric and artifact logging across training runs and notebook environments.
    * Implemented and executed a dedicated 3D U-Net training notebook (`spatial_dims=3`) with patch-based volumetric extraction to compare spatial dynamics against the 2D baseline.
* **Diagnostic Observations & Pipeline Discrepancy:**
    * Across extended runs (2D U-Net over 23 epochs; 3D U-Net over 8 epochs), training loss curves exhibited severe instability, oscillating erratically at elevated values (>0.964–0.974) without standard convergence decay.
    * Concurrently, validation metrics flatlined at ~0.10 Mean Dice, mirroring results across both 2D and 3D architectures.
* **Checkpoint Saved:** `ai-module/pretrained_models/best-unet3d_1-10.pth`(No changes in the 2du-net best weight)
* **Wandb visualization**: 
![2du-net-1/10](logs_and_benchmark/2du-net_1_10.png)
![3du-net-1/10](logs_and_benchmark/3du-net_1_10.png)
---

### 02/10/2026 - Keras 2D U-Net Benchmark & Offline Caching Architecture
* **Reference Implementation:** Adapted the 2D U-Net baseline from the open-source BraTS2021 Kaggle implementation ([2D U-Net BraTS21 by Abdullah Al Munem](https://www.kaggle.com/code/abdullahalmunem/2d-u-net-brats21/notebook)) and adapted it in `ai-module/notebooks/2_10.ipynb`.
* **Pipeline Acceleration (Offline Slice Caching):**
    * Identified that on-the-fly decompression and parsing of full 3D `.nii.gz` volumes via `nibabel` during each batch step starved the GPU (I/O bottleneck).
    * Developed an offline preprocessing routine that extracts valid slices (filtering for tumor-bearing slices and non-empty brain tissue), resizes them to $128 \times 128$, and caches them directly as flat `.npy` files (`/content/processed_slices/images` and `masks`).
    * Coupled with `mixed_float16` precision and `batch_size=64`, training throughput accelerated dramatically to **<30 minutes for 30 epochs** (~180ms/step).
* **Loss & Label Restructuring:**
    * Formulated custom multi-label Dice + Binary Cross-Entropy loss operating over independent sigmoid outputs: Whole Tumor (WT: labels 1+2+3), Tumor Core (TC: labels 1+3), and Enhancing Tumor (ET: label 3).
    * Enforced clinical containment constraints post-inference: $\text{ET} \subseteq \text{TC} \subseteq \text{WT}$.
* **Results & Metric Verification:**
    * Loss converged smoothly from 1.10 to ~0.04.
    * Validation Mean Dice reached **~0.79** on 2D slices and achieved **0.8427 Overall Mean Dice** (WT: 0.8963, TC: 0.8515, ET: 0.7802) when evaluated on unseen full 3D patient volumes.
* **Benchmark Visualization (Keras 2D U-Net):**
    ![Keras 2D U-Net Training Metrics](logs_and_benchmark/2d-net-keras-2_10.png)
---

### 04/10/2026 - Refactored MONAI Pipeline & Extended Convergence
* **Architecture & Pipeline Overhaul (`ai-module/notebooks/4_10.ipynb`):**
    * Migrated the MONAI pipeline to ingest pre-extracted `.npy` slices via a custom `BraTSNpyDataset`, bypassing runtime NIfTI parsing.
    * Activated PyTorch native Automatic Mixed Precision (`torch.amp.autocast('cuda')` and `GradScaler`).
    * Configured `UNet(spatial_dims=2, in_channels=4, out_channels=3, channels=(32, 64, 128, 256, 512))` with `DiceCELoss(to_onehot_y=False, sigmoid=True, squared_pred=True)` to properly model multi-label hierarchical targets.
    * Configured `DiceMetric(include_background=True, reduction="mean_batch")` to track all three tumor compartments independently.
    * Changed back from `DiceLoss` to `DiceCELoss`
    * Applied post-processing hierarchical constraints ($\text{ET} = \text{ET} \times \text{TC}$; $\text{TC} = \text{TC} \times \text{WT}$).
* **Training (50 Epochs):**
    * **At epoch 14:** Best Mean Dice reached **0.74578** (WT: 0.8002, TC: 0.73359, ET: 0.70354).
    * After 14 epochs later after epoch 14th, the mean dice score didn't get better, so I manually stopped the training process.
* **Benchmark Visualization (Refactored MONAI 2D U-Net):**
    ![Refactored MONAI 2D U-Net Training Curves](logs_and_benchmark/2du-net_4_10.png)
* **Checkpoint Saved:** `ai-module/pretrained_models/best_monai_2dunet.pth`

**Compare the pipeline from `1_10_2du-net` and `4_10`**

The two experiments use the same general 2D U-Net family, but they are **not controlled copies of the same experiment**. Several training variables changed simultaneously.

| Factor | `1_10_2du-net` | `4_10` |
|---|---|---|
| Data representation | Full 3D NIfTI volumes | Offline cached 2D `.npy` slices |
| Slice selection | All volume slices | Tumor slices + subsampled brain slices |
| Effective batching | `batch_size=1` patient volume | `batch_size=64` slices |
| U-Net channels | 16-32-64-128-256 | 32-64-128-256-512 |
| Normalization | MONAI percentile scaling + nonzero channel-wise normalization | Manual equivalent percentile/nonzero normalization |
| Loss | `DiceLoss` | `DiceCELoss` |
| Learning rate | `1e-4` | `3e-4` |
| Batch normalization | Not explicitly configured | `norm="batch"` |
| Dropout | Not configured | `dropout=0.3` |
| Precision | Standard FP32 training | AMP/FP16 |
| Validation | Full-volume reconstruction | Slice-level validation |
| Patient split | Patient-level split | Corrected patient-level split |
| Recorded Mean Dice | ~0.09–0.11 in `1_10` output | Best recorded ~0.7458 |

In `1_10`, the model receives a highly imbalanced collection of axial slices and updates once per patient volume, while using a smaller network and Dice-only loss. The later cached-slice pipeline produces much denser positive supervision and more diverse slice-level updates, while also using a larger U-Net and DiceCE objective.

---
### 05/10/2026 - V1: Higher-Resolution Input & Tumor-Aware Sampling
* Increased cached slice resolution from **128×128 → 192×192** for all four MRI modalities and masks.
* Added `WeightedRandomSampler`: tumor slices weight **3.0**, non-tumor slices **1.0**, reducing background-slice imbalance.
* Kept the 4-channel MRI / 3-channel WT-TC-ET target representation and hierarchical post-processing.
* Reduced U-Net capacity from `32-64-128-256-512` to `16-32-64-128-256`; retained batch norm, dropout `0.3`, and 2 residual units.
* Added `ReduceLROnPlateau` on validation Mean Dice (`factor=0.5`, `patience=3`, `min_lr=1e-6`).
* Added early stopping with patience **12** and minimum Mean Dice improvement of `1e-3`.
* Training: Adam, LR `3e-4`, batch size `64`, AMP/FP16, maximum **50 epochs**.
* Validation used fixed threshold `0.5` with `TC = TC × WT` and `ET = ET × TC`.
* **Best Mean Dice: ~0.7492**, stopping at epoch **32**; improvement over 04/10 was limited.

### 05/10/2026 - V2: Loss Rebalancing & More Conservative Validation
* Kept V1's **192×192** preprocessing and compact U-Net architecture.
* Reduced tumor-slice sampling from **3.0 → 2.0** while retaining `WeightedRandomSampler`.
* Explicitly changed the loss to `DiceCELoss(..., lambda_dice=1.0, lambda_ce=0.5)` to emphasize Dice over CE.
* Kept foreground normalization, 0.5–99.5 percentile clipping, four modalities, and WT/TC/ET multi-label masks.
* Validation frequency changed from every epoch to **every 2 epochs**.
* Early-stopping patience reduced from **12 → 8**; `ReduceLROnPlateau` remained unchanged.
* Training: Adam, LR `3e-4`, batch size `64`, AMP/FP16, maximum **50 epochs**.
* **Best Mean Dice: ~0.7555** (WT ~0.802, TC ~0.735, ET ~0.719), stopping at epoch **32**.
* Result suggested moderate tumor oversampling and explicit Dice/CE weighting were more effective than V1's stronger sampling.

### 05/10/2026 - V3: Augmentation, Region-Aware Sampling & Adaptive Thresholds
* Increased brain-slice density from `brain_slices[::4]` to `brain_slices[::2]`; retained tumor slices and recorded `has_tumor`, `has_tc`, and `has_et`.
* Introduced region-aware sampling: **ET 3.0, TC 3.0, WT-only 2.0, background 1.0**.
* Added training-only augmentation: two axis flips (`p=0.5` each), random 90° rotations (`p=0.30`), channel scaling `[0.90,1.10]` (`p=0.30`), and foreground shift `[-0.10,0.10]` (`p=0.20`).
* Retained the compact `16-32-64-128-256` U-Net (**1,628,798 parameters**) with Adam, LR `3e-4`, batch size `64`, AMP/FP16.
* Replaced `DiceCELoss` with custom `WeightedDiceLoss`: WT/TC/ET weights **2/3/3**, giving harder TC/ET regions greater influence.
* Kept `ReduceLROnPlateau` and early stopping patience **8**; validation ran every **2 epochs**.
* Added per-class threshold search over **0.20–0.70** instead of using a universal `0.5` threshold.
* Best checkpoint stored `model_state_dict`, `best_metric`, and `best_thresholds`; optimal thresholds were **WT 0.20 / TC 0.45 / ET 0.55**.
* **Best Mean Dice: 0.7684** at epoch **28** (WT 0.8024, TC 0.7786, ET 0.7243); training stopped at epoch **44** after degradation.
* Overall improvement from 05/10 baseline (~0.7458) to V3 was **~0.0226 Mean Dice (~3.0%)**; checkpoint `best_monai_2dunet_v4.pth`.
* **Benchmark Visualization (Enhanced MONAI 2D U-Net):**
    ![Enhanced 2D U-Net Training Curves](logs_and_benchmark/2du-net_5_10.png)

---
### 06/10/2026 : Paper-Inspired 2D Dense-UNet & Training Pipeline Update

The segmentation pipeline was reworked following the methodology described in [McHugh et al., *2D Dense-UNet: A Clinically Valid Approach to Automated Glioma Segmentation*](https://www.researchgate.net/profile/Hugh-Mchugh/publication/345224386_2D_Dense-UNet_A_Clinically_Valid_Approach_to_Automated_Glioma_Segmentation/links/5fa0f93292851c14bcff4cab/2D-Dense-UNet-A-Clinically-Valid-Approach-to-Automated-Glioma-Segmentation.pdf). The implementation is **paper-inspired rather than an exact reproduction**, with a smaller architecture and several project-specific adaptations.

#### **Dataset**

* Continued using **BraTS 2020**, with **368 valid cases** after excluding the incomplete case.
* Patient-level split remains **294 training / 74 validation patients (80/20)** with `random_state=42`.
* All **155 axial slices per patient** are retained instead of filtering to tumor/brain-containing slices.
* Total samples:

  * **45,570 training slices**
  * **11,470 validation slices**

#### **Data Representation & Preprocessing**

* Input resolution increased from **192×192 to 240×240**.
* Four MRI modalities are used: **FLAIR, T1, T1ce, T2**.
* Each slice is represented as **240×240×4**.
* Intensity preprocessing follows the paper:

  * collect non-zero voxels for each modality;
  * calculate the **95th percentile**;
  * divide non-zero intensities by the P95 value;
  * keep background voxels at zero.
* No additional Z-score normalization is applied.
* Labels are converted to four classes:

  * `0 = BG`
  * `1 = ET`
  * `2 = NC`
  * `3 = OE`
* Cached images use `float16` and are converted to `float32` during training.

#### **DataLoader**

* `batch_size=16`
* `shuffle=True`
* `drop_last=True`
* No `WeightedRandomSampler`; the complete axial-slice dataset is shuffled normally.
* Training: **2,848 batches/epoch**
* Validation is performed by reconstructing the complete patient volume rather than averaging individual slice metrics.
* DataLoader uses multiple workers, pinned memory, persistent workers and prefetching.

#### **Augmentation**

Online augmentation was simplified to follow the paper's approach:

* Random non-zero intensity shift with probability `0.75`, range `[-0.08, 0.08]`.
* Random in-plane affine transformation with probability `0.75`.
* Rotation: `[-12°, +12°]`.
* Translation: up to `6%` of image dimensions.
* Bilinear interpolation for MRI images.
* Nearest-neighbor interpolation for segmentation labels.

#### **Model Architecture**

The previous MONAI U-Net was replaced with a custom **2D Dense-UNet-inspired architecture**:

```text
Input:       4 channels
Encoder:     16 → 32 → 64 → 128
Bottleneck:  256
Decoder:     Symmetric 2D encoder-decoder
DenseUnit:   BN → Conv → Dropout → BN → Conv + dense concatenation
Dropout:     0.20
Output:      4 classes (BG / ET / NC / OE)
```

* Dense connections concatenate input and newly generated feature maps.
* Downsampling uses `1×1 Conv + 2×2 MaxPool`.
* Upsampling uses `2×2 ConvTranspose` followed by encoder skip connections.
* Total parameters: **4,911,316**.
* FP32 model parameters: approximately **18.74 MiB**.
* FP16 exported checkpoint: approximately **9.43 MiB**.
* The implementation is smaller than the architecture described in the paper and should therefore be considered a **compact adaptation**.

#### **Loss & Training**

* Changed from multi-label Weighted Dice Loss to **Weighted Cross-Entropy (WCE)**.
* Four-class pixel-frequency-based weights are used.
* Stage 2 increases the background weight by `1.25×` followed by normalization.
* Optimizer: **Adam**
* Learning rate: **1e-4**
* Mixed precision: CUDA AMP with `GradScaler`.
* Two-stage training:

  * **Stage 1: 140 epochs**
  * **Stage 2: 80 epochs**
  * **220 epochs maximum**
* Stage 2 starts from the best Stage-1 checkpoint.
* Validation is performed every **5 epochs**.
* **NOTE**: Due to hardware limitation, I manually stopped at *epoch 20th* since the execution time exceeded the colab free tier usage, but the mean dice score achieved at that epoch also higher than the score in the paper, so I think it's reasonable to use this as a baseline.

#### **Validation & Post-processing**

* Predictions use **4-class softmax + argmax**.
* WT, TC and ET are reconstructed from the multiclass segmentation.
* Metrics are calculated at the **patient/3D-volume level**.
* Connected-component post-processing is applied:

  * retain the largest connected component;
  * optionally retain the second-largest component above a volume threshold;
  * remove very small ET predictions by relabeling them as NC.
* Validation search identified:

  * second LCC ≥ **100 voxels**
  * minimum ET ≥ **100 voxels**
* Best post-processed result:

  * **WT: 0.8765**
  * **TC: 0.8307**
  * **ET: 0.7778**
  * **Mean Dice: 0.8283**
* Raw validation Mean Dice before post-processing: **0.8166**.

#### **Summary**

The main improvement is a **methodological shift toward the paper's 2D Dense-UNet pipeline**, combining:

* full axial-slice coverage;
* 240×240×4 input;
* P95 non-zero intensity normalization;
* multiclass BG/ET/NC/OE segmentation;
* Weighted Cross-Entropy;
* two-stage training;
* patient-level 3D validation;
* connected-component post-processing.

* **Benchmark Visualization (2D Dense-net):**
    ![2D Dense-net Training Curves](logs_and_benchmark/2d-densenet-6_10.png)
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