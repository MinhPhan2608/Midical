# SwarmNeuro — Decentralized Swarm Learning & 8-Channel Brain Tumor Segmentation Platform (SE374)

A full-stack decentralized clinical AI platform built on:
- **AI & Federated Methodology (`kaboom-ieee`)**: 8-channel modality-conditioned 2D `DenseUNet2DFoundation` (44.15M params, supporting 1–4 MRI sequences `[FLAIR, T1, T1ce, T2]` with missing-modality binary masks), **Fed-TIES** (magnitude-trimmed sign-consensus merging) and **Fed-MSCR** (8-channel modality-aware stem-gated sign-consensus merging), plus `Fed-OPCM`, `FedAvg`, and `FedProx`.
- **Pure-P2P Consensus & Cryptography (`ai-module/`)**: Basic 3-Phase **HotStuff BFT** consensus over gRPC HTTP/2 streaming, **Zero-Knowledge Proofs** (Halo2 `EZKL` & `fast` algebraic transcript), Weighted Round-Robin Leader Election, Two-Way Reputation Credit/Slashing Ledger, and **Dynamic Hospital Node Onboarding** (`RegisterPeer`, `GetPeerRegistry`, `Block.new_peers`).
- **Control Plane & Auth (`backend/`)**: Lean FastAPI + PostgreSQL + JWT RBAC (`NETWORK_ADMIN`, `HOSPITAL_ADMIN`, `DOCTOR`), SSE live telemetry, local node subprocess spawner & external config bundle exporter, and async inference bridge.
- **Clinical & Swarm Web UI (`frontend/`)**: React 19 + TypeScript + Tailwind CSS + `@niivue/niivue` 2D MPR / 3D medical viewer + Recharts reputation analytics.

---

## 1. Quick Start

### Option A: Local macOS Development (Apple Silicon MPS / CPU + Local PostgreSQL)
1. Ensure PostgreSQL 16 is running with database `se374_swarm` (or set `DATABASE_URL` in `backend/.env` based on `backend/.env.example`):
   ```bash
   docker run -d --name se374_pg -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=se374_swarm -p 5432:5432 postgres:16-alpine
   ```
2. Launch the complete stack (4 Genesis Swarm Daemon Nodes + AI Inference Service `:8001` + FastAPI `:8000` + Vite UI `:5173`):
   ```bash
   ./dev_up.sh
   ```
3. Open **http://localhost:5173** and sign in with seeded demo accounts:
   - **`NETWORK_ADMIN`**: `admin@swarm.med` / `admin123` (approve & spawn new hospital nodes, trigger Swarm rounds)
   - **`HOSPITAL_ADMIN`**: `hospadmin@brats2020.med` / `hosp123` (register hospital node, export config bundle, add doctors)
   - **`DOCTOR`**: `doctor@brats2020.med` / `doctor123` (run Global Model inference on 1–4 NIfTI scans, annotate/contribute local training samples)
4. Stop all local processes:
   ```bash
   ./dev_down.sh
   ```

### Option B: Full-Stack Docker Compose
```bash
docker compose up --build
```
- Web UI: **http://localhost:3000**
- FastAPI Swagger Docs: **http://localhost:8000/docs**
- AI Inference Service Health: **http://localhost:8001/health**

---

## 2. Core Use Cases

### Use Case 1: Global Model Inference (Missing-Modality 1–4 NIfTI)
1. Navigate to **Global Inference** -> click **New Inference Case**.
2. Select any committed **Global Model Round** (Round `0` pretrained `stage2_ft_best.pt` or any newly committed Swarm round `R1..RN`).
3. Upload **1 to 4 NIfTI files** (`FLAIR`, `T1`, `T1ce`, `T2`); missing sequences are automatically masked to `0`.
4. The dedicated **AI Inference Service** (`:8001`) verifies the checkpoint's deterministic `SHA-256` hash against the committed ledger, executes slice-by-slice 8-channel `DenseUNet2D` inference with live SSE progress, applies 3D LCC postprocessing, and renders the result in the **NiiVue 2D MPR / 3D Viewer** alongside physical `WT / TC / ET` volumes ($\text{cm}^3$).
5. Clinicians can optionally upload a ground-truth `.nii.gz` mask (or paint directly in NiiVue) to add a preprocessed `.npz` sample into their hospital node's local training pool (raw scans never leave the hospital).

### Use Case 2: Dynamic New Hospital Onboarding & Swarm Training
1. Register a `HOSPITAL_ADMIN` account and submit a **New Hospital Node** onboarding request under **Hospital Nodes** (specify hospital code, name, available MRI modalities, and `LOCAL_MANAGED` or `EXTERNAL` mode).
2. Sign in as `NETWORK_ADMIN`, click **Approve** (generates an Ed25519 keypair and broadcasts `RegisterPeer` across active Swarm peers), then either:
   - Click **Spawn Local Node** for 1-click local onboarding demo (new node automatically fetches peer registry, syncs committed ledger blocks & downloads the latest SHA-256 verified Global Model), OR
   - Click **Config** to download the Ed25519 key, CLI command, and Docker Compose snippet for running the hospital node on an external server.
3. Go to **Swarm Monitor**, select aggregation algorithm (`Fed-TIES`, `Fed-MSCR`, `Fed-OPCM`, `FedAvg`, or `FedProx`), ZKP backend (`fast` or `ezkl`), and data mode (`simulate` or `deploy`), and click **Start Round**. Watch the live HotStuff phase stepper commit the new block and update the **Blockchain Ledger** & **Global Inference** model dropdown.

---

## 3. Verification & Automated Tests

### AI Module Unit & Inference Tests
```bash
HOME=/tmp EZKL_REPO_PATH=/tmp/.ezkl_swarm \
PYTHONPATH="ai-module/.venv/lib/python3.12/site-packages:ai-module:ai-module/network:ai-module/network/protos" \
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m unittest \
  ai-module/tests/test_dl_core.py \
  ai-module/tests/test_swarm_network.py \
  ai-module/tests/test_inference.py -v
```

### AI Module E2E Pure-P2P Swarm + Dynamic 5th Hospital Join Tests
```bash
HOME=/tmp EZKL_REPO_PATH=/tmp/.ezkl_swarm \
PYTHONPATH="ai-module/.venv/lib/python3.12/site-packages:ai-module:ai-module/tests:ai-module/network:ai-module/network/protos" \
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m unittest \
  ai-module/tests/test_e2e_swarm_round.py -v
```

### Backend FastAPI RBAC & Onboarding Integration Tests
```bash
PYTHONPATH="backend/.venv/lib/python3.12/site-packages:backend:ai-module/network/protos" \
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12 -m unittest \
  backend/tests/test_api.py -v
```

### Frontend Typecheck & Production Build
```bash
npm --prefix frontend run build
```
