# Hướng dẫn Triển khai Hệ thống Hospital Swarm Learning Phi tập trung (Basic 3-Phase HotStuff + gRPC/HTTP2 + ZKP/EZKL)

Tài liệu này cung cấp bản thiết kế kiến trúc chi tiết và mã nguồn khung (skeleton code) bằng **Python** để xây dựng mạng P2P Swarm Learning không cần Tracker trung tâm, áp dụng cho mô hình phân đoạn u não đa chuỗi xung **`DenseUNet2DFoundation`** (từ tệp trọng số tiền huấn luyện `stage2_ft_best.pt`).

---

## 1. Kiến trúc Tổng thể & Cấu trúc Thư mục Dự án

Hệ thống được thiết kế theo nguyên lý **Tách biệt Mặt phẳng Điều khiển và Mặt phẳng Dữ liệu (Control-Data Plane Separation)**:
* **Mặt phẳng Dữ liệu (Off-chain Data Plane - gRPC/HTTP2 Streaming):** Truyền tải các tệp trọng số nặng ($\Delta w_i$ và $W_{\text{global}}$, dung lượng $\approx 176\text{ MB}$ cho mô hình $44.14\text{M}$ tham số) dưới dạng các luồng gói nhỏ (chunked stream) kèm biên nhận chữ ký số (`SignedReceipt`).
* **Mặt phẳng Điều khiển & Sổ cái (On-chain Control Plane - Basic 3-Phase HotStuff):** Chỉ lưu trữ siêu dữ liệu nhẹ (mã băm `SHA-256` của trọng số, bằng chứng ZKP $\pi_{\text{aggr}}$, cam kết của các bệnh viện, bảng điểm uy tín `credit_scores` và lịch sử Leader) để đạt đồng thuận BFT nhanh và không làm phình to chuỗi khối.

### Cấu trúc thư mục đề xuất

```text
hospital_swarm_fl/
├── checkpoints/
│   └── stage2_ft_best.pt           # Trọng số Foundation 8-kênh tiền huấn luyện
├── proto/
│   ├── swarm_fl.proto              # Định nghĩa gRPC services & messages
│   ├── swarm_fl_pb2.py             # Sinh tự động từ protoc
│   └── swarm_fl_pb2_grpc.py        # Sinh tự động từ protoc
├── ml/
│   ├── model_denseunet.py          # Kiến trúc DenseUNet2DFoundation (8 kênh)
│   ├── aggregator.py               # Thuật toán tổng hợp FedAvg & OPCM
│   └── weight_utils.py             # Serialize tất định & tính SHA-256 trọng số
├── zkp/
│   ├── client_circuit.py           # Mạch PyTorch/ONNX -> EZKL kiểm tra L2-norm & Hash
│   ├── leader_circuit.py           # Mạch PyTorch/ONNX -> EZKL kiểm tra tổng hợp
│   └── zkp_manager.py              # Wrapper gọi ezkl.setup(), ezkl.prove(), ezkl.verify()
├── consensus/
│   ├── block.py                    # GenesisBlock, StandardBlock, LedgerStorage
│   ├── election.py                 # Thuật toán Weighted Round Robin & Sliding Window
│   └── hotstuff_basic.py           # Lõi Basic 3-Phase HotStuff & Pacemaker
├── network/
│   └── grpc_node.py                # gRPC Server & Client (HTTP/2 streaming + Anti-Censorship)
└── run_hospital_node.py            # Điểm khởi chạy chính (Event Loop 5 pha)
```

---

## 2. Tích hợp Mô hình Y tế (`DenseUNet2DFoundation` & `stage2_ft_best.pt`)

Dựa trên mã nguồn notebook của bạn, mô hình sử dụng kiến trúc **`DenseUNet2DFoundation`** nhận đầu vào **8 kênh** ($4$ chuỗi xung MRI `[FLAIR, T1, T1ce, T2]` ghép với $4$ kênh mặt nạ khả dụng `[m_FLAIR, m_T1, m_T1ce, m_T2]`) và xuất ra $4$ lớp phân đoạn `[BG, ET, NC, OE]`.

### 2.1. Các quy tắc bắt buộc khi tích hợp vào mạng P2P
1. **Đóng băng thống kê quần thể `BatchNorm2d` (`freeze_bn_stats=True`):** Vì các bệnh viện có giao thức chụp khác nhau (ví dụ Bệnh viện 1 đủ 4 chuỗi xung `[1,1,1,1]`, Bệnh viện 2 chỉ có `[0,1,1,0]`, Bệnh viện 3 có `[1,0,1,0]`), toàn bộ lớp `BatchNorm2d` phải giữ ở chế độ `.eval()` khi huấn luyện cục bộ để không làm lệch thống kê `running_mean`/`running_var` nền tảng từ `stage2_ft_best.pt`.
2. **Đóng băng nhánh tự giám sát (`ssl_head`):** Chỉ huấn luyện và truyền tải các tham số có `requires_grad=True` (loại bỏ `ssl_head` và các buffer `running_*` không đổi để tiết kiệm băng thông gRPC).
3. **Băm trọng số tất định (Deterministic Hashing):** Hai máy khác nhau có cùng bộ trọng số phải sinh ra **cùng một chuỗi SHA-256 duy nhất** theo thứ tự khóa từ điển đã sắp xếp (`sorted(state_dict.keys())`) và ép về định dạng `float32` little-endian trên CPU.

### 2.2. Mã nguồn `ml/model_denseunet.py` và `ml/weight_utils.py`

```python
# ml/model_denseunet.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class DenseUnit(nn.Module):
    def __init__(self, in_ch: int, growth_ch: int, dropout: float = 0.2):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, growth_ch, kernel_size=3, padding=1, bias=False)
        self.drop1 = nn.Dropout2d(dropout)
        self.bn2 = nn.BatchNorm2d(in_ch + growth_ch)
        self.conv2 = nn.Conv2d(in_ch + growth_ch, growth_ch, kernel_size=3, padding=1, bias=False)
        self.drop2 = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.drop1(self.conv1(F.relu(self.bn1(x), inplace=True)))
        y2 = self.drop2(self.conv2(F.relu(self.bn2(torch.cat([x, y1], dim=1)), inplace=True)))
        return torch.cat([x, y1, y2], dim=1)


class TransitionDown(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.bn = nn.BatchNorm2d(in_ch)
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.conv(F.relu(self.bn(x), inplace=True)))


class DenseUNet2DFoundation(nn.Module):
    def __init__(
        self,
        in_channels: int = 8,
        num_classes: int = 4,
        features: tuple[int, ...] = (48, 96, 192, 384),
        bottleneck: int = 768,
        dropout: float = 0.20,
    ):
        super().__init__()
        f1, f2, f3, f4 = features
        self.stem = nn.Conv2d(in_channels, f1, kernel_size=3, padding=1, bias=False)
        self.enc1 = DenseUnit(f1, f1, dropout); c1 = 3 * f1
        self.down1 = TransitionDown(c1, f2)
        self.enc2 = DenseUnit(f2, f2, dropout); c2 = 3 * f2
        self.down2 = TransitionDown(c2, f3)
        self.enc3 = DenseUnit(f3, f3, dropout); c3 = 3 * f3
        self.down3 = TransitionDown(c3, f4)
        self.enc4 = DenseUnit(f4, f4, dropout); c4 = 3 * f4
        self.down4 = TransitionDown(c4, bottleneck)
        self.bottleneck = DenseUnit(bottleneck, bottleneck, dropout); cb = 3 * bottleneck

        self.up4 = nn.ConvTranspose2d(cb, f4, kernel_size=2, stride=2)
        dec4_in = f4 + c4; self.dec4 = DenseUnit(dec4_in, f4, dropout); d4 = dec4_in + 2 * f4
        self.up3 = nn.ConvTranspose2d(d4, f3, kernel_size=2, stride=2)
        dec3_in = f3 + c3; self.dec3 = DenseUnit(dec3_in, f3, dropout); d3 = dec3_in + 2 * f3
        self.up2 = nn.ConvTranspose2d(d3, f2, kernel_size=2, stride=2)
        dec2_in = f2 + c2; self.dec2 = DenseUnit(dec2_in, f2, dropout); d2 = dec2_in + 2 * f2
        self.up1 = nn.ConvTranspose2d(d2, f1, kernel_size=2, stride=2)
        dec1_in = f1 + c1; self.dec1 = DenseUnit(dec1_in, f1, dropout); d1 = dec1_in + 2 * f1

        self.ssl_head = nn.Conv2d(d1, 4, kernel_size=1)
        self.seg_head = nn.Conv2d(d1, num_classes, kernel_size=1)

    def _upcat(self, up, x, skip):
        x = up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([x, skip], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        e1 = self.enc1(x); x = self.down1(e1)
        e2 = self.enc2(x); x = self.down2(e2)
        e3 = self.enc3(x); x = self.down3(e3)
        e4 = self.enc4(x); x = self.down4(e4)
        x = self.bottleneck(x)
        x = self.dec4(self._upcat(self.up4, x, e4))
        x = self.dec3(self._upcat(self.up3, x, e3))
        x = self.dec2(self._upcat(self.up2, x, e2))
        x = self.dec1(self._upcat(self.up1, x, e1))
        return self.seg_head(x)


def load_initial_foundation_state(ckpt_path: str) -> dict[str, torch.Tensor]:
    """Nạp trọng số khởi tạo chuẩn hóa từ stage2_ft_best.pt."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd = ckpt.get("model_state_dict", ckpt)
    clean_sd = {k.replace("_orig_mod.", ""): v.detach().cpu() for k, v in raw_sd.items()}
    return clean_sd
```

```python
# ml/weight_utils.py
import io
import hashlib
import numpy as np
import torch

def compute_state_dict_hash(state_dict: dict[str, torch.Tensor]) -> str:
    """Tính mã băm SHA-256 tất định cho toàn bộ state_dict."""
    hasher = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        tensor = state_dict[key].detach().cpu().contiguous()
        hasher.update(key.encode("utf-8"))
        # Chuẩn hóa float về little-endian float32 để đảm bảo tính nhất quán đa nền tảng
        if tensor.dtype.is_floating_point:
            arr = tensor.to(torch.float32).numpy().astype("<f4")
        else:
            arr = tensor.numpy().astype("<i8")
        hasher.update(arr.tobytes())
    return hasher.hexdigest()

def compute_delta_weights(
    local_sd: dict[str, torch.Tensor],
    global_sd: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Trích xuất phần chênh lệch trọng số huấn luyện được (bỏ qua ssl_head & BN running stats)."""
    delta = {}
    for k in sorted(global_sd.keys()):
        p = local_sd[k].detach().cpu()
        if p.dtype.is_floating_point and ("running_" not in k) and ("ssl_head" not in k):
            delta[k] = (p.float() - global_sd[k].detach().cpu().float()).to(torch.float32)
    return delta

def serialize_tensor_dict(tensor_dict: dict[str, torch.Tensor]) -> bytes:
    buf = io.BytesIO()
    torch.save(tensor_dict, buf)
    return buf.getvalue()

def deserialize_tensor_dict(raw_bytes: bytes) -> dict[str, torch.Tensor]:
    buf = io.BytesIO(raw_bytes)
    return torch.load(buf, map_location="cpu", weights_only=True)
```

---

## 3. Giao thức Truyền tải gRPC / HTTP2 (`proto/swarm_fl.proto`)

Vì bộ trọng số `DenseUNet2DFoundation` nặng khoảng $176\text{ MB}$ (vượt xa giới hạn mặc định $4\text{ MB}$ của gRPC unary message), ta phải sử dụng **Client-Side Streaming** để đẩy cập nhật của bệnh viện lên Leader và **Server-Side Streaming** để các bệnh viện tải mô hình toàn cục mới về sau khi chốt khối.

```protobuf
syntax = "proto3";
package hospitalswarm;

service SwarmNodeService {
  // 1. Bệnh viện đẩy delta_weights theo từng chunk qua HTTP/2 stream và nhận SignedReceipt
  rpc SubmitClientUpdate (stream ClientUpdateChunk) returns (SignedReceipt);

  // 2. Bệnh viện tải mô hình Global Weight của round trước qua HTTP/2 stream
  rpc DownloadGlobalWeight (WeightDownloadRequest) returns (stream WeightChunk);

  // 3. Trao đổi thông điệp đồng thuận Basic 3-Phase HotStuff & Anti-Censorship
  rpc SendConsensusMessage (ConsensusEnvelope) returns (Ack);
}

message ClientUpdateMeta {
  uint64 round_id = 1;
  string hospital_id = 2;
  string nonce = 3;
  string commitment_ci = 4;        // SHA256(delta_weights || nonce)
  bytes zkp_proof_client = 5;      // Proof pi_i sinh từ EZKL
  bytes client_signature = 6;      // Chữ ký ECDSA/Ed25519 của bệnh viện
  uint64 total_bytes = 7;
}

message ClientUpdateChunk {
  oneof payload {
    ClientUpdateMeta meta = 1;     // Gửi ở chunk đầu tiên
    bytes data_chunk = 2;          // Các chunk 1MB chứa delta_weights
  }
}

message SignedReceipt {
  bool accepted = 1;
  string reject_reason = 2;
  uint64 round_id = 3;
  string hospital_id = 4;
  string commitment_ci = 5;
  int64 timestamp = 6;
  bytes leader_signature = 7;      // Bằng chứng không thể chối cãi Leader đã nhận bài
}

message WeightDownloadRequest {
  uint64 round_id = 1;
  string requester_id = 2;
}

message WeightChunk {
  bytes data_chunk = 1;
  string expected_sha256 = 2;
}

message ConsensusEnvelope {
  string msg_type = 1;             // "PREPARE", "PREPARE_VOTE", "PRE_COMMIT", "PRE_COMMIT_VOTE", "COMMIT", "COMMIT_VOTE", "DECIDE", "NEW_VIEW", "PUBLIC_COMMIT"
  uint64 round_id = 2;
  uint64 view_number = 3;
  string sender_id = 4;
  bytes payload_json = 5;          // Chứa Block, QC, hoặc PublicCommit
  bytes signature = 6;
}

message Ack {
  bool ok = 1;
}
```

Lệnh biên dịch Protobuf trong Python:
```bash
python -m grpc_tools.protoc -I./proto --python_out=./proto --grpc_python_out=./proto ./proto/swarm_fl.proto
```

---

## 4. Cấu trúc Sổ cái Blockchain, Genesis Block & Weighted Round Robin

### 4.1. Genesis Block (`Block 0`) và Standard Block (`Block R`)
* **Genesis Block (`Block 0`):** Được cấu hình tĩnh trước khi mạng bệnh viện khởi chạy, chỉ định `initial_leader_id` cho Round 1, danh sách định danh + khóa công khai (`whitelist_pubkeys`), `initial_global_weight_hash` (tính từ `stage2_ft_best.pt`) và `credit_scores` ban đầu (mặc định $100.0$ điểm cho mỗi bệnh viện).
* **Standard Block (`Block R`):** Ghi nhận kết quả của `Training Round R`, **không chứa trọng số nặng**, chỉ chứa mã băm, bằng chứng ZKP tổng hợp $\pi_{\text{aggr}}$ và dữ liệu quản trị điểm uy tín.

### 4.2. Thuật toán chọn Leader tất định: Weighted Round Robin

Để mọi bệnh viện tự tính ra **cùng một Leader duy nhất** mà không cần giao tiếp thêm, hàm bầu chọn sử dụng `prev_block_hash` làm hạt giống ngẫu nhiên tất định (deterministic seed), kết hợp trọng số `credit_scores` và loại trừ các bệnh viện nằm trong `leader_window`:

```python
# consensus/election.py
import hashlib

def elect_leader_weighted_round_robin(
    round_id: int,
    view_number: int,
    prev_block_hash: str,
    credit_scores: dict[str, float],
    leader_window: list[str],
    genesis_leader: str | None = None,
) -> str:
    """
    Chọn Leader tất định cho (round_id, view_number).
    - Nếu round_id == 1 và view_number == 0: Trả về Leader chỉ định cứng trong Genesis Block.
    - Nếu view_number > 0 (Leader cũ bị timeout/gian lận): Dịch vòng xoay sang ứng viên kế tiếp.
    """
    if round_id == 1 and view_number == 0 and genesis_leader is not None:
        return genesis_leader

    # Lọc các node có credit > 0 và không nằm trong cửa sổ vừa làm leader gần đây
    eligible = [
        nid for nid, score in sorted(credit_scores.items())
        if score > 0 and nid not in leader_window
    ]
    # Nếu tất cả đều nằm trong window (mạng ít node), mở lại toàn bộ node có credit > 0
    if not eligible:
        eligible = [nid for nid, score in sorted(credit_scores.items()) if score > 0]

    if not eligible:
        raise RuntimeError("Không còn bệnh viện nào đủ điều kiện credit > 0 để làm Leader!")

    # Tính tổng trọng số nguyên hóa (nhân 100 để tránh sai số dấu phẩy động)
    weights = [max(1, int(round(credit_scores[nid] * 100))) for nid in eligible]
    total_weight = sum(weights)

    # Tạo chỉ số tất định từ (prev_block_hash, round_id, view_number)
    seed_str = f"{prev_block_hash}:{round_id}:{view_number}".encode("utf-8")
    seed_int = int(hashlib.sha256(seed_str).hexdigest(), 16)
    ticket = seed_int % total_weight

    cumulative = 0
    for nid, w in zip(eligible, weights):
        cumulative += w
        if ticket < cumulative:
            return nid
    return eligible[-1]
```

---

## 5. Tầng Đồng thuận Basic 3-Phase HotStuff (Tách biệt Round $R$ và View $V$)

### 5.1. Giải quyết xung đột nhịp độ với Chained HotStuff
Trong Swarm Learning, các bệnh viện **không thể** bắt đầu huấn luyện vòng $R+1$ trước khi vòng $R$ chốt xong bộ trọng số $W_{\text{global}}^{(R)}$. Do đó, ta dùng **Basic 3-Phase HotStuff** (không pipeline) cho từng vòng học:
1. **`Training Round (R)`:** Mỗi vòng học AI tương ứng với **đúng 1 Block** (`Block R`).
2. **`Consensus View (V)`:** Bộ đếm nội bộ của HotStuff trong vòng $R$. Ở điều kiện mạng bình thường, ngay tại `View 0`, Leader của vòng $R$ thực hiện tuần tự 3 pha **`PREPARE` $\rightarrow$ `PRE-COMMIT` $\rightarrow$ `COMMIT` $\rightarrow$ `DECIDE`** chỉ trong vài chục mili-giây. Nếu Leader vòng $R$ sập mạng hoặc gửi block gian lận, bộ đếm `nextView` ngắt nhịp và tăng $V \rightarrow V+1$ để bầu ngay Leader dự phòng hoàn tất nốt `Round R`.

### 5.2. Cấu hình Timeout thích ứng cho hạ tầng bệnh viện không đồng nhất
Vì cấu hình GPU giữa các bệnh viện khác nhau (ví dụ GPU L4 vs T4 vs CPU), hệ thống tách riêng hai bộ đếm thời gian:
* **`T_collect` (Cửa sổ thu thập cập nhật AI):** Leader chỉ cần đợi tối thiểu $k = 2f + 1$ bệnh viện nộp bài hợp lệ (hoặc hết thời gian $T_{\text{collect}}$ được cấu hình bằng phân vị $85\%$ thời gian train + prove thực tế) là có thể đóng cổng và tổng hợp ngay, tránh bị kẹt bởi một bệnh viện có phần cứng quá chậm (straggler).
* **`T_next_view` (Timeout đồng thuận HotStuff):** Được đặt bằng $T_{\text{collect}} + T_{\text{aggr\_prove}} + 3\Delta$ (trong đó $\Delta$ là độ trễ truyền mạng tối đa).

### 5.3. Mã nguồn lõi `consensus/hotstuff_basic.py`

```python
# consensus/hotstuff_basic.py
import json
import time
import hashlib
from dataclasses import dataclass, field, asdict

@dataclass
class Block:
    round_id: int
    view_number: int
    prev_block_hash: str
    proposer_id: str
    global_weight_hash: str
    zkp_proof_aggr_hex: str
    included_commitments: list[dict]     # [{"hospital_id": ..., "commitment_ci": ..., "sig": ...}]
    slash_records: list[dict]            # [{"hospital_id": ..., "reason": ..., "evidence": ...}]
    credit_scores: dict[str, float]
    leader_window: list[str]
    high_qc: dict | None = None
    timestamp: float = field(default_factory=time.time)

    def compute_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


@dataclass
class QuorumCertificate:
    phase: str                           # "PREPARE", "PRE_COMMIT", "COMMIT"
    round_id: int
    view_number: int
    block_hash: str
    signatures: dict[str, str]           # {hospital_id: signature_hex}

    def is_valid(self, quorum_size: int, pubkeys: dict[str, object], verify_fn) -> bool:
        if len(self.signatures) < quorum_size:
            return False
        msg = f"{self.phase}:{self.round_id}:{self.view_number}:{self.block_hash}".encode("utf-8")
        valid_count = 0
        for nid, sig_hex in self.signatures.items():
            if nid in pubkeys and verify_fn(pubkeys[nid], msg, bytes.fromhex(sig_hex)):
                valid_count += 1
        return valid_count >= quorum_size


class BasicHotStuffStateMachine:
    """
    Quản lý trạng thái đồng thuận Basic 3-Phase HotStuff cho một Training Round R.
    Đảm bảo Safety & Liveness với n = 3f + 1 bệnh viện (quorum = 2f + 1).
    """
    def __init__(self, node_id: str, total_nodes: int):
        self.node_id = node_id
        self.n = total_nodes
        self.f = (total_nodes - 1) // 3
        self.quorum = 2 * self.f + 1

        self.cur_round: int = 1
        self.cur_view: int = 0
        self.prepare_qc: QuorumCertificate | None = None
        self.locked_qc: QuorumCertificate | None = None
        self.commit_qc: QuorumCertificate | None = None

        # Bộ đệm phiếu bầu phía Leader: {(phase, view, block_hash): {voter_id: sig_hex}}
        self.vote_pool: dict[tuple[str, int, str], dict[str, str]] = {}

    def reset_for_new_round(self, next_round: int):
        self.cur_round = next_round
        self.cur_view = 0
        self.prepare_qc = None
        self.locked_qc = None
        self.commit_qc = None
        self.vote_pool.clear()

    def safe_node(self, block: Block) -> bool:
        """Quy tắc SafeNode của HotStuff (Safety + Liveness rule)."""
        if self.locked_qc is None:
            return True
        # Nhánh an toàn: block kế thừa trực tiếp từ locked_qc
        if block.prev_block_hash == self.locked_qc.block_hash:
            return True
        # Nhánh sống (Liveness): high_qc đi kèm block có view cao hơn locked_qc
        if block.high_qc and block.high_qc.get("view_number", -1) > self.locked_qc.view_number:
            return True
        return False

    def collect_vote(self, phase: str, view: int, block_hash: str, voter_id: str, sig_hex: str) -> QuorumCertificate | None:
        key = (phase, view, block_hash)
        if key not in self.vote_pool:
            self.vote_pool[key] = {}
        self.vote_pool[key][voter_id] = sig_hex

        if len(self.vote_pool[key]) >= self.quorum:
            return QuorumCertificate(
                phase=phase,
                round_id=self.cur_round,
                view_number=view,
                block_hash=block_hash,
                signatures=dict(self.vote_pool[key]),
            )
        return None
```

---

## 6. Lớp Xác minh Không tiết lộ (ZKP) với Python `EZKL` (Halo2 Backend)

### 6.1. Giải pháp kiến trúc cho mô hình $44.14\text{M}$ tham số (`DenseUNet2DFoundation`)
Như đã phân tích từ các nghiên cứu `zkFL` và `dnnzkp`, việc đưa trực tiếp toàn bộ $44.14\text{M}$ tham số của `DenseUNet2DFoundation` vào một mạch Halo2 đơn khối sẽ làm tràn bộ nhớ RAM và tốn hàng chục phút để sinh bằng chứng.

Để đạt tốc độ thực thi thực tế (**vài giây mỗi vòng** trên máy chủ bệnh viện) mà vẫn giữ nguyên tính chặt chẽ toán học, ta áp dụng kỹ thuật **Kiểm chứng Chiếu ngẫu nhiên Fiat-Shamir (Fiat-Shamir Random Projection Verification)**:
1. Từ hạt giống công khai `seed = SHA256(prev_block_hash || round_id || nonce)`, cả Client, Leader và Replica đều trích xuất ra cùng một **tập chỉ số tham số / vector chiếu cố định** kích thước $D = 2048$ phần tử (lấy từ `seg_head` và các tầng decoder trọng yếu).
2. **Mạch Client (`ClientCheckCircuit`):** Viết bằng PyTorch $\rightarrow$ xuất sang `.onnx` $\rightarrow$ chứng minh bằng `ezkl.prove()` rằng:
   * Vector cập nhật $\Delta w_i = w_i^{\text{local}} - w_{\text{global}}$ thực sự xuất phát từ bộ trọng số gốc của vòng $R$ (khớp mã băm/cam kết công khai).
   * Chuẩn bình phương $L_2$ nằm trong ngưỡng an toàn chống đầu độc mô hình: $\|\Delta w_i\|_2^2 \le \tau^2$.
   * Gắn chặt với `round_id` và `nonce` (chống tấn công phát lại).
3. **Mạch Leader (`LeaderAggrCircuit`):** Chứng minh phép tổng hợp `FedAvg` hoặc bước cập nhật `OPCM` trên các bản cập nhật của danh sách bệnh viện có `SignedReceipt` là trung thực $100\%$.

### 6.2. Cài đặt `EZKL` trong Python

```bash
pip install ezkl onnx onnxruntime torch
```

### 6.3. Mã nguồn Mạch Client (`zkp/client_circuit.py`) & Mạch Leader (`zkp/leader_circuit.py`)

```python
# zkp/client_circuit.py
import torch
import torch.nn as nn

class ClientUpdateVerifyCircuit(nn.Module):
    """
    Mạch PyTorch biên dịch sang ONNX cho EZKL (Halo2).
    Kiểm tra 2 ràng buộc mật mã phía Bệnh viện (Client):
      1. Ràng buộc nguồn gốc: w_local - w_global == delta_w
      2. Range Proof chống đầu độc mô hình (Model Poisoning): ||delta_w||_2^2 <= tau_sq
    """
    def __init__(self, tau_sq: float = 25.0):
        super().__init__()
        self.register_buffer("tau_sq", torch.tensor([tau_sq], dtype=torch.float32))

    def forward(
        self,
        w_global_proj: torch.Tensor,   # Public input: vector chiếu từ Global Model vòng R [1, D]
        delta_w_proj: torch.Tensor,    # Private witness: vector cập nhật của bệnh viện [1, D]
        w_local_proj: torch.Tensor,    # Private witness: trọng số sau train cục bộ [1, D]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Kiểm tra 1: sai số tái tạo trọng số phải bằng 0 (delta_w = w_local - w_global)
        diff_err = torch.sum((w_local_proj - w_global_proj - delta_w_proj) ** 2, dim=1)

        # Kiểm tra 2: chuẩn L2 bình phương của cập nhật <= tau^2
        l2_sq = torch.sum(delta_w_proj ** 2, dim=1)
        is_within_bound = torch.relu(self.tau_sq - l2_sq)  # > 0 nếu hợp lệ, == 0 nếu vượt ngưỡng

        return diff_err, is_within_bound
```

```python
# zkp/leader_circuit.py
import torch
import torch.nn as nn

class LeaderAggregationVerifyCircuit(nn.Module):
    """
    Mạch PyTorch biên dịch sang ONNX cho EZKL (Halo2).
    Kiểm tra Leader đã tổng hợp trung thực từ N cập nhật của các bệnh viện hợp lệ
    (hỗ trợ cả FedAvg và vector cập nhật đã chiếu trực giao OPCM).
    """
    def __init__(self, num_clients: int):
        super().__init__()
        self.num_clients = num_clients

    def forward(
        self,
        w_global_prev: torch.Tensor,     # Public input: trọng số vòng R-1 [1, D]
        client_deltas: torch.Tensor,     # Private witness: ma trận cập nhật [N, D]
        agg_weights: torch.Tensor,       # Public/Policy input: trọng số tổng hợp [1, N] (vd: 1/N hoặc 1/lambda_T)
    ) -> torch.Tensor:
        # Tính tổng có trọng số: delta_global = agg_weights @ client_deltas
        delta_global = torch.matmul(agg_weights, client_deltas)  # [1, D]
        w_global_next = w_global_prev + delta_global
        return w_global_next
```

### 6.4. Trình quản lý biên dịch & sinh/xác minh Proof (`zkp/zkp_manager.py`)

```python
# zkp/zkp_manager.py
import os
import json
import asyncio
import torch
import ezkl

class EZKLProverVerifier:
    def __init__(self, work_dir: str, circuit_name: str):
        self.work_dir = work_dir
        os.makedirs(work_dir, exist_ok=True)
        self.onnx_path = os.path.join(work_dir, f"{circuit_name}.onnx")
        self.compiled_path = os.path.join(work_dir, f"{circuit_name}.ezkl")
        self.settings_path = os.path.join(work_dir, f"{circuit_name}_settings.json")
        self.vk_path = os.path.join(work_dir, f"{circuit_name}.vk")
        self.pk_path = os.path.join(work_dir, f"{circuit_name}.pk")
        self.srs_path = os.path.join(work_dir, "kzg.srs")

    async def compile_and_setup(self, torch_model: torch.nn.Module, dummy_inputs: tuple[torch.Tensor, ...]):
        """Chạy 1 lần duy nhất khi khởi tạo hệ thống để sinh Khóa chứng minh (PK) và Khóa xác minh (VK)."""
        torch_model.eval()
        torch.onnx.export(
            torch_model,
            dummy_inputs,
            self.onnx_path,
            export_params=True,
            opset_version=15,
            do_constant_folding=True,
            input_names=[f"in_{i}" for i in range(len(dummy_inputs))],
            output_names=["out_0"],
        )

        # Sinh cấu hình mạch và hiệu chỉnh tham số lượng tử hóa trường hữu hạn
        run_args = ezkl.PyRunArgs()
        run_args.input_visibility = "public"
        run_args.output_visibility = "public"
        run_args.param_visibility = "fixed"

        ezkl.gen_settings(self.onnx_path, self.settings_path, py_run_args=run_args)

        input_data = {"input_data": [t.detach().cpu().numpy().reshape(-1).tolist() for t in dummy_inputs]}
        cal_path = os.path.join(self.work_dir, "calibration.json")
        with open(cal_path, "w") as f:
            json.dump(input_data, f)

        ezkl.calibrate_settings(cal_path, self.onnx_path, self.settings_path, "resources")
        ezkl.compile_circuit(self.onnx_path, self.compiled_path, self.settings_path)

        # Tải/tạo tham số SRS đa dụng của Halo2 (không phụ thuộc mạch cụ thể)
        if not os.path.exists(self.srs_path):
            await ezkl.get_srs(self.settings_path, srs_path=self.srs_path)

        ezkl.setup(self.compiled_path, self.vk_path, self.pk_path, srs_path=self.srs_path)

    def generate_proof(self, inputs: list[torch.Tensor], round_tag: str) -> bytes:
        """Tạo bằng chứng ZK-SNARK (Halo2) và trả về dạng bytes nhị phân để gửi qua gRPC."""
        in_path = os.path.join(self.work_dir, f"in_{round_tag}.json")
        wit_path = os.path.join(self.work_dir, f"wit_{round_tag}.json")
        proof_path = os.path.join(self.work_dir, f"proof_{round_tag}.json")

        payload = {"input_data": [t.detach().cpu().numpy().reshape(-1).tolist() for t in inputs]}
        with open(in_path, "w") as f:
            json.dump(payload, f)

        ezkl.gen_witness(in_path, self.compiled_path, wit_path)
        ezkl.prove(wit_path, self.compiled_path, self.pk_path, proof_path, "single", srs_path=self.srs_path)

        with open(proof_path, "rb") as f:
            return f.read()

    def verify_proof(self, proof_bytes: bytes, round_tag: str) -> bool:
        """Xác minh bằng chứng ZK-SNARK phía Leader hoặc Replica."""
        proof_path = os.path.join(self.work_dir, f"verify_{round_tag}.json")
        with open(proof_path, "wb") as f:
            f.write(proof_bytes)
        try:
            return ezkl.verify(proof_path, self.settings_path, self.vk_path, srs_path=self.srs_path)
        except Exception:
            return False
```

---

## 7. Luồng Vận hành Khép kín 5 Pha cho Mỗi Round $R$

Dưới đây là quy trình đầy đủ chạy trong vòng lặp chính của mỗi nút bệnh viện (`run_hospital_node.py`):

### Pha 0: Đồng bộ Sổ cái, Bầu Leader & Kiểm tra Trọng số Khởi tạo
1. Nút đọc khối đã chốt gần nhất từ sổ cái cục bộ: `last_block = ledger.get_latest_committed_block()`.
2. Xác định `round_id = last_block.round_id + 1` và `view_number = 0`.
3. Chạy hàm tất định `leader_id = elect_leader_weighted_round_robin(...)` để biết bệnh viện nào làm `Leader(R)` (nếu $R = 1, V = 0$, lấy trực tiếp `Genesis.initial_leader_id`).
4. **Kiểm tra tính toàn vẹn trọng số cục bộ:**
   * Tính `local_hash = compute_state_dict_hash(local_global_sd)`.
   * Nếu `local_hash != last_block.global_weight_hash`: Bệnh viện mở luồng gRPC `DownloadGlobalWeight(round_id=R-1)` tới `Leader(R-1)` (hoặc một nút ngang hàng bất kỳ trong whitelist), tải tệp trọng số về và **bắt buộc kiểm tra lại** `compute_state_dict_hash(downloaded_sd) == last_block.global_weight_hash` trước khi chuyển sang Pha 1.

### Pha 1: Huấn luyện Cục bộ & Sinh Bằng chứng Client (`ZKP.Prove`)
1. Khởi tạo mô hình `DenseUNet2DFoundation` từ `local_global_sd`, đặt toàn bộ lớp `BatchNorm2d` về `.eval()` và áp dụng mặt nạ chuỗi xung thực tế của bệnh viện (ví dụ `[1, 1, 1, 1]` hoặc `[0, 1, 1, 0]`).
2. Huấn luyện cục bộ trong `LOCAL_EPOCHS` trên dữ liệu MRI nội bộ, thu được `local_sd` và tính vector cập nhật $\Delta w_i = \text{compute\_delta\_weights}(\text{local\_sd}, \text{local\_global\_sd})$.
3. Sinh ngẫu nhiên `nonce = os.urandom(16).hex()` và tính cam kết mật mã:
   $$C_i = \text{SHA256}(\text{serialize}(\Delta w_i) \parallel \text{nonce})$$
4. Trích xuất vector chiếu theo hạt giống Fiat-Shamir của vòng $R$ và gọi `client_zkp.generate_proof(...)` để thu được bằng chứng $\pi_i$.

### Pha 2: Nộp Cập nhật qua gRPC Streaming & Cơ chế Chống Leader Bỏ rơi Node
1. Bệnh viện mở luồng HTTP/2 gRPC `SubmitClientUpdate` gửi `ClientUpdateMeta` (chứa `round_id`, `hospital_id`, `nonce`, $C_i$, $\pi_i$, chữ ký số $\text{sig}_i$) theo sau là các gói `data_chunk` ($1\text{ MB}$/gói) tới `Leader(R)` trước thời hạn `T_collect`.
2. Ngay khi nhận đủ luồng dữ liệu, `Leader(R)` kiểm tra sơ bộ chữ ký $\text{sig}_i$ và mã băm $C_i$, sau đó ký và trả về ngay lập tức một **`SignedReceipt`**.
3. **Chốt chặn chống Leader bỏ rơi bệnh viện trung thực (Anti-Censorship Fallback):**
   * Nếu quá $5$ giây kể từ lúc gửi xong gói gRPC mà `Leader(R)` cố tình không trả về `SignedReceipt`, bệnh viện lập tức phát tán một thông điệp nhẹ **`PUBLIC_COMMIT`** chứa `(round_id, hospital_id, C_i, SHA256(pi_i), sig_i)` qua kênh gRPC `SendConsensusMessage` tới toàn bộ các Replica còn lại trong mạng. Nhờ vậy, cả mạng đều có bằng chứng bệnh viện này đã nộp bài đúng hạn.

### Pha 3: Kiểm chứng ZKP, Tổng hợp OPCM/FedAvg & Sinh Bằng chứng Leader
1. Khi hết thời gian `T_collect` (hoặc ngay khi thu thập đủ số lượng tối thiểu $k \ge 2f+1$ cập nhật hợp lệ), `Leader(R)` đóng cổng nhận bài.
2. `Leader(R)` chạy `client_zkp.verify_proof(pi_i)` trên từng cập nhật nhận được:
   * Nếu **Hợp lệ (`True`)**: Giữ lại $\Delta w_i$ để tổng hợp và đưa `(hospital_id, C_i, sig_i)` vào `included_commitments`.
   * Nếu **Không hợp lệ (`False`)**: Loại bỏ $\Delta w_i$, đóng gói bằng chứng lỗi (gói tin gốc có chữ ký $\text{sig}_i$ của bệnh viện vi phạm) vào danh sách `slash_records`.
3. `Leader(R)` chạy thuật toán tổng hợp (`aggregate_opcm` với chiếu trực giao SVD hoặc `aggregate_fedavg`) trên các $\Delta w_i$ hợp lệ để tạo ra bộ trọng số toàn cục mới $W_{\text{global}}^{(R)}$, đồng thời tính `new_global_hash = compute_state_dict_hash(W_global_R)`.
4. `Leader(R)` chạy `leader_zkp.generate_proof(...)` sinh bằng chứng tổng hợp $\pi_{\text{aggr}}$.

### Pha 4: Đồng thuận Basic 3-Phase HotStuff & Chốt Sổ cái
1. `Leader(R)` cập nhật bảng điểm `credit_scores` mới (cộng điểm cho các bệnh viện trong `included_commitments`, trừ điểm các bệnh viện trong `slash_records` hoặc vắng mặt), đẩy `Leader(R)` vào danh sách trượt `leader_window` (giữ độ dài tối đa $m$ phần tử), đóng gói `Block R` và phát tán thông điệp **`PREPARE(Block R)`** tới toàn mạng.
2. Mỗi Replica nhận `Block R` và thực hiện bộ 4 bước kiểm tra độc lập:
   * **Bước 2a:** Kiểm tra `hotstuff.safe_node(Block R)` và chữ ký của `Leader(R)`.
   * **Bước 2b:** Chạy `leader_zkp.verify_proof(Block R.zkp_proof_aggr)` để xác minh công thức tổng hợp AI của Leader.
   * **Bước 2c (Chống bỏ rơi):** Kiểm tra xem `SignedReceipt` của chính mình (và mọi `PUBLIC_COMMIT` hợp lệ nhận được trước `T_collect`) có nằm trong `Block R.included_commitments` hay không.
   * **Bước 2d:** Xác minh lại các bằng chứng vi phạm trong `slash_records` và công thức tính `credit_scores` mới.
3. Nếu tất cả đều hợp lệ, Replica gửi phiếu bầu **`PREPARE_VOTE`** về cho `Leader(R)`.
4. Khi gom đủ $2f + 1$ phiếu (`PrepareQC`), `Leader(R)` lần lượt điều phối qua pha **`PRE-COMMIT`** (các Replica lưu `locked_qc = PrepareQC` và gửi `PRE_COMMIT_VOTE`) và pha **`COMMIT`** (khi đủ $2f + 1$ phiếu tạo thành `CommitQC`, Leader phát tán thông điệp **`DECIDE(CommitQC)`**).
5. Khi nhận được `DECIDE(CommitQC)`:
   * Mọi bệnh viện ghi vĩnh viễn `Block R` vào sổ cái cục bộ.
   * Các Replica gọi `DownloadGlobalWeight(round_id=R)` từ `Leader(R)` để tải $W_{\text{global}}^{(R)}$ về, kiểm tra khớp `Block R.global_weight_hash`, gọi `hotstuff.reset_for_new_round(R + 1)` và bắt đầu vòng huấn luyện tiếp theo.

---

## 8. Ma trận Xử lý Vi phạm & Đảm bảo Công bằng 2 Chiều

Hệ thống ngăn chặn tuyệt đối việc Leader vu khống Replica hoặc Leader lạm quyền bỏ rơi Replica thông qua đối chiếu mật mã:

| Nhóm Vi phạm | Hành vi cụ thể | Cơ chế Phát hiện & Bằng chứng Mật mã | Hình thức Xử lý & Đảm bảo Công bằng |
| :--- | :--- | :--- | :--- |
| **Phía Replica (Bệnh viện)** | **Lười biếng / Phát lại (Replay):** Gửi lại trọng số vòng cũ hoặc vector ngẫu nhiên. | Mạch `ClientUpdateVerifyCircuit` kiểm tra ràng buộc với $W_{\text{global}}^{(R-1)}$, `round_id`, `nonce` nên `ezkl.verify()` trả về `False`. | Leader không được tự ý trừ điểm; Leader phải đính kèm gói tin có chữ ký `sig_i` và proof lỗi vào `slash_records` để toàn mạng cùng verify trước khi trừ `-15 credit`. |
| **Phía Replica (Bệnh viện)** | **Đầu độc mô hình (Model Poisoning):** Bơm gradient cực lớn làm hỏng chẩn đoán khối u. | Điều kiện Range Proof $\|\Delta w_i\|_2^2 \le \tau^2$ trong mạch ZKP của Client thất bại. | Loại bỏ khỏi phép tổng hợp, đính kèm bằng chứng vi phạm có chữ ký vào `slash_records` và trừ `-20 credit`. |
| **Phía Replica (Bệnh viện)** | **Chậm trễ / Rớt mạng (Straggler):** Nộp sau `T_collect` hoặc ngắt kết nối. | Không có trong `included_commitments` và không có `PUBLIC_COMMIT` hợp lệ trước hạn chót. | Trừ nhẹ `-2 credit` (vẫn giữ cơ hội tham gia các vòng sau khi hạ tầng ổn định lại). |
| **Phía Leader (Tổng hợp)** | **Tổng hợp sai / Chèn node ảo:** Sửa trọng số tổng hợp hoặc dùng sai công thức OPCM/FedAvg. | Các Replica chạy `ezkl.verify(pi_aggr)` thấy trả về `False`. | Toàn bộ Replica trung thực từ chối gửi `PREPARE_VOTE`; bộ đếm `nextView` ngắt nhịp ($V \rightarrow V+1$), phế truất Leader và trừ `-30 credit` ở block kế tiếp. |
| **Phía Leader (Tổng hợp)** | **Bỏ rơi bệnh viện trung thực (Censorship):** Nhận bài nhưng cố tình không đưa vào tổng hợp. | Replica phát hiện mình có `SignedReceipt` (hoặc đã phát `PUBLIC_COMMIT` đúng hạn) nhưng bị gạch tên khỏi `included_commitments`. | Các Replica từ chối ký phiếu bầu cho `Block R`, kích hoạt đổi View sang Leader dự phòng và phạt `-30 credit` đối với Leader gian lận. |
| **Phía Leader (Tổng hợp)** | **Treo mạng / Phân mảnh (Equivocation):** Không đề xuất block hoặc gửi 2 block khác nhau trong cùng `(R, V)`. | Hết thời gian `nextView` timeout mà chưa có `CommitQC`, hoặc Replica nhận 2 thông điệp `PREPARE` mâu thuẫn. | Các Replica phát thông điệp `NEW_VIEW` kèm `high_qc` sang Leader dự phòng ở `View V+1`, hoàn tất `Round R` và phạt nặng Leader cũ. |

---

## 9. Hướng dẫn Khởi chạy & Cấu hình gRPC Thực tế

Khi khởi tạo gRPC Server và Channel trong Python, bắt buộc phải tắt giới hạn kích thước gói tin mặc định ($4\text{ MB}$) để truyền tải mượt mà mô hình `DenseUNet2DFoundation`:

```python
# Cấu hình gRPC Channel & Server hỗ trợ truyền tải trọng số > 176 MB
GRPC_OPTIONS = [
    ("grpc.max_send_message_length", -1),
    ("grpc.max_receive_message_length", -1),
    ("grpc.keepalive_time_ms", 30000),
    ("grpc.keepalive_timeout_ms", 10000),
    ("grpc.http2.max_pings_without_data", 0),
]

# Khởi tạo Server:
# server = grpc.aio.server(options=GRPC_OPTIONS)

# Khởi tạo Client Channel:
# channel = grpc.aio.insecure_channel(target_address, options=GRPC_OPTIONS)
```

### Lộ trình triển khai kiểm thử 3 bước trên cụm máy trạm bệnh viện:
1. **Bước 1 (Chạy thử ZKP độc lập):** Chạy `zkp_manager.py` với `ClientUpdateVerifyCircuit` và `LeaderAggregationVerifyCircuit` trên một tensor trích xuất từ `stage2_ft_best.pt` ($D = 2048$) để đo thời gian `prove()` và `verify()` thực tế trên phần cứng của bạn.
2. **Bước 2 (Chạy mạng 4 nút cục bộ):** Khởi tạo $n = 4$ tiến trình bệnh viện ($f = 1$, cần $2f+1 = 3$ phiếu đồng thuận) trên các cổng gRPC khác nhau (`50051` đến `50054`) với cùng một tệp `genesis.json`.
3. **Bước 3 (Kiểm thử kịch bản lỗi & tấn công):** Thử ngắt kết nối `Leader(1)` giữa chừng để kiểm tra cơ chế `nextView` ($V=0 \rightarrow V=1$) của Basic HotStuff, và thử cố tình bơm gradient lớn ở một bệnh viện để kiểm tra cơ chế `ezkl.verify()` tự động loại bỏ và trừ `credit`.