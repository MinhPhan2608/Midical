from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
from pathlib import Path

from app.config import settings
from app.core.storage import ensure_storage_dirs, hospital_dataset_dir
from app.models import Hospital

logger = logging.getLogger("backend.node_spawner")


def _ai_pythonpath() -> str:
    ai_dir = Path(settings.AI_MODULE_DIR)
    venv_site = ai_dir / ".venv" / "lib" / "python3.12" / "site-packages"
    parts = [
        str(venv_site),
        str(ai_dir),
        str(ai_dir / "network"),
        str(ai_dir / "network" / "protos"),
    ]
    return ":".join(parts)


def generate_ed25519_keypair(hospital_code: str) -> tuple[str, str, str]:
    """
    Generates an Ed25519 keypair `(privkey_hex, pubkey_hex, key_file_path)` and persists
    the private key inside `GENESIS_DIR/keys/{hospital_code}.key`.
    Uses `cryptography` directly if installed, otherwise delegates to `ai-module` Python.
    """
    keys_dir = Path(settings.GENESIS_DIR) / "keys"
    keys_dir.mkdir(parents=True, exist_ok=True)
    key_file = keys_dir / f"{hospital_code}.key"

    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        priv = Ed25519PrivateKey.generate()
        priv_hex = priv.private_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PrivateFormat.Raw,
            encryption_algorithm=serialization.NoEncryption(),
        ).hex()
        pub_hex = priv.public_key().public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        ).hex()
    except ImportError:
        env = dict(os.environ)
        env["PYTHONPATH"] = _ai_pythonpath()
        code = (
            "import json; from consensus.crypto import generate_ed25519_keypair; "
            "p, u = generate_ed25519_keypair(); print(json.dumps({'priv': p, 'pub': u}))"
        )
        out = subprocess.check_output([settings.AI_PYTHON, "-c", code], env=env, text=True)
        parsed = json.loads(out.strip())
        priv_hex, pub_hex = parsed["priv"], parsed["pub"]

    key_file.write_text(priv_hex, encoding="utf-8")
    return priv_hex, pub_hex, str(key_file)


def allocate_next_local_endpoint(existing_endpoints: list[str]) -> str:
    used_ports: set[int] = set()
    for ep in existing_endpoints:
        try:
            used_ports.add(int(ep.rsplit(":", 1)[-1]))
        except ValueError:
            pass
    port = settings.DYNAMIC_NODE_PORT_START
    while port in used_ports:
        port += 1
    host = "127.0.0.1" if settings.SWARM_HOST_MODE == "local" else "0.0.0.0"
    return f"{host}:{port}"


def is_pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def spawn_local_hospital_node(hospital: Hospital, bootstrap_peer: str) -> int:
    """Spawns a detached `HospitalSwarmNode --daemon` process for 1-click local onboarding demo."""
    if is_pid_alive(hospital.managed_pid):
        return int(hospital.managed_pid)

    dirs = ensure_storage_dirs()
    data_dir = Path(hospital.data_dir) if hospital.data_dir else hospital_dataset_dir(hospital.hospital_code)
    data_dir.mkdir(parents=True, exist_ok=True)

    log_path = dirs["node_logs"] / f"{hospital.hospital_code}.log"
    node_script = Path(settings.AI_MODULE_DIR) / "network" / "p2p_node" / "hospital_swarm_node.py"
    mask_str = ",".join(str(float(x)) for x in (hospital.modality_mask or [1.0, 1.0, 1.0, 1.0]))

    cmd = [
        settings.AI_PYTHON,
        "-u",
        str(node_script),
        "--hospital-id",
        hospital.hospital_code,
        "--genesis-dir",
        settings.GENESIS_DIR,
        "--bootstrap-peer",
        bootstrap_peer,
        "--endpoint",
        hospital.grpc_endpoint,
        "--modality-mask",
        mask_str,
        "--checkpoint",
        settings.CHECKPOINT_PATH,
        "--output-dir",
        settings.CHECKPOINTS_OUT_DIR,
        "--data-dir",
        str(data_dir),
        "--agg-method",
        "fed_ties",
        "--zkp-backend",
        "fast",
        "--mode",
        "simulate",
        "--daemon",
    ]
    if hospital.key_file_path:
        cmd.extend(["--key-file", hospital.key_file_path])

    env = dict(os.environ)
    env["PYTHONPATH"] = _ai_pythonpath()
    env.setdefault("EZKL_REPO_PATH", "/tmp/.ezkl_swarm")

    log_f = open(log_path, "a", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    logger.info(
        f"Spawned local HospitalSwarmNode '{hospital.hospital_code}' "
        f"(pid={proc.pid}, endpoint={hospital.grpc_endpoint}, bootstrap={bootstrap_peer}, log={log_path})"
    )
    return int(proc.pid)


def stop_local_hospital_node(pid: int | None) -> bool:
    if not is_pid_alive(pid):
        return False
    try:
        os.kill(int(pid), signal.SIGTERM)
        return True
    except OSError:
        return False


def build_node_config_bundle(hospital: Hospital, bootstrap_peer: str) -> dict:
    privkey_hex = ""
    if hospital.key_file_path and Path(hospital.key_file_path).exists():
        privkey_hex = Path(hospital.key_file_path).read_text(encoding="utf-8").strip()
    mask_str = ",".join(str(int(round(float(x)))) for x in (hospital.modality_mask or [1, 1, 1, 1]))
    port = hospital.grpc_endpoint.rsplit(":", 1)[-1]

    cli_command = (
        f"python3 ai-module/network/p2p_node/hospital_swarm_node.py \\\n"
        f"  --hospital-id {hospital.hospital_code} \\\n"
        f"  --bootstrap-peer {bootstrap_peer} \\\n"
        f"  --endpoint {hospital.grpc_endpoint} \\\n"
        f"  --key-file ./keys/{hospital.hospital_code}.key \\\n"
        f"  --modality-mask {mask_str} \\\n"
        f"  --checkpoint ./ai-module/stage2_ft_best.pt \\\n"
        f"  --data-dir ./storage/local_datasets/{hospital.hospital_code} \\\n"
        f"  --agg-method fed_ties --zkp-backend fast --daemon"
    )

    docker_compose_snippet = f"""services:
  {hospital.hospital_code}:
    build:
      context: .
      dockerfile: ai-module/Dockerfile
    container_name: node_{hospital.hospital_code}
    command: >
      python3 -u /app/ai-module/network/p2p_node/hospital_swarm_node.py
      --hospital-id {hospital.hospital_code}
      --bootstrap-peer {bootstrap_peer}
      --endpoint {hospital.hospital_code}:{port}
      --key-file /app/keys/{hospital.hospital_code}.key
      --modality-mask {mask_str}
      --checkpoint /app/ai-module/stage2_ft_best.pt
      --output-dir /app/ai-module/checkpoints_out
      --data-dir /app/local_dataset
      --agg-method fed_ties --zkp-backend fast --daemon
    ports:
      - "{port}:{port}"
    volumes:
      - ./ai-module/stage2_ft_best.pt:/app/ai-module/stage2_ft_best.pt:ro
      - ./keys/{hospital.hospital_code}.key:/app/keys/{hospital.hospital_code}.key:ro
      - ./local_dataset:/app/local_dataset
"""

    return {
        "hospital_code": hospital.hospital_code,
        "grpc_endpoint": hospital.grpc_endpoint,
        "bootstrap_peer": bootstrap_peer,
        "pubkey_hex": hospital.pubkey_hex or "",
        "privkey_hex": privkey_hex,
        "modality_mask": hospital.modality_mask or [1.0, 1.0, 1.0, 1.0],
        "cli_command": cli_command,
        "docker_compose_snippet": docker_compose_snippet,
    }
