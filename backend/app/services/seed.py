from __future__ import annotations

import json
import logging
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import settings
from app.core.security import hash_password
from app.core.storage import ensure_storage_dirs, hospital_dataset_dir
from app.models import Hospital, User

logger = logging.getLogger("backend.seed")

GENESIS_HOSPITALS = [
    {
        "hospital_code": "hospital_brats2020",
        "name": "BraTS 2020 Tertiary Neuro-Oncology Center",
        "port": 50051,
        "modality_mask": [1.0, 1.0, 1.0, 1.0],
    },
    {
        "hospital_code": "hospital_brats2021",
        "name": "BraTS 2021 Regional Surgical Hospital",
        "port": 50052,
        "modality_mask": [0.0, 1.0, 1.0, 0.0],
    },
    {
        "hospital_code": "hospital_brats2022",
        "name": "BraTS 2022 Longitudinal Glioma Clinic",
        "port": 50053,
        "modality_mask": [1.0, 0.0, 1.0, 1.0],
    },
    {
        "hospital_code": "hospital_peds_ssa",
        "name": "Pediatric & SSA Multi-Site MRI Center",
        "port": 50054,
        "modality_mask": [1.0, 1.0, 1.0, 0.0],
    },
]


def seed_initial_data(db: Session) -> None:
    ensure_storage_dirs()

    # Load genesis.json pubkeys if already initialized
    genesis_peers: dict = {}
    genesis_file = Path(settings.GENESIS_DIR) / "genesis.json"
    if genesis_file.exists():
        try:
            genesis_peers = json.loads(genesis_file.read_text(encoding="utf-8")).get("peers", {})
        except Exception:
            pass

    hospitals_by_code: dict[str, Hospital] = {}
    for item in GENESIS_HOSPITALS:
        code = item["hospital_code"]
        existing = db.query(Hospital).filter(Hospital.hospital_code == code).first()
        host = code if settings.SWARM_HOST_MODE == "docker" else "127.0.0.1"
        endpoint = f"{host}:{item['port']}"
        pubkey = genesis_peers.get(code, {}).get("pubkey_hex")
        key_file = Path(settings.GENESIS_DIR) / "keys" / f"{code}.key"

        if not existing:
            hosp = Hospital(
                hospital_code=code,
                name=item["name"],
                status="ACTIVE",
                grpc_endpoint=endpoint,
                modality_mask=item["modality_mask"],
                pubkey_hex=pubkey,
                key_file_path=str(key_file) if key_file.exists() else None,
                spawn_mode="GENESIS",
                credit_score=100.0,
                data_dir=str(hospital_dataset_dir(code)),
            )
            db.add(hosp)
            db.flush()
            hospitals_by_code[code] = hosp
        else:
            if pubkey and not existing.pubkey_hex:
                existing.pubkey_hex = pubkey
            hospitals_by_code[code] = existing

    # Seed default users (idempotent)
    default_users = [
        {
            "email": "admin@swarm.med",
            "password": "admin123",
            "full_name": "Swarm Network Administrator",
            "role": "NETWORK_ADMIN",
            "hospital_id": None,
        },
        {
            "email": "hospadmin@brats2020.med",
            "password": "hosp123",
            "full_name": "Dr. Minh — BraTS2020 Hospital Admin",
            "role": "HOSPITAL_ADMIN",
            "hospital_id": hospitals_by_code["hospital_brats2020"].id,
        },
        {
            "email": "doctor@brats2020.med",
            "password": "doctor123",
            "full_name": "Dr. Lan — Neuroradiologist",
            "role": "DOCTOR",
            "hospital_id": hospitals_by_code["hospital_brats2020"].id,
        },
    ]

    for u in default_users:
        if not db.query(User).filter(User.email == u["email"]).first():
            db.add(
                User(
                    email=u["email"],
                    password_hash=hash_password(u["password"]),
                    full_name=u["full_name"],
                    role=u["role"],
                    hospital_id=u["hospital_id"],
                    is_active=True,
                )
            )
    db.commit()
    logger.info("Database seeded with Genesis hospitals and default RBAC accounts.")
