from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import get_current_user, hash_password, require_roles
from app.core.storage import hospital_dataset_dir
from app.database import get_db
from app.models import Hospital, LocalTrainingSample, User
from app.schemas import (
    CreateHospitalUserRequest,
    HospitalOut,
    HospitalRegisterRequest,
    LocalTrainingSampleOut,
    NodeConfigBundleOut,
    UserOut,
)
from app.services.node_spawner import (
    allocate_next_local_endpoint,
    build_node_config_bundle,
    generate_ed25519_keypair,
    is_pid_alive,
    spawn_local_hospital_node,
    stop_local_hospital_node,
)
from app.services.swarm_grpc_client import (
    find_first_reachable_peer,
    register_peer_across_swarm,
)

router = APIRouter(prefix="/hospitals", tags=["hospitals"])


def _to_hospital_out(db: Session, hosp: Hospital) -> HospitalOut:
    cnt = db.query(LocalTrainingSample).filter(LocalTrainingSample.hospital_id == hosp.id).count()
    pid = hosp.managed_pid if is_pid_alive(hosp.managed_pid) else None
    return HospitalOut(
        id=hosp.id,
        hospital_code=hosp.hospital_code,
        name=hosp.name,
        status=hosp.status,
        grpc_endpoint=hosp.grpc_endpoint,
        modality_mask=hosp.modality_mask or [1.0, 1.0, 1.0, 1.0],
        pubkey_hex=hosp.pubkey_hex,
        spawn_mode=hosp.spawn_mode,
        managed_pid=pid,
        credit_score=hosp.credit_score,
        data_dir=hosp.data_dir,
        notes=hosp.notes,
        sample_count=cnt,
        created_at=hosp.created_at,
    )


def _active_peer_endpoints(db: Session, exclude_code: str | None = None) -> list[str]:
    rows = db.query(Hospital).filter(Hospital.status.in_(["ACTIVE", "APPROVED"])).all()
    return [h.grpc_endpoint for h in rows if h.hospital_code != exclude_code and h.grpc_endpoint]


@router.get("", response_model=list[HospitalOut])
def list_hospitals(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    hospitals = db.query(Hospital).order_by(Hospital.created_at.asc()).all()
    return [_to_hospital_out(db, h) for h in hospitals]


@router.post("/register", response_model=HospitalOut, status_code=status.HTTP_201_CREATED)
def register_hospital(
    payload: HospitalRegisterRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN", "HOSPITAL_ADMIN")),
):
    code = payload.hospital_code.strip().lower()
    if db.query(Hospital).filter(Hospital.hospital_code == code).first():
        raise HTTPException(status_code=409, detail=f"Hospital code '{code}' already exists")

    all_eps = [h.grpc_endpoint for h in db.query(Hospital).all()]
    endpoint = (payload.grpc_endpoint or "").strip() or allocate_next_local_endpoint(all_eps)
    mask = [1.0 if float(x) > 0.5 else 0.0 for x in payload.modality_mask]
    if sum(mask) < 1.0:
        raise HTTPException(status_code=422, detail="At least one MRI modality must be enabled")

    hosp = Hospital(
        hospital_code=code,
        name=payload.name.strip(),
        status="PENDING",
        grpc_endpoint=endpoint,
        modality_mask=mask,
        spawn_mode=payload.spawn_mode,
        credit_score=100.0,
        data_dir=str(hospital_dataset_dir(code)),
        notes=payload.notes,
    )
    db.add(hosp)
    db.flush()

    # Bind registering HOSPITAL_ADMIN to this hospital if unbound
    if current_user.role == "HOSPITAL_ADMIN" and not current_user.hospital_id:
        current_user.hospital_id = hosp.id

    db.commit()
    db.refresh(hosp)
    return _to_hospital_out(db, hosp)


@router.post("/{hospital_id}/approve", response_model=HospitalOut)
def approve_hospital(
    hospital_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN")),
):
    hosp = db.query(Hospital).filter(Hospital.id == hospital_id).first()
    if not hosp:
        raise HTTPException(status_code=404, detail="Hospital not found")
    if hosp.status not in ("PENDING", "REJECTED", "SUSPENDED", "APPROVED"):
        raise HTTPException(status_code=400, detail=f"Cannot approve hospital in status '{hosp.status}'")

    if not hosp.pubkey_hex or not hosp.key_file_path:
        _, pub_hex, key_file = generate_ed25519_keypair(hosp.hospital_code)
        hosp.pubkey_hex = pub_hex
        hosp.key_file_path = key_file

    hosp.status = "APPROVED"
    db.commit()

    # Broadcast RegisterPeer across currently online Swarm peers
    endpoints = _active_peer_endpoints(db, exclude_code=hosp.hospital_code)
    if endpoints and hosp.pubkey_hex:
        register_peer_across_swarm(
            endpoints=endpoints,
            hospital_code=hosp.hospital_code,
            new_endpoint=hosp.grpc_endpoint,
            pubkey_hex=hosp.pubkey_hex,
            modality_mask=hosp.modality_mask or [1.0, 1.0, 1.0, 1.0],
            initial_credit=hosp.credit_score,
        )

    db.refresh(hosp)
    return _to_hospital_out(db, hosp)


@router.post("/{hospital_id}/reject", response_model=HospitalOut)
def reject_hospital(
    hospital_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN")),
):
    hosp = db.query(Hospital).filter(Hospital.id == hospital_id).first()
    if not hosp:
        raise HTTPException(status_code=404, detail="Hospital not found")
    hosp.status = "REJECTED"
    db.commit()
    db.refresh(hosp)
    return _to_hospital_out(db, hosp)


@router.post("/{hospital_id}/spawn", response_model=HospitalOut)
def spawn_hospital_node(
    hospital_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN")),
):
    hosp = db.query(Hospital).filter(Hospital.id == hospital_id).first()
    if not hosp:
        raise HTTPException(status_code=404, detail="Hospital not found")
    if hosp.status not in ("APPROVED", "ACTIVE"):
        raise HTTPException(status_code=400, detail="Hospital must be approved before spawning its node")

    if not hosp.pubkey_hex or not hosp.key_file_path:
        _, pub_hex, key_file = generate_ed25519_keypair(hosp.hospital_code)
        hosp.pubkey_hex = pub_hex
        hosp.key_file_path = key_file

    endpoints = _active_peer_endpoints(db, exclude_code=hosp.hospital_code)
    if endpoints:
        register_peer_across_swarm(
            endpoints=endpoints,
            hospital_code=hosp.hospital_code,
            new_endpoint=hosp.grpc_endpoint,
            pubkey_hex=hosp.pubkey_hex,
            modality_mask=hosp.modality_mask or [1.0, 1.0, 1.0, 1.0],
            initial_credit=hosp.credit_score,
        )

    bootstrap_peer = find_first_reachable_peer(endpoints) or "127.0.0.1:50051"
    pid = spawn_local_hospital_node(hosp, bootstrap_peer=bootstrap_peer)
    hosp.managed_pid = pid
    hosp.status = "ACTIVE"
    db.commit()
    db.refresh(hosp)
    return _to_hospital_out(db, hosp)


@router.post("/{hospital_id}/stop", response_model=HospitalOut)
def stop_hospital_node(
    hospital_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN")),
):
    hosp = db.query(Hospital).filter(Hospital.id == hospital_id).first()
    if not hosp:
        raise HTTPException(status_code=404, detail="Hospital not found")
    if hosp.spawn_mode == "GENESIS":
        raise HTTPException(status_code=400, detail="Genesis nodes are managed by docker-compose / run_swarm")

    stop_local_hospital_node(hosp.managed_pid)
    hosp.managed_pid = None
    if hosp.status == "ACTIVE":
        hosp.status = "APPROVED"
    db.commit()
    db.refresh(hosp)
    return _to_hospital_out(db, hosp)


@router.get("/{hospital_id}/config-bundle", response_model=NodeConfigBundleOut)
def get_config_bundle(
    hospital_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN", "HOSPITAL_ADMIN")),
):
    hosp = db.query(Hospital).filter(Hospital.id == hospital_id).first()
    if not hosp:
        raise HTTPException(status_code=404, detail="Hospital not found")
    if current_user.role == "HOSPITAL_ADMIN" and current_user.hospital_id != hosp.id:
        raise HTTPException(status_code=403, detail="Cannot access another hospital's node credentials")
    if hosp.status not in ("APPROVED", "ACTIVE"):
        raise HTTPException(status_code=400, detail="Hospital must be approved before exporting node config")

    endpoints = _active_peer_endpoints(db, exclude_code=hosp.hospital_code)
    bootstrap_peer = find_first_reachable_peer(endpoints) or "127.0.0.1:50051"
    bundle = build_node_config_bundle(hosp, bootstrap_peer=bootstrap_peer)
    return NodeConfigBundleOut(**bundle)


@router.get("/{hospital_id}/users", response_model=list[UserOut])
def list_hospital_users(
    hospital_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN", "HOSPITAL_ADMIN")),
):
    if current_user.role == "HOSPITAL_ADMIN" and current_user.hospital_id != hospital_id:
        raise HTTPException(status_code=403, detail="Cannot list users of another hospital")
    users = db.query(User).filter(User.hospital_id == hospital_id).order_by(User.created_at.asc()).all()
    return [
        UserOut(
            id=u.id,
            email=u.email,
            full_name=u.full_name,
            role=u.role,
            hospital_id=u.hospital_id,
            hospital_code=u.hospital.hospital_code if u.hospital else None,
            hospital_name=u.hospital.name if u.hospital else None,
            is_active=u.is_active,
            created_at=u.created_at,
        )
        for u in users
    ]


@router.post("/{hospital_id}/users", response_model=UserOut, status_code=status.HTTP_201_CREATED)
def create_hospital_user(
    hospital_id: str,
    payload: CreateHospitalUserRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN", "HOSPITAL_ADMIN")),
):
    if current_user.role == "HOSPITAL_ADMIN" and current_user.hospital_id != hospital_id:
        raise HTTPException(status_code=403, detail="Cannot create users in another hospital")
    hosp = db.query(Hospital).filter(Hospital.id == hospital_id).first()
    if not hosp:
        raise HTTPException(status_code=404, detail="Hospital not found")

    email_norm = payload.email.strip().lower()
    if db.query(User).filter(User.email == email_norm).first():
        raise HTTPException(status_code=409, detail="Email is already registered")

    user = User(
        email=email_norm,
        password_hash=hash_password(payload.password),
        full_name=payload.full_name.strip(),
        role=payload.role,
        hospital_id=hosp.id,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return UserOut(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        role=user.role,
        hospital_id=user.hospital_id,
        hospital_code=hosp.hospital_code,
        hospital_name=hosp.name,
        is_active=user.is_active,
        created_at=user.created_at,
    )


@router.get("/{hospital_id}/training-samples", response_model=list[LocalTrainingSampleOut])
def list_training_samples(
    hospital_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if current_user.role != "NETWORK_ADMIN" and current_user.hospital_id != hospital_id:
        raise HTTPException(status_code=403, detail="Cannot view training samples of another hospital")
    rows = (
        db.query(LocalTrainingSample)
        .filter(LocalTrainingSample.hospital_id == hospital_id)
        .order_by(LocalTrainingSample.created_at.desc())
        .all()
    )
    return [LocalTrainingSampleOut.model_validate(r) for r in rows]
