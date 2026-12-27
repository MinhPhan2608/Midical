from __future__ import annotations

import asyncio
import json
import shutil
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.core.storage import case_mask_path, case_scan_path, hospital_dataset_dir
from app.database import get_db
from app.models import Hospital, InferenceCase, LocalTrainingSample, User
from app.schemas import (
    CreateCaseRequest,
    InferenceCaseOut,
    LocalTrainingSampleOut,
    RunInferenceRequest,
)
from app.services.inference_client import (
    case_progress_broker,
    preprocess_training_sample_via_service,
    run_inference_job_sync,
)
from app.services.swarm_grpc_client import get_ledger

router = APIRouter(prefix="/cases", tags=["inference"])

MODALITY_ORDER = ("flair", "t1", "t1ce", "t2")


def _to_case_out(case: InferenceCase) -> InferenceCaseOut:
    paths = case.modality_paths or {}
    avail = [m for m in MODALITY_ORDER if paths.get(m)]
    return InferenceCaseOut(
        id=case.id,
        hospital_id=case.hospital_id,
        hospital_code=case.hospital.hospital_code if case.hospital else None,
        created_by=case.created_by,
        case_label=case.case_label,
        patient_ref=case.patient_ref,
        status=case.status,
        progress=case.progress,
        progress_stage=case.progress_stage,
        progress_message=case.progress_message,
        model_round_id=case.model_round_id,
        model_weight_hash=case.model_weight_hash,
        available_modalities=avail,
        modality_mask=case.modality_mask or [0.0, 0.0, 0.0, 0.0],
        has_prediction=bool(case.pred_mask_path and Path(case.pred_mask_path).exists()),
        metrics_json=case.metrics_json,
        error_message=case.error_message,
        created_at=case.created_at,
        completed_at=case.completed_at,
    )


def _get_accessible_case(db: Session, case_id: str, user: User) -> InferenceCase:
    case = db.query(InferenceCase).filter(InferenceCase.id == case_id).first()
    if not case:
        raise HTTPException(status_code=404, detail="Inference case not found")
    if user.role != "NETWORK_ADMIN" and case.hospital_id != user.hospital_id:
        raise HTTPException(status_code=403, detail="Access denied for another hospital's case")
    return case


def _resolve_expected_weight_hash(db: Session, round_id: int) -> str | None:
    hospitals = db.query(Hospital).filter(Hospital.status.in_(["ACTIVE", "APPROVED"])).all()
    endpoints = [h.grpc_endpoint for h in hospitals if h.grpc_endpoint]
    records = get_ledger(endpoints, from_round=0, timeout=2.0)
    for rec in records:
        blk = rec.get("block", {})
        if int(blk.get("round_id", -1)) == round_id:
            return str(blk.get("global_weight_hash", "")) or None
    return None


@router.get("", response_model=list[InferenceCaseOut])
def list_cases(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    q = db.query(InferenceCase)
    if current_user.role != "NETWORK_ADMIN":
        if not current_user.hospital_id:
            return []
        q = q.filter(InferenceCase.hospital_id == current_user.hospital_id)
    rows = q.order_by(InferenceCase.created_at.desc()).all()
    return [_to_case_out(c) for c in rows]


@router.post("", response_model=InferenceCaseOut, status_code=status.HTTP_201_CREATED)
def create_case(
    payload: CreateCaseRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    hospital_id = payload.hospital_id if current_user.role == "NETWORK_ADMIN" else current_user.hospital_id
    if not hospital_id:
        # Fallback for NETWORK_ADMIN if hospital_id not supplied: assign first active hospital
        first_hosp = db.query(Hospital).order_by(Hospital.created_at.asc()).first()
        if not first_hosp:
            raise HTTPException(status_code=400, detail="No hospital available to bind case")
        hospital_id = first_hosp.id

    case = InferenceCase(
        hospital_id=hospital_id,
        created_by=current_user.id,
        case_label=payload.case_label.strip(),
        patient_ref=(payload.patient_ref.strip() if payload.patient_ref else None),
        status="DRAFT",
        model_round_id=payload.model_round_id,
        modality_paths={},
        modality_mask=[0.0, 0.0, 0.0, 0.0],
    )
    db.add(case)
    db.commit()
    db.refresh(case)
    return _to_case_out(case)


@router.get("/{case_id}", response_model=InferenceCaseOut)
def get_case(
    case_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = _get_accessible_case(db, case_id, current_user)
    return _to_case_out(case)


@router.post("/{case_id}/upload", response_model=InferenceCaseOut)
def upload_modalities(
    case_id: str,
    flair: UploadFile | None = File(default=None),
    t1: UploadFile | None = File(default=None),
    t1ce: UploadFile | None = File(default=None),
    t2: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = _get_accessible_case(db, case_id, current_user)
    uploads = {"flair": flair, "t1": t1, "t1ce": t1ce, "t2": t2}
    if not any(uploads.values()):
        raise HTTPException(status_code=400, detail="Please upload at least 1 NIfTI modality file")

    paths = dict(case.modality_paths or {})
    for mod, fobj in uploads.items():
        if fobj is None:
            continue
        fname = fobj.filename or f"{mod}.nii.gz"
        if not (fname.lower().endswith(".nii") or fname.lower().endswith(".nii.gz")):
            raise HTTPException(status_code=422, detail=f"Invalid file format for {mod}: must be .nii or .nii.gz")
        dest = case_scan_path(case.id, mod, fname)
        with open(dest, "wb") as out_f:
            shutil.copyfileobj(fobj.file, out_f)
        paths[mod] = str(dest)

    mask = [1.0 if paths.get(m) else 0.0 for m in MODALITY_ORDER]
    case.modality_paths = paths
    case.modality_mask = mask
    db.commit()
    db.refresh(case)
    return _to_case_out(case)


@router.post("/{case_id}/infer", response_model=InferenceCaseOut)
def start_inference(
    case_id: str,
    payload: RunInferenceRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = _get_accessible_case(db, case_id, current_user)
    paths = case.modality_paths or {}
    if not any(paths.get(m) for m in MODALITY_ORDER):
        raise HTTPException(status_code=400, detail="Upload at least 1 MRI modality before running inference")
    if case.status == "RUNNING":
        raise HTTPException(status_code=409, detail="Inference is already running for this case")

    round_id = payload.model_round_id if payload.model_round_id is not None else case.model_round_id
    expected_hash = _resolve_expected_weight_hash(db, round_id)

    case.status = "QUEUED"
    case.model_round_id = round_id
    case.progress = 1
    case.progress_stage = "queued"
    case.progress_message = f"Queued Global Model Round {round_id} inference..."
    case.error_message = None
    db.commit()
    db.refresh(case)

    t = threading.Thread(
        target=run_inference_job_sync,
        args=(case.id, round_id, expected_hash, payload.batch_size),
        daemon=True,
    )
    t.start()
    return _to_case_out(case)


@router.get("/{case_id}/stream")
async def stream_case_progress(
    case_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = _get_accessible_case(db, case_id, current_user)
    initial_payload = {
        "status": case.status,
        "stage": case.progress_stage,
        "progress": case.progress,
        "message": case.progress_message,
        "metrics": case.metrics_json,
        "error": case.error_message,
    }
    loop = asyncio.get_running_loop()
    queue = case_progress_broker.subscribe(case_id, loop)

    async def _gen():
        try:
            yield f"data: {json.dumps(initial_payload)}\n\n"
            if case.status in ("COMPLETED", "FAILED"):
                return
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=20.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                    if ev.get("status") in ("COMPLETED", "FAILED"):
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            case_progress_broker.unsubscribe(case_id, queue)

    return StreamingResponse(_gen(), media_type="text/event-stream")


@router.get("/{case_id}/files/{artifact}")
def download_case_file(
    case_id: str,
    artifact: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = _get_accessible_case(db, case_id, current_user)
    art = artifact.lower().strip()
    if art == "mask":
        path_str = case.pred_mask_path
    elif art in MODALITY_ORDER:
        path_str = (case.modality_paths or {}).get(art)
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported artifact '{artifact}'")

    if not path_str or not Path(path_str).exists():
        raise HTTPException(status_code=404, detail=f"Artifact '{artifact}' not found for case")

    file_path = Path(path_str)
    media_type = "application/gzip" if file_path.name.endswith(".gz") else "application/octet-stream"
    return FileResponse(path=str(file_path), filename=file_path.name, media_type=media_type)


@router.post("/{case_id}/training-sample", response_model=LocalTrainingSampleOut, status_code=status.HTTP_201_CREATED)
def add_case_to_training_pool(
    case_id: str,
    label_source: str = Form(default="UPLOADED_GT"),
    use_predicted_mask: bool = Form(default=False),
    gt_mask: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    case = _get_accessible_case(db, case_id, current_user)
    hosp = db.query(Hospital).filter(Hospital.id == case.hospital_id).first()
    if not hosp:
        raise HTTPException(status_code=404, detail="Hospital not found")

    if gt_mask is not None:
        fname = gt_mask.filename or "gt_mask.nii.gz"
        ext = ".nii.gz" if fname.lower().endswith(".nii.gz") else ".nii"
        gt_dest = case_mask_path(case.id, f"gt_submitted{ext}")
        with open(gt_dest, "wb") as out_f:
            shutil.copyfileobj(gt_mask.file, out_f)
        gt_path_str = str(gt_dest)
    elif use_predicted_mask and case.pred_mask_path and Path(case.pred_mask_path).exists():
        gt_path_str = case.pred_mask_path
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide a ground-truth NIfTI mask file or set use_predicted_mask=true after inference",
        )

    data_dir = Path(hosp.data_dir) if hosp.data_dir else hospital_dataset_dir(hosp.hospital_code)
    out_npz = data_dir / f"case_{case.id[:8]}.npz"

    try:
        res = preprocess_training_sample_via_service(
            modality_paths=case.modality_paths or {},
            gt_mask_path=gt_path_str,
            output_npz_path=str(out_npz),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"AI preprocessing service error: {exc}")

    sample = LocalTrainingSample(
        hospital_id=hosp.id,
        source_case_id=case.id,
        label_source=label_source,
        gt_mask_path=gt_path_str,
        processed_npz_path=res["output_npz_path"],
        slice_count=int(res["slice_count"]),
        tumor_slice_count=int(res["tumor_slice_count"]),
        modality_mask=res.get("modality_mask", case.modality_mask),
        created_by=current_user.id,
    )
    db.add(sample)
    db.commit()
    db.refresh(sample)
    return LocalTrainingSampleOut.model_validate(sample)
