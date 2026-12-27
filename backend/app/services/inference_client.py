from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import httpx

from app.config import settings
from app.core.storage import case_mask_path
from app.database import SessionLocal
from app.models import InferenceCase

logger = logging.getLogger("backend.inference_client")


class CaseProgressBroker:
    """In-memory pub/sub broker for streaming case inference progress via SSE."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = defaultdict(list)

    def subscribe(self, case_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            self._subscribers[case_id].append((loop, q))
        return q

    def unsubscribe(self, case_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            items = self._subscribers.get(case_id, [])
            self._subscribers[case_id] = [(lp, qq) for lp, qq in items if qq is not q]

    def publish(self, case_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(case_id, []))
        for loop, q in subs:
            try:
                loop.call_soon_threadsafe(q.put_nowait, event)
            except Exception:
                pass


case_progress_broker = CaseProgressBroker()


def check_inference_service_health(timeout: float = 2.0) -> dict[str, Any]:
    try:
        r = httpx.get(f"{settings.INFERENCE_SERVICE_URL}/health", timeout=timeout)
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return {"ok": False, "device": "offline", "loaded_round_id": None, "loaded_weight_hash": None}


def preprocess_training_sample_via_service(
    modality_paths: dict[str, str | None],
    gt_mask_path: str,
    output_npz_path: str,
    seg_format: str = "auto",
) -> dict[str, Any]:
    resp = httpx.post(
        f"{settings.INFERENCE_SERVICE_URL}/preprocess-training",
        json={
            "modality_paths": modality_paths,
            "gt_mask_path": gt_mask_path,
            "output_npz_path": output_npz_path,
            "seg_format": seg_format,
        },
        timeout=120.0,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("ok"):
        raise RuntimeError(data.get("error", "Preprocessing failed"))
    return data


def run_inference_job_sync(
    case_id: str,
    round_id: int,
    expected_weight_hash: str | None,
    batch_size: int = 16,
) -> None:
    """Background worker function that streams NDJSON progress from AI Inference Service and updates DB."""
    db = SessionLocal()
    try:
        case = db.query(InferenceCase).filter(InferenceCase.id == case_id).first()
        if not case:
            return

        out_mask = str(case_mask_path(case.id, f"pred_round_{round_id:02d}.nii.gz"))
        case.status = "RUNNING"
        case.model_round_id = round_id
        case.progress = 2
        case.progress_stage = "starting"
        case.progress_message = f"Connecting to AI Inference Service (Round {round_id})..."
        case.error_message = None
        db.commit()

        case_progress_broker.publish(
            case_id,
            {
                "status": "RUNNING",
                "stage": "starting",
                "progress": 2,
                "message": case.progress_message,
            },
        )

        payload = {
            "modality_paths": case.modality_paths or {},
            "output_mask_path": out_mask,
            "round_id": round_id,
            "expected_weight_hash": expected_weight_hash or "",
            "batch_size": batch_size,
            "stream": True,
        }

        final_metrics: dict[str, Any] | None = None
        error_text: str | None = None

        with httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            with client.stream("POST", f"{settings.INFERENCE_SERVICE_URL}/infer", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    ev = json.loads(line)
                    stage = str(ev.get("stage", "inferring"))
                    pct = int(ev.get("progress", case.progress))
                    msg = str(ev.get("message", ""))

                    case.progress = pct
                    case.progress_stage = stage
                    case.progress_message = msg

                    if stage == "failed":
                        error_text = str(ev.get("error") or msg or "Inference failed")
                    elif stage == "completed":
                        final_metrics = ev.get("metrics")

                    db.commit()
                    case_progress_broker.publish(
                        case_id,
                        {
                            "status": "FAILED" if error_text else ("COMPLETED" if final_metrics else "RUNNING"),
                            "stage": stage,
                            "progress": pct,
                            "message": msg,
                            "metrics": final_metrics,
                            "error": error_text,
                        },
                    )

        if error_text:
            case.status = "FAILED"
            case.error_message = error_text
            db.commit()
        elif final_metrics:
            case.status = "COMPLETED"
            case.progress = 100
            case.progress_stage = "completed"
            case.pred_mask_path = out_mask
            case.model_weight_hash = final_metrics.get("verified_weight_hash")
            case.modality_mask = final_metrics.get("modality_mask", case.modality_mask)
            case.metrics_json = final_metrics
            case.completed_at = datetime.now(timezone.utc)
            db.commit()
        else:
            case.status = "FAILED"
            case.error_message = "Inference stream ended unexpectedly without completion payload."
            db.commit()
    except Exception as exc:
        logger.error(f"Inference job for case {case_id} failed: {exc}", exc_info=True)
        try:
            case = db.query(InferenceCase).filter(InferenceCase.id == case_id).first()
            if case:
                case.status = "FAILED"
                case.progress_stage = "failed"
                case.error_message = str(exc)
                db.commit()
        except Exception:
            pass
        case_progress_broker.publish(
            case_id,
            {"status": "FAILED", "stage": "failed", "progress": 100, "message": str(exc), "error": str(exc)},
        )
    finally:
        db.close()
