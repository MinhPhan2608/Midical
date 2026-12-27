from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.core.security import get_current_user, require_roles
from app.database import SessionLocal, get_db
from app.models import Hospital, LocalTrainingSample, TrainingRound, User
from app.schemas import (
    AdminNetworkTelemetryOut,
    AdminNodeTelemetryRow,
    AdminRoundMetricRow,
    GlobalModelVersionOut,
    LiveNodeStatusOut,
    SwarmStatusOut,
    TriggerRoundRequest,
)
from app.services.inference_client import check_inference_service_health
from app.services.swarm_grpc_client import (
    get_all_nodes_status,
    get_ledger,
    trigger_round_on_swarm,
)

router = APIRouter(prefix="/swarm", tags=["swarm"])


def _build_live_swarm_status(db: Session) -> SwarmStatusOut:
    hospitals = db.query(Hospital).order_by(Hospital.created_at.asc()).all()
    probe_map = {
        h.hospital_code: h.grpc_endpoint
        for h in hospitals
        if h.status in ("ACTIVE", "APPROVED") and h.grpc_endpoint
    }
    live_map = get_all_nodes_status(probe_map, timeout=1.5)
    inf_health = check_inference_service_health(timeout=1.5)

    nodes_out: list[LiveNodeStatusOut] = []
    online_count = 0
    latest_round = 0
    latest_block_hash = ""
    latest_weight_hash = ""
    any_in_progress = False
    bft_n = 0
    quorum_size = 0

    for h in hospitals:
        live = live_map.get(h.hospital_code)
        db_samples = db.query(LocalTrainingSample).filter(LocalTrainingSample.hospital_id == h.id).count()
        if live and live.get("online"):
            online_count += 1
            if live["committed_round"] >= latest_round:
                latest_round = live["committed_round"]
                latest_block_hash = live["latest_block_hash"]
                latest_weight_hash = live["latest_global_weight_hash"]
            if live["round_in_progress"]:
                any_in_progress = True
            bft_n = max(bft_n, live.get("total_peers", 0))
            quorum_size = max(quorum_size, live.get("quorum_size", 0))

            # Keep Postgres credit score in sync with committed ledger
            if abs(h.credit_score - live["credit_score"]) > 1e-3:
                h.credit_score = live["credit_score"]
            if h.status == "APPROVED":
                h.status = "ACTIVE"

            nodes_out.append(
                LiveNodeStatusOut(
                    hospital_code=h.hospital_code,
                    name=h.name,
                    grpc_endpoint=h.grpc_endpoint,
                    spawn_mode=h.spawn_mode,
                    status=h.status,
                    online=True,
                    committed_round=live["committed_round"],
                    current_round=live["current_round"],
                    current_view=live["current_view"],
                    current_phase=live["current_phase"],
                    agg_method=live["agg_method"],
                    zkp_backend=live["zkp_backend"],
                    run_mode=live["run_mode"],
                    credit_score=live["credit_score"],
                    modality_mask=live["modality_mask"] or h.modality_mask,
                    latest_block_hash=live["latest_block_hash"],
                    latest_global_weight_hash=live["latest_global_weight_hash"],
                    local_dataset_count=max(live["local_dataset_count"], db_samples),
                    round_in_progress=live["round_in_progress"],
                    last_error=live["last_error"],
                    bytes_sent=live.get("bytes_sent", 0),
                    bytes_received=live.get("bytes_received", 0),
                    last_train_loss=live.get("last_train_loss", 0.0),
                    connected_peers=live.get("connected_peers", 0),
                    uptime_seconds=live.get("uptime_seconds", 0.0),
                )
            )
        else:
            nodes_out.append(
                LiveNodeStatusOut(
                    hospital_code=h.hospital_code,
                    name=h.name,
                    grpc_endpoint=h.grpc_endpoint,
                    spawn_mode=h.spawn_mode,
                    status=h.status,
                    online=False,
                    credit_score=h.credit_score,
                    modality_mask=h.modality_mask or [1.0, 1.0, 1.0, 1.0],
                    local_dataset_count=db_samples,
                )
            )

    db.commit()

    if bft_n == 0:
        bft_n = len(probe_map)
    bft_f = (bft_n - 1) // 3 if bft_n > 0 else 0
    if quorum_size == 0 and bft_n > 0:
        quorum_size = max(1, bft_n - bft_f)

    return SwarmStatusOut(
        total_registered=len(hospitals),
        online_nodes=online_count,
        bft_n=bft_n,
        bft_f=bft_f,
        quorum_size=quorum_size,
        latest_committed_round=latest_round,
        latest_block_hash=latest_block_hash,
        latest_global_weight_hash=latest_weight_hash,
        round_in_progress=any_in_progress,
        inference_service_ok=bool(inf_health.get("ok")),
        inference_device=str(inf_health.get("device", "offline")),
        nodes=nodes_out,
    )


def _fetch_ledger_records(db: Session) -> list[dict[str, Any]]:
    hospitals = db.query(Hospital).filter(Hospital.status.in_(["ACTIVE", "APPROVED"])).all()
    endpoints = [h.grpc_endpoint for h in hospitals if h.grpc_endpoint]
    records = get_ledger(endpoints, from_round=0, timeout=2.5)

    # Sync newly committed blocks back into TrainingRound table
    for rec in records:
        blk = rec.get("block", {})
        r_id = int(blk.get("round_id", 0))
        if r_id <= 0:
            continue
        tr = db.query(TrainingRound).filter(TrainingRound.round_id == r_id).first()
        if not tr:
            tr = TrainingRound(
                round_id=r_id,
                status="COMMITTED",
                agg_method=str(blk.get("agg_method", "fed_ties")),
                proposer_id=str(blk.get("proposer_id", "")),
                block_hash=str(rec.get("block_hash", "")),
                global_weight_hash=str(blk.get("global_weight_hash", "")),
                participants_json=blk.get("included_commitments", []),
                slash_records_json=blk.get("slash_records", []),
                credit_scores_json=blk.get("credit_scores", {}),
                new_peers_json=blk.get("new_peers", []),
                committed_at=datetime.now(timezone.utc),
            )
            db.add(tr)
        elif tr.status != "COMMITTED":
            tr.status = "COMMITTED"
            tr.proposer_id = str(blk.get("proposer_id", ""))
            tr.block_hash = str(rec.get("block_hash", ""))
            tr.global_weight_hash = str(blk.get("global_weight_hash", ""))
            tr.participants_json = blk.get("included_commitments", [])
            tr.slash_records_json = blk.get("slash_records", [])
            tr.credit_scores_json = blk.get("credit_scores", {})
            tr.new_peers_json = blk.get("new_peers", [])
            tr.committed_at = datetime.now(timezone.utc)
    db.commit()
    return records


@router.get("/status", response_model=SwarmStatusOut)
def swarm_status(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    return _build_live_swarm_status(db)


@router.get("/ledger")
def swarm_ledger(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    records = _fetch_ledger_records(db)
    if records:
        return {"source": "live_swarm", "blocks": records}

    # Offline fallback from Postgres history
    rounds = db.query(TrainingRound).order_by(TrainingRound.round_id.asc()).all()
    fallback_blocks = [
        {
            "block_hash": r.block_hash or "",
            "block": {
                "round_id": r.round_id,
                "view_number": 0,
                "proposer_id": r.proposer_id or "",
                "agg_method": r.agg_method,
                "global_weight_hash": r.global_weight_hash or "",
                "included_commitments": r.participants_json or [],
                "slash_records": r.slash_records_json or [],
                "credit_scores": r.credit_scores_json or {},
                "new_peers": r.new_peers_json or [],
                "timestamp": r.committed_at.timestamp() if r.committed_at else 0.0,
            },
            "commit_qc": None,
        }
        for r in rounds
    ]
    return {"source": "database_cache", "blocks": fallback_blocks}


@router.get("/models", response_model=list[GlobalModelVersionOut])
def list_global_models(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    records = _fetch_ledger_records(db)
    models: list[GlobalModelVersionOut] = []
    if records:
        for rec in records:
            blk = rec.get("block", {})
            r_id = int(blk.get("round_id", 0))
            agg = str(blk.get("agg_method", "genesis"))
            label = (
                "Round 0 — Pretrained DenseUNet2D Foundation (stage2_ft_best.pt)"
                if r_id == 0
                else f"Round {r_id} — Global Model ({agg.upper()})"
            )
            models.append(
                GlobalModelVersionOut(
                    round_id=r_id,
                    label=label,
                    agg_method=agg,
                    proposer_id=str(blk.get("proposer_id", "GENESIS")),
                    block_hash=str(rec.get("block_hash", "")),
                    global_weight_hash=str(blk.get("global_weight_hash", "")),
                    participants_count=len(blk.get("included_commitments", [])),
                    timestamp=blk.get("timestamp"),
                )
            )
    else:
        # Always expose Round 0 foundation checkpoint even if P2P nodes are offline
        models.append(
            GlobalModelVersionOut(
                round_id=0,
                label="Round 0 — Pretrained DenseUNet2D Foundation (stage2_ft_best.pt)",
                agg_method="genesis",
                proposer_id="GENESIS",
                block_hash="",
                global_weight_hash="",
                participants_count=0,
                timestamp=None,
            )
        )
    return list(reversed(models))


@router.post("/rounds/trigger")
def trigger_round(
    payload: TriggerRoundRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN")),
):
    status_snapshot = _build_live_swarm_status(db)
    online_nodes = [n for n in status_snapshot.nodes if n.online]
    if len(online_nodes) < max(1, status_snapshot.quorum_size):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Insufficient online hospital nodes to reach BFT quorum "
                f"({len(online_nodes)} online < quorum {status_snapshot.quorum_size})"
            ),
        )
    if status_snapshot.round_in_progress:
        raise HTTPException(status_code=409, detail="A Swarm training round is already in progress")

    target_round = status_snapshot.latest_committed_round + 1
    endpoints_by_code = {n.hospital_code: n.grpc_endpoint for n in online_nodes}

    outcomes = trigger_round_on_swarm(
        endpoints_by_code=endpoints_by_code,
        target_round=target_round,
        agg_method=payload.agg_method,
        zkp_backend=payload.zkp_backend,
        run_mode=payload.run_mode,
        local_steps=payload.local_steps,
        sim_sleep_seconds=payload.sim_sleep_seconds,
    )
    accepted_nodes = [code for code, res in outcomes.items() if res.get("accepted")]
    if len(accepted_nodes) < status_snapshot.quorum_size:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to trigger quorum of nodes for Round {target_round}: {outcomes}",
        )

    tr = db.query(TrainingRound).filter(TrainingRound.round_id == target_round).first()
    if not tr:
        tr = TrainingRound(
            round_id=target_round,
            status="RUNNING",
            agg_method=payload.agg_method,
            zkp_backend=payload.zkp_backend,
            run_mode=payload.run_mode,
            local_steps=payload.local_steps,
            triggered_by=current_user.id,
        )
        db.add(tr)
    else:
        tr.status = "RUNNING"
        tr.agg_method = payload.agg_method
        tr.zkp_backend = payload.zkp_backend
        tr.run_mode = payload.run_mode
    db.commit()

    return {
        "ok": True,
        "target_round": target_round,
        "agg_method": payload.agg_method,
        "zkp_backend": payload.zkp_backend,
        "run_mode": payload.run_mode,
        "accepted_nodes": accepted_nodes,
        "node_outcomes": outcomes,
    }


@router.get("/admin/telemetry", response_model=AdminNetworkTelemetryOut)
def admin_network_telemetry(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_roles("NETWORK_ADMIN")),
):
    """Tabular network, bandwidth, connection, weight-sync, and round loss metrics for NETWORK_ADMIN."""
    snap = _build_live_swarm_status(db)
    records = _fetch_ledger_records(db)

    node_rows: list[AdminNodeTelemetryRow] = []
    total_tx = 0.0
    total_rx = 0.0
    for n in snap.nodes:
        tx_mb = round(n.bytes_sent / (1024.0 * 1024.0), 3)
        rx_mb = round(n.bytes_received / (1024.0 * 1024.0), 3)
        total_tx += tx_mb
        total_rx += rx_mb
        if not n.online:
            sync_state = "OFFLINE"
            conn_state = "DISCONNECTED"
        elif (
            n.committed_round == snap.latest_committed_round
            and (not snap.latest_global_weight_hash or n.latest_global_weight_hash == snap.latest_global_weight_hash)
        ):
            sync_state = "SYNCED"
            conn_state = f"CONNECTED ({n.connected_peers}/{max(1, snap.bft_n)})"
        else:
            sync_state = "BEHIND"
            conn_state = f"SYNCING ({n.connected_peers}/{max(1, snap.bft_n)})"

        node_rows.append(
            AdminNodeTelemetryRow(
                hospital_code=n.hospital_code,
                name=n.name,
                grpc_endpoint=n.grpc_endpoint,
                spawn_mode=n.spawn_mode,
                online=n.online,
                connection_status=conn_state,
                connected_peers=n.connected_peers,
                total_peers=snap.bft_n,
                tx_mb=tx_mb,
                rx_mb=rx_mb,
                total_bandwidth_mb=round(tx_mb + rx_mb, 3),
                committed_round=n.committed_round,
                weight_hash=n.latest_global_weight_hash,
                weight_sync_status=sync_state,
                last_train_loss=round(n.last_train_loss, 6),
                credit_score=round(n.credit_score, 2),
                current_phase=n.current_phase,
                local_dataset_count=n.local_dataset_count,
                uptime_seconds=round(n.uptime_seconds, 1),
            )
        )

    round_rows: list[AdminRoundMetricRow] = []
    for rec in records:
        blk = rec.get("block", {})
        r_id = int(blk.get("round_id", 0))
        if r_id <= 0:
            continue
        rm = blk.get("round_metrics") or {}
        qc = rec.get("commit_qc") or {}
        sigs = qc.get("signatures") or {}
        round_rows.append(
            AdminRoundMetricRow(
                round_id=r_id,
                agg_method=str(blk.get("agg_method", "fed_ties")),
                proposer_id=str(blk.get("proposer_id", "")),
                avg_train_loss=round(float(rm.get("avg_train_loss", 0.0)), 6),
                valid_participants=len(blk.get("included_commitments", [])),
                slashed_count=len(blk.get("slash_records", [])),
                new_peers_count=len(blk.get("new_peers", [])),
                bytes_exchanged_mb=round(float(rm.get("bytes_exchanged", 0)) / (1024.0 * 1024.0), 3),
                round_duration_sec=round(float(rm.get("round_duration_sec", 0.0)), 2),
                zkp_verified=bool(blk.get("zkp_proof_aggr_b64")),
                zkp_backend=str(rm.get("zkp_backend", "fast")),
                global_weight_hash=str(blk.get("global_weight_hash", "")),
                block_hash=str(rec.get("block_hash", "")),
                qc_signatures=len(sigs),
            )
        )
    round_rows.reverse()

    return AdminNetworkTelemetryOut(
        online_nodes=snap.online_nodes,
        total_nodes=snap.total_registered,
        bft_n=snap.bft_n,
        bft_f=snap.bft_f,
        quorum_size=snap.quorum_size,
        latest_committed_round=snap.latest_committed_round,
        latest_global_weight_hash=snap.latest_global_weight_hash,
        total_network_tx_mb=round(total_tx, 3),
        total_network_rx_mb=round(total_rx, 3),
        inference_service_ok=snap.inference_service_ok,
        inference_device=snap.inference_device,
        node_rows=node_rows,
        round_rows=round_rows,
    )


@router.get("/stream")
async def stream_swarm_status(
    current_user: User = Depends(get_current_user),
):
    """Server-Sent Events stream pushing live HotStuff node phases & round commits every 1.2s."""

    async def _gen():
        for _ in range(300):
            db = SessionLocal()
            try:
                snap = _build_live_swarm_status(db)
                data = snap.model_dump(mode="json")
            finally:
                db.close()
            yield f"data: {json.dumps(data)}\n\n"
            await asyncio.sleep(1.2)

    return StreamingResponse(_gen(), media_type="text/event-stream")
