#!/usr/bin/env python3
"""
Zero-Knowledge Proof Manager (`SwarmZKPManager`) for Hospital Swarm Learning.
Supports two interchangeable cryptographic backends:
1. `backend="ezkl"` (Default Production Backend):
   - Compiles PyTorch `ClientUpdateVerifyCircuit` & `LeaderAggregationVerifyCircuit` to ONNX + Halo2 (`ezkl`).
   - Uses local KZG SRS (`ezkl.gen_srs`) with `input_visibility="private"` and `output_visibility="public"`
     so hospital updates (`delta_w_proj`, `w_local_proj`) remain 100% private witnesses!
   - Decodes public field elements directly from `proof["instances"]` over the BN254 scalar field
     (preventing any tampering with human-readable metadata) to enforce:
       * Anchor consistency (`w_global_proj` matches Round R-1 global projection),
       * Exact delta relation (`||w_local - w_global - delta_w||^2 <= eps`),
       * Anti-poisoning L2 bound (`||delta_w_proj||_2^2 <= tau_sq`),
       * Honest Leader linear aggregation (`w_next_proj == w_prev_proj + agg_weights @ client_deltas_proj`).
2. `backend="fast"` (Deterministic Algebraic Transcript Mode for rapid CI / resource-constrained tests):
   - Evaluates the exact same projection circuits & SHA-256 witness commitments with sub-millisecond latency.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import os
import shutil
import tempfile
import warnings
from pathlib import Path
from typing import Any, Sequence

# Ensure EZKL writes any internal repo metadata inside writable /tmp (sandbox & container safe)
os.environ.setdefault("EZKL_REPO_PATH", "/tmp/.ezkl_swarm")
if not os.access(os.path.expanduser("~"), os.W_OK):
    os.environ["HOME"] = "/tmp"

import filelock
import numpy as np
import torch

from zkp.circuits import (
    ClientUpdateVerifyCircuit,
    LeaderAggregationVerifyCircuit,
    LeaderTIESVerifyCircuit,
)

logger = logging.getLogger("zkp.manager")

# BN254 scalar field prime modulus used by Halo2 / EZKL
BN254_SCALAR_MODULUS = 21888242871839275222246405745257275088548364400416034343698204186575808495617


def _decode_halo2_felt_hex_to_float(felt_hex: str, scale: int) -> float:
    """
    Decodes an EZKL Halo2 public instance field element (`0x...` hex string)
    into its signed fixed-point float value using `BN254_SCALAR_MODULUS` and `2**scale`.

    Note: EZKL serializes BN254 field elements in 32-byte **little-endian** byte order
    inside `proof["instances"]` (whereas `pretty_public_inputs` shows big-endian hex).
    We support little-endian bytes (`int.from_bytes(raw, 'little')`) cleanly.
    """
    clean = felt_hex[2:] if felt_hex.startswith(("0x", "0X")) else felt_hex
    raw = bytes.fromhex(clean)
    val = int.from_bytes(raw, byteorder="little")
    if val > BN254_SCALAR_MODULUS // 2:
        val -= BN254_SCALAR_MODULUS
    return float(val) / float(1 << int(scale))


def _export_onnx_quiet(model: torch.nn.Module, dummy_inputs: tuple[torch.Tensor, ...], onnx_path: Path) -> None:
    model.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(
                model,
                dummy_inputs,
                str(onnx_path),
                export_params=True,
                opset_version=14,
                do_constant_folding=True,
                input_names=[f"in_{i}" for i in range(len(dummy_inputs))],
                output_names=["out_0"],
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                model,
                dummy_inputs,
                str(onnx_path),
                export_params=True,
                opset_version=14,
                do_constant_folding=True,
                input_names=[f"in_{i}" for i in range(len(dummy_inputs))],
                output_names=["out_0"],
            )


def _prune_empty_ezkl_cache_dirs() -> None:
    """Removes empty rangecheck subdirs left by OS /tmp cleanup so EZKL regenerates lookup tensors cleanly."""
    repo_root = Path(os.environ.get("EZKL_REPO_PATH", "/tmp/.ezkl_swarm"))
    cache_dir = repo_root / "cache"
    if cache_dir.is_dir():
        for entry in cache_dir.iterdir():
            if entry.is_dir():
                try:
                    if not any(entry.iterdir()):
                        shutil.rmtree(entry, ignore_errors=True)
                except OSError:
                    pass


class EZKLCompiledCircuit:
    """Manages shared setup artifacts (`.onnx`, `.ezkl`, `settings.json`, `.vk`, `.pk`, `kzg.srs`) for one circuit."""

    def __init__(self, artifacts_dir: Path, name: str):
        self.artifacts_dir = artifacts_dir
        self.name = name
        self.onnx_path = artifacts_dir / f"{name}.onnx"
        self.settings_path = artifacts_dir / f"{name}_settings.json"
        self.compiled_path = artifacts_dir / f"{name}.ezkl"
        self.vk_path = artifacts_dir / f"{name}.vk"
        self.pk_path = artifacts_dir / f"{name}.pk"
        self.srs_path = artifacts_dir / f"{name}_kzg.srs"
        self.lock_path = artifacts_dir / f"{name}.setup.lock"
        self.output_scale: int = 16

    def is_ready(self) -> bool:
        return all(
            p.exists() and p.stat().st_size > 0
            for p in (self.settings_path, self.compiled_path, self.vk_path, self.pk_path, self.srs_path)
        )

    def ensure_setup(
        self,
        model: torch.nn.Module,
        dummy_inputs: tuple[torch.Tensor, ...],
        min_logrows: int = 13,
    ) -> None:
        import ezkl

        _prune_empty_ezkl_cache_dirs()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        with filelock.FileLock(str(self.lock_path), timeout=180):
            if not self.is_ready():
                logger.info(f"[EZKL] Compiling & running trusted setup for circuit '{self.name}'...")
                _export_onnx_quiet(model, dummy_inputs, self.onnx_path)

                run_args = ezkl.PyRunArgs()
                run_args.input_visibility = "private"
                run_args.output_visibility = "public"
                run_args.param_visibility = "fixed"
                # Fixed scale=8 (output scale=8 or 16) avoids multi-pass calibration overhead
                run_args.input_scale = 8
                run_args.param_scale = 8
                run_args.scale_rebase_multiplier = 1
                run_args.logrows = int(min_logrows)

                ezkl.gen_settings(str(self.onnx_path), str(self.settings_path), py_run_args=run_args)
                ezkl.compile_circuit(str(self.onnx_path), str(self.compiled_path), str(self.settings_path))

                settings_obj = json.loads(self.settings_path.read_text(encoding="utf-8"))
                num_rows = int(settings_obj.get("num_rows", 0))
                logrows = int(settings_obj["run_args"]["logrows"])
                needed_logrows = max(int(min_logrows), int(math.ceil(math.log2(max(256, num_rows + 256)))))
                if needed_logrows > logrows:
                    run_args.logrows = needed_logrows
                    ezkl.gen_settings(str(self.onnx_path), str(self.settings_path), py_run_args=run_args)
                    ezkl.compile_circuit(str(self.onnx_path), str(self.compiled_path), str(self.settings_path))
                    settings_obj = json.loads(self.settings_path.read_text(encoding="utf-8"))
                    logrows = int(settings_obj["run_args"]["logrows"])

                ezkl.gen_srs(str(self.srs_path), logrows)

                cal_data = {"input_data": [t.detach().cpu().numpy().reshape(-1).tolist() for t in dummy_inputs]}
                with tempfile.TemporaryDirectory(dir="/tmp") as tmpd:
                    in_p = os.path.join(tmpd, "init_in.json")
                    wit_p = os.path.join(tmpd, "init_wit.json")
                    with open(in_p, "w", encoding="utf-8") as f:
                        json.dump(cal_data, f)
                    ezkl.gen_witness(in_p, str(self.compiled_path), wit_p)
                    ezkl.setup(
                        str(self.compiled_path),
                        str(self.vk_path),
                        str(self.pk_path),
                        str(self.srs_path),
                        wit_p,
                    )
                logger.info(f"[EZKL] Circuit '{self.name}' ready (logrows={logrows}).")

            settings_obj = json.loads(self.settings_path.read_text(encoding="utf-8"))
            scales = settings_obj.get("model_output_scales", [16])
            self.output_scale = int(scales[0]) if scales else 16

    def prove(self, inputs: Sequence[torch.Tensor]) -> dict[str, Any]:
        import ezkl

        payload = {"input_data": [t.detach().cpu().to(torch.float32).numpy().reshape(-1).tolist() for t in inputs]}
        with tempfile.TemporaryDirectory(dir="/tmp") as tmpd:
            in_p = os.path.join(tmpd, "input.json")
            wit_p = os.path.join(tmpd, "witness.json")
            prf_p = os.path.join(tmpd, "proof.json")
            with open(in_p, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            ezkl.gen_witness(in_p, str(self.compiled_path), wit_p)
            ezkl.prove(
                wit_p,
                str(self.compiled_path),
                str(self.pk_path),
                prf_p,
                srs_path=str(self.srs_path),
            )
            with open(prf_p, "r", encoding="utf-8") as f:
                return json.load(f)

    def verify_and_extract_public_outputs(self, proof_obj: dict[str, Any]) -> tuple[bool, list[float]]:
        import ezkl

        with tempfile.TemporaryDirectory(dir="/tmp") as tmpd:
            prf_p = os.path.join(tmpd, "verify_proof.json")
            with open(prf_p, "w", encoding="utf-8") as f:
                json.dump(proof_obj, f)
            try:
                ok = bool(
                    ezkl.verify(
                        prf_p,
                        str(self.settings_path),
                        str(self.vk_path),
                        srs_path=str(self.srs_path),
                    )
                )
            except Exception as exc:
                logger.warning(f"[EZKL] Cryptographic verify exception on '{self.name}': {exc}")
                return False, []

        if not ok:
            return False, []

        # Decode directly from cryptographic `instances` vector (immune to pretty_public_inputs spoofing)
        instances = proof_obj.get("instances", [])
        if not instances or not instances[0]:
            return False, []

        decoded = [_decode_halo2_felt_hex_to_float(hx, self.output_scale) for hx in instances[0]]
        return True, decoded


class SwarmZKPManager:
    """
    High-level ZKP interface for Hospital Clients, Round Leaders, and Auditing Replicas.
    """

    def __init__(
        self,
        artifacts_dir: str | Path,
        proj_dim: int = 64,
        max_clients: int = 4,
        tau_sq: float = 25.0,
        backend: str = "ezkl",
    ):
        self.artifacts_dir = Path(artifacts_dir)
        self.proj_dim = int(proj_dim)
        self.max_clients = int(max_clients)
        self.tau_sq = float(tau_sq)
        self.backend = backend.lower()

        self.client_model = ClientUpdateVerifyCircuit(proj_dim=self.proj_dim).eval()
        self.leader_model = LeaderAggregationVerifyCircuit(
            max_clients=self.max_clients, proj_dim=self.proj_dim
        ).eval()
        self.leader_ties_model = LeaderTIESVerifyCircuit(
            max_clients=self.max_clients, proj_dim=self.proj_dim
        ).eval()

        self._client_ezkl: EZKLCompiledCircuit | None = None
        self._leader_ezkl: EZKLCompiledCircuit | None = None
        self._leader_ties_ezkl: EZKLCompiledCircuit | None = None

        if self.backend == "ezkl":
            self._init_ezkl_circuits()

    def ensure_leader_ties_ready(self) -> None:
        """Lazily compiles & runs setup for the Fed-TIES Halo2 circuit when `fed_ties` is active."""
        if self.backend != "ezkl" or self._leader_ties_ezkl is not None:
            return
        t_tag = f"leader_ties_n{self.max_clients}_d{self.proj_dim}"
        circuit = EZKLCompiledCircuit(self.artifacts_dir, t_tag)
        d = self.proj_dim
        n = self.max_clients
        dummy_weights = torch.full((1, n), 1.0 / max(1, n), dtype=torch.float32)
        circuit.ensure_setup(
            self.leader_ties_model,
            (
                torch.zeros(1, d),
                torch.zeros(n, d),
                torch.zeros(n, d),
                torch.zeros(n, d),
                torch.zeros(1, d),
                dummy_weights,
                torch.zeros(1, d),
            ),
            min_logrows=15,
        )
        self._leader_ties_ezkl = circuit

    def _init_ezkl_circuits(self) -> None:
        c_tag = f"client_d{self.proj_dim}"
        l_tag = f"leader_n{self.max_clients}_d{self.proj_dim}"
        self._client_ezkl = EZKLCompiledCircuit(self.artifacts_dir, c_tag)
        self._leader_ezkl = EZKLCompiledCircuit(self.artifacts_dir, l_tag)

        d = self.proj_dim
        n = self.max_clients
        self._client_ezkl.ensure_setup(
            self.client_model,
            (torch.zeros(1, d), torch.zeros(1, d), torch.zeros(1, d)),
        )
        self._leader_ezkl.ensure_setup(
            self.leader_model,
            (torch.zeros(1, d), torch.zeros(n, d), torch.full((1, n), 1.0 / max(1, n))),
        )

    # =========================================================================
    # Client Proof Generation & Verification
    # =========================================================================
    def generate_client_proof(
        self,
        w_global_proj: torch.Tensor,
        delta_w_proj: torch.Tensor,
        w_local_proj: torch.Tensor,
        round_id: int,
        hospital_id: str,
        commitment_ci: str,
        nonce: str,
    ) -> bytes:
        wg = w_global_proj.detach().cpu().to(torch.float32).view(1, self.proj_dim)
        dw = delta_w_proj.detach().cpu().to(torch.float32).view(1, self.proj_dim)
        wl = w_local_proj.detach().cpu().to(torch.float32).view(1, self.proj_dim)

        binding = hashlib.sha256(
            f"CLIENT_BIND:{round_id}:{hospital_id}:{commitment_ci}:{nonce}".encode("utf-8")
        ).hexdigest()

        if self.backend == "ezkl":
            assert self._client_ezkl is not None
            snark_obj = self._client_ezkl.prove([wg, dw, wl])
            envelope = {
                "backend": "ezkl",
                "round_id": int(round_id),
                "hospital_id": str(hospital_id),
                "commitment_ci": str(commitment_ci),
                "nonce": str(nonce),
                "binding": binding,
                "snark": snark_obj,
            }
            return json.dumps(envelope, separators=(",", ":")).encode("utf-8")

        # Fast algebraic transcript mode (for fast unit tests)
        with torch.no_grad():
            pub_out = self.client_model(wg, dw, wl).squeeze(0).tolist()
        wit_hash = hashlib.sha256(dw.numpy().astype("<f4").tobytes() + wl.numpy().astype("<f4").tobytes()).hexdigest()
        envelope = {
            "backend": "fast",
            "round_id": int(round_id),
            "hospital_id": str(hospital_id),
            "commitment_ci": str(commitment_ci),
            "nonce": str(nonce),
            "binding": binding,
            "witness_digest": wit_hash,
            "public_outputs": pub_out,
        }
        return json.dumps(envelope, separators=(",", ":")).encode("utf-8")

    def verify_client_proof(
        self,
        proof_bytes: bytes,
        expected_w_global_proj: torch.Tensor,
        round_id: int,
        hospital_id: str,
        commitment_ci: str,
        nonce: str,
        actual_delta_proj: torch.Tensor | None = None,
    ) -> tuple[bool, str]:
        """
        Verifies Client ZKP and returns `(is_valid, failure_reason)`.
        Distinguishes `"MODEL_POISONING"` (`||delta_w||^2 > tau_sq`) from `"INVALID_ZKP_OR_REPLAY"`
        so Leader & Replicas apply the exact Section 8 slashing penalty (-20 vs -15)!
        """
        try:
            env = json.loads(proof_bytes.decode("utf-8"))
        except Exception:
            return False, "INVALID_ZKP_OR_REPLAY"

        expected_binding = hashlib.sha256(
            f"CLIENT_BIND:{round_id}:{hospital_id}:{commitment_ci}:{nonce}".encode("utf-8")
        ).hexdigest()
        if env.get("binding") != expected_binding or int(env.get("round_id", -1)) != int(round_id):
            return False, "INVALID_ZKP_OR_REPLAY"

        if env.get("backend") != self.backend:
            return False, "INVALID_ZKP_OR_REPLAY"

        if self.backend == "ezkl":
            assert self._client_ezkl is not None
            ok, pub_out = self._client_ezkl.verify_and_extract_public_outputs(env.get("snark", {}))
            if not ok or len(pub_out) != self.proj_dim + 2:
                return False, "INVALID_ZKP_OR_REPLAY"
            tol = 0.08
        else:
            pub_out = [float(x) for x in env.get("public_outputs", [])]
            if len(pub_out) != self.proj_dim + 2:
                return False, "INVALID_ZKP_OR_REPLAY"
            tol = 1e-3

        exp_wg = expected_w_global_proj.detach().cpu().to(torch.float32).view(-1).tolist()
        max_anchor_diff = max(abs(a - b) for a, b in zip(pub_out[: self.proj_dim], exp_wg))
        if max_anchor_diff > tol:
            return False, "INVALID_ZKP_OR_REPLAY"

        recon_sq_err = float(pub_out[self.proj_dim])
        delta_l2_sq = float(pub_out[self.proj_dim + 1])

        if recon_sq_err > tol:
            return False, "INVALID_ZKP_OR_REPLAY"

        # Cross-check proven delta L2 norm against received delta projection (prevents witness-payload swap!)
        if actual_delta_proj is not None:
            actual_l2_sq = float(torch.sum(actual_delta_proj.detach().cpu().float() ** 2).item())
            if abs(actual_l2_sq - delta_l2_sq) > max(tol, 0.05 * max(1.0, actual_l2_sq)):
                return False, "INVALID_ZKP_OR_REPLAY"

        if delta_l2_sq > self.tau_sq + tol:
            return False, "MODEL_POISONING"

        return True, "OK"

    # =========================================================================
    # Leader Aggregation Proof Generation & Verification
    # =========================================================================
    def generate_leader_proof(
        self,
        w_prev_proj: torch.Tensor,
        client_deltas_proj_list: list[torch.Tensor],
        agg_weights: list[float],
        round_id: int,
        proposer_id: str,
        global_weight_hash: str,
    ) -> str:
        """Generates Leader Aggregation ZKP and returns base64-encoded proof string."""
        if len(client_deltas_proj_list) > self.max_clients:
            raise ValueError(f"Too many clients ({len(client_deltas_proj_list)} > {self.max_clients})")

        w_prev = w_prev_proj.detach().cpu().to(torch.float32).view(1, self.proj_dim)
        padded_deltas = torch.zeros((self.max_clients, self.proj_dim), dtype=torch.float32)
        padded_weights = torch.zeros((1, self.max_clients), dtype=torch.float32)

        for idx, (d_t, w_val) in enumerate(zip(client_deltas_proj_list, agg_weights)):
            padded_deltas[idx] = d_t.detach().cpu().to(torch.float32).view(-1)
            padded_weights[0, idx] = float(w_val)

        binding = hashlib.sha256(
            f"LEADER_BIND:{round_id}:{proposer_id}:{global_weight_hash}".encode("utf-8")
        ).hexdigest()

        if self.backend == "ezkl":
            assert self._leader_ezkl is not None
            snark_obj = self._leader_ezkl.prove([w_prev, padded_deltas, padded_weights])
            env = {
                "backend": "ezkl",
                "round_id": int(round_id),
                "proposer_id": str(proposer_id),
                "global_weight_hash": str(global_weight_hash),
                "active_clients": len(client_deltas_proj_list),
                "binding": binding,
                "snark": snark_obj,
            }
        else:
            with torch.no_grad():
                pub_out = self.leader_model(w_prev, padded_deltas, padded_weights).squeeze(0).tolist()
            env = {
                "backend": "fast",
                "round_id": int(round_id),
                "proposer_id": str(proposer_id),
                "global_weight_hash": str(global_weight_hash),
                "active_clients": len(client_deltas_proj_list),
                "binding": binding,
                "public_outputs": pub_out,
            }

        raw = json.dumps(env, separators=(",", ":")).encode("utf-8")
        return base64.b64encode(raw).decode("ascii")

    def verify_leader_proof(
        self,
        proof_b64: str,
        expected_w_prev_proj: Sequence[float] | torch.Tensor,
        claimed_w_next_proj: Sequence[float] | torch.Tensor,
        round_id: int,
        proposer_id: str,
        global_weight_hash: str,
        expected_active_clients: int,
    ) -> bool:
        try:
            raw = base64.b64decode(proof_b64.encode("ascii"))
            env = json.loads(raw.decode("utf-8"))
        except Exception:
            return False

        expected_binding = hashlib.sha256(
            f"LEADER_BIND:{round_id}:{proposer_id}:{global_weight_hash}".encode("utf-8")
        ).hexdigest()
        if (
            env.get("binding") != expected_binding
            or env.get("backend") != self.backend
            or int(env.get("active_clients", -1)) != int(expected_active_clients)
        ):
            return False

        total_out_len = 2 * self.proj_dim + self.max_clients
        if self.backend == "ezkl":
            assert self._leader_ezkl is not None
            ok, pub_out = self._leader_ezkl.verify_and_extract_public_outputs(env.get("snark", {}))
            if not ok or len(pub_out) != total_out_len:
                return False
            tol = 0.08
        else:
            pub_out = [float(x) for x in env.get("public_outputs", [])]
            if len(pub_out) != total_out_len:
                return False
            tol = 1e-3

        exp_prev = (
            expected_w_prev_proj.detach().cpu().view(-1).tolist()
            if isinstance(expected_w_prev_proj, torch.Tensor)
            else [float(x) for x in expected_w_prev_proj]
        )
        exp_next = (
            claimed_w_next_proj.detach().cpu().view(-1).tolist()
            if isinstance(claimed_w_next_proj, torch.Tensor)
            else [float(x) for x in claimed_w_next_proj]
        )
        if len(exp_prev) != self.proj_dim or len(exp_next) != self.proj_dim:
            return False

        prev_out = pub_out[: self.proj_dim]
        next_out = pub_out[self.proj_dim : 2 * self.proj_dim]
        norms_sq = pub_out[2 * self.proj_dim :]

        if max(abs(a - b) for a, b in zip(prev_out, exp_prev)) > tol:
            return False
        if max(abs(a - b) for a, b in zip(next_out, exp_next)) > tol:
            return False

        # Every active client delta included by Leader must satisfy L2 bound, and padded slots must be 0!
        for i in range(self.max_clients):
            if i < expected_active_clients:
                if norms_sq[i] > self.tau_sq + tol:
                    return False
            else:
                if abs(norms_sq[i]) > tol:
                    return False

        return True

    # =========================================================================
    # Fed-TIES Non-Linear Leader Proof Generation & Verification
    # =========================================================================
    def generate_leader_ties_proof(
        self,
        w_prev_proj: torch.Tensor,
        raw_deltas_proj_list: list[torch.Tensor],
        trimmed_deltas_proj_list: list[torch.Tensor],
        agree_masks_proj_list: list[torch.Tensor],
        elected_sign_proj: torch.Tensor,
        client_weights: list[float],
        delta_ties_proj: torch.Tensor,
        round_id: int,
        proposer_id: str,
        global_weight_hash: str,
    ) -> str:
        """Generates non-linear Fed-TIES Leader ZKP and returns base64-encoded proof string."""
        active_n = len(raw_deltas_proj_list)
        if active_n > self.max_clients or active_n == 0:
            raise ValueError(f"Invalid active client count for TIES proof: {active_n} (max={self.max_clients})")
        if not (len(trimmed_deltas_proj_list) == len(agree_masks_proj_list) == len(client_weights) == active_n):
            raise ValueError("Mismatched per-client input lengths for Fed-TIES ZKP.")

        w_prev = w_prev_proj.detach().cpu().to(torch.float32).view(1, self.proj_dim)
        raw_pad = torch.zeros((self.max_clients, self.proj_dim), dtype=torch.float32)
        trim_pad = torch.zeros((self.max_clients, self.proj_dim), dtype=torch.float32)
        agree_pad = torch.zeros((self.max_clients, self.proj_dim), dtype=torch.float32)
        weights_pad = torch.zeros((1, self.max_clients), dtype=torch.float32)

        for idx in range(active_n):
            raw_pad[idx] = raw_deltas_proj_list[idx].detach().cpu().to(torch.float32).view(-1)
            trim_pad[idx] = trimmed_deltas_proj_list[idx].detach().cpu().to(torch.float32).view(-1)
            agree_pad[idx] = agree_masks_proj_list[idx].detach().cpu().to(torch.float32).view(-1)
            weights_pad[0, idx] = float(client_weights[idx])

        sign_t = elected_sign_proj.detach().cpu().to(torch.float32).view(1, self.proj_dim)
        delta_t = delta_ties_proj.detach().cpu().to(torch.float32).view(1, self.proj_dim)

        binding = hashlib.sha256(
            f"LEADER_TIES_BIND:{round_id}:{proposer_id}:{global_weight_hash}".encode("utf-8")
        ).hexdigest()

        inputs = (w_prev, raw_pad, trim_pad, agree_pad, sign_t, weights_pad, delta_t)
        if self.backend == "ezkl":
            self.ensure_leader_ties_ready()
            assert self._leader_ties_ezkl is not None
            snark_obj = self._leader_ties_ezkl.prove(inputs)
            env = {
                "backend": "ezkl",
                "circuit": "leader_ties",
                "round_id": int(round_id),
                "proposer_id": str(proposer_id),
                "global_weight_hash": str(global_weight_hash),
                "active_clients": active_n,
                "binding": binding,
                "snark": snark_obj,
            }
        else:
            with torch.no_grad():
                pub_out = self.leader_ties_model(*inputs).squeeze(0).tolist()
            env = {
                "backend": "fast",
                "circuit": "leader_ties",
                "round_id": int(round_id),
                "proposer_id": str(proposer_id),
                "global_weight_hash": str(global_weight_hash),
                "active_clients": active_n,
                "binding": binding,
                "public_outputs": pub_out,
            }

        raw = json.dumps(env, separators=(",", ":")).encode("utf-8")
        return base64.b64encode(raw).decode("ascii")

    def verify_leader_ties_proof(
        self,
        proof_b64: str,
        expected_w_prev_proj: Sequence[float] | torch.Tensor,
        claimed_w_next_proj: Sequence[float] | torch.Tensor,
        round_id: int,
        proposer_id: str,
        global_weight_hash: str,
        expected_active_clients: int,
    ) -> bool:
        try:
            raw = base64.b64decode(proof_b64.encode("ascii"))
            env = json.loads(raw.decode("utf-8"))
        except Exception:
            return False

        expected_binding = hashlib.sha256(
            f"LEADER_TIES_BIND:{round_id}:{proposer_id}:{global_weight_hash}".encode("utf-8")
        ).hexdigest()
        if (
            env.get("binding") != expected_binding
            or env.get("backend") != self.backend
            or env.get("circuit") != "leader_ties"
            or int(env.get("active_clients", -1)) != int(expected_active_clients)
        ):
            return False

        n_checks = LeaderTIESVerifyCircuit.NUM_CHECKS
        total_out_len = 2 * self.proj_dim + 2 * self.max_clients + n_checks
        if self.backend == "ezkl":
            self.ensure_leader_ties_ready()
            assert self._leader_ties_ezkl is not None
            ok, pub_out = self._leader_ties_ezkl.verify_and_extract_public_outputs(env.get("snark", {}))
            if not ok or len(pub_out) != total_out_len:
                return False
            tol = 0.08
            check_tol = 0.06
        else:
            pub_out = [float(x) for x in env.get("public_outputs", [])]
            if len(pub_out) != total_out_len:
                return False
            tol = 1e-3
            check_tol = 1e-4

        exp_prev = (
            expected_w_prev_proj.detach().cpu().view(-1).tolist()
            if isinstance(expected_w_prev_proj, torch.Tensor)
            else [float(x) for x in expected_w_prev_proj]
        )
        exp_next = (
            claimed_w_next_proj.detach().cpu().view(-1).tolist()
            if isinstance(claimed_w_next_proj, torch.Tensor)
            else [float(x) for x in claimed_w_next_proj]
        )
        if len(exp_prev) != self.proj_dim or len(exp_next) != self.proj_dim:
            return False

        d = self.proj_dim
        n = self.max_clients
        prev_out = pub_out[:d]
        next_out = pub_out[d : 2 * d]
        norms_sq = pub_out[2 * d : 2 * d + n]
        weights_out = pub_out[2 * d + n : 2 * d + 2 * n]
        checks = pub_out[2 * d + 2 * n :]

        if max(abs(a - b) for a, b in zip(prev_out, exp_prev)) > tol:
            return False
        if max(abs(a - b) for a, b in zip(next_out, exp_next)) > tol:
            return False

        active_weight_sum = 0.0
        for i in range(n):
            if i < expected_active_clients:
                if norms_sq[i] > self.tau_sq + tol:
                    return False
                if weights_out[i] < -tol:
                    return False
                active_weight_sum += weights_out[i]
            else:
                if abs(norms_sq[i]) > tol or abs(weights_out[i]) > tol:
                    return False

        if abs(active_weight_sum - 1.0) > tol:
            return False

        if any(abs(c) > check_tol for c in checks):
            return False

        return True
