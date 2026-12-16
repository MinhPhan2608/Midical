#!/usr/bin/env python3
"""
Lightweight Zero-Extra-Dependency HTTP/NDJSON AI Inference Service for SE374.
Runs inside `ai-module` PyTorch/nibabel/scipy environment on port 8001 (default).

Endpoints:
  - GET  /health               -> Device & loaded Global Model round/hash status
  - POST /infer                -> Runs 8-ch DenseUNet2D NIfTI inference, streams NDJSON progress
  - POST /preprocess-training  -> Converts NIfTI + GT mask into local hospital `.npz` sample
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_AI_MODULE_DIR = _THIS_DIR.parent
_NETWORK_DIR = _AI_MODULE_DIR / "network"
_PROTOS_DIR = _NETWORK_DIR / "protos"
for _p in [str(_AI_MODULE_DIR), str(_NETWORK_DIR), str(_PROTOS_DIR)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dl_core.inference import (
    GlobalModelCache,
    preprocess_case_for_training,
    run_nifti_inference,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
)
logger = logging.getLogger("inference_service")


def make_handler(model_cache: GlobalModelCache):
    class InferenceHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            logger.info("%s - " + format, self.address_string(), *args)

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"ok": True, **model_cache.status})
                return
            self._send_json(404, {"error": f"Unknown path: {self.path}"})

        def do_POST(self) -> None:
            path = self.path.rstrip("/")
            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON body: {exc}"})
                return

            if path == "/preprocess-training":
                try:
                    result = preprocess_case_for_training(
                        modality_paths=body.get("modality_paths", {}),
                        gt_mask_path=body["gt_mask_path"],
                        output_npz_path=body["output_npz_path"],
                        seg_format=body.get("seg_format", "auto"),
                    )
                    self._send_json(200, {"ok": True, **result})
                except Exception as exc:
                    logger.error(f"preprocess-training failed: {exc}", exc_info=True)
                    self._send_json(500, {"ok": False, "error": str(exc)})
                return

            if path == "/infer":
                stream_mode = bool(body.get("stream", True))
                if not stream_mode:
                    try:
                        metrics = run_nifti_inference(
                            model_cache=model_cache,
                            modality_paths=body.get("modality_paths", {}),
                            output_mask_path=body["output_mask_path"],
                            round_id=int(body.get("round_id", 0)),
                            expected_weight_hash=body.get("expected_weight_hash") or None,
                            override_checkpoint_path=body.get("override_checkpoint_path") or None,
                            batch_size=int(body.get("batch_size", 16)),
                        )
                        self._send_json(200, {"ok": True, "metrics": metrics})
                    except Exception as exc:
                        logger.error(f"infer failed: {exc}", exc_info=True)
                        self._send_json(500, {"ok": False, "error": str(exc)})
                    return

                # Streaming NDJSON progress events
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def _write_event(ev: dict[str, Any]) -> None:
                    line = (json.dumps(ev) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                try:
                    run_nifti_inference(
                        model_cache=model_cache,
                        modality_paths=body.get("modality_paths", {}),
                        output_mask_path=body["output_mask_path"],
                        round_id=int(body.get("round_id", 0)),
                        expected_weight_hash=body.get("expected_weight_hash") or None,
                        override_checkpoint_path=body.get("override_checkpoint_path") or None,
                        batch_size=int(body.get("batch_size", 16)),
                        progress_cb=_write_event,
                    )
                except Exception as exc:
                    logger.error(f"streaming infer failed: {exc}", exc_info=True)
                    _write_event({"stage": "failed", "progress": 100, "message": str(exc), "error": str(exc)})
                return

            self._send_json(404, {"error": f"Unknown path: {self.path}"})

    return InferenceHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="SE374 Global Model 8-Channel Inference Service")
    parser.add_argument("--host", type=str, default=os.environ.get("INFERENCE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("INFERENCE_PORT", "8001")))
    parser.add_argument(
        "--foundation-ckpt",
        type=str,
        default=os.environ.get("FOUNDATION_CKPT", str(_AI_MODULE_DIR / "stage2_ft_best.pt")),
    )
    parser.add_argument(
        "--checkpoints-root",
        type=str,
        default=os.environ.get("CHECKPOINTS_ROOT", str(_AI_MODULE_DIR / "checkpoints_out")),
    )
    parser.add_argument(
        "--swarm-endpoints",
        type=str,
        default=os.environ.get(
            "SWARM_ENDPOINTS",
            "127.0.0.1:50051,127.0.0.1:50052,127.0.0.1:50053,127.0.0.1:50054",
        ),
    )
    parser.add_argument("--device", type=str, default=os.environ.get("INFERENCE_DEVICE", "auto"))
    args = parser.parse_args()

    endpoints = [ep.strip() for ep in args.swarm_endpoints.split(",") if ep.strip()]
    cache = GlobalModelCache(
        foundation_ckpt_path=args.foundation_ckpt,
        checkpoints_root=args.checkpoints_root,
        swarm_endpoints=endpoints,
        device_pref=args.device,
    )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(cache))
    logger.info(
        f"AI Inference Service listening on http://{args.host}:{args.port} | "
        f"device={cache.device} | foundation={args.foundation_ckpt}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down AI Inference Service...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
