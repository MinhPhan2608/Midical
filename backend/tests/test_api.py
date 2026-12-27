#!/usr/bin/env python3
"""Backend API & RBAC integration tests (SQLite in-tempdir isolation)."""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_TMP_ROOT = tempfile.mkdtemp(prefix="se374_be_test_", dir="/tmp")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_ROOT}/test.db"
os.environ["STORAGE_ROOT"] = f"{_TMP_ROOT}/storage"
os.environ["GENESIS_DIR"] = f"{_TMP_ROOT}/genesis"

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from fastapi.testclient import TestClient  # noqa: E402
from app.main import app  # noqa: E402


class TestBackendAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_cm.__exit__(None, None, None)

    def _login(self, email: str, password: str) -> dict[str, str]:
        r = self.client.post("/api/v1/auth/login", json={"email": email, "password": password})
        self.assertEqual(r.status_code, 200, r.text)
        token = r.json()["access_token"]
        return {"Authorization": f"Bearer {token}"}

    def test_01_auth_and_rbac(self):
        # Unauthenticated rejected
        self.assertEqual(self.client.get("/api/v1/auth/me").status_code, 401)

        admin_h = self._login("admin@swarm.med", "admin123")
        me = self.client.get("/api/v1/auth/me", headers=admin_h)
        self.assertEqual(me.status_code, 200)
        self.assertEqual(me.json()["role"], "NETWORK_ADMIN")

        doc_h = self._login("doctor@brats2020.med", "doctor123")
        # Doctor cannot register hospital or trigger round
        r_forbid = self.client.post(
            "/api/v1/hospitals/register",
            headers=doc_h,
            json={"hospital_code": "hospital_bad", "name": "Bad", "modality_mask": [1, 1, 1, 1]},
        )
        self.assertEqual(r_forbid.status_code, 403)

        r_trig = self.client.post("/api/v1/swarm/rounds/trigger", headers=doc_h, json={})
        self.assertEqual(r_trig.status_code, 403)

        # Admin telemetry table endpoint strictly requires NETWORK_ADMIN
        self.assertEqual(self.client.get("/api/v1/swarm/admin/telemetry", headers=doc_h).status_code, 403)
        r_tel = self.client.get("/api/v1/swarm/admin/telemetry", headers=admin_h)
        self.assertEqual(r_tel.status_code, 200, r_tel.text)
        self.assertIn("node_rows", r_tel.json())
        self.assertIn("round_rows", r_tel.json())

    def test_02_hospital_onboarding_approval_and_bundle(self):
        # Self-register a new HOSPITAL_ADMIN
        reg_u = self.client.post(
            "/api/v1/auth/register",
            json={
                "email": "admin@choray.med",
                "password": "password123",
                "full_name": "Cho Ray Hospital Admin",
                "role": "HOSPITAL_ADMIN",
            },
        )
        self.assertEqual(reg_u.status_code, 201, reg_u.text)
        hosp_admin_h = {"Authorization": f"Bearer {reg_u.json()['access_token']}"}

        # Submit new hospital join request
        r_hosp = self.client.post(
            "/api/v1/hospitals/register",
            headers=hosp_admin_h,
            json={
                "hospital_code": "hospital_cho_ray",
                "name": "Cho Ray Neurosurgery Center",
                "modality_mask": [1, 0, 1, 0],
                "spawn_mode": "LOCAL_MANAGED",
            },
        )
        self.assertEqual(r_hosp.status_code, 201, r_hosp.text)
        hosp_data = r_hosp.json()
        self.assertEqual(hosp_data["status"], "PENDING")
        hosp_id = hosp_data["id"]

        # Approve as NETWORK_ADMIN (mocking live gRPC broadcast & keygen)
        admin_h = self._login("admin@swarm.med", "admin123")
        with patch("app.api.v1.hospitals.register_peer_across_swarm", return_value=(True, "Admitted", 4)):
            r_app = self.client.post(f"/api/v1/hospitals/{hosp_id}/approve", headers=admin_h)
        self.assertEqual(r_app.status_code, 200, r_app.text)
        approved = r_app.json()
        self.assertEqual(approved["status"], "APPROVED")
        self.assertTrue(approved["pubkey_hex"] and len(approved["pubkey_hex"]) == 64)

        # Own HOSPITAL_ADMIN can export config bundle
        r_bundle = self.client.get(f"/api/v1/hospitals/{hosp_id}/config-bundle", headers=hosp_admin_h)
        self.assertEqual(r_bundle.status_code, 200, r_bundle.text)
        bundle = r_bundle.json()
        self.assertEqual(bundle["hospital_code"], "hospital_cho_ray")
        self.assertIn("hospital_swarm_node.py", bundle["cli_command"])
        self.assertIn("services:", bundle["docker_compose_snippet"])

    def test_03_inference_case_missing_modality_and_isolation(self):
        doc_h = self._login("doctor@brats2020.med", "doctor123")
        r_create = self.client.post(
            "/api/v1/cases",
            headers=doc_h,
            json={"case_label": "Glioma PreOp #01", "patient_ref": "PT-001", "model_round_id": 0},
        )
        self.assertEqual(r_create.status_code, 201, r_create.text)
        case_id = r_create.json()["id"]

        # Upload only 2 of 4 modalities (FLAIR + T1ce)
        r_up = self.client.post(
            f"/api/v1/cases/{case_id}/upload",
            headers=doc_h,
            files={
                "flair": ("pt01_flair.nii.gz", io.BytesIO(b"fake-nifti-flair"), "application/gzip"),
                "t1ce": ("pt01_t1ce.nii.gz", io.BytesIO(b"fake-nifti-t1ce"), "application/gzip"),
            },
        )
        self.assertEqual(r_up.status_code, 200, r_up.text)
        up_data = r_up.json()
        self.assertEqual(up_data["modality_mask"], [1.0, 0.0, 1.0, 0.0])
        self.assertEqual(up_data["available_modalities"], ["flair", "t1ce"])

        # Another hospital's admin CANNOT access BraTS2020 case
        other_h = self._login("admin@choray.med", "password123")
        r_deny = self.client.get(f"/api/v1/cases/{case_id}", headers=other_h)
        self.assertEqual(r_deny.status_code, 403)

        # Global models & swarm status endpoints work cleanly
        r_models = self.client.get("/api/v1/swarm/models", headers=doc_h)
        self.assertEqual(r_models.status_code, 200)
        self.assertGreaterEqual(len(r_models.json()), 1)
        self.assertEqual(r_models.json()[0]["round_id"], 0)


if __name__ == "__main__":
    unittest.main()
