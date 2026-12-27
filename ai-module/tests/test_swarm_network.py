#!/usr/bin/env python3
"""
Unit tests for Pure-P2P Blockchain Consensus, Ed25519 Cryptography,
Weighted Round Robin Leader Election, Anti-Framing Governance, and Real EZKL Halo2 ZKP Circuits.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

_AI_MODULE_DIR = Path(__file__).resolve().parent.parent
if str(_AI_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_AI_MODULE_DIR))

from consensus import (
    BasicHotStuffStateMachine,
    Block,
    LedgerStorage,
    QuorumCertificate,
    canonical_vote_msg,
    compute_updated_governance_state,
    elect_leader_weighted_round_robin,
    initialize_swarm_genesis,
    sign_hex,
)
from zkp import SwarmZKPManager


class TestConsensusAndZKP(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory(dir="/tmp")
        self.work_path = Path(self.tmp_dir.name)
        self.genesis, self.privkeys = initialize_swarm_genesis(
            output_dir=self.work_path / "genesis",
            precomputed_weight_hash="a" * 64,
            proj_dim=16,
            tau_sq=9.0,
            force=True,
        )

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_ed25519_quorum_certificate_validation(self):
        b_hash = "b" * 64
        msg = canonical_vote_msg("PREPARE", 1, 0, b_hash)
        sigs = {}
        for hid in list(self.privkeys.keys())[:3]:
            sigs[hid] = sign_hex(self.privkeys[hid], msg)

        qc = QuorumCertificate(phase="PREPARE", round_id=1, view_number=0, block_hash=b_hash, signatures=sigs)
        self.assertTrue(qc.is_valid(quorum_size=3, pubkeys_hex=self.genesis.pubkeys_map))
        self.assertFalse(qc.is_valid(quorum_size=4, pubkeys_hex=self.genesis.pubkeys_map))

        # Corrupt one signature -> drops valid count below 3
        bad_sigs = dict(sigs)
        first_k = next(iter(bad_sigs))
        bad_sigs[first_k] = "00" * 64
        bad_qc = QuorumCertificate(phase="PREPARE", round_id=1, view_number=0, block_hash=b_hash, signatures=bad_sigs)
        self.assertFalse(bad_qc.is_valid(quorum_size=3, pubkeys_hex=self.genesis.pubkeys_map))

    def test_bft_quorum_intersection_n_minus_f(self):
        """Verify Q = n - f guarantees quorum intersection >= f + 1 for n = 4..10."""
        from consensus.hotstuff import BasicHotStuffStateMachine

        first_id = next(iter(self.privkeys))
        sm = BasicHotStuffStateMachine(first_id, self.privkeys[first_id], self.genesis)
        expected = {4: (1, 3), 5: (1, 4), 6: (1, 5), 7: (2, 5), 8: (2, 6), 9: (2, 7), 10: (3, 7)}
        self.assertEqual((sm.n, sm.f, sm.quorum), (4, 1, 3))
        for target_n in range(5, 11):
            sm.add_peer(f"hospital_dyn_{target_n}", "ab" * 32)
            exp_f, exp_q = expected[target_n]
            self.assertEqual((sm.n, sm.f, sm.quorum), (target_n, exp_f, exp_q))
            # Safety property: any two quorums of size Q intersect in at least f + 1 replicas (>= 1 honest)
            self.assertGreaterEqual(2 * sm.quorum - sm.n, sm.f + 1)

    def test_weighted_round_robin_election_and_view_rotation(self):
        credits = {h: 100.0 for h in self.genesis.peers}
        # Round 1 View 0 -> Genesis initial leader
        ldr_r1_v0 = elect_leader_weighted_round_robin(
            round_id=1,
            view_number=0,
            prev_block_hash="0" * 64,
            credit_scores=credits,
            leader_window=[],
            genesis_leader=self.genesis.initial_leader_id,
        )
        self.assertEqual(ldr_r1_v0, self.genesis.initial_leader_id)

        # Round 1 View 1 (after leader failure) MUST select a different live hospital
        ldr_r1_v1 = elect_leader_weighted_round_robin(
            round_id=1,
            view_number=1,
            prev_block_hash="0" * 64,
            credit_scores=credits,
            leader_window=[],
            genesis_leader=self.genesis.initial_leader_id,
        )
        self.assertNotEqual(ldr_r1_v1, ldr_r1_v0)

        # Round 2 View 0 MUST exclude nodes in `leader_window`
        window = ["hospital_brats2020", "hospital_brats2021"]
        ldr_r2_v0 = elect_leader_weighted_round_robin(
            round_id=2,
            view_number=0,
            prev_block_hash="f" * 64,
            credit_scores=credits,
            leader_window=window,
            genesis_leader=self.genesis.initial_leader_id,
        )
        self.assertNotIn(ldr_r2_v0, window)

    def test_slashing_governance_and_anti_framing_audit(self):
        prev_credits = {h: 100.0 for h in self.genesis.peers}
        included = [
            {"hospital_id": "hospital_brats2020"},
            {"hospital_id": "hospital_brats2021"},
            {"hospital_id": "hospital_brats2022"},
        ]
        slashes = [{"hospital_id": "hospital_peds_ssa", "reason": "MODEL_POISONING"}]
        new_credits, new_window = compute_updated_governance_state(
            prev_credits=prev_credits,
            prev_leader_window=[],
            proposer_id="hospital_brats2020",
            included_commitments=included,
            slash_records=slashes,
            window_size=2,
        )
        self.assertEqual(new_credits["hospital_brats2020"], 105.0)
        self.assertEqual(new_credits["hospital_peds_ssa"], 80.0)
        self.assertEqual(new_window, ["hospital_brats2020"])

        # Anti-framing check: Leader cannot slash a hospital without valid Ed25519 signed evidence!
        hs = BasicHotStuffStateMachine("hospital_brats2021", self.privkeys["hospital_brats2021"], self.genesis)
        genesis_blk = self.genesis.create_genesis_block()
        forged_blk = Block(
            round_id=1,
            view_number=0,
            prev_block_hash=genesis_blk.compute_hash(),
            proposer_id="hospital_brats2020",
            global_weight_hash="c" * 64,
            agg_method="opcm",
            zkp_proof_aggr_b64="dummy",
            w_prev_proj=[0.0] * 16,
            w_next_proj=[0.0] * 16,
            included_commitments=[
                {
                    "hospital_id": h,
                    "view_number": 0,
                    "commitment_ci": "ci",
                    "nonce": "n",
                    "client_sig_hex": "00" * 64,
                }
                for h in ["hospital_brats2020", "hospital_brats2021", "hospital_brats2022"]
            ],
            slash_records=[{
                "hospital_id": "hospital_peds_ssa",
                "reason": "MODEL_POISONING",
                "evidence": {"commitment_ci": "fake", "nonce": "fake", "client_sig_hex": "00" * 64},
            }],
            credit_scores=new_credits,
            leader_window=new_window,
        )
        forged_blk.proposer_sig_hex = sign_hex(
            self.privkeys["hospital_brats2020"], forged_blk.compute_hash().encode("utf-8")
        )
        ok, reason = hs.register_and_audit_proposal(forged_blk, genesis_blk, lambda _b: True)
        self.assertFalse(ok)

    def test_ezkl_halo2_snark_client_and_leader_verification(self):
        zkp = SwarmZKPManager(
            artifacts_dir=self.work_path / "zkp_ezkl",
            proj_dim=16,
            max_clients=4,
            tau_sq=4.0,
            backend="ezkl",
        )
        wg = torch.linspace(-0.4, 0.4, 16).unsqueeze(0)
        dw = torch.full((1, 16), 0.15)
        wl = wg + dw

        # 1. Honest client SNARK proof passes
        c_proof = zkp.generate_client_proof(wg, dw, wl, 1, "hospital_brats2020", "comm_ok", "nonce_1")
        ok, reason = zkp.verify_client_proof(
            c_proof, wg, 1, "hospital_brats2020", "comm_ok", "nonce_1", actual_delta_proj=dw
        )
        self.assertTrue(ok, f"Expected honest EZKL proof to pass, got {reason}")

        # 2. Poisoned client update (||dw||^2 = 16 * 1.0 = 16.0 > tau_sq=4.0) is caught as MODEL_POISONING
        dw_poison = torch.full((1, 16), 1.0)
        p_proof = zkp.generate_client_proof(
            wg, dw_poison, wg + dw_poison, 1, "hospital_peds_ssa", "comm_bad", "nonce_2"
        )
        ok_p, reason_p = zkp.verify_client_proof(
            p_proof, wg, 1, "hospital_peds_ssa", "comm_bad", "nonce_2", actual_delta_proj=dw_poison
        )
        self.assertFalse(ok_p)
        self.assertEqual(reason_p, "MODEL_POISONING")

        # 3. Replay / wrong global model anchor is caught as INVALID_ZKP_OR_REPLAY
        ok_rep, reason_rep = zkp.verify_client_proof(
            c_proof, wg + 0.5, 1, "hospital_brats2020", "comm_ok", "nonce_1", actual_delta_proj=dw
        )
        self.assertFalse(ok_rep)
        self.assertEqual(reason_rep, "INVALID_ZKP_OR_REPLAY")

        # 4. Honest Leader SNARK proof passes; tampered output rejected
        d_list = [dw, dw * 0.5, dw * -0.25]
        agg_w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
        w_next = wg + (d_list[0] + d_list[1] + d_list[2]) / 3.0
        l_proof = zkp.generate_leader_proof(wg, d_list, agg_w, 1, "hospital_brats2020", "global_hash_r1")

        self.assertTrue(
            zkp.verify_leader_proof(l_proof, wg, w_next, 1, "hospital_brats2020", "global_hash_r1", 3)
        )
        self.assertFalse(
            zkp.verify_leader_proof(l_proof, wg, w_next + 0.3, 1, "hospital_brats2020", "global_hash_r1", 3)
        )

    def test_ezkl_halo2_snark_leader_ties_verification(self):
        zkp = SwarmZKPManager(
            artifacts_dir=self.work_path / "zkp_ezkl_ties",
            proj_dim=16,
            max_clients=4,
            tau_sq=4.0,
            backend="ezkl",
        )
        torch.manual_seed(77)
        w_prev = torch.linspace(-0.4, 0.4, 16).unsqueeze(0)
        raw_t = torch.randn(3, 16) * 0.25
        raw_t[:, 0] = torch.tensor([0.3, -0.3, 0.0])  # tie-to-zero test coordinate

        trimmed_t = torch.zeros_like(raw_t)
        for i in range(3):
            flat = raw_t[i].abs()
            thresh = torch.topk(flat, 4, largest=True).values.min()
            trimmed_t[i] = torch.where(flat >= thresh, raw_t[i], torch.zeros_like(raw_t[i]))
        trimmed_t[:, 0] = torch.tensor([0.3, -0.3, 0.0])
        raw_t[:, 0] = torch.tensor([0.3, -0.3, 0.0])

        weights = [0.4, 0.4, 0.2]
        w_col = torch.tensor(weights).view(3, 1)
        e_sign = torch.sign((trimmed_t * w_col).sum(dim=0, keepdim=True))
        agree = ((torch.sign(trimmed_t) == e_sign) & (trimmed_t != 0)).float()
        vw = w_col * agree
        denom = vw.sum(dim=0, keepdim=True).clamp(min=1e-8)
        d_ties = torch.where(e_sign != 0, (trimmed_t * vw).sum(dim=0, keepdim=True) / denom, torch.zeros_like(e_sign))
        w_next = w_prev + d_ties

        raw_list = [raw_t[i : i + 1] for i in range(3)]
        trim_list = [trimmed_t[i : i + 1] for i in range(3)]
        agree_list = [agree[i : i + 1] for i in range(3)]

        # 1. Honest TIES Leader proof passes
        ties_proof = zkp.generate_leader_ties_proof(
            w_prev, raw_list, trim_list, agree_list, e_sign, weights, d_ties,
            round_id=1, proposer_id="hospital_brats2020", global_weight_hash="ties_hash_r1",
        )
        self.assertTrue(
            zkp.verify_leader_ties_proof(
                ties_proof, w_prev, w_next, 1, "hospital_brats2020", "ties_hash_r1", 3
            )
        )

        # 2. Tampered claimed w_next rejected
        self.assertFalse(
            zkp.verify_leader_ties_proof(
                ties_proof, w_prev, w_next + 0.3, 1, "hospital_brats2020", "ties_hash_r1", 3
            )
        )

        # 3. Tampered elected sign rejected by in-circuit checks
        nz_col = int((e_sign != 0).nonzero(as_tuple=False)[0, 1].item())
        bad_sign = e_sign.clone()
        bad_sign[0, nz_col] = -bad_sign[0, nz_col]
        bad_sign_proof = zkp.generate_leader_ties_proof(
            w_prev, raw_list, trim_list, agree_list, bad_sign, weights, d_ties,
            round_id=1, proposer_id="hospital_brats2020", global_weight_hash="ties_hash_r1",
        )
        self.assertFalse(
            zkp.verify_leader_ties_proof(
                bad_sign_proof, w_prev, w_next, 1, "hospital_brats2020", "ties_hash_r1", 3
            )
        )

        # 4. Fabricated trim (not subset of raw) rejected
        bad_trim_list = [t.clone() for t in trim_list]
        bad_trim_list[0][0, nz_col] = raw_list[0][0, nz_col] + 0.5
        bad_trim_proof = zkp.generate_leader_ties_proof(
            w_prev, raw_list, bad_trim_list, agree_list, e_sign, weights, d_ties,
            round_id=1, proposer_id="hospital_brats2020", global_weight_hash="ties_hash_r1",
        )
        self.assertFalse(
            zkp.verify_leader_ties_proof(
                bad_trim_proof, w_prev, w_next, 1, "hospital_brats2020", "ties_hash_r1", 3
            )
        )

        # 5. Omitted agreeing client rejected
        ag_nz = agree.nonzero(as_tuple=False)[0]
        bad_agree_list = [a.clone() for a in agree_list]
        bad_agree_list[int(ag_nz[0].item())][0, int(ag_nz[1].item())] = 0.0
        bad_agree_proof = zkp.generate_leader_ties_proof(
            w_prev, raw_list, trim_list, bad_agree_list, e_sign, weights, d_ties,
            round_id=1, proposer_id="hospital_brats2020", global_weight_hash="ties_hash_r1",
        )
        self.assertFalse(
            zkp.verify_leader_ties_proof(
                bad_agree_proof, w_prev, w_next, 1, "hospital_brats2020", "ties_hash_r1", 3
            )
        )

        # 6. Poisoned raw delta (> tau_sq) rejected even under TIES
        poison_raw = [r.clone() for r in raw_list]
        poison_raw[2] = torch.full((1, 16), 1.0)  # L2^2 = 16 > tau_sq=4
        poison_proof = zkp.generate_leader_ties_proof(
            w_prev, poison_raw, trim_list, agree_list, e_sign, weights, d_ties,
            round_id=1, proposer_id="hospital_brats2020", global_weight_hash="ties_hash_r1",
        )
        self.assertFalse(
            zkp.verify_leader_ties_proof(
                poison_proof, w_prev, w_next, 1, "hospital_brats2020", "ties_hash_r1", 3
            )
        )

    def test_ledger_sync_export_and_import(self):
        ledger_a = LedgerStorage(self.genesis, self.work_path / "node_a_ledger.jsonl")
        ledger_b = LedgerStorage(self.genesis, self.work_path / "node_b_ledger.jsonl")

        g_blk = ledger_a.get_latest_committed_block()
        blk1 = Block(
            round_id=1,
            view_number=0,
            prev_block_hash=g_blk.compute_hash(),
            proposer_id="hospital_brats2020",
            global_weight_hash="d" * 64,
            agg_method="opcm",
            zkp_proof_aggr_b64="proof",
            w_prev_proj=[0.0] * 16,
            w_next_proj=[0.1] * 16,
            included_commitments=[],
            slash_records=[],
            credit_scores=dict(g_blk.credit_scores),
            leader_window=["hospital_brats2020"],
        )
        b1_hash = blk1.compute_hash()
        sigs = {
            h: sign_hex(self.privkeys[h], canonical_vote_msg("COMMIT", 1, 0, b1_hash))
            for h in list(self.privkeys.keys())[:3]
        }
        commit_qc = QuorumCertificate("COMMIT", 1, 0, b1_hash, sigs)
        self.assertTrue(ledger_a.append_committed_block(blk1, commit_qc))

        exported = ledger_a.export_records_from(1)
        imported_cnt = ledger_b.import_synced_records(exported, quorum_size=3)
        self.assertEqual(imported_cnt, 1)
        self.assertEqual(ledger_b.get_latest_committed_block().compute_hash(), b1_hash)


if __name__ == "__main__":
    unittest.main()
