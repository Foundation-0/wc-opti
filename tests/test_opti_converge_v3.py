# SPDX-License-Identifier: Apache-2.0
"""Convergence v3 CPU tests: K=1152 dequant cure, row-0 R5 audit, H4/H16 dyadic & ledger gates."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import types
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from check_submission_readiness import check_repo_readiness
from wc_opti import (
    Row0AuditResult,
    audit_nvfp4_bank_row0,
    audit_quant_linear_row0,
    dequantize_bank_k128,
    dequantize_bank_tiled_cpu,
    maybe_patch_dequant_k128,
    select_dequant_block_k,
    supports_fused_dequant_k128,
)
from wc_opti.frozen_bank_cache import dequantize_nvfp4_row


def _make_nvfp4_bank(
    num_experts: int, out_features: int, in_features: int, *, seed: int = 2026, groups: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    data = torch.randint(0, 256, (num_experts, out_features, in_features // 2), generator=gen, dtype=torch.uint8)
    # Use clean finite positive BF16-representable block scales (mirrors e4m3 decode)
    scales = (torch.randint(1, 32, (num_experts, out_features, in_features // 16), generator=gen, dtype=torch.int32).float() * 0.0625).to(torch.float32)
    if groups is None:
        gscale = (torch.randint(1, 8, (num_experts,), generator=gen, dtype=torch.int32).float() * 0.25).to(torch.float32)
    else:
        gscale = (torch.randint(1, 8, (num_experts, groups), generator=gen, dtype=torch.int32).float() * 0.25).to(torch.float32)
    return data, scales, gscale


class TestOptiConvergeV3(unittest.TestCase):
    """Deterministic CPU-only parity, R5 fault-injection, Hadamard, Lean & ledger tests."""

    def test_01_loc_budget_and_exports(self) -> None:
        src_dir = REPO_ROOT / "src" / "wc_opti"
        # Scope <150 LoC guard strictly to modular optimization-hook modules (excluding OrthTriad safety/eval engines).
        non_hook_engines = frozenset({"eval_orthtriad_wc.py", "orthtriad_qsi_gate.py"})
        hook_files = [p for p in sorted(src_dir.glob("*.py")) if p.name not in non_hook_engines]
        self.assertGreaterEqual(len(hook_files), 17)
        for path in hook_files:
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            self.assertLess(n_lines, 150, f"{path.name} exceeds <150 LoC ({n_lines})")
        audit_lines = len((src_dir / "quant_row0_audit.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(audit_lines, 140, f"quant_row0_audit.py must be <=140 LoC ({audit_lines})")

    def test_02_k1152_nvfp4_and_mxfp8_delta0_exact(self) -> None:
        # Tile selection: 256 for 256|K, 128 for 128|K (including Inkling-2-Mini down_proj K=1152 = 9*128)
        self.assertEqual(select_dequant_block_k(2304, "nvfp4"), 256)
        self.assertEqual(select_dequant_block_k(4608, "mxfp8"), 256)
        self.assertEqual(select_dequant_block_k(1152, "nvfp4"), 128)
        self.assertEqual(select_dequant_block_k(1152, "mxfp8"), 128)
        self.assertEqual(select_dequant_block_k(384, "nvfp4"), 128)
        for bad_k in (0, -128, 64, 1153, True):
            with self.assertRaises(ValueError):
                select_dequant_block_k(bad_k, "nvfp4")  # type: ignore[arg-type]

        # CPU tensor never claims CUDA fused support; Triton kernels parse cleanly if Triton installed
        self.assertFalse(supports_fused_dequant_k128(torch.zeros((1, 4, 576), dtype=torch.uint8), 1152))

        # Exact Delta=0 verification at K=1152 across [E] and [E, G=2] global_scale layouts
        for groups in (None, 2):
            data, scales, gscale = _make_nvfp4_bank(3, 8, 1152, seed=77 if groups is None else 88, groups=groups)
            w_k128 = dequantize_bank_k128(data, scales, gscale, "nvfp4", out_dtype=torch.bfloat16)
            w_t128 = dequantize_bank_tiled_cpu(data, scales, gscale, "nvfp4", block_k=128, out_dtype=torch.bfloat16)
            w_t16 = dequantize_bank_tiled_cpu(data, scales, gscale, "nvfp4", block_k=16, out_dtype=torch.bfloat16)
            self.assertEqual(tuple(w_k128.shape), (3, 8, 1152))
            self.assertTrue(torch.equal(w_k128, w_t128))
            self.assertTrue(torch.equal(w_k128, w_t16))

            # Independent scalar reference decode via frozen_bank_cache.dequantize_nvfp4_row (all rows, all 9 tiles)
            w_f32 = dequantize_bank_k128(data, scales, gscale, "nvfp4", out_dtype=torch.float32)
            for e in range(3):
                for r in range(8):
                    gval = float(gscale[e].item()) if groups is None else float(gscale[e, r // (8 // groups)].item())
                    ref_row = torch.tensor(
                        dequantize_nvfp4_row(bytes(data[e, r].tolist()), [float(v) for v in scales[e, r].tolist()], gval),
                        dtype=torch.float32,
                    )
                    self.assertTrue(torch.equal(w_f32[e, r], ref_row), f"Delta!=0 at e={e}, r={r}, groups={groups}")
                    self.assertTrue(torch.equal(w_k128[e, r], ref_row.to(torch.bfloat16)))

        # Padded non-128-multiple K=144 (16|K) still works bit-identically on tiled CPU path
        d_pad, s_pad, g_pad = _make_nvfp4_bank(2, 4, 144, seed=99)
        self.assertTrue(
            torch.equal(
                dequantize_bank_tiled_cpu(d_pad, s_pad, g_pad, "nvfp4", block_k=128),
                dequantize_bank_tiled_cpu(d_pad, s_pad, g_pad, "nvfp4", block_k=16),
            )
        )

        # MXFP8 K=1152 parity including E8M0_NAN=255 propagation
        gen = torch.Generator(device="cpu").manual_seed(314)
        mx_data = torch.randn((2, 6, 1152), generator=gen, dtype=torch.float32).to(torch.bfloat16)
        mx_scales = torch.randint(120, 135, (2, 6, 1152 // 32), generator=gen, dtype=torch.uint8)
        mx_scales[1, 5, -1] = 255  # Inject E8M0_NAN on final boundary block
        w_mx_128 = dequantize_bank_k128(mx_data, mx_scales, None, "mxfp8", out_dtype=torch.bfloat16)
        w_mx_32 = dequantize_bank_tiled_cpu(mx_data, mx_scales, None, "mxfp8", block_k=32, out_dtype=torch.bfloat16)
        self.assertTrue(torch.isnan(w_mx_128[1, 5, -32:]).all().item())
        self.assertTrue(torch.equal(torch.nan_to_num(w_mx_128, nan=0.0), torch.nan_to_num(w_mx_32, nan=0.0)))

        # Patch hook toggles cleanly
        dq_mod, fb_mod = types.SimpleNamespace(), types.SimpleNamespace()
        old_env = os.environ.get("HALO_OPT_DEQUANT_K128")
        try:
            os.environ["HALO_OPT_DEQUANT_K128"] = "0"
            self.assertFalse(maybe_patch_dequant_k128(dq_mod, fb_mod))
            os.environ["HALO_OPT_DEQUANT_K128"] = "1"
            self.assertTrue(maybe_patch_dequant_k128(dq_mod, fb_mod))
            self.assertIs(dq_mod.dequantize_bank_triton, dequantize_bank_k128)
            self.assertIs(fb_mod.supports_fused_dequant, supports_fused_dequant_k128)
            self.assertFalse(maybe_patch_dequant_k128(dq_mod, fb_mod))  # idempotent
        finally:
            if old_env is None:
                os.environ.pop("HALO_OPT_DEQUANT_K128", None)
            else:
                os.environ["HALO_OPT_DEQUANT_K128"] = old_env

    def test_03_quant_row0_audit_and_r5_fault_injection_100pct(self) -> None:
        data, scales, gscale = _make_nvfp4_bank(4, 16, 1152, seed=2026)
        clean_res = audit_nvfp4_bank_row0(data, scales, gscale, dequantize_bank_k128, quant_format="nvfp4", tile_k=128)
        self.assertIsInstance(clean_res, Row0AuditResult)
        self.assertTrue(clean_res.passed, f"Clean K=1152 bank failed audit: {clean_res}")
        self.assertEqual(clean_res.row0_ref_max_abs, 0.0)
        self.assertEqual(clean_res.boundary_tile_max_abs, 0.0)
        self.assertEqual(clean_res.failure_codes, ())

        # Domain-valid R5 fault-injection suite: 6 distinct silent corruptions -> 6/6 (100%) MUST FAIL
        w_ref = dequantize_bank_k128(data, scales, gscale, "nvfp4", out_dtype=torch.bfloat16)
        ref_lin = lambda x: torch.matmul(x, w_ref[0].transpose(0, 1))

        # Fault 1: Silent row-0 scale corruption on NVFP4 bank (expert 2, row 0 scaled by 1.25x)
        def _fault_row0_scale(d, s, g, fmt):
            w = dequantize_bank_k128(d, s, g, fmt).clone()
            w[2, 0, :] = (w[2, 0, :].float() * 1.25).to(w.dtype)
            return w

        f1 = audit_nvfp4_bank_row0(data, scales, gscale, _fault_row0_scale, quant_format="nvfp4", tile_k=128)
        self.assertFalse(f1.passed)
        self.assertIn("ROW0_SCALE_PARITY_FAIL", f1.failure_codes)

        # Fault 2: Silent row-0 additive offset corruption in linear output (>1 BF16 ULP)
        def _fault_row0_offset(x):
            y = ref_lin(x).clone()
            y[0, 0] = (y[0, 0].float() + 2.5).to(y.dtype)
            return y

        f2 = audit_quant_linear_row0(_fault_row0_offset, in_features=1152, ref_linear_fn=ref_lin, tile_k=128)
        self.assertFalse(f2.passed)
        self.assertIn("ROW0_SCALE_PARITY_FAIL", f2.failure_codes)

        # Fault 3: Silent K=1152 boundary-tile (9th tile [1024:1152]) zeroing / truncation
        def _fault_boundary_tile(d, s, g, fmt):
            w = dequantize_bank_k128(d, s, g, fmt).clone()
            w[:, :, 1024:] = 0
            return w

        f3 = audit_nvfp4_bank_row0(data, scales, gscale, _fault_boundary_tile, quant_format="nvfp4", tile_k=128)
        self.assertFalse(f3.passed)
        self.assertIn("BOUNDARY_TILE_PARITY_FAIL", f3.failure_codes)

        # Fault 4: Cross-row batch bleed (row 0 polluted by batch mean of peer rows)
        def _fault_batch_bleed(x):
            y = ref_lin(x).clone()
            y[0] = (y[0].float() + 0.05 * x.float().mean(dim=0)[: y.shape[1]]).to(y.dtype)
            return y

        f4 = audit_quant_linear_row0(_fault_batch_bleed, in_features=1152, ref_linear_fn=ref_lin, tile_k=128)
        self.assertFalse(f4.passed)
        self.assertIn("ROW0_BATCH_DRIFT", f4.failure_codes)
        self.assertIn("ROW0_SINGLETON_DRIFT", f4.failure_codes)

        # Fault 5: Non-deterministic kernel between identical back-to-back invocations
        calls = {"n": 0}
        def _fault_nondet(x):
            calls["n"] += 1
            y = ref_lin(x).clone()
            if calls["n"] == 2:
                y[0, 0] = (y[0, 0].float() + 0.25).to(y.dtype)
            return y

        f5 = audit_quant_linear_row0(_fault_nondet, in_features=1152, ref_linear_fn=ref_lin, tile_k=128)
        self.assertFalse(f5.passed)
        self.assertIn("NON_DETERMINISTIC", f5.failure_codes)

        # Fault 6: Silent NaN on boundary tile
        def _fault_nan(d, s, g, fmt):
            w = dequantize_bank_k128(d, s, g, fmt).clone()
            w[0, -1, -1] = float("nan")
            return w

        f6 = audit_nvfp4_bank_row0(data, scales, gscale, _fault_nan, quant_format="nvfp4", tile_k=128)
        self.assertFalse(f6.passed)
        self.assertIn("NON_FINITE_OUTPUT", f6.failure_codes)

        # Fail-closed type checks
        with self.assertRaises(ValueError):
            audit_quant_linear_row0(ref_lin, in_features=True, tile_k=128)  # type: ignore[arg-type]

    def test_04_hadamard_h4_h16_dyadic_zero_bf16_error(self) -> None:
        h4 = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.int64)
        h16 = torch.kron(h4, h4)
        self.assertTrue(torch.equal(h4.T @ h4, 4 * torch.eye(4, dtype=torch.int64)))
        self.assertTrue(torch.equal(h16.T @ h16, 16 * torch.eye(16, dtype=torch.int64)))
        # Exact dyadic 2^-1 and 2^-2 -> 0.0 BF16 & FP32 entrywise error vs 1/sqrt(8) > 1e-5
        h4_bf16 = (h4.float() * 0.5).to(torch.bfloat16).double()
        h16_bf16 = (h16.float() * 0.25).to(torch.bfloat16).double()
        self.assertEqual(float((h4_bf16 - h4.double() / 2.0).abs().max().item()), 0.0)
        self.assertEqual(float((h16_bf16 - h16.double() / 4.0).abs().max().item()), 0.0)
        h8 = torch.kron(torch.tensor([[1, 1], [1, -1]], dtype=torch.int64), h4)
        h8_bf16_err = float(((h8.float() / math.sqrt(8.0)).to(torch.bfloat16).double() - h8.double() / math.sqrt(8.0)).abs().max().item())
        self.assertGreater(h8_bf16_err, 1e-5)

    def test_05_lean_certs_and_experiment_verifiers(self) -> None:
        lean_src = (REPO_ROOT / "lean" / "OptiEquiv.lean").read_text(encoding="utf-8")
        ver_src = (REPO_ROOT / "lean" / "VerifyAxioms.lean").read_text(encoding="utf-8")
        self.assertNotRegex(lean_src, r"\bsorry\b")
        self.assertNotRegex(lean_src, r"\bnative_decide\b")
        self.assertNotRegex(lean_src, r"^\s*axiom\s+", re.MULTILINE)
        printed = re.findall(r"^#print axioms WcOpti\.(\w+)\s*$", ver_src, re.MULTILINE)
        self.assertGreaterEqual(len(printed), 20, f"Expected >=20 audited Lean theorems, got {len(printed)}")
        for orig in (
            "matVec_append", "split_concat_gemm_equiv", "split_concat_gemm_bias_equiv",
            "deinterleave_interleave", "deinterleave_concat_gemm_equiv", "empty_cache_sound",
            "cachedDequant_equiv", "cachedDequant_preserves_sound", "evictOldest_preserves_sound",
            "key_mismatch_no_stale_hit", "placeInBin_preserves_tokens", "placeInBin_preserves_bos",
            "swapped_gate_up_not_equiv", "missing_bos_rejected",
        ):
            self.assertIn(orig, printed, f"Original theorem missing from VerifyAxioms.lean: {orig}")

        # Verify Round 01 & Round 02 self-verifiers + Round 03 preregistration + convergence doc
        for rel in (
            "experiments/round_01_day1_baseline/verify.py",
            "experiments/round_02_modal_h200_day2_waterfall/verify.py",
        ):
            proc = subprocess.run([sys.executable, "-I", "-B", str(REPO_ROOT / rel)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"{rel} failed: {proc.stderr}")
            self.assertEqual(json.loads(proc.stdout)["status"], "PASS")

        self.assertTrue((REPO_ROOT / "experiments" / "round_03_nvfp4_multitrack" / "PREREGISTRATION.md").is_file())
        self.assertTrue((REPO_ROOT / "docs" / "CONVERGENCE_PR6_HADAMARD_GS.md").is_file())
        rep = check_repo_readiness(REPO_ROOT)
        self.assertTrue(rep["passed"], f"Readiness check failed: {rep['errors']}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
