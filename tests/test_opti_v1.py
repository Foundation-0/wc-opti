# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU-only unit, parity, R5 negative-control & LoC test suite."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import time
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from wc_opti import (
    ENERGY_VARIANCE_DISCLAIMER,
    GEMMA4_CONTRACT,
    BankCacheKey,
    FrozenBankCache,
    NvmlTelemetryHarness,
    OptiFlags,
    deinterleave_concat_gate_up,
    e2e_geomean_speedup,
    geglu_tanh_packed,
    gptoss_glu_packed,
    halo_digest_rows,
    pack_bfd_arrow,
    pack_bfd_reference,
    softcapped_silu_eager,
    softcapped_silu_packed,
    validate_docs_contract,
)
from wc_opti.frozen_bank_cache import compute_bank_digest, dequantize_nvfp4_row
from wc_opti.glu_combine import softcapped_silu_grad_scalar, softcapped_silu_scalar
from wc_opti.silitok_pack import _bfd_assign_bins

try:
    import numpy as np
    import pyarrow as pa
except ImportError:
    np = pa = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = F = None  # type: ignore[assignment]


class TestOptiV1(unittest.TestCase):
    """Core functional, parity, R5 negative-control, LoC and dry-run gates."""

    def test_01_loc_budget_under_150(self) -> None:
        src_dir = REPO_ROOT / "src" / "wc_opti"
        # Standalone OrthTriad safety/eval engines live alongside the <150 LoC optimization-hook overlay.
        non_hook_engines = frozenset({"eval_orthtriad_wc.py", "orthtriad_qsi_gate.py"})
        all_py_files = sorted(src_dir.glob("*.py"))
        py_files = [p for p in all_py_files if p.name not in non_hook_engines]
        self.assertGreaterEqual(len(py_files), 17)
        for path in py_files:
            n_lines = len(path.read_text(encoding="utf-8").splitlines())
            self.assertLess(n_lines, 150, f"{path.name} exceeds <150 LoC rule ({n_lines} lines)")

    def test_02_flags_and_deinterleave_parity(self) -> None:
        flags = OptiFlags.from_env()
        self.assertTrue(isinstance(flags.glu_softcap, bool))
        interleaved = [10, 100, 20, 200, 30, 300]
        self.assertEqual(deinterleave_concat_gate_up(interleaved), [10, 20, 30, 100, 200, 300])
        with self.assertRaises(ValueError):
            deinterleave_concat_gate_up([1, 2, 3])

    def test_03_softcapped_silu_scalar_finite_diff_and_r5_neg(self) -> None:
        eps = 1e-6
        for g, u, dout in ((-3.5, 12.0, 0.7), (0.0, 0.0, 1.0), (5.2, -18.0, -1.3)):
            dg, du = softcapped_silu_grad_scalar(g, u, dout, 4.0, 25.0)
            fd_g = dout * (softcapped_silu_scalar(g + eps, u, 4.0, 25.0) - softcapped_silu_scalar(g - eps, u, 4.0, 25.0)) / (2.0 * eps)
            fd_u = dout * (softcapped_silu_scalar(g, u + eps, 4.0, 25.0) - softcapped_silu_scalar(g, u - eps, 4.0, 25.0)) / (2.0 * eps)
            self.assertLess(abs(dg - fd_g), 1e-7)
            self.assertLess(abs(du - fd_u), 1e-7)
        # R5 negative control: dropping the (1 - tanh^2) factor must fail parity clearly
        g, u, dout = 3.0, 10.0, 1.0
        true_dg, _ = softcapped_silu_grad_scalar(g, u, dout, 4.0, 25.0)
        tg, tu = math.tanh(g / 4.0), math.tanh(u / 25.0)
        sg = 1.0 / (1.0 + math.exp(-g))
        broken_dg = dout * (25.0 * tu) * sg * (1.0 + (4.0 * tg) * (1.0 - sg))
        self.assertGreater(abs(broken_dg - true_dg), 0.5)

    def test_04_glu_combine_torch_fwd_bwd_and_r5_swapped_neg(self) -> None:
        if torch is None:
            return
        gen = torch.Generator().manual_seed(123)
        g0 = torch.randn((16, 64), generator=gen, dtype=torch.float32)
        u0 = torch.randn((16, 64), generator=gen, dtype=torch.float32)
        do = torch.randn((16, 64), generator=gen, dtype=torch.float32)

        ge, ue = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
        ye = softcapped_silu_eager(ge, ue, 4.0, 25.0)
        ye.backward(do)

        gu = torch.cat((g0, u0), dim=-1).clone().requires_grad_(True)
        yp = softcapped_silu_packed(gu, 4.0, 25.0)
        yp.backward(do)
        self.assertLess(float((yp - ye).abs().max().item()), 1e-6)
        self.assertLess(float((gu.grad - torch.cat((ge.grad, ue.grad), dim=-1)).abs().max().item()), 1e-5)

        # R5 negative control: swapped [up | gate] MUST fail parity
        swapped = torch.cat((u0, g0), dim=-1)
        y_bad = softcapped_silu_packed(swapped, 4.0, 25.0)
        self.assertGreater(float((y_bad - ye).abs().max().item()), 1.0)

        # #267 1-GEMM [gate|up] + bias parity vs dual-GEMM
        x0 = torch.randn((12, 32), generator=gen)
        w_int = torch.randn((32, 64), generator=gen) * 0.1
        b_int = torch.randn((64,), generator=gen) * 0.1
        wg, wu = w_int[:, 0::2].contiguous(), w_int[:, 1::2].contiguous()
        bg, bu = b_int[0::2].contiguous(), b_int[1::2].contiguous()
        g_ref, u_ref = x0 @ wg + bg, x0 @ wu + bu
        y_ref = (u_ref.clamp(min=-7.0, max=7.0) + 1.0) * (g_ref.clamp(max=7.0) * torch.sigmoid(g_ref.clamp(max=7.0) * 1.702))
        y_1g = gptoss_glu_packed(x0 @ deinterleave_concat_gate_up(w_int) + deinterleave_concat_gate_up(b_int))
        self.assertLess(float((y_1g - y_ref).abs().max().item()), 1e-5)
        self.assertLess(float((geglu_tanh_packed(torch.cat((g0, u0), dim=-1)) - F.gelu(g0, approximate="tanh") * u0).abs().max().item()), 1e-6)

    def test_05_frozen_bank_cache_invariance_eviction_and_r5_neg(self) -> None:
        raw_a = bytes(range(16))
        raw_b = bytes(reversed(range(16)))
        scales = [0.5, 1.25]
        dig_a = compute_bank_digest(raw_a, b"s0")
        dig_b = compute_bank_digest(raw_b, b"s0")
        self.assertNotEqual(dig_a, dig_b)

        calls = {"n": 0}
        def _deq(raw: bytes) -> list[float]:
            calls["n"] += 1
            return dequantize_nvfp4_row(raw, scales, 1.0)

        cache = FrozenBankCache(max_bytes=512, enabled=True)
        ka = BankCacheKey("L0", dig_a, "nvfp4", "bf16", True)
        v1 = cache.get_or_dequant(ka, lambda: _deq(raw_a))
        v2 = cache.get_or_dequant(ka, lambda: _deq(raw_a))
        self.assertEqual(v1, v2)
        self.assertEqual(calls["n"], 1)
        self.assertEqual(cache.stats.hits, 1)

        # R5 negative control: mutated buffer produces new digest -> cache miss, never stale
        kb = BankCacheKey("L0", dig_b, "nvfp4", "bf16", True)
        v3 = cache.get_or_dequant(kb, lambda: _deq(raw_b))
        self.assertNotEqual(v1, v3)
        self.assertEqual(calls["n"], 2)

        # Tight budget triggers LRU eviction without error
        tiny = FrozenBankCache(max_bytes=256, enabled=True)
        tiny.get_or_dequant(ka, lambda: _deq(raw_a))
        tiny.get_or_dequant(kb, lambda: _deq(raw_b))
        self.assertEqual(tiny.stats.evictions, 1)
        self.assertEqual(len(tiny), 1)

    def test_06_silitok_pack_bit_exact_and_r5_contract_neg(self) -> None:
        rng = random.Random(77)
        docs = []
        for _ in range(180):
            dlen = rng.randint(12, 190)
            docs.append([2] + [rng.randint(3, 50000) for _ in range(dlen - 1)])
        self.assertEqual(validate_docs_contract(docs, GEMMA4_CONTRACT), sum(len(d) for d in docs))

        # R5 negative controls: dropped BOS=2 and OOB token ID must fail closed
        bad_bos = [list(docs[0]), [99, 100, 101]]
        with self.assertRaises(ValueError):
            validate_docs_contract(bad_bos, GEMMA4_CONTRACT)
        bad_oob = [[2, GEMMA4_CONTRACT.vocab_size]]
        with self.assertRaises(ValueError):
            validate_docs_contract(bad_oob, GEMMA4_CONTRACT)

        ref_ids, ref_lens = pack_bfd_reference(docs, seq_length=256, batch_rows=60)
        ref_dig = halo_digest_rows(ref_ids, ref_lens)
        self.assertEqual(ref_dig["tokens"], sum(len(d) for d in docs))

        # Check segment-tree bin assignment matches reference on pure Python too
        seg_ids, seg_lens = [], []
        for start in range(0, len(docs), 60):
            chunk = docs[start : start + 60]
            bdocs, blens = _bfd_assign_bins([len(d) for d in chunk], 256)
            for bd, bl in zip(bdocs, blens):
                flat = []
                for idx in bd:
                    flat.extend(chunk[idx])
                seg_ids.append(flat)
                seg_lens.append(bl)
        self.assertEqual(halo_digest_rows(seg_ids, seg_lens), ref_dig)

        # R5 negative control: truncating one token breaks HALO digest_rows SHA-256
        corrupt_ids = [list(r) for r in seg_ids]
        corrupt_ids[0] = corrupt_ids[0][:-1]
        self.assertNotEqual(halo_digest_rows(corrupt_ids, seg_lens)["content_sha256"], ref_dig["content_sha256"])

        if pa is not None and np is not None:
            tbl = pa.table({"input_ids": pa.array(docs, type=pa.list_(pa.int32()))})
            opt_tbl = pack_bfd_arrow(tbl, seq_length=256, batch_rows=60, contract=GEMMA4_CONTRACT)
            opt_dig = halo_digest_rows(opt_tbl.column("input_ids"), opt_tbl.column("seq_lengths"))
            self.assertEqual(opt_dig, ref_dig)

    def test_07_nvml_harness_and_geomean(self) -> None:
        harness = NvmlTelemetryHarness(sample_hz=50.0, power_reader=lambda: 250.0)
        harness.start()
        time.sleep(0.06)
        rep = harness.stop(steps=2, total_tokens=4096)
        self.assertGreaterEqual(rep.sample_count, 2)
        self.assertGreater(rep.energy_joules, 0.0)
        self.assertEqual(rep.disclaimer, ENERGY_VARIANCE_DISCLAIMER)
        gm = e2e_geomean_speedup([[100.0, 100.0, 100.0], [100.0, 100.0, 100.0]], [[125.0, 125.0, 125.0], [100.5, 100.5, 100.5]])
        self.assertAlmostEqual(gm["point_speedups"][1], 1.0, places=6)
        self.assertAlmostEqual(gm["e2e_geomean"], math.sqrt(1.25), places=6)

    def test_08_cloud_runners_dry_run(self) -> None:
        p1 = subprocess.run(
            [sys.executable, "-I", "-B", str(REPO_ROOT / "infra" / "modal_opti_bench.py"), "--dry-run", "--gpu", "H200"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        plan = json.loads(p1.stdout)
        self.assertEqual(plan["halo_pinned_commit"], "2e91de0e3aab1387d608845ecc3ec119c7924775")
        self.assertEqual(plan["volume_name"], "wc-opti-cache")
        self.assertEqual(plan["timeout_s"], 600)

        p2 = subprocess.run(
            ["bash", str(REPO_ROOT / "infra" / "nebius_run.sh"), "--dry-run", "--gpu", "B200"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(p2.returncode, 0, p2.stderr)
        nplan = json.loads(p2.stdout)
        self.assertEqual(nplan["image"], "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
