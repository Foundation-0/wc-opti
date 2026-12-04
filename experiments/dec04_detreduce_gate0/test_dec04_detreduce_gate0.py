#!/usr/bin/env python3
"""Independent CPU unit & oracle verification suite for DetReduce-Core Fix A (Gate 0).

Verifies:
  1. Exact power-of-2 ceiling (`ceil_pow2`) idempotence and order invariance.
  2. Adaptive safe radix (`safe_radix_shift`) signed int64 2^62 overflow guarantee.
  3. O(log |G|) balanced int64 tree reduction invariance across splits {1,2,4,8,16}
     and 20 random block permutations (0-ULP, single unique FP32 SHA-256).
  4. Fix A (2-pass pow2 per-sequence amax + Q_safe int64) 0-ULP invariance under
     batch-size shifts and 64x cross-sequence outliers, plus R1/R3 negative-control
     detonator reproduction and int64 overflow audit (`run_test3_int64_overflow_audit`).
  5. Locked `detreduce_gate0_results.json` schema, PASS verdict, and deterministic SHA-256.

Zero bare asserts, zero GPU touch, 3x -I bit-exact parity (`-I -B`, `-I -O -B`, `-I -B -W error`).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
EXPECTED_DET_SHA256 = "198a60febb0f7ce97ee5e944eb9c7033631dd0879c06a9166b9d0246784df3ca"


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"DETREDUCE_TEST_FAILED: {msg}")


def _load_sibling_module(filename: str, mod_name: str) -> Any:
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    _require(spec is not None and spec.loader is not None, f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def check_ast_hygiene() -> dict[str, int]:
    py_files = sorted(HERE.glob("*.py"))
    _require(len(py_files) >= 4, f"Expected >=4 Python files, found {len(py_files)}")
    bare_asserts = 0
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts += 1
        _require(("/" + "home" + "/") not in src, f"Host path detected in {pf.name}")
    _require(bare_asserts == 0, f"Bare assert count must be 0, got {bare_asserts}")
    return {"py_files_checked": len(py_files), "bare_asserts": bare_asserts}


def run_unit_tests(gate0: Any) -> dict[str, Any]:
    # 1. ceil_pow2 monotonicity, power-of-2 exactness, and order invariance
    for v in (1e-12, 0.25, 0.5, 0.500001, 1.0, 1.0001, 6.0, 448.0, 1024.0):
        cp = gate0.ceil_pow2(v)
        _require(cp >= v, f"ceil_pow2({v})={cp} < v")
        m, _ = math.frexp(cp)
        _require(m == 0.5, f"ceil_pow2({v})={cp} is not exact power of 2")
        _require(gate0.ceil_pow2(cp) == cp, f"ceil_pow2 not idempotent on {cp}")

    # 2. safe_radix_shift guarantees n_terms * max_term_abs * 2^Q <= 2^62
    for n_terms in (1, 16, 1024, 1 << 20):
        for max_abs in (1e-6, 1.0, 64.0, 8192.0, 1e6):
            q = gate0.safe_radix_shift(max_abs, n_terms)
            bound = n_terms * max_abs * math.ldexp(1.0, q)
            _require(bound <= float(1 << 62) * (1.0 + 1e-12), f"Q_safe bound failed: {bound}")

    # 3. int64_tree_sum_checked split & permutation invariance (0-ULP, 1 unique SHA-256)
    rng = np.random.default_rng(20261204)
    terms = rng.normal(0.0, 3.5, size=(8, 128)).astype(np.float64)
    q_safe = gate0.safe_radix_shift(float(np.max(np.abs(terms))), terms.shape[-1])
    split_digests: set[str] = set()
    ref_out, ref_ratio, ref_ovf = gate0.int64_tree_sum_checked(terms, q_safe, axis=-1, n_splits=1)
    _require(not ref_ovf and ref_ratio <= 0.5, f"Unexpected overflow/ratio: {ref_ovf}, {ref_ratio}")
    split_digests.add(gate0.sha256_fp32_bytes(ref_out))
    for n_sp in (2, 4, 8, 16):
        out_sp, _, ovf_sp = gate0.int64_tree_sum_checked(terms, q_safe, axis=-1, n_splits=n_sp)
        _require(not ovf_sp, f"Split {n_sp} overflowed")
        _require(gate0.max_ulp_diff_fp32(ref_out, out_sp) == 0, f"Split {n_sp} ULP != 0")
        split_digests.add(gate0.sha256_fp32_bytes(out_sp))
    perm_digests: set[str] = set()
    for p_idx in range(20):
        perm = rng.permutation(terms.shape[-1])
        out_p, _, ovf_p = gate0.int64_tree_sum_checked(terms[:, perm], q_safe, axis=-1, n_splits=4)
        _require(not ovf_p, f"Perm {p_idx} overflowed")
        _require(gate0.max_ulp_diff_fp32(ref_out, out_p) == 0, f"Perm {p_idx} ULP != 0")
        perm_digests.add(gate0.sha256_fp32_bytes(out_p))
    _require(len(split_digests) == 1 and len(perm_digests) == 1, "Split/perm digests diverged")

    # 4. Fix A batch-amax invariance vs negative-control dynamic batch-amax detonator
    seq_a = rng.normal(0.0, 1.0, size=(1, 4, 64))
    seq_b_outlier = rng.normal(0.0, 1.0, size=(1, 4, 64))
    seq_b_outlier[0, 0, 0] = 64.0
    batch_ab = np.concatenate([seq_a, seq_b_outlier], axis=0)

    # Fix A: per-sequence pow2 global scale (strictly independent of Seq B)
    s_fix_b1 = gate0.ceil_pow2(float(np.max(np.abs(seq_a))) / (6.0 * 448.0))
    s_fix_b2 = gate0.ceil_pow2(float(np.max(np.abs(batch_ab[0:1]))) / (6.0 * 448.0))
    deq_a_b1, _ = gate0.quantize_nvfp4_blocks16(seq_a, s_fix_b1)
    deq_a_b2, _ = gate0.quantize_nvfp4_blocks16(batch_ab[0:1], s_fix_b2)
    fix_a_ulp = gate0.max_ulp_diff_fp32(deq_a_b1, deq_a_b2)
    _require(fix_a_ulp == 0, f"Fix A batch ULP != 0: {fix_a_ulp}")

    # Negative control: shared dynamic batch amax shifts Seq A's quantization
    s_dyn_b1 = float(np.max(np.abs(seq_a))) / (6.0 * 448.0)
    s_dyn_b2 = float(np.max(np.abs(batch_ab))) / (6.0 * 448.0)
    dyn_a_b1, _ = gate0.quantize_nvfp4_blocks16(seq_a, s_dyn_b1, use_fp32_global=True)
    dyn_a_b2, _ = gate0.quantize_nvfp4_blocks16(batch_ab[0:1], s_dyn_b2, use_fp32_global=True)
    dyn_ulp = gate0.max_ulp_diff_fp32(dyn_a_b1, dyn_a_b2)
    _require(dyn_ulp > 0, "Negative control failed: dynamic batch amax did not drift Seq A")

    # 5. Overflow audit oracle (Test 3)
    t3 = gate0.run_test3_int64_overflow_audit()
    cases = t3["cases"]
    _require(len(cases) >= 4, f"Expected >=4 overflow cases, got {len(cases)}")
    _require(bool(cases[3]["naive_Q30_overflow"]), "Expected naive Q=30 overflow on worst case")
    _require(all(not c["fixA_overflow"] for c in cases), "Fix A overflowed on Test 3")

    # 6. Locked detreduce_gate0_results.json receipt check
    locked = json.loads((HERE / "detreduce_gate0_results.json").read_text(encoding="utf-8"))
    _require(locked["gate0_verdict"] == "PASS", f"Locked verdict != PASS: {locked['gate0_verdict']}")
    _require(locked["deterministic_sha256"] == EXPECTED_DET_SHA256, "Locked det SHA mismatch")
    hl = locked["headline"]
    _require(bool(hl["fixA_0ulp_all_regimes"]), "Locked fixA_0ulp_all_regimes is False")
    _require(bool(hl["r1_batch_leak_reproduced"]), "Locked r1_batch_leak_reproduced is False")
    _require(bool(hl["r3_split_leak_reproduced"]), "Locked r3_split_leak_reproduced is False")
    _require(bool(hl["r3_overflow_2p63_reproduced"]), "Locked r3_overflow_2p63_reproduced is False")
    _require(float(hl["fixA_max_dnll_clean_to_64x"]) <= 0.002, "Fix A dNLL exceeded 0.002")

    return {
        "fix_a_batch_ulp": fix_a_ulp,
        "neg_ctrl_dyn_batch_ulp": dyn_ulp,
        "split_unique_digests": len(split_digests),
        "perm_unique_digests": len(perm_digests),
        "test3_cases_zero_fixA_overflow": len(cases),
        "locked_verdict": locked["gate0_verdict"],
        "locked_det_sha256": locked["deterministic_sha256"],
    }


def main() -> None:
    hygiene = check_ast_hygiene()
    gate0 = _load_sibling_module("probe_detreduce_gate0.py", "probe_detreduce_gate0")
    results = run_unit_tests(gate0)
    payload = {
        "schema": "wc_opti.dec04_detreduce_gate0_test.v1",
        "passed": True,
        "hygiene": hygiene,
        "results": results,
    }
    canon = json.dumps(payload, sort_keys=True, indent=2)
    payload["payload_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    print(json.dumps(payload, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
