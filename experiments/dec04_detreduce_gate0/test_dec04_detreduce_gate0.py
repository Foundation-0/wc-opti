#!/usr/bin/env python3
"""Independent CPU unit & oracle verification suite for DetReduce-Core Fix A (Gate 0).

Verifies:
  1. Exact power-of-2 ceiling (`ceil_pow2`) idempotence, order invariance, & finite guards.
  2. Adaptive safe radix (`safe_radix_shift`) signed int64 2^62 overflow guarantee,
     fail-closed NaN/Inf/invalid-N rejection, and OverflowError when Q < -60.
  3. O(log |G|) balanced int64 tree reduction invariance across splits {1,2,4,8,16}
     and 20 random block permutations (0-ULP, single unique FP32 SHA-256), plus
     fail-closed N=0 and NaN/Inf guards.
  4. Real non-trivial Fix A multi-batch (`B in {1, 2, 8}` with 64x outlier seq),
     calling `gate0.run_test1_batch_amax_leak([0])` AND direct batched Fix A vs
     unfixed global-amax negative control (>0 ULP drift).
  5. Direct Split-K, 20-permutation, and MUFU.EX2 / pow2 0-ULP bit-exact parity
     for Fix A, PLUS R5 negative controls proving naive FP32 Split-K, online FP32
     Split-KV attention, and per-split dynamic E4M3 baselines FAIL (>0 ULP drift).
  6. `probe_fp4_cayley_bent4.py` signed int64 overflow guard in `int64_tree_sum_exact`,
     corrected lexicographical signed `fp32_ulp_diff` (-0.0 vs +0.0, cross-sign,
     negative adjacent floats, non-finite rejection), AND central finite-difference
     gradcheck (`|analytic - FD| < 1e-6` and `rel_err < 1e-6`) across all 6 weight
     matrices including `W_K` (both benchmark init and unit-scale Gaussian stress).
  7. `probe_l20_wm_dnu.py` portable CLI/env input resolution (fail-closed FileNotFoundError).
  8. Full directory hygiene scan across all `.py`, `.md`, and `.json` files (zero host
     paths, zero bare asserts, strict RFC-8259 JSON, LF-only).
  9. Locked `detreduce_gate0_results.json` schema, PASS verdict, and deterministic SHA-256.

Zero bare asserts, zero GPU touch, 3x -I bit-exact parity (`-I -B`, `-I -O -B`, `-I -B -W error`).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, Callable

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
EXPECTED_DET_SHA256 = "198a60febb0f7ce97ee5e944eb9c7033631dd0879c06a9166b9d0246784df3ca"

# Non-self-matching forbidden host-path & hygiene needles
_FORBIDDEN_NEEDLES: tuple[tuple[str, str], ...] = (
    ("unix_home", "/" + "ho" + "me/"),
    ("exp_user", "expand" + "user"),
    ("path_home", "Path." + "home("),
    ("tilde_projects", "~/" + "Projects"),
    ("file_uri", "file:" + "//"),
    ("tmp_path", "/tm" + "p/"),
    ("dollar_home", "$" + "HOME"),
    ("dot_venvs", ".ve" + "nvs"),
    ("expedition_scratch", "expedition/" + "scratch"),
    ("expedition_studies", "expedition/" + "studies"),
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"DETREDUCE_TEST_FAILED: {msg}")


def _expect_raises(
    exc_type: type[BaseException] | tuple[type[BaseException], ...],
    fn: Callable[[], Any],
    label: str,
) -> None:
    try:
        fn()
    except exc_type:
        return
    except Exception as exc:
        raise RuntimeError(
            f"DETREDUCE_TEST_FAILED: {label} raised {type(exc).__name__} instead of {exc_type}"
        ) from exc
    raise RuntimeError(f"DETREDUCE_TEST_FAILED: {label} did not raise {exc_type}")


def _load_sibling_module(filename: str, mod_name: str) -> Any:
    path = HERE / filename
    spec = importlib.util.spec_from_file_location(mod_name, path)
    _require(spec is not None and spec.loader is not None, f"Cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {token!r}")


def _check_no_neg_zero(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise RuntimeError(f"DETREDUCE_TEST_FAILED: non-finite float at {path}: {obj!r}")
        if obj == 0.0 and math.copysign(1.0, obj) < 0.0:
            raise RuntimeError(f"DETREDUCE_TEST_FAILED: signed -0.0 at {path}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_neg_zero(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_no_neg_zero(v, f"{path}[{i}]")


def check_directory_hygiene() -> dict[str, int]:
    py_files = sorted(HERE.glob("*.py"))
    md_files = sorted(HERE.glob("*.md"))
    json_files = sorted(HERE.glob("*.json"))
    _require(len(py_files) >= 4, f"Expected >=4 Python files, found {len(py_files)}")
    _require(len(md_files) >= 4, f"Expected >=4 Markdown files, found {len(md_files)}")
    _require(len(json_files) >= 1, f"Expected >=1 JSON file, found {len(json_files)}")

    bare_asserts = 0
    for pf in py_files:
        raw = pf.read_bytes()
        _require(b"\r" not in raw, f"CRLF detected in {pf.name}")
        src = raw.decode("utf-8")
        compile(src, pf.name, "exec")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts += 1
        for label, needle in _FORBIDDEN_NEEDLES:
            _require(needle not in src, f"Forbidden pattern '{label}' detected in {pf.name}")
    _require(bare_asserts == 0, f"Bare assert count must be 0, got {bare_asserts}")

    for mf in md_files:
        raw = mf.read_bytes()
        _require(b"\r" not in raw, f"CRLF detected in {mf.name}")
        txt = raw.decode("utf-8")
        for label, needle in _FORBIDDEN_NEEDLES:
            _require(needle not in txt, f"Forbidden pattern '{label}' detected in {mf.name}")

    for jf in json_files:
        raw = jf.read_bytes()
        _require(b"\r" not in raw, f"CRLF detected in {jf.name}")
        txt = raw.decode("utf-8")
        for label, needle in _FORBIDDEN_NEEDLES:
            _require(needle not in txt, f"Forbidden pattern '{label}' detected in {jf.name}")
        parsed = json.loads(txt, parse_constant=_reject_json_constant)
        _check_no_neg_zero(parsed, jf.name)

    return {
        "py_files_checked": len(py_files),
        "md_files_checked": len(md_files),
        "json_files_checked": len(json_files),
        "bare_asserts": bare_asserts,
    }


def _run_batched_fix_a_gemm(gate0: Any, x_batch: np.ndarray, w_q: np.ndarray) -> np.ndarray:
    """Real multi-batch Fix A forward: quantizes EVERY seq in (B, T, D) independently and reduces."""
    bsz, t_len, d_dim = x_batch.shape
    v_dim = w_q.shape[0]
    w_max = float(np.max(np.abs(w_q)))
    out_batch = np.empty((bsz, t_len, v_dim), dtype=np.float64)
    for bi in range(bsz):
        seq = x_batch[bi]
        s_seq = gate0.ceil_pow2(float(np.max(np.abs(seq))) / (6.0 * 448.0))
        xq_i, _ = gate0.quantize_nvfp4_blocks16(seq, s_seq, use_fp32_global=False)
        q_sh = gate0.safe_radix_shift(float(np.max(np.abs(xq_i))) * w_max, d_dim)
        prod_i = xq_i[:, None, :] * w_q[None, :, :]
        out_i, l1_r, ovf_i = gate0.int64_tree_sum_checked(prod_i, q_shift=q_sh, axis=-1, n_splits=1)
        _require(not ovf_i and l1_r <= 0.5, f"Fix A batched GEMM overflow on b={bi}")
        out_batch[bi] = out_i
    return out_batch


def _run_batched_global_amax_gemm(gate0: Any, x_batch: np.ndarray, w_q: np.ndarray) -> np.ndarray:
    """Negative control: unfixed dynamic batch-shared FP32 global amax across (B, T, D)."""
    d_dim = x_batch.shape[-1]
    s_glob = float(np.max(np.abs(x_batch))) / (6.0 * 448.0)
    xq_all, _ = gate0.quantize_nvfp4_blocks16(x_batch, s_glob, use_fp32_global=True)
    w_max = float(np.max(np.abs(w_q)))
    q_sh = gate0.safe_radix_shift(float(np.max(np.abs(xq_all))) * w_max, d_dim)
    prod = xq_all[:, :, None, :] * w_q[None, None, :, :]
    out_batch, _, ovf = gate0.int64_tree_sum_checked(prod, q_shift=q_sh, axis=-1, n_splits=1)
    _require(not ovf, "Unfixed global-amax negative control unexpectedly overflowed int64")
    return out_batch


def run_unit_tests(gate0: Any, cayley: Any, l20: Any) -> dict[str, Any]:
    # 1. ceil_pow2 monotonicity, power-of-2 exactness, order invariance, & fail-closed finiteness
    for v in (0.0, 1e-12, 0.25, 0.5, 0.500001, 1.0, 1.0001, 6.0, 448.0, 1024.0):
        cp = gate0.ceil_pow2(v)
        _require(cp >= v, f"ceil_pow2({v})={cp} < v")
        m, _ = math.frexp(cp)
        _require(m == 0.5, f"ceil_pow2({v})={cp} is not exact power of 2")
        _require(gate0.ceil_pow2(cp) == cp, f"ceil_pow2 not idempotent on {cp}")
    for bad in (float("nan"), float("inf"), float("-inf")):
        _expect_raises(ValueError, lambda b=bad: gate0.ceil_pow2(b), f"ceil_pow2({bad})")

    # 2. safe_radix_shift 2^62 bound, fail-closed NaN/Inf/invalid-N, and -60 clamp OverflowError
    for n_terms in (1, 16, 1024, 1 << 20):
        for max_abs in (1e-6, 1.0, 64.0, 8192.0, 1e6):
            q = gate0.safe_radix_shift(max_abs, n_terms)
            bound = n_terms * max_abs * math.ldexp(1.0, q)
            _require(bound <= float(1 << 62) * (1.0 + 1e-12), f"Q_safe bound failed: {bound}")
    # Exact boundary Q == -60 must succeed (bits_n=22, e_max=100 => 62-22-100 = -60)
    q_edge = gate0.safe_radix_shift(math.ldexp(0.75, 100), 1 << 22)
    _require(q_edge == -60, f"Expected boundary Q=-60, got {q_edge}")
    # Overflow when required Q < -60 (bits_n=24, e_max=101 => Q=-63 < -60) must raise OverflowError
    _expect_raises(
        OverflowError,
        lambda: gate0.safe_radix_shift(math.ldexp(1.0, 100), 1 << 24),
        "safe_radix_shift Q < -60 overflow",
    )
    for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
        _expect_raises(
            ValueError,
            lambda b=bad: gate0.safe_radix_shift(b, 16),
            f"safe_radix_shift({bad}, 16)",
        )
    for bad_n in (0, -1, True):
        _expect_raises(
            ValueError,
            lambda bn=bad_n: gate0.safe_radix_shift(1.0, bn),
            f"safe_radix_shift(1.0, {bad_n})",
        )

    # 3. int64_tree_sum_checked split & permutation invariance + fail-closed N=0 & NaN/Inf guards
    _expect_raises(
        ValueError,
        lambda: gate0.int64_tree_sum_checked(np.zeros((2, 0), dtype=np.float64), 10, axis=-1),
        "int64_tree_sum_checked N=0",
    )
    for bad in (float("nan"), float("inf"), float("-inf")):
        arr_bad = np.array([1.0, bad, 2.0, 3.0], dtype=np.float64)
        _expect_raises(
            ValueError,
            lambda a=arr_bad: gate0.int64_tree_sum_checked(a, 10, axis=-1),
            f"int64_tree_sum_checked({bad})",
        )
    _expect_raises(
        ValueError,
        lambda: gate0.int64_tree_sum_checked(np.ones(8, dtype=np.float64), 10, axis=0, n_splits=0),
        "int64_tree_sum_checked n_splits=0",
    )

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

    # 4A. Real non-trivial oracle test: call gate0.run_test1_batch_amax_leak([0]) directly
    t1_s0 = gate0.run_test1_batch_amax_leak([0])
    t1_fix_a = t1_s0["FixA_2Pass_Pow2SeqAmax_Int64"]
    t1_dyn = t1_s0["DynBatch_NVFP4_Int64"]
    _require(bool(t1_fix_a["pass_0ulp"]), f"run_test1 Fix A failed: {t1_fix_a}")
    _require(int(t1_fix_a["unique_digests_of_4_max"]) == 1, "run_test1 Fix A digest count != 1")
    _require(int(t1_fix_a["max_ulp_vs_b1"]) == 0, f"run_test1 Fix A ULP != 0: {t1_fix_a['max_ulp_vs_b1']}")
    _require(not bool(t1_fix_a["any_overflow"]), "run_test1 Fix A overflowed")
    # R5 negative control inside run_test1: dynamic global batch amax MUST fail
    _require(not bool(t1_dyn["pass_0ulp"]), "R5 neg control failed: DynBatch passed run_test1")
    _require(int(t1_dyn["max_ulp_vs_b1"]) > 0, "R5 neg control failed: DynBatch ULP == 0")
    _require(int(t1_dyn["unique_digests_of_4_max"]) > 1, "R5 neg control failed: DynBatch digests <= 1")

    # 4B. Direct Fix A multi-batch (B in {1, 2, 8}) with huge 64x outlier seq in batch
    #     passing the FULL combined batch tensors (never slicing seq_a pre-quantization!)
    seq_a = rng.standard_normal((1, 8, 64))
    amax_a = float(np.max(np.abs(seq_a)))
    seq_b_outlier = rng.standard_normal((1, 8, 64))
    seq_b_outlier[0, 3, 19] = 63.7 * amax_a  # Realistic non-pow2 ~64x outlier in Seq B
    seq_others = rng.standard_normal((6, 8, 64))
    seq_others[4, 1, 7] = 71.3 * amax_a  # Distinct non-pow2 outlier in B=8 batch
    w_raw = rng.standard_normal((16, 64)) / math.sqrt(64.0)
    w_s = gate0.ceil_pow2(float(np.max(np.abs(w_raw))) / (6.0 * 448.0))
    w_q, _ = gate0.quantize_nvfp4_blocks16(w_raw, w_s, use_fp32_global=False)

    batches = {
        1: seq_a.copy(),
        2: np.concatenate([seq_a, seq_b_outlier], axis=0),
        8: np.concatenate([seq_a, seq_b_outlier, seq_others], axis=0),
    }
    fix_a_b_outs = {b: _run_batched_fix_a_gemm(gate0, xb, w_q)[0] for b, xb in batches.items()}
    fix_a_b_digs = {gate0.sha256_fp32_bytes(o) for o in fix_a_b_outs.values()}
    fix_a_batch_ulp = max(
        gate0.max_ulp_diff_fp32(fix_a_b_outs[1], fix_a_b_outs[b]) for b in (2, 8)
    )
    _require(fix_a_batch_ulp == 0 and len(fix_a_b_digs) == 1, f"Direct Fix A B={{1,2,8}} failed: ulp={fix_a_batch_ulp}")

    # R5 negative control on exact same B in {1, 2, 8} batches: global batch amax MUST drift >0 ULP
    dyn_b_outs = {b: _run_batched_global_amax_gemm(gate0, xb, w_q)[0] for b, xb in batches.items()}
    dyn_b_digs = {gate0.sha256_fp32_bytes(o) for o in dyn_b_outs.values()}
    dyn_batch_ulp = max(
        gate0.max_ulp_diff_fp32(dyn_b_outs[1], dyn_b_outs[b]) for b in (2, 8)
    )
    _require(dyn_batch_ulp > 0 and len(dyn_b_digs) > 1, "R5 neg control: global-amax batch did not drift")

    # 5. Direct Split-K, permutation, & MUFU.EX2/pow2 0-ULP parity + R5 naive FP32 negative controls
    k_dim, m_dim, n_dim = 512, 6, 12
    a_mat = rng.standard_normal((m_dim, k_dim))
    a_mat[0, 37] = 64.0
    b_mat = rng.standard_normal((n_dim, k_dim)) / math.sqrt(k_dim)
    wb_s = gate0.ceil_pow2(float(np.max(np.abs(b_mat))) / (6.0 * 448.0))
    b_q, _ = gate0.quantize_nvfp4_blocks16(b_mat, wb_s, use_fp32_global=False)

    # Fix A Split-K GEMM across splits {1,2,4,8,16} + 20 block-16 permutations
    s_a_fix = gate0.ceil_pow2(float(np.max(np.abs(a_mat))) / (6.0 * 448.0))
    a_q_fix, _ = gate0.quantize_nvfp4_blocks16(a_mat, s_a_fix, use_fp32_global=False)
    prod_fix = a_q_fix[:, None, :] * b_q[None, :, :]
    q_sh_g = gate0.safe_radix_shift(float(np.max(np.abs(prod_fix))), k_dim)
    fix_gemm_ref, _, ovf_g0 = gate0.int64_tree_sum_checked(prod_fix, q_sh_g, axis=-1, n_splits=1)
    _require(not ovf_g0, "Fix A GEMM split=1 overflowed")
    fix_gemm_digs = {gate0.sha256_fp32_bytes(fix_gemm_ref)}
    for n_sp in (2, 4, 8, 16):
        og, _, ovf_g = gate0.int64_tree_sum_checked(prod_fix, q_sh_g, axis=-1, n_splits=n_sp)
        _require(not ovf_g and gate0.max_ulp_diff_fp32(fix_gemm_ref, og) == 0, f"Fix A GEMM split={n_sp} drifted")
        fix_gemm_digs.add(gate0.sha256_fp32_bytes(og))
    n_blks = k_dim // 16
    for p_idx in range(20):
        bperm = rng.permutation(n_blks)
        k_idx = np.concatenate([np.arange(b * 16, (b + 1) * 16) for b in bperm])
        ap_q, _ = gate0.quantize_nvfp4_blocks16(a_mat[:, k_idx], s_a_fix, use_fp32_global=False)
        prod_p = ap_q[:, None, :] * b_q[:, k_idx][None, :, :]
        og_p, _, ovf_p = gate0.int64_tree_sum_checked(prod_p, q_sh_g, axis=-1, n_splits=4)
        _require(not ovf_p and gate0.max_ulp_diff_fp32(fix_gemm_ref, og_p) == 0, f"Fix A GEMM perm={p_idx} drifted")
        fix_gemm_digs.add(gate0.sha256_fp32_bytes(og_p))
    _require(len(fix_gemm_digs) == 1, "Fix A GEMM split/perm digest count != 1")

    # R5 negative control: naive FP32 Split-K MUST drift (>0 ULP) across splits {1,2,4,8,16}
    a32 = a_mat.astype(np.float32)
    b32 = b_q.astype(np.float32)
    fp32_split_outs: list[np.ndarray] = []
    for n_sp in (1, 2, 4, 8, 16):
        ch = k_dim // n_sp
        acc = np.zeros((m_dim, n_dim), dtype=np.float32)
        for s in range(n_sp):
            acc = acc + (a32[:, s * ch : (s + 1) * ch] @ b32[:, s * ch : (s + 1) * ch].T)
        fp32_split_outs.append(acc.astype(np.float64))
    fp32_split_ulp = max(gate0.max_ulp_diff_fp32(fp32_split_outs[0], o) for o in fp32_split_outs[1:])
    fp32_split_digs = {gate0.sha256_fp32_bytes(o) for o in fp32_split_outs}
    _require(fp32_split_ulp > 0 and len(fp32_split_digs) > 1, "R5 neg control: naive FP32 Split-K did not drift")

    # Fix A Split-KV attention with 2-ULP MUFU.EX2 & ceil_pow2 V-amax across splits {1,2,4,8,16} + 10 perms
    t_kv, q_len, d_att = 128, 16, 32
    q_att = rng.standard_normal((q_len, d_att))
    k_att = rng.standard_normal((t_kv, d_att))
    v_att = rng.standard_normal((t_kv, d_att))
    v_att[19, 5] = 64.0
    scores_base = ((q_att.astype(np.float32) @ k_att.astype(np.float32).T) * np.float32(1.0 / math.sqrt(d_att))).astype(np.float64)
    m_glob = np.max(scores_base, axis=-1, keepdims=True)
    w_mufu_base = gate0.mufu_ex2_fp32((scores_base - m_glob) * math.log2(math.e), perturb_ulp=2)
    s_v_fix = gate0.ceil_pow2(float(np.max(np.abs(v_att))) / (6.0 * 448.0))
    v_q_t, _ = gate0.quantize_nvfp4_blocks16(v_att.T, s_v_fix, use_fp32_global=False)
    v_q = v_q_t.T
    q_sh_d = gate0.safe_radix_shift(1.0, t_kv)
    q_sh_n = gate0.safe_radix_shift(float(np.max(np.abs(v_q))), t_kv)

    mufu_digs: set[str] = set()
    mufu_ref: np.ndarray | None = None
    for n_sp in (1, 2, 4, 8, 16):
        den, _, ovf_d = gate0.int64_tree_sum_checked(w_mufu_base, q_sh_d, axis=-1, n_splits=n_sp)
        num, _, ovf_n = gate0.int64_tree_sum_checked(
            w_mufu_base[:, None, :] * v_q.T[None, :, :], q_sh_n, axis=-1, n_splits=n_sp
        )
        _require(not (ovf_d or ovf_n), f"Fix A MUFU.EX2 split={n_sp} overflowed")
        out_a = (num / den[:, None]).astype(np.float32).astype(np.float64)
        if mufu_ref is None:
            mufu_ref = out_a
        else:
            _require(gate0.max_ulp_diff_fp32(mufu_ref, out_a) == 0, f"Fix A MUFU.EX2 split={n_sp} drifted")
        mufu_digs.add(gate0.sha256_fp32_bytes(out_a))
    _require(mufu_ref is not None and len(mufu_digs) == 1, "Fix A MUFU.EX2 split digest count != 1")

    # Verify MUFU.EX2 2-ULP model actually perturbs exp2 (>0 ULP vs 0-ULP) while staying bit-exact across splits/perms
    w_exact_exp2 = gate0.mufu_ex2_fp32((scores_base - m_glob) * math.log2(math.e), perturb_ulp=0)
    mufu_vs_exact_ulp = gate0.max_ulp_diff_fp32(w_exact_exp2, w_mufu_base)
    _require(1 <= mufu_vs_exact_ulp <= 2, f"Unexpected MUFU.EX2 perturbation: {mufu_vs_exact_ulp}")
    for p_idx in range(10):
        t_bperm = rng.permutation(t_kv // 16)
        t_idx = np.concatenate([np.arange(b * 16, (b + 1) * 16) for b in t_bperm])
        sc_p = ((q_att.astype(np.float32) @ k_att[t_idx].astype(np.float32).T) * np.float32(1.0 / math.sqrt(d_att))).astype(np.float64)
        mg_p = np.max(sc_p, axis=-1, keepdims=True)
        wm_p = gate0.mufu_ex2_fp32((sc_p - mg_p) * math.log2(math.e), perturb_ulp=2)
        sv_p = gate0.ceil_pow2(float(np.max(np.abs(v_att[t_idx]))) / (6.0 * 448.0))
        vqt_p, _ = gate0.quantize_nvfp4_blocks16(v_att[t_idx].T, sv_p, use_fp32_global=False)
        den_p, _, ovf_dp = gate0.int64_tree_sum_checked(wm_p, q_sh_d, axis=-1, n_splits=4)
        num_p, _, ovf_np = gate0.int64_tree_sum_checked(
            wm_p[:, None, :] * vqt_p[None, :, :], q_sh_n, axis=-1, n_splits=4
        )
        _require(not (ovf_dp or ovf_np), f"Fix A MUFU.EX2 perm={p_idx} overflowed")
        out_p = (num_p / den_p[:, None]).astype(np.float32).astype(np.float64)
        _require(gate0.max_ulp_diff_fp32(mufu_ref, out_p) == 0, f"Fix A MUFU.EX2 perm={p_idx} drifted")
        mufu_digs.add(gate0.sha256_fp32_bytes(out_p))
    _require(len(mufu_digs) == 1, "Fix A MUFU.EX2 perm digest count != 1")

    # R5 negative control: naive online FlashDecoding FP32 Split-KV MUST drift (>0 ULP) across splits
    fp32_att_outs: list[np.ndarray] = []
    for n_sp in (1, 2, 4, 8, 16):
        ch = t_kv // n_sp
        m_acc = np.full((q_len, 1), -1e30, dtype=np.float32)
        l_acc = np.zeros((q_len, 1), dtype=np.float32)
        o_acc = np.zeros((q_len, d_att), dtype=np.float32)
        for s in range(n_sp):
            sc_s = scores_base[:, s * ch : (s + 1) * ch].astype(np.float32)
            v_s = v_att[s * ch : (s + 1) * ch].astype(np.float32)
            m_s = np.max(sc_s, axis=-1, keepdims=True)
            p_s = np.exp2((sc_s - m_s) * np.float32(math.log2(math.e))).astype(np.float32)
            l_s = np.sum(p_s, axis=-1, keepdims=True, dtype=np.float32)
            o_s = p_s @ v_s
            m_new = np.maximum(m_acc, m_s)
            a_old = np.exp2((m_acc - m_new) * np.float32(math.log2(math.e))).astype(np.float32)
            a_new = np.exp2((m_s - m_new) * np.float32(math.log2(math.e))).astype(np.float32)
            o_acc = o_acc * a_old + o_s * a_new
            l_acc = l_acc * a_old + l_s * a_new
            m_acc = m_new
        fp32_att_outs.append((o_acc / l_acc).astype(np.float64))
    fp32_att_ulp = max(gate0.max_ulp_diff_fp32(fp32_att_outs[0], o) for o in fp32_att_outs[1:])
    fp32_att_digs = {gate0.sha256_fp32_bytes(o) for o in fp32_att_outs}
    _require(fp32_att_ulp > 0 and len(fp32_att_digs) > 1, "R5 neg control: online FP32 Split-KV did not drift")

    # 6. Overflow audit oracle (Test 3)
    t3 = gate0.run_test3_int64_overflow_audit()
    cases = t3["cases"]
    _require(len(cases) >= 4, f"Expected >=4 overflow cases, got {len(cases)}")
    _require(bool(cases[3]["naive_Q30_overflow"]), "Expected naive Q=30 overflow on worst case")
    _require(all(not c["fixA_overflow"] for c in cases), "Fix A overflowed on Test 3")

    # 7. probe_fp4_cayley_bent4.py: int64_tree_sum_exact 2^63 overflow + fp32_ulp_diff sign fix
    i64_max = (1 << 63) - 1
    i64_min = -(1 << 63)
    _require(cayley.int64_tree_sum_exact([(1 << 62), (1 << 62) - 1]) == i64_max, "int64_tree_sum_exact max boundary failed")
    _require(cayley.int64_tree_sum_exact([-(1 << 62), -(1 << 62)]) == i64_min, "int64_tree_sum_exact min boundary failed")
    _expect_raises(OverflowError, lambda: cayley.int64_tree_sum_exact([(1 << 62), (1 << 62)]), "int64_tree_sum_exact +2^63")
    _expect_raises(OverflowError, lambda: cayley.int64_tree_sum_exact([i64_min, -1]), "int64_tree_sum_exact -2^63-1")
    _expect_raises(OverflowError, lambda: cayley.int64_tree_sum_exact([1 << 63]), "int64_tree_sum_exact out-of-range input")
    _expect_raises(
        OverflowError,
        lambda: cayley.int64_tree_sum_exact([(1 << 62), (1 << 62), -(1 << 62), -(1 << 62)]),
        "int64_tree_sum_exact intermediate overflow",
    )

    neg_sub = struct.unpack("<f", struct.pack("<I", 0x80000001))[0]
    pos_sub = struct.unpack("<f", struct.pack("<I", 0x00000001))[0]
    neg_one_next = struct.unpack("<f", struct.pack("<I", 0xBF800001))[0]
    _require(cayley.fp32_ulp_diff(-0.0, 0.0) == 0, "fp32_ulp_diff(-0.0, +0.0) != 0")
    _require(cayley.fp32_ulp_diff(-1.0, -1.0) == 0, "fp32_ulp_diff(-1.0, -1.0) != 0")
    _require(cayley.fp32_ulp_diff(-1.0, neg_one_next) == 1, "fp32_ulp_diff(-1.0, next_neg) != 1")
    _require(cayley.fp32_ulp_diff(neg_sub, 0.0) == 1, "fp32_ulp_diff(-sub, +0.0) != 1")
    _require(cayley.fp32_ulp_diff(neg_sub, -0.0) == 1, "fp32_ulp_diff(-sub, -0.0) != 1")
    _require(cayley.fp32_ulp_diff(neg_sub, pos_sub) == 2, "fp32_ulp_diff(-sub, +sub) != 2")
    _require(cayley.fp32_ulp_diff(-1.0, 1.0) == 2 * 0x3F800000, "fp32_ulp_diff(-1.0, +1.0) mismatch")
    _require(cayley.fp32_ulp_diff(-3.5, 2.25) == cayley.fp32_ulp_diff(2.25, -3.5), "fp32_ulp_diff not symmetric")
    _expect_raises(ValueError, lambda: cayley.fp32_ulp_diff(float("nan"), 0.0), "fp32_ulp_diff(nan, 0.0)")
    _expect_raises(ValueError, lambda: cayley.fp32_ulp_diff(0.0, float("inf")), "fp32_ulp_diff(0.0, inf)")

    # 7b. probe_fp4_cayley_bent4.py: deterministic central-FD gradcheck across all 6 matrices (incl. W_K)
    gc_report = cayley.run_gradcheck_fd(seed=0, eps=1e-6, samples_per_layer=32)
    _require(set(gc_report.keys()) == set(cayley.LAYER_NAMES), "gradcheck missing weight matrices")
    gc_worst_abs = max(float(v["max_abs_err"]) for v in gc_report.values())
    gc_worst_rel = max(float(v["max_rel_err"]) for v in gc_report.values())
    gc_wk_max_grad = float(gc_report["W_K"]["max_abs_grad"])
    _require(gc_worst_abs < 1e-6, f"cayley gradcheck max_abs_err >= 1e-6: {gc_worst_abs:.3e}")
    _require(gc_worst_rel < 1e-6, f"cayley gradcheck max_rel_err >= 1e-6: {gc_worst_rel:.3e}")
    _require(gc_wk_max_grad > 1e-3, f"cayley gradcheck W_K collapsed: {gc_wk_max_grad:.3e}")

    # Direct unit-scale Gaussian stress on W_K[0][0] & W_K[16][5] (catching dk[t] vs dk[s] regression)
    rng_gc = np.random.default_rng(20261204)
    d_m = int(cayley.D_MODEL)
    t_len = int(cayley.SEQ_LEN)
    x_gc = rng_gc.standard_normal((t_len, d_m)).tolist()
    y_gc = rng_gc.standard_normal((t_len, d_m)).tolist()
    w_gc = {ln: (0.4 * rng_gc.standard_normal((d_m, d_m))).tolist() for ln in cayley.LAYER_NAMES}
    _l_gc, g_gc = cayley.forward_backward_sample(x_gc, y_gc, w_gc, compute_grad=True, quant_act=False)
    _require(g_gc is not None, "unit-scale gradcheck returned None grads")
    eps_gc = 1e-6
    wk_stress_max_err = 0.0
    wk_stress_max_fd = 0.0
    for r_idx, c_idx in ((0, 0), (0, 7), (15, 3), (16, 5), (31, 31)):
        orig_val = w_gc["W_K"][r_idx][c_idx]
        w_gc["W_K"][r_idx][c_idx] = orig_val + eps_gc
        lp_gc, _ = cayley.forward_backward_sample(x_gc, y_gc, w_gc, compute_grad=False, quant_act=False)
        w_gc["W_K"][r_idx][c_idx] = orig_val - eps_gc
        lm_gc, _ = cayley.forward_backward_sample(x_gc, y_gc, w_gc, compute_grad=False, quant_act=False)
        w_gc["W_K"][r_idx][c_idx] = orig_val
        fd_val = (lp_gc - lm_gc) / (2.0 * eps_gc)
        ana_val = float(g_gc["W_K"][r_idx][c_idx])
        err_val = abs(ana_val - fd_val)
        wk_stress_max_err = max(wk_stress_max_err, err_val)
        wk_stress_max_fd = max(wk_stress_max_fd, abs(fd_val))
    _require(wk_stress_max_fd > 1e-2, f"unit-scale W_K FD gradient too small: {wk_stress_max_fd:.3e}")
    _require(wk_stress_max_err < 1e-6, f"unit-scale W_K |analytic - FD| >= 1e-6: {wk_stress_max_err:.3e}")

    # 8. probe_l20_wm_dnu.py: fail-closed FileNotFoundError when study inputs are absent
    _expect_raises(
        FileNotFoundError,
        lambda: l20.main(["--input-dir", str(HERE)]),
        "probe_l20_wm_dnu missing inputs fail-closed",
    )

    # 9. Locked detreduce_gate0_results.json receipt check
    locked = json.loads(
        (HERE / "detreduce_gate0_results.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    _require(locked["gate0_verdict"] == "PASS", f"Locked verdict != PASS: {locked['gate0_verdict']}")
    _require(locked["deterministic_sha256"] == EXPECTED_DET_SHA256, "Locked det SHA mismatch")
    hl = locked["headline"]
    _require(bool(hl["fixA_0ulp_all_regimes"]), "Locked fixA_0ulp_all_regimes is False")
    _require(bool(hl["r1_batch_leak_reproduced"]), "Locked r1_batch_leak_reproduced is False")
    _require(bool(hl["r3_split_leak_reproduced"]), "Locked r3_split_leak_reproduced is False")
    _require(bool(hl["r3_overflow_2p63_reproduced"]), "Locked r3_overflow_2p63_reproduced is False")
    _require(float(hl["fixA_max_dnll_clean_to_64x"]) <= 0.002, "Fix A dNLL exceeded 0.002")

    return {
        "run_test1_fixA_ulp": int(t1_fix_a["max_ulp_vs_b1"]),
        "run_test1_neg_ctrl_dyn_ulp": int(t1_dyn["max_ulp_vs_b1"]),
        "direct_fixA_multi_batch_ulp": fix_a_batch_ulp,
        "direct_neg_ctrl_global_amax_ulp": dyn_batch_ulp,
        "split_unique_digests": len(split_digests),
        "perm_unique_digests": len(perm_digests),
        "fixA_gemm_split_perm_digests": len(fix_gemm_digs),
        "neg_ctrl_fp32_split_k_ulp": fp32_split_ulp,
        "fixA_mufu2_split_perm_digests": len(mufu_digs),
        "mufu2_vs_exact_exp2_ulp": mufu_vs_exact_ulp,
        "neg_ctrl_fp32_online_kv_ulp": fp32_att_ulp,
        "test3_cases_zero_fixA_overflow": len(cases),
        "p1_3_p2_4_edge_guards_verified": True,
        "cayley_gradcheck_all6_passed": True,
        "cayley_gradcheck_wk_stress_passed": True,
        "l20_fail_closed_verified": True,
        "locked_verdict": locked["gate0_verdict"],
        "locked_det_sha256": locked["deterministic_sha256"],
    }


def check_sha256sums() -> dict[str, Any]:
    sums_path = HERE / "SHA256SUMS"
    _require(sums_path.is_file(), "Missing SHA256SUMS")
    raw_sums = sums_path.read_bytes()
    _require(b"\r" not in raw_sums, "CRLF detected in SHA256SUMS")
    lines = [ln for ln in raw_sums.decode("utf-8").splitlines() if ln.strip()]
    entries: dict[str, str] = {}
    for ln in lines:
        parts = ln.split("  ", 1)
        _require(len(parts) == 2, f"Malformed SHA256SUMS line: {ln!r}")
        digest, rel = parts[0].strip(), parts[1].strip()
        _require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"Bad digest for {rel}")
        target = HERE / rel
        _require(target.is_file() and not target.is_symlink(), f"Missing/symlink target in SHA256SUMS: {rel}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        _require(actual == digest, f"SHA256SUMS mismatch for {rel}: expected {digest}, got {actual}")
        entries[rel] = digest
    expected_files = {
        p.name
        for p in HERE.iterdir()
        if p.is_file() and p.name != "SHA256SUMS" and p.suffix in (".py", ".md", ".json")
    }
    missing = sorted(expected_files - set(entries))
    _require(not missing, f"Files missing from SHA256SUMS: {missing}")
    return {"entries_verified": len(entries)}


def main() -> None:
    hygiene = check_directory_hygiene()
    sha_receipt = check_sha256sums()
    gate0 = _load_sibling_module("probe_detreduce_gate0.py", "probe_detreduce_gate0")
    cayley = _load_sibling_module("probe_fp4_cayley_bent4.py", "probe_fp4_cayley_bent4")
    l20 = _load_sibling_module("probe_l20_wm_dnu.py", "probe_l20_wm_dnu")
    results = run_unit_tests(gate0, cayley, l20)
    payload: dict[str, Any] = {
        "schema": "wc_opti.dec04_detreduce_gate0_test.v2",
        "passed": True,
        "hygiene": hygiene,
        "sha256sums": sha_receipt,
        "results": results,
    }
    canon = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)
    payload["canonical_payload_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    print(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
