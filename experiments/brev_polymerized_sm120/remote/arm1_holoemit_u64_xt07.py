#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Arm 1 (XT-07): WORLD FIRST LIVE BLACKWELL sm_120 EXECUTION of Pure-Init
Lean 4.36.0-Proved holoemit U_64 & Tier-1 PTX Kernels + RM(1,4)/bent_4/Had.16.3
+ ActGram-EF Benchmark with NVML 20 Hz Telemetry & Privileged ncu Support.

Zero sm_120a rc=255 bug: uses explicit `ptxas --gpu-name sm_120` AND CUDA Driver
API `cuModuleLoadDataEx` (JIT) + `cuModuleLoad` (.cubin).
Zero bare asserts. Built-in `--cpu-selftest` (0 GPU).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import nvml_and_quant_core as core  # noqa: E402

EXPECTED_WHT_U64_PTX_SHA256 = "1ccdda55903c9e4ff8af7cf8082bccde5802342b145f41ac8f178614c8bc171c"
EXPECTED_TIER1_PTX_SHA256 = "0c10981b5e0564af7daba317fcd9c55614bee3f87c1113afb4f383673eac92b6"


def require(cond: bool, code: str, msg: str) -> None:
    core.require(cond, code, msg)


# ---------------------------------------------------------------------------
# Verbatim Lean U_64 PTX Body Splicer -> Batched Multi-CTA sm_120 PTX + bent4/bent6
# ---------------------------------------------------------------------------

def extract_lean_u64_body(wht_ptx_text: str) -> tuple[list[str], str]:
    """Extract the exact Lean-proved instruction body between ld.param and ret
    from `wht_u64_sm120.ptx` without altering a single opcode or register."""
    m = re.search(
        r"\.visible\s+\.entry\s+holo_wht_u64_tiled\s*\([^)]*\)\s*\.reqntid\s+64,\s*1,\s*1\s*\{([\s\S]*?)\n\}",
        wht_ptx_text,
        re.MULTILINE,
    )
    require(m is not None, "WHT_U64_PARSE", "Could not locate holo_wht_u64_tiled in wht_u64_sm120.ptx")
    lines = m.group(1).splitlines()
    idx_start = None
    idx_ret = None
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s == "mov.u32 %r5, %tid.x;":
            idx_start = idx
        elif s == "ret;":
            idx_ret = idx
    require(
        idx_start is not None and idx_ret is not None and idx_start < idx_ret,
        "WHT_U64_BOUNDS",
        f"Unexpected Lean U_64 body bounds start={idx_start}, ret={idx_ret}",
    )
    body_lines = lines[idx_start:idx_ret]
    # Ensure shfl.sync.bfly.b32 x5 and bar.sync 0 are intact
    body_joined = "\n".join(body_lines)
    require(body_joined.count("shfl.sync.bfly.b32") == 5, "WHT_U64_SHFL_CNT", "Expected 5 shfl.sync.bfly.b32 ops")
    require("bar.sync 0;" in body_joined, "WHT_U64_BAR_SYNC", "Missing bar.sync 0")
    return body_lines, hashlib.sha256(body_joined.encode("utf-8")).hexdigest()


def build_batched_sm120_ptx(wht_ptx_text: str, target_sm: str = "sm_120") -> tuple[str, dict[str, str]]:
    """Build 3 multi-CTA sm_120 PTX kernels preserving the exact Lean U_64 body verbatim:
      1. `holo_wht_u64_batched`: verbatim Lean U_64 body tiled across `n_tiles` CTAs
         (each CTA shifts `%rd0` and `%rd1` by `%ctaid.x * 256` bytes in disjoint `%rv*`/`%rdv*` regs).
      2. `holo_wht_u64_bent4_batched`: applies exact `bent_4` Boolean phase (`0x7888` on `%tid.x & 15`,
         0 extra smem, 0 spills) right after the verbatim load, then runs the exact Lean butterfly body!
      3. `holo_wht_u64_bent6_batched`: applies exact `bent_6` (`f4 ^ ((tid>>4)&1)&((tid>>5)&1)`) phase!
    """
    body_lines, lean_body_sha = extract_lean_u64_body(wht_ptx_text)
    # Locate the exact global load line so bent4/bent6 sign-flip sits immediately after load
    idx_ld = None
    for idx, ln in enumerate(body_lines):
        if ln.strip() == "@%p1 ld.global.u32 %r0, [%rd3];":
            idx_ld = idx
            break
    require(idx_ld is not None, "WHT_U64_LD_LINE", "Could not find @%p1 ld.global.u32 %r0, [%rd3];")

    pre_ld = body_lines[: idx_ld + 1]
    post_ld = body_lines[idx_ld + 1 :]
    post_ld_sha = hashlib.sha256("\n".join(post_ld).encode("utf-8")).hexdigest()

    bent4_mask = core.bent4_bitmask_u16()
    require(bent4_mask == 0x7888, "BENT4_MASK_CONST", f"Expected 0x7888, got {hex(bent4_mask)}")

    # Header shared by all 3 batched kernels
    header = [
        ".version 8.7",
        f".target {target_sm}",
        ".address_size 64",
        "",
    ]

    def _prologue(fn_name: str, extra_regs: int = 3) -> list[str]:
        return [
            f".visible .entry {fn_name}(.param .u64 in_ptr, .param .u64 out_ptr, .param .u32 n_tiles)",
            ".reqntid 64, 1, 1",
            "{",
            "  .shared .align 4 .b32 smem[64];",
            "  .reg .b32 %r<8>;",
            "  .reg .b64 %rd<7>;",
            "  .reg .pred %p<2>;",
            f"  .reg .b32 %rv<{extra_regs + 2}>;",
            "  .reg .b64 %rdv<2>;",
            "  .reg .pred %pv<2>;",
            "  mov.u32 %rv0, %ctaid.x;",
            "  ld.param.u32 %rv1, [n_tiles];",
            "  setp.ge.u32 %pv0, %rv0, %rv1;",
            "  @%pv0 bra DONE;",
            "  ld.param.u64 %rd0, [in_ptr];",
            "  ld.param.u64 %rd1, [out_ptr];",
            "  mul.wide.u32 %rdv0, %rv0, 256;",
            "  add.u64 %rd0, %rd0, %rdv0;",
            "  add.u64 %rd1, %rd1, %rdv0;",
        ]

    # 1. Exact verbatim Lean U_64 batched
    k_u64 = _prologue("holo_wht_u64_batched", extra_regs=2) + body_lines + ["DONE:", "  ret;", "}", ""]

    # 2. Exact bent_4 phase-modulated U_64 (30856 == 0x7888)
    bent4_inject = [
        "  and.b32 %rv2, %r5, 15;",
        f"  mov.u32 %rv3, {bent4_mask};",
        "  shr.u32 %rv3, %rv3, %rv2;",
        "  and.b32 %rv3, %rv3, 1;",
        "  setp.ne.u32 %pv1, %rv3, 0;",
        "  @%pv1 neg.s32 %r0, %r0;",
    ]
    k_bent4 = _prologue("holo_wht_u64_bent4_batched", extra_regs=4) + pre_ld + bent4_inject + post_ld + ["DONE:", "  ret;", "}", ""]

    # 3. Exact bent_6 phase-modulated U_64: f6 = bent_4(tid&15) ^ ((tid>>4)&1 & (tid>>5)&1)
    bent6_inject = [
        "  and.b32 %rv2, %r5, 15;",
        f"  mov.u32 %rv3, {bent4_mask};",
        "  shr.u32 %rv3, %rv3, %rv2;",
        "  and.b32 %rv3, %rv3, 1;",
        "  shr.u32 %rv4, %r5, 4;",
        "  shr.u32 %rv5, %r5, 5;",
        "  and.b32 %rv4, %rv4, %rv5;",
        "  and.b32 %rv4, %rv4, 1;",
        "  xor.b32 %rv3, %rv3, %rv4;",
        "  setp.ne.u32 %pv1, %rv3, 0;",
        "  @%pv1 neg.s32 %r0, %r0;",
    ]
    k_bent6 = _prologue("holo_wht_u64_bent6_batched", extra_regs=6) + pre_ld + bent6_inject + post_ld + ["DONE:", "  ret;", "}", ""]

    ptx_out = "\n".join(header + k_u64 + k_bent4 + k_bent6)
    return ptx_out, {
        "lean_u64_body_sha256": lean_body_sha,
        "lean_u64_post_ld_sha256": post_ld_sha,
        "batched_ptx_sha256": hashlib.sha256(ptx_out.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# CUDA Driver API Wrapper (Supports BOTH cuModuleLoadDataEx JIT AND cuModuleLoad .cubin)
# ---------------------------------------------------------------------------

class CudaDriver:
    def __init__(self) -> None:
        self.lib = ctypes.CDLL("libcuda.so.1")
        self.lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        self.lib.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        self.lib.cuModuleUnload.argtypes = [ctypes.c_void_p]
        self.lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        self.lib.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        self._check(self.lib.cuInit(0), "cuInit")
        self.dev = ctypes.c_int(0)
        self._check(self.lib.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        self.ctx = ctypes.c_void_p()
        fn_create = getattr(self.lib, "cuCtxCreate_v2", None)
        if fn_create is not None:
            self._check(fn_create(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")
        else:
            fn_create4 = getattr(self.lib, "cuCtxCreate_v4")
            self._check(fn_create4(ctypes.byref(self.ctx), None, 0, self.dev), "cuCtxCreate_v4")

    def _check(self, rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"[CUDA_DRV_ERR] {name} returned error code {rc}")

    def load_cubin(self, cubin_path: Path) -> ctypes.c_void_p:
        mod = ctypes.c_void_p()
        self._check(self.lib.cuModuleLoad(ctypes.byref(mod), str(cubin_path).encode("utf-8")), "cuModuleLoad")
        return mod

    def load_ptx_jit(self, ptx_bytes: bytes) -> ctypes.c_void_p:
        """Load verbatim Lean-proved PTX directly via cuModuleLoadDataEx."""
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(ptx_bytes + b"\x00")
        rc = self.lib.cuModuleLoadDataEx(
            ctypes.byref(mod),
            ctypes.cast(buf, ctypes.c_void_p),
            ctypes.c_uint(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
        )
        self._check(rc, "cuModuleLoadDataEx")
        return mod

    def unload_module(self, mod: ctypes.c_void_p) -> None:
        if mod:
            self._check(self.lib.cuModuleUnload(mod), "cuModuleUnload")

    def get_function(self, mod: ctypes.c_void_p, name: str) -> ctypes.c_void_p:
        fn = ctypes.c_void_p()
        self._check(self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, name.encode("utf-8")), f"cuModuleGetFunction({name})")
        return fn

    def mem_alloc(self, nbytes: int) -> ctypes.c_uint64:
        ptr = ctypes.c_uint64(0)
        self._check(self.lib.cuMemAlloc_v2(ctypes.byref(ptr), ctypes.c_size_t(nbytes)), "cuMemAlloc_v2")
        return ptr

    def mem_free(self, ptr: ctypes.c_uint64) -> None:
        self._check(self.lib.cuMemFree_v2(ptr), "cuMemFree_v2")

    def htod(self, dst: ctypes.c_uint64, src_ptr: Any, nbytes: int) -> None:
        p = ctypes.c_void_p(src_ptr) if isinstance(src_ptr, int) else src_ptr
        self._check(self.lib.cuMemcpyHtoD_v2(dst, p, ctypes.c_size_t(nbytes)), "cuMemcpyHtoD_v2")

    def dtoh(self, dst_ptr: Any, src: ctypes.c_uint64, nbytes: int) -> None:
        p = ctypes.c_void_p(dst_ptr) if isinstance(dst_ptr, int) else dst_ptr
        self._check(self.lib.cuMemcpyDtoH_v2(p, src, ctypes.c_size_t(nbytes)), "cuMemcpyDtoH_v2")

    def launch(self, fn: ctypes.c_void_p, grid_x: int, block_x: int, params: list[Any]) -> None:
        arr = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
        self._check(
            self.lib.cuLaunchKernel(
                fn,
                ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(block_x), ctypes.c_uint(1), ctypes.c_uint(1),
                ctypes.c_uint(0), ctypes.c_void_p(0),
                ctypes.cast(arr, ctypes.c_void_p), ctypes.c_void_p(0),
            ),
            "cuLaunchKernel",
        )

    def sync(self) -> None:
        self._check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def close(self) -> None:
        fn_destroy = getattr(self.lib, "cuCtxDestroy_v2", None)
        if fn_destroy is not None and self.ctx:
            fn_destroy(self.ctx)
            self.ctx = ctypes.c_void_p()


# ---------------------------------------------------------------------------
# ptxas --gpu-name sm_120 + cuobjdump --dump-sass Auditor
# ---------------------------------------------------------------------------

def detect_gpu_and_tools() -> dict[str, Any]:
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip().splitlines()[0]
    parts = [p.strip() for p in smi.split(",")]
    gpu_name, cc_str, mem_total, drv_ver = parts[0], parts[1], parts[2], parts[3]
    sm_arch = "sm_" + cc_str.replace(".", "")

    def _find(name: str) -> str:
        for cand in (
            f"/usr/local/cuda-13.2/bin/{name}",
            f"/usr/local/cuda-13.0/bin/{name}",
            f"/usr/local/cuda/bin/{name}",
            f"/usr/bin/{name}",
        ):
            if Path(cand).is_file():
                return cand
        r = subprocess.run(["which", name], capture_output=True, text=True, check=False)
        return r.stdout.strip()

    ptxas = _find("ptxas")
    cuobjdump = _find("cuobjdump")
    ncu = _find("ncu")
    require(bool(ptxas) and bool(cuobjdump), "MISSING_CUDA_TOOLS", f"ptxas={ptxas!r}, cuobjdump={cuobjdump!r}")
    ptxas_ver = subprocess.run([ptxas, "--version"], capture_output=True, text=True, check=True).stdout.strip()
    return {
        "gpu_name": gpu_name,
        "compute_cap": cc_str,
        "sm_arch": sm_arch,
        "memory_total": mem_total,
        "driver_version": drv_ver,
        "ptxas_path": ptxas,
        "ptxas_version": ptxas_ver,
        "cuobjdump_path": cuobjdump,
        "ncu_path": ncu,
    }


def compile_and_disassemble_sm120(
    ptx_path: Path, cubin_path: Path, sass_path: Path, sm_arch: str, ptxas: str, cuobjdump: str
) -> dict[str, Any]:
    """Assemble with explicit `ptxas --gpu-name sm_120 -v` (zero sm_120a rc=255 bug!)."""
    r_ptxas = subprocess.run(
        [ptxas, "--gpu-name", sm_arch, "-v", str(ptx_path), "-o", str(cubin_path)],
        capture_output=True, text=True, check=False,
    )
    ptxas_log = (r_ptxas.stdout + "\n" + r_ptxas.stderr).strip()
    if r_ptxas.returncode != 0:
        return {"ok": False, "returncode": int(r_ptxas.returncode), "ptxas_log": ptxas_log}

    entries: dict[str, dict[str, int]] = {}
    blocks = re.split(r"(?=ptxas info\s*:\s*Compiling entry function)", ptxas_log)
    for blk in blocks:
        m_fn = re.search(r"Compiling entry function '([^']+)'", blk)
        if not m_fn:
            continue
        fn = m_fn.group(1)
        m_reg = re.search(r"Used\s+(\d+)\s+registers", blk)
        m_smem = re.search(r"(\d+)\s+bytes\s+smem", blk)
        m_stk = re.search(r"(\d+)\s+bytes\s+stack\s+frame", blk)
        m_ss = re.search(r"(\d+)\s+bytes\s+spill\s+stores", blk)
        m_sl = re.search(r"(\d+)\s+bytes\s+spill\s+loads", blk)
        entries[fn] = {
            "registers": int(m_reg.group(1)) if m_reg else -1,
            "smem_bytes": int(m_smem.group(1)) if m_smem else 0,
            "stack_bytes": int(m_stk.group(1)) if m_stk else 0,
            "spill_stores_bytes": int(m_ss.group(1)) if m_ss else 0,
            "spill_loads_bytes": int(m_sl.group(1)) if m_sl else 0,
        }

    r_sass = subprocess.run([cuobjdump, "--dump-sass", str(cubin_path)], capture_output=True, text=True, check=True)
    sass_text = r_sass.stdout
    sass_path.write_text(sass_text, encoding="utf-8")
    insn_lines = [ln for ln in sass_text.splitlines() if re.search(r"/\*[0-9a-fA-F]+\*/", ln)]
    insn_joined = "\n".join(insn_lines)
    sass_stats = {
        "total_sass_insns": int(len(insn_lines)),
        "SHFL": int(len(re.findall(r"\bSHFL\b", insn_joined))),
        "BAR": int(len(re.findall(r"\bBAR\.SYNC\b", insn_joined))),
        "STS": int(len(re.findall(r"\bSTS\b", insn_joined))),
        "LDS": int(len(re.findall(r"\bLDS\b", insn_joined))),
        "LOP3_LUT": int(len(re.findall(r"\bLOP3\.LUT\b", insn_joined))),
        "LDL": int(len(re.findall(r"\bLDL\b", insn_joined))),
        "STL": int(len(re.findall(r"\bSTL\b", insn_joined))),
        "sass_sha256": hashlib.sha256(sass_text.encode("utf-8")).hexdigest(),
    }
    return {
        "ok": True,
        "returncode": 0,
        "sm_arch": sm_arch,
        "ptx_sha256": hashlib.sha256(ptx_path.read_bytes()).hexdigest(),
        "cubin_sha256": hashlib.sha256(cubin_path.read_bytes()).hexdigest(),
        "ptxas_log": ptxas_log,
        "entries": entries,
        "sass_stats": sass_stats,
    }


# ---------------------------------------------------------------------------
# Deterministic Test Vector Suite for Verbatim Lean U_64 & Tier-1 Kernels
# ---------------------------------------------------------------------------

def build_u64_test_vectors() -> list[tuple[str, list[int]]]:
    rng = np.random.default_rng(20261204)
    vecs: list[tuple[str, list[int]]] = []
    # 64 standard basis vectors e_0..e_63
    for i in range(64):
        v = [0] * 64
        v[i] = 1
        vecs.append((f"basis_e{i:02d}", v))
    # Adversarial INT8 peak (+127 all) & (-127 all)
    vecs.append(("adv_int8_pos127", [127] * 64))
    vecs.append(("adv_int8_neg127", [-127] * 64))
    # Adversarial INT16 peak (+32767 all) for two-pass involution peak 2,097,088 (64 * 32767)
    vecs.append(("adv_int16_pos32767", [32767] * 64))
    # Alternating sign pattern
    vecs.append(("adv_alt_pm127", [(127 if (i % 2 == 0) else -127) for i in range(64)]))
    # RM(1,4)-aligned adversarial codeword tiled x4
    rm14 = core.build_rm14_codewords_bits()
    cw7 = [int(127 if b == 0 else -127) for b in rm14[7].tolist()]
    vecs.append(("adv_rm14_cw7_x4", cw7 * 4))
    # bent_4 flat-spectrum vector tiled x4
    b4 = [int(127 if bit == 0 else -127) for bit in core.bent4_bits_list()]
    vecs.append(("adv_bent4_x4", b4 * 4))
    # 6 random INT8 vectors
    for k in range(6):
        vecs.append((f"rand_int8_{k}", [int(x) for x in rng.integers(-127, 128, size=64)]))
    # 4 random INT16 vectors
    for k in range(4):
        vecs.append((f"rand_int16_{k}", [int(x) for x in rng.integers(-32767, 32768, size=64)]))
    return vecs  # 80 total


# ---------------------------------------------------------------------------
# XT-07 Signal & Algebraic Benchmark (RM(1,4) PAR, Kurtosis, Packed ActGram-EF)
# ---------------------------------------------------------------------------

def run_xt07_signal_benchmark(device: torch.device) -> dict[str, Any]:
    """Head-to-head benchmark of Sylvester U_64 vs bent4-U_64 vs bent6-U_64 vs
    I_4 (x) Had.16.3 vs Dense Haar O(64) vs 32 Random Non-Bent Balanced Diagonals D_g."""
    rm14_bits = core.build_rm14_codewords_bits()  # [32, 16] in {0, 1}
    rm14_pm = (1.0 - 2.0 * rm14_bits.astype(np.float64))  # [32, 16] in {+1, -1}
    b4_bits = np.array(core.bent4_bits_list(), dtype=np.int64)
    b4_pm = 1.0 - 2.0 * b4_bits.astype(np.float64)

    # Verify exact combinatorial properties
    w_b4 = core.build_walsh_int_np(16) @ b4_pm.astype(np.int64)
    bent4_abs_walsh = sorted({abs(int(v)) for v in w_b4})
    rm14_dists = sorted({int(np.sum(cw != b4_bits)) for cw in rm14_bits})
    rm14_weights = sorted([int(np.sum(cw)) for cw in rm14_bits])
    require(bent4_abs_walsh == [4], "BENT4_FLAT_FAIL", f"abs_walsh={bent4_abs_walsh}")
    require(rm14_dists == [6, 10], "BENT4_DIST_FAIL", f"dists={rm14_dists}")
    require(rm14_weights.count(0) == 1 and rm14_weights.count(8) == 30 and rm14_weights.count(16) == 1, "RM14_WT", "Bad RM(1,4)")

    # Build all 32 RM(1,4)-aligned 64D activation vectors: [c, c, c, c] AND [c, -c, c, -c]
    rm14_tiles_64: list[np.ndarray] = []
    for cw in rm14_pm:
        rm14_tiles_64.append(np.concatenate([cw, cw, cw, cw]))
        rm14_tiles_64.append(np.concatenate([cw, -cw, cw, -cw]))
    x_rm14 = np.stack(rm14_tiles_64, axis=0)  # [64, 64]

    # Also build 512 noisy RM(1,4)-aligned activation spikes (signal + 0.15 Gaussian)
    rng = np.random.default_rng(2026120401)
    idx_choice = rng.integers(0, x_rm14.shape[0], size=512)
    x_noisy_rm14 = x_rm14[idx_choice] + 0.15 * rng.standard_normal((512, 64), dtype=np.float64)

    def _par_and_kurt(mat_64: np.ndarray, x_in: np.ndarray) -> dict[str, float]:
        y = x_in @ mat_64.T
        y2 = y * y
        pars = np.max(y2, axis=1) / np.maximum(np.mean(y2, axis=1), 1e-30)
        # Excess kurtosis per row: E[y^4] / (E[y^2])^2 - 3
        m2 = np.maximum(np.mean(y2, axis=1), 1e-30)
        m4 = np.mean(y2 * y2, axis=1)
        kurts = m4 / (m2 * m2) - 3.0
        return {
            "worst_par": core.nz(float(np.max(pars)), 6),
            "mean_par": core.nz(float(np.mean(pars)), 6),
            "median_par": core.nz(float(np.median(pars)), 6),
            "mean_excess_kurtosis": core.nz(float(np.mean(kurts)), 6),
            "worst_excess_kurtosis": core.nz(float(np.max(kurts)), 6),
        }

    u64 = core.build_walsh_np(64)
    u64_b4 = core.build_u64_bent4_np()
    u64_b6 = core.build_u64_bent6_np()
    i4_h16_b4 = np.kron(np.eye(4, dtype=np.float64), core.build_walsh_np(16) * b4_pm[None, :])
    i4_had163 = core.build_i4_had163_np()
    haar64 = core.build_haar_orth_np(64, seed=20261204)

    transforms = {
        "sylvester_u64": u64,
        "u64_bent4": u64_b4,
        "u64_bent6": u64_b6,
        "i4_h16_bent4": i4_h16_b4,
        "i4_had163": i4_had163,
        "dense_haar_o64": haar64,
    }
    rm14_exact_stats = {k: _par_and_kurt(m, x_rm14) for k, m in transforms.items()}
    rm14_noisy_stats = {k: _par_and_kurt(m, x_noisy_rm14) for k, m in transforms.items()}

    # Matched Null: 32 random non-bent balanced Boolean diagonals D_g (max |W_g| >= 8)
    h16_int = core.build_walsh_int_np(16)
    null_worst_pars: list[float] = []
    null_mean_pars: list[float] = []
    null_noisy_mean_pars: list[float] = []
    attempts = 0
    while len(null_worst_pars) < 32 and attempts < 5000:
        attempts += 1
        perm = rng.permutation(16)
        g_pm = np.ones(16, dtype=np.int64)
        g_pm[perm[:8]] = -1  # balanced
        max_w = int(np.max(np.abs(h16_int @ g_pm)))
        if max_w < 8:
            continue
        d_g = np.tile(g_pm.astype(np.float64), 4)
        u_g = u64 * d_g[None, :]
        st_ex = _par_and_kurt(u_g, x_rm14)
        st_ns = _par_and_kurt(u_g, x_noisy_rm14)
        null_worst_pars.append(st_ex["worst_par"])
        null_mean_pars.append(st_ex["mean_par"])
        null_noisy_mean_pars.append(st_ns["mean_par"])
    require(len(null_worst_pars) == 32, "NULL_DG_SHORT", f"Only found {len(null_worst_pars)} non-bent D_g")

    bent4_worst_par = rm14_exact_stats["u64_bent4"]["worst_par"]
    syl_worst_par = rm14_exact_stats["sylvester_u64"]["worst_par"]
    par_reduction_ratio = syl_worst_par / max(bent4_worst_par, 1e-12)
    bent4_beats_null_count = sum(1 for v in null_worst_pars if bent4_worst_par < v)
    # Exact one-sided sign-test p-value (binomial P(X >= k | p=0.5))
    n_null = len(null_worst_pars)
    sign_p = sum(math.comb(n_null, k) for k in range(bent4_beats_null_count, n_null + 1)) / float(2 ** n_null)

    # Controlled Packed INT4_g64 & NVFP4_g16 SQNR + ActGram-EF on RM(1,4)-spiked synthetic benchmark
    tgen = torch.Generator(device="cpu").manual_seed(2026120402)
    w_syn = torch.randn((512, 512), generator=tgen, dtype=torch.float32)
    # Inject correlated RM(1,4) structure + heavy-tailed channel outliers
    rm_pat = torch.from_numpy(x_rm14[:8].astype(np.float32)).reshape(1, 512)
    w_syn = w_syn + 0.65 * (torch.randn((512, 1), generator=tgen) @ rm_pat)
    x_cal = torch.randn((1024, 512), generator=tgen, dtype=torch.float32)
    x_eval = torch.randn((512, 512), generator=tgen, dtype=torch.float32)
    ch_scale = torch.exp(0.9 * torch.randn(512, generator=tgen, dtype=torch.float32))
    x_cal = x_cal * ch_scale[None, :]
    x_eval = x_eval * ch_scale[None, :]

    w_dev = w_syn.to(device)
    xc_dev = x_cal.to(device)
    xe_dev = x_eval.to(device)
    y_ref = xe_dev @ w_dev.T
    sig_pow = float(y_ref.to(torch.float64).pow(2).sum().item())

    def _sqnr(w_hat: torch.Tensor) -> float:
        err = xe_dev @ (w_hat - w_dev).T
        ep = float(err.to(torch.float64).pow(2).sum().item())
        return core.nz(10.0 * math.log10(max(sig_pow, 1e-30) / max(ep, 1e-30)), 4)

    packed_sqnr: dict[str, dict[str, float]] = {}
    for qn in ("int4_g64", "nvfp4_g16"):
        row: dict[str, float] = {}
        w_id, _ = core.apply_packed_quant(w_dev, qn, verify_roundtrip=True)
        row["packed_id"] = _sqnr(w_id)
        for tname, m_np in (
            ("sylvester_u64", u64),
            ("u64_bent4", u64_b4),
            ("u64_bent6", u64_b6),
            ("i4_had163", i4_had163),
            ("dense_haar_o64", haar64),
        ):
            u_t = torch.from_numpy(m_np.astype(np.float32)).to(device)
            w_r, _ = core.apply_packed_quant(core.rot64(w_dev, u_t.T), qn, verify_roundtrip=True)
            row[f"packed_{tname}"] = _sqnr(core.unrot64(w_r, u_t))
            if tname in ("sylvester_u64", "u64_bent4", "i4_had163"):
                w_ef, _ = core.actgram_ef_packed_quant(w_dev, xc_dev, u_t, qn)
                row[f"packed_{tname}_actgram_ef"] = _sqnr(w_ef)
        packed_sqnr[qn] = row

    return {
        "combinatorics": {
            "rm14_codeword_count": int(rm14_bits.shape[0]),
            "rm14_weight_enumerator": {"0": 1, "8": 30, "16": 1},
            "bent4_bitmask_hex": hex(core.bent4_bitmask_u16()),
            "bent4_abs_walsh_set": bent4_abs_walsh,
            "bent4_rm14_hamming_dists": rm14_dists,
            "bent4_min_hamming_dist": int(min(rm14_dists)),
        },
        "rm14_exact_par_kurtosis": rm14_exact_stats,
        "rm14_noisy_par_kurtosis": rm14_noisy_stats,
        "random_nonbent_dg_null": {
            "n_seeds": int(n_null),
            "worst_par_min": core.nz(min(null_worst_pars), 6),
            "worst_par_median": core.nz(statistics.median(null_worst_pars), 6),
            "worst_par_max": core.nz(max(null_worst_pars), 6),
            "mean_par_median": core.nz(statistics.median(null_mean_pars), 6),
            "noisy_mean_par_median": core.nz(statistics.median(null_noisy_mean_pars), 6),
            "bent4_beats_null_count": int(bent4_beats_null_count),
            "exact_sign_test_p": core.nz(sign_p, 12),
        },
        "par_reduction_sylvester_over_bent4": core.nz(par_reduction_ratio, 6),
        "par_reduction_sylvester_over_bent6": core.nz(
            syl_worst_par / max(rm14_exact_stats["u64_bent6"]["worst_par"], 1e-12), 6
        ),
        "controlled_packed_sqnr_db": packed_sqnr,
    }


# ---------------------------------------------------------------------------
# Live Blackwell sm_120 Execution & Benchmarking
# ---------------------------------------------------------------------------

def run_live_arm1(wht_ptx_path: Path, tier1_ptx_path: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_gpu_and_tools()
    sm_arch = hw["sm_arch"]
    require(sm_arch == "sm_120", "NOT_SM120", f"Expected sm_120 Blackwell, got {sm_arch}")

    wht_bytes = wht_ptx_path.read_bytes()
    tier1_bytes = tier1_ptx_path.read_bytes()
    wht_sha = core.sha256_bytes(wht_bytes)
    tier1_sha = core.sha256_bytes(tier1_bytes)
    require(wht_sha == EXPECTED_WHT_U64_PTX_SHA256, "WHT_PTX_SHA", f"Got {wht_sha}")
    require(tier1_sha == EXPECTED_TIER1_PTX_SHA256, "TIER1_PTX_SHA", f"Got {tier1_sha}")

    # 1. Assemble EXACT verbatim Lean PTX files with `ptxas --gpu-name sm_120 -v`
    wht_cubin = out_dir / "wht_u64_sm120.cubin"
    wht_sass = out_dir / "wht_u64_sm120.sass"
    wht_asm = compile_and_disassemble_sm120(wht_ptx_path, wht_cubin, wht_sass, sm_arch, hw["ptxas_path"], hw["cuobjdump_path"])
    require(wht_asm["ok"] and wht_asm["returncode"] == 0, "WHT_PTXAS_FAIL", str(wht_asm))

    tier1_cubin = out_dir / "tier1_sm120.cubin"
    tier1_sass = out_dir / "tier1_sm120.sass"
    tier1_asm = compile_and_disassemble_sm120(tier1_ptx_path, tier1_cubin, tier1_sass, sm_arch, hw["ptxas_path"], hw["cuobjdump_path"])
    require(tier1_asm["ok"] and tier1_asm["returncode"] == 0, "TIER1_PTXAS_FAIL", str(tier1_asm))

    # 2. Build & assemble batched sm_120 PTX preserving exact Lean body verbatim
    batched_ptx_text, splice_hashes = build_batched_sm120_ptx(wht_bytes.decode("utf-8"), target_sm=sm_arch)
    batched_ptx_path = out_dir / "holo_wht_u64_batched_sm120.ptx"
    batched_ptx_path.write_text(batched_ptx_text, encoding="utf-8")
    batched_cubin = out_dir / "holo_wht_u64_batched_sm120.cubin"
    batched_sass = out_dir / "holo_wht_u64_batched_sm120.sass"
    batched_asm = compile_and_disassemble_sm120(
        batched_ptx_path, batched_cubin, batched_sass, sm_arch, hw["ptxas_path"], hw["cuobjdump_path"]
    )
    require(batched_asm["ok"] and batched_asm["returncode"] == 0, "BATCHED_PTXAS_FAIL", str(batched_asm))

    # Assert 0 stack, 0 spill, 0 LDL, 0 STL across ALL compiled sm_120 PTX artifacts
    for label, asm in (("wht_u64_verbatim", wht_asm), ("tier1_verbatim", tier1_asm), ("batched_u64_bent", batched_asm)):
        for fn_name, ed in asm["entries"].items():
            require(ed["stack_bytes"] == 0, "PTXAS_STACK", f"{label}/{fn_name} stack={ed['stack_bytes']}")
            require(ed["spill_stores_bytes"] == 0 and ed["spill_loads_bytes"] == 0, "PTXAS_SPILL", f"{label}/{fn_name} spill={ed}")
        require(asm["sass_stats"]["LDL"] == 0 and asm["sass_stats"]["STL"] == 0, "SASS_SPILL", f"{label} sass={asm['sass_stats']}")

    # 3. LIVE sm_120 Execution via CUDA Driver API (BOTH cuModuleLoadDataEx JIT & .cubin!)
    drv = CudaDriver()
    try:
        # 3a. Exact verbatim wht_u64_sm120.ptx (JIT + cubin) across all 80 test vectors + 2-pass involution
        mod_wht_jit = drv.load_ptx_jit(wht_bytes)
        fn_wht_jit = drv.get_function(mod_wht_jit, "holo_wht_u64_tiled")
        mod_wht_cub = drv.load_cubin(wht_cubin)
        fn_wht_cub = drv.get_function(mod_wht_cub, "holo_wht_u64_tiled")

        d_in64 = drv.mem_alloc(64 * 4)
        d_out64 = drv.mem_alloc(64 * 4)
        d_out64_2 = drv.mem_alloc(64 * 4)
        h_mat_f64 = core.build_walsh_np(64)

        test_vecs = build_u64_test_vectors()
        exact_mismatches_jit = 0
        exact_mismatches_cubin = 0
        involution_mismatches = 0
        max_fp64_abs_err = 0.0
        fnv64 = 14695981039346656037
        adv_peak_int8 = 0
        adv_peak_int16_2pass = 0

        for vname, vec in test_vecs:
            ref_int = core.exact_wht64_int_vec(vec)
            ref_f64 = h_mat_f64 @ np.array(vec, dtype=np.float64) * 8.0  # unnormalized H_64 = 8 * U_64
            in_arr = (ctypes.c_int32 * 64)(*vec)
            out_jit = (ctypes.c_int32 * 64)()
            out_cub = (ctypes.c_int32 * 64)()

            drv.htod(d_in64, ctypes.byref(in_arr), 64 * 4)
            drv.launch(fn_wht_jit, 1, 64, [d_in64, d_out64])
            drv.sync()
            drv.dtoh(ctypes.byref(out_jit), d_out64, 64 * 4)

            drv.launch(fn_wht_cub, 1, 64, [d_in64, d_out64])
            drv.sync()
            drv.dtoh(ctypes.byref(out_cub), d_out64, 64 * 4)

            got_jit = [int(out_jit[i]) for i in range(64)]
            got_cub = [int(out_cub[i]) for i in range(64)]
            if got_jit != ref_int:
                exact_mismatches_jit += 1
            if got_cub != ref_int:
                exact_mismatches_cubin += 1

            fp64_err = float(np.max(np.abs(np.array(got_jit, dtype=np.float64) - ref_f64)))
            max_fp64_abs_err = max(max_fp64_abs_err, fp64_err)

            if vname == "adv_int8_pos127":
                adv_peak_int8 = max(abs(x) for x in got_jit)
            if vname in ("adv_int16_pos32767", "rand_int16_0", "adv_rm14_cw7_x4"):
                # Two-pass involution on GPU: H_64(H_64(x)) == 64 * x
                drv.launch(fn_wht_jit, 1, 64, [d_out64, d_out64_2])
                drv.sync()
                out_2 = (ctypes.c_int32 * 64)()
                drv.dtoh(ctypes.byref(out_2), d_out64_2, 64 * 4)
                got_2 = [int(out_2[i]) for i in range(64)]
                exp_2 = [64 * x for x in vec]
                if got_2 != exp_2:
                    involution_mismatches += 1
                if vname == "adv_int16_pos32767":
                    adv_peak_int16_2pass = max(abs(x) for x in got_2)

            for x in got_jit:
                fnv64 = ((fnv64 ^ (x & 0xFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF

        drv.mem_free(d_in64)
        drv.mem_free(d_out64)
        drv.mem_free(d_out64_2)
        drv.unload_module(mod_wht_jit)
        drv.unload_module(mod_wht_cub)

        require(exact_mismatches_jit == 0 and exact_mismatches_cubin == 0, "WHT_PARITY_FAIL", f"jit={exact_mismatches_jit}, cub={exact_mismatches_cubin}")
        require(involution_mismatches == 0, "WHT_INVOL_FAIL", f"involution_mismatches={involution_mismatches}")
        require(adv_peak_int8 == 8128, "INT8_PEAK", f"Expected 8128, got {adv_peak_int8}")
        require(adv_peak_int16_2pass == 2097088, "INT16_2PASS_PEAK", f"Expected 2097088 (64*32767), got {adv_peak_int16_2pass}")

        # 3b. Exact verbatim tier1_sm120.ptx via cuModuleLoadDataEx JIT
        mod_t1_jit = drv.load_ptx_jit(tier1_bytes)
        fn_qss = drv.get_function(mod_t1_jit, "holo_tier1_quant_scale_shift_s8")
        fn_par = drv.get_function(mod_t1_jit, "holo_a16_folded_parity_compat")
        d_s32 = drv.mem_alloc(4)
        h_s32 = ctypes.c_int32(0)

        tier1_qss_cases = [
            (127, 2097409, 128, -128, 127),  # W_max=64 peak test
            (0x7FFFFFFF, 1, 1, -2147483648, 2147483647),  # S32_MAX + 1 wraparound
            (-127, 256, 128, -128, 127),
            (64, 512, 0, -128, 127),
            (-5000, 100, 64, -128, 127),
            (42, 300, -100, -100, 100),
            (256, 1, 2, -1000, 1000),
            (-1, 1, 0, -128, 127),
        ]
        t1_qss_mismatches = 0
        for x, sc, b, lo, hi in tier1_qss_cases:
            exp = core.exact_tier1_quant_scale_shift_s8(x, sc, b, lo, hi)
            drv.launch(fn_qss, 1, 1, [d_s32, ctypes.c_int32(x), ctypes.c_int32(sc), ctypes.c_int32(b), ctypes.c_int32(lo), ctypes.c_int32(hi)])
            drv.sync()
            drv.dtoh(ctypes.byref(h_s32), d_s32, 4)
            if int(h_s32.value) != exp:
                t1_qss_mismatches += 1

        t1_par_mismatches = 0
        for w_val in list(range(64)) + [0xFFFF, 0xAAAA, 0x5555, 0x12345678, 0x8000000E]:
            exp = core.exact_a16_folded_parity_compat(w_val)
            drv.launch(fn_par, 1, 1, [d_s32, ctypes.c_uint32(w_val)])
            drv.sync()
            drv.dtoh(ctypes.byref(h_s32), d_s32, 4)
            if int(h_s32.value) != exp:
                t1_par_mismatches += 1

        drv.mem_free(d_s32)
        drv.unload_module(mod_t1_jit)
        require(t1_qss_mismatches == 0 and t1_par_mismatches == 0, "TIER1_PARITY_FAIL", f"qss={t1_qss_mismatches}, par={t1_par_mismatches}")

        # 3c. Batched Multi-CTA Live Blackwell sm_120 Parity + Thue-Morse ABBABAAB + 20 Hz NVML!
        mod_bat = drv.load_cubin(batched_cubin)
        fn_bat_u64 = drv.get_function(mod_bat, "holo_wht_u64_batched")
        fn_bat_b4 = drv.get_function(mod_bat, "holo_wht_u64_bent4_batched")
        fn_bat_b6 = drv.get_function(mod_bat, "holo_wht_u64_bent6_batched")

        # 65,536-tile (4,194,304-element) exact parity check for ALL 3 batched kernels
        n_par_tiles = 65536
        rng_p = np.random.default_rng(2026120403)
        x_par = rng_p.integers(-127, 128, size=(n_par_tiles, 64), dtype=np.int32)
        d_pin = drv.mem_alloc(x_par.nbytes)
        d_pout = drv.mem_alloc(x_par.nbytes)
        drv.htod(d_pin, x_par.ctypes.data, x_par.nbytes)
        h_int = core.build_walsh_int_np(64).astype(np.int64)
        b4_signs = np.tile(np.array([(-1 if bit else 1) for bit in core.bent4_bits_list()], dtype=np.int64), 4)
        b6_signs = np.array([(-1 if bit else 1) for bit in core.bent6_bits_list()], dtype=np.int64)

        batched_parity: dict[str, int] = {}
        for kname, fn_k, signs in (
            ("holo_wht_u64_batched", fn_bat_u64, None),
            ("holo_wht_u64_bent4_batched", fn_bat_b4, b4_signs),
            ("holo_wht_u64_bent6_batched", fn_bat_b6, b6_signs),
        ):
            drv.launch(fn_k, n_par_tiles, 64, [d_pin, d_pout, ctypes.c_uint32(n_par_tiles)])
            drv.sync()
            y_got = np.empty_like(x_par)
            drv.dtoh(y_got.ctypes.data, d_pout, y_got.nbytes)
            x_eff = x_par.astype(np.int64) if signs is None else (x_par.astype(np.int64) * signs[None, :])
            y_ref = (x_eff @ h_int.T).astype(np.int32)
            mm = int(np.sum(y_got != y_ref))
            batched_parity[kname] = mm
            require(mm == 0, "BATCHED_PARITY_FAIL", f"{kname} mismatches={mm}")

        drv.mem_free(d_pin)
        drv.mem_free(d_pout)

        # High-throughput benchmark: 1,048,576 tiles x 64 int32 = 67,108,864 elems = 536.87 MB R+W/launch
        n_bench_tiles = 1048576
        bytes_buf = n_bench_tiles * 64 * 4  # 268.435456 MB
        gb_per_launch = (2.0 * bytes_buf) / 1e9  # 0.536870912 GB (decimal GB/s matching ncu!)
        d_bin = drv.mem_alloc(bytes_buf)
        d_bout = drv.mem_alloc(bytes_buf)
        # Seed input buffer with repeating pattern
        seed_chunk = rng_p.integers(-127, 128, size=(16384, 64), dtype=np.int32)
        for off_idx in range(n_bench_tiles // 16384):
            drv.htod(ctypes.c_uint64(d_bin.value + off_idx * seed_chunk.nbytes), seed_chunk.ctypes.data, seed_chunk.nbytes)
        drv.sync()

        # Warmup
        for fn_k in (fn_bat_u64, fn_bat_b4, fn_bat_b6):
            for _ in range(10):
                drv.launch(fn_k, n_bench_tiles, 64, [d_bin, d_bout, ctypes.c_uint32(n_bench_tiles)])
        drv.sync()

        # ABBABAAB Thue-Morse co-timing: A = holo_wht_u64_batched, B = holo_wht_u64_bent4_batched
        slot_iters = 80
        tm_u64_ms: list[float] = []
        tm_b4_ms: list[float] = []
        for ch in core.THUE_MORSE_SCHEDULE:
            fn_cur = fn_bat_u64 if ch == "A" else fn_bat_b4
            drv.sync()
            t0 = time.perf_counter()
            for _ in range(slot_iters):
                drv.launch(fn_cur, n_bench_tiles, 64, [d_bin, d_bout, ctypes.c_uint32(n_bench_tiles)])
            drv.sync()
            per_launch_ms = ((time.perf_counter() - t0) * 1000.0) / float(slot_iters)
            if ch == "A":
                tm_u64_ms.append(per_launch_ms)
            else:
                tm_b4_ms.append(per_launch_ms)

        med_u64_ms = statistics.median(tm_u64_ms)
        med_b4_ms = statistics.median(tm_b4_ms)
        u64_gb_s = gb_per_launch / (med_u64_ms / 1000.0)
        b4_gb_s = gb_per_launch / (med_b4_ms / 1000.0)
        b4_latency_ratio = med_b4_ms / max(med_u64_ms, 1e-12)

        # Sustained 20 Hz NVML energy runs (>= 2.2s each) for all 3 batched sm_120 PTX kernels
        # Count 1 tile (64-dim vector) = 1 tile-token; 1 launch = 1,048,576 64-dim tile-tokens
        # Also record 4096-dim LLM token equivalent (= 64 tiles = 16,384 LLM tokens/launch)!
        nvml_runs: dict[str, Any] = {}
        for kname, fn_k in (
            ("holo_wht_u64_batched", fn_bat_u64),
            ("holo_wht_u64_bent4_batched", fn_bat_b4),
            ("holo_wht_u64_bent6_batched", fn_bat_b6),
        ):
            mon = core.SteadyNvmlMonitor(device_index=0, poll_hz=20.0)
            drv.sync()
            mon.start()
            t_start = time.monotonic()
            launches = 0
            while (time.monotonic() - t_start) < 2.25 or launches < 200:
                for _ in range(25):
                    drv.launch(fn_k, n_bench_tiles, 64, [d_bin, d_bout, ctypes.c_uint32(n_bench_tiles)])
                drv.sync()
                launches += 25
            # Total 4096-dim tokens processed = launches * (n_bench_tiles // 64)
            llm_tokens_4096 = launches * (n_bench_tiles // 64)
            rec = mon.stop(
                steps=launches,
                total_tokens=llm_tokens_4096,
                total_gb=launches * gb_per_launch,
            )
            rec["token_def"] = "4096-dim_token_eq_64_tiles_of_U64"
            rec["tiles_per_launch"] = int(n_bench_tiles)
            rec["tiles_per_s"] = core.nz((launches * n_bench_tiles) / max(rec["wall_s"], 1e-9), 2)
            rec["tile_tok_per_j"] = core.nz((launches * n_bench_tiles) / max(rec["energy_j_run"], 1e-12), 2)
            rec["pct_rtxpro6000_1792gbs"] = core.nz(100.0 * rec["gb_per_s"] / 1792.0, 2)
            nvml_runs[kname] = rec
            print(
                f"[Arm 1] {kname}: {rec['gb_per_s']:.1f} GB/s ({rec['pct_rtxpro6000_1792gbs']:.1f}% of 1792) | "
                f"{rec['nvml_avg_power_w']:.1f} W | {rec['energy_tok_per_j']:.1f} tok(4096d)/J | "
                f"complete={rec['telemetry_complete']} thr_mask={hex(rec['throttle_mask_or'])}",
                flush=True,
            )

        drv.mem_free(d_bin)
        drv.mem_free(d_bout)
        drv.unload_module(mod_bat)
    finally:
        drv.close()

    # 4. XT-07 Signal & Algebraic Benchmark on Blackwell GPU
    xt07 = run_xt07_signal_benchmark(torch.device("cuda:0"))

    summary = {
        "schema": "brev_polymerized_sm120.arm1_holoemit_xt07.v1",
        "hardware": hw,
        "verbatim_lean_ptx": {
            "wht_u64_sm120_sha256": wht_sha,
            "tier1_sm120_sha256": tier1_sha,
            "wht_u64_asm": wht_asm,
            "tier1_asm": tier1_asm,
            "wht_u64_live_test_vectors": int(len(test_vecs)),
            "wht_u64_jit_exact_mismatches": int(exact_mismatches_jit),
            "wht_u64_cubin_exact_mismatches": int(exact_mismatches_cubin),
            "wht_u64_involution_mismatches": int(involution_mismatches),
            "wht_u64_max_fp64_abs_err": core.nz(max_fp64_abs_err, 15),
            "wht_u64_adv_int8_peak": int(adv_peak_int8),
            "wht_u64_adv_int16_2pass_peak": int(adv_peak_int16_2pass),
            "wht_u64_all80_fnv64": f"{fnv64:016x}",
            "tier1_qss_cases": int(len(tier1_qss_cases)),
            "tier1_qss_mismatches": int(t1_qss_mismatches),
            "tier1_parity_cases": int(len(list(range(64)) + [0xFFFF, 0xAAAA, 0x5555, 0x12345678, 0x8000000E])),
            "tier1_parity_mismatches": int(t1_par_mismatches),
            "executed_via": ["cuModuleLoadDataEx_JIT", "ptxas_sm120_cubin_cuModuleLoad"],
        },
        "batched_sm120_ptx": {
            "splice_hashes": splice_hashes,
            "asm": batched_asm,
            "parity_65536_tiles_mismatches": batched_parity,
            "thue_morse_schedule": core.THUE_MORSE_SCHEDULE,
            "thue_morse_slot_iters": int(slot_iters),
            "bench_tiles_per_launch": int(n_bench_tiles),
            "gb_per_launch": core.nz(gb_per_launch, 6),
            "u64_slot_ms": [core.nz(x, 6) for x in tm_u64_ms],
            "bent4_slot_ms": [core.nz(x, 6) for x in tm_b4_ms],
            "u64_median_ms": core.nz(med_u64_ms, 6),
            "bent4_median_ms": core.nz(med_b4_ms, 6),
            "u64_gb_per_s": core.nz(u64_gb_s, 3),
            "bent4_gb_per_s": core.nz(b4_gb_s, 3),
            "bent4_vs_u64_latency_ratio": core.nz(b4_latency_ratio, 6),
            "nvml_runs": nvml_runs,
        },
        "xt07_signal_benchmark": xt07,
    }
    out_json = out_dir / "arm1_holoemit_u64_xt07.json"
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def run_ncu_single_kernel(cubin_path: Path, kernel_name: str, n_tiles: int) -> None:
    drv = CudaDriver()
    try:
        mod = drv.load_cubin(cubin_path)
        fn = drv.get_function(mod, kernel_name)
        nbytes = n_tiles * 64 * 4
        d_in = drv.mem_alloc(nbytes)
        d_out = drv.mem_alloc(nbytes)
        drv.launch(fn, n_tiles, 64, [d_in, d_out, ctypes.c_uint32(n_tiles)])
        drv.sync()
        drv.mem_free(d_in)
        drv.mem_free(d_out)
        drv.unload_module(mod)
    finally:
        drv.close()


def run_cpu_selftest(wht_ptx_path: Path, tier1_ptx_path: Path) -> dict[str, Any]:
    wht_bytes = wht_ptx_path.read_bytes()
    tier1_bytes = tier1_ptx_path.read_bytes()
    require(core.sha256_bytes(wht_bytes) == EXPECTED_WHT_U64_PTX_SHA256, "SELFTEST_WHT_SHA", "Bad wht PTX SHA")
    require(core.sha256_bytes(tier1_bytes) == EXPECTED_TIER1_PTX_SHA256, "SELFTEST_T1_SHA", "Bad tier1 PTX SHA")

    batched_ptx, hashes = build_batched_sm120_ptx(wht_bytes.decode("utf-8"), target_sm="sm_120")
    require("holo_wht_u64_batched" in batched_ptx and "holo_wht_u64_bent4_batched" in batched_ptx, "SELFTEST_BAT", "Missing entries")

    # Verify exact-int U_64 involution on CPU across all 80 vectors
    vecs = build_u64_test_vectors()
    require(len(vecs) == 80, "SELFTEST_NVEC", f"len={len(vecs)}")
    for vname, vec in vecs:
        y = core.exact_wht64_int_vec(vec)
        if vname == "adv_int8_pos127":
            require(max(abs(v) for v in y) == 8128, "SELFTEST_PEAK8", str(y[:4]))
        if vname == "adv_int16_pos32767":
            y2 = core.exact_wht64_int_vec(y)
            require(y2 == [64 * v for v in vec] and max(abs(v) for v in y2) == 2097088, "SELFTEST_PEAK16", str(y2[:4]))

    xt07 = run_xt07_signal_benchmark(torch.device("cpu"))
    require(xt07["par_reduction_sylvester_over_bent4"] >= 1.5, "SELFTEST_PAR", str(xt07["par_reduction_sylvester_over_bent4"]))
    require(xt07["random_nonbent_dg_null"]["exact_sign_test_p"] < 0.01, "SELFTEST_PVAL", str(xt07["random_nonbent_dg_null"]))
    return {
        "arm1_cpu_selftest_pass": True,
        "splice_hashes": hashes,
        "par_reduction_sylvester_over_bent4": xt07["par_reduction_sylvester_over_bent4"],
        "par_reduction_sylvester_over_bent6": xt07["par_reduction_sylvester_over_bent6"],
        "bent4_beats_null_count": xt07["random_nonbent_dg_null"]["bent4_beats_null_count"],
        "exact_sign_test_p": xt07["random_nonbent_dg_null"]["exact_sign_test_p"],
        "controlled_int4_sqnr": xt07["controlled_packed_sqnr_db"]["int4_g64"],
        "controlled_nvfp4_sqnr": xt07["controlled_packed_sqnr_db"]["nvfp4_g16"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wht-ptx", type=Path, required=True)
    ap.add_argument("--tier1-ptx", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--ncu-kernel", type=str, default="")
    ap.add_argument("--ncu-tiles", type=int, default=1048576)
    ap.add_argument("--cubin-path", type=Path, default=None)
    args = ap.parse_args()

    if args.cpu_selftest:
        res = run_cpu_selftest(args.wht_ptx, args.tier1_ptx)
        print(json.dumps(res, indent=2))
        return 0

    if args.ncu_kernel:
        # Post-run R2 hardening (P2-11): allow explicit --cubin-path so --ncu-kernel
        # does not need to share --out-dir with the primary run.
        cubin = args.cubin_path if args.cubin_path is not None else (args.out_dir / "holo_wht_u64_batched_sm120.cubin")
        run_ncu_single_kernel(cubin, args.ncu_kernel, args.ncu_tiles)
        return 0

    run_live_arm1(args.wht_ptx, args.tier1_ptx, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
