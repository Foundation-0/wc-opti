#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Arm A2: Real Blackwell Silicon Kernel Suite (D* (x) U_64, D* (x) Had.16.3,
Fused NVFP4_g16, and Fused 32-Coset BW_16^int Lattice CVP) with:
  - Native Blackwell ptxas -v & cuobjdump --dump-sass audit (regs, 0 spill, LDL/STL)
  - Exact FP32-ieee numerical parity (<= 1e-5), 0.0 BF16 ortho defect, 100% BW_16 membership
  - Exact ABBABAAB Thue-Morse co-timing + sustained 20 Hz NVML (W, J/tok, tok/J)
  - Dedicated `--ncu-target` single-launch mode for privileged root `ncu` roofline capture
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
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as tl_libdevice
except ImportError:
    from triton.language.extra.cuda import libdevice as tl_libdevice

THUE_MORSE_SCHEDULE = "ABBABAAB"
KERNEL_SHAPES: tuple[tuple[int, int], ...] = (
    (2048, 5120),
    (2048, 14336),
    (8192, 5120),
    (8192, 14336),
)

HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

ENERGY_VARIANCE_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[{code}] {msg}")


def _nz(val: float, ndigits: int = 6) -> float:
    r = round(float(val), ndigits)
    return 0.0 if r == 0.0 else r


def _geomean(vals: list[float]) -> float:
    require(len(vals) > 0 and all(v > 0.0 for v in vals), "BAD_GEOMEAN", f"vals={vals}")
    return math.exp(sum(math.log(v) for v in vals) / float(len(vals)))


# ---------------------------------------------------------------------------
# Rotation & Reed-Muller Builders
# ---------------------------------------------------------------------------

def build_walsh_np(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def build_had163_np() -> np.ndarray:
    h = np.ones((16, 16), dtype=np.float64)
    for r, mask in enumerate(HAD163_ROW_NEG_MASKS):
        for c in range(16):
            if (mask >> c) & 1:
                h[r, c] = -1.0
    return h / 4.0


def build_haar_orth_np(n: int, seed: int = 20260401) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n), dtype=np.float64)
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    return q * d[None, :]


def build_rm14_np() -> np.ndarray:
    gens = (
        [1] * 16,
        [(j >> 0) & 1 for j in range(16)],
        [(j >> 1) & 1 for j in range(16)],
        [(j >> 2) & 1 for j in range(16)],
        [(j >> 3) & 1 for j in range(16)],
    )
    rows = []
    for mask in range(32):
        cw = [0] * 16
        for bit in range(5):
            if (mask >> bit) & 1:
                for j in range(16):
                    cw[j] ^= gens[bit][j]
        rows.append(cw)
    return np.array(rows, dtype=np.float32)


def bf16_ortho_errors() -> dict[str, float]:
    h16 = build_had163_np()
    h4 = build_walsh_np(4)
    u64 = np.kron(h4, h16)
    out: dict[str, float] = {}
    for name, mat in (("had163", h16), ("u64", u64)):
        t = torch.from_numpy(mat).to(torch.bfloat16)
        prod = (t.to(torch.float32) @ t.to(torch.float32).T) - torch.eye(mat.shape[0], dtype=torch.float32)
        out[name] = _nz(float(prod.abs().max().item()), 8)
    return out


# ---------------------------------------------------------------------------
# Reference PyTorch Quantizers (NVFP4_g16 and BW_16^int)
# ---------------------------------------------------------------------------

def quantize_nvfp4_g16_ref(x: torch.Tensor) -> torch.Tensor:
    m, k = int(x.shape[0]), int(x.shape[1])
    xf = x.to(torch.float32)
    row_amax = xf.abs().amax(dim=-1, keepdim=True)
    g_scale = torch.clamp(row_amax / (6.0 * 448.0), min=1e-12)
    xb = xf.reshape(m, k // 16, 16)
    b_amax = xb.abs().amax(dim=-1, keepdim=True)
    s_raw = torch.clamp(b_amax / (6.0 * g_scale.unsqueeze(-1)), min=0.0, max=448.0)
    s_fp8 = s_raw.to(torch.float8_e4m3fn).to(torch.float32)
    eff_s = torch.clamp(s_fp8 * g_scale.unsqueeze(-1), min=1e-12)
    y = xb / eff_s
    ay = y.abs()
    q_mag = torch.zeros_like(ay)
    q_mag = torch.where(ay >= 0.25, 0.5, q_mag)
    q_mag = torch.where(ay >= 0.75, 1.0, q_mag)
    q_mag = torch.where(ay >= 1.25, 1.5, q_mag)
    q_mag = torch.where(ay >= 1.75, 2.0, q_mag)
    q_mag = torch.where(ay >= 2.50, 3.0, q_mag)
    q_mag = torch.where(ay >= 3.50, 4.0, q_mag)
    q_mag = torch.where(ay >= 5.00, 6.0, q_mag)
    yq = torch.where(y < 0.0, -q_mag, q_mag)
    return (yq * eff_s).reshape(m, k)


def cvp_d16_torch(u: torch.Tensor) -> torch.Tensor:
    f = torch.round(u)
    parity = (f.sum(dim=-1).to(torch.int64) & 1) != 0
    err = torch.abs(u - f)
    idx = torch.argmax(err, dim=-1, keepdim=True)
    delta = torch.where(torch.gather(u, -1, idx) >= torch.gather(f, -1, idx), 1.0, -1.0)
    delta = torch.where(parity.unsqueeze(-1), delta, torch.zeros_like(delta))
    return f.scatter_add(-1, idx, delta)


def quantize_bw16_g16_ref(x: torch.Tensor, rm14_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 32-coset BW_16^int = 2*D_16 + RM(1,4) lattice quantizer (returns dequantized + raw lattice ints)."""
    m, k = int(x.shape[0]), int(x.shape[1])
    r_lat = 7.0 * (2.0 ** (12.0 / 16.0))
    xf = x.to(torch.float32)
    row_amax = xf.abs().amax(dim=-1, keepdim=True)
    g_scale = torch.clamp(row_amax / (r_lat * 448.0), min=1e-12)
    xb = xf.reshape(m, k // 16, 16)
    b_amax = xb.abs().amax(dim=-1, keepdim=True)
    s_raw = torch.clamp(b_amax / (r_lat * g_scale.unsqueeze(-1)), min=0.0, max=448.0)
    s_fp8 = s_raw.to(torch.float8_e4m3fn).to(torch.float32)
    eff_s = torch.clamp(s_fp8 * g_scale.unsqueeze(-1), min=1e-12)
    y = torch.clamp(xb / eff_s, -r_lat, r_lat).reshape(-1, 16)

    # Chunk over N to avoid giant (N, 32, 16) OOM on large matrices
    n_vec = y.shape[0]
    z_out = torch.empty_like(y)
    chunk = 65536
    for s0 in range(0, n_vec, chunk):
        yc = y[s0 : s0 + chunk]
        u = (yc[:, None, :] - rm14_t[None, :, :]) * 0.5
        z = cvp_d16_torch(u)
        cand = 2.0 * z + rm14_t[None, :, :]
        dist = ((yc[:, None, :] - cand) ** 2).sum(dim=-1)
        best = torch.argmin(dist, dim=-1)
        z_out[s0 : s0 + chunk] = cand[torch.arange(yc.shape[0], device=x.device), best, :]
    deq = (z_out.reshape(m, k // 16, 16) * eff_s).reshape(m, k)
    return deq, z_out


def verify_bw16_membership(z_int: torch.Tensor, rm14_t: torch.Tensor) -> float:
    """Verify 100% of decoded 16D vectors lie in BW_16^int = 2*D_16 + RM(1,4)."""
    # Exact check: z is integer, and exists c in RM(1,4) with (z - c) even and sum((z - c)/2) even
    zi = torch.round(z_int).to(torch.int32)
    int_ok = ((z_int - zi.to(torch.float32)).abs().max(dim=-1).values < 1e-5)
    # Match parity bit-vector mod 2 against RM(1,4)
    z_mod2 = (zi & 1).to(torch.int32)  # (N, 16)
    rm_i = rm14_t.to(torch.int32)      # (32, 16)
    # Find matching codeword
    eq = (z_mod2[:, None, :] == rm_i[None, :, :]).all(dim=-1)  # (N, 32)
    has_cw = eq.any(dim=-1)
    cw_idx = eq.to(torch.int32).argmax(dim=-1)
    c_match = rm_i[cw_idx]
    half = (zi - c_match) >> 1
    d16_even = (half.sum(dim=-1) & 1) == 0
    valid = int_ok & has_cw & d16_even
    return float(valid.to(torch.float32).mean().item())


# ---------------------------------------------------------------------------
# Triton Kernels (Blackwell sm_120 Native!)
# ---------------------------------------------------------------------------

@triton.jit
def _triton_fused_scale_rot64_f32_kernel(
    x_ptr,
    d_ptr,
    h16_t_ptr,
    out_ptr,
    M,
    K,
    BLOCK_M: tl.constexpr,
    DO_H4: tl.constexpr,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_c = tl.arange(0, 16)
    k_base = pid_k * 64

    d0 = tl.load(d_ptr + k_base + 0 + offs_c).to(tl.float32)
    d1 = tl.load(d_ptr + k_base + 16 + offs_c).to(tl.float32)
    d2 = tl.load(d_ptr + k_base + 32 + offs_c).to(tl.float32)
    d3 = tl.load(d_ptr + k_base + 48 + offs_c).to(tl.float32)

    base = offs_m[:, None] * K + k_base + offs_c[None, :]
    x0 = tl.load(x_ptr + base + 0, mask=mask_m[:, None], other=0.0).to(tl.float32) * d0[None, :]
    x1 = tl.load(x_ptr + base + 16, mask=mask_m[:, None], other=0.0).to(tl.float32) * d1[None, :]
    x2 = tl.load(x_ptr + base + 32, mask=mask_m[:, None], other=0.0).to(tl.float32) * d2[None, :]
    x3 = tl.load(x_ptr + base + 48, mask=mask_m[:, None], other=0.0).to(tl.float32) * d3[None, :]

    h16_t = tl.load(h16_t_ptr + offs_c[:, None] * 16 + offs_c[None, :]).to(tl.float32)
    t0 = tl.dot(x0, h16_t, input_precision="ieee", out_dtype=tl.float32)
    t1 = tl.dot(x1, h16_t, input_precision="ieee", out_dtype=tl.float32)
    t2 = tl.dot(x2, h16_t, input_precision="ieee", out_dtype=tl.float32)
    t3 = tl.dot(x3, h16_t, input_precision="ieee", out_dtype=tl.float32)

    if DO_H4:
        s01 = t0 + t1
        d01 = t0 - t1
        s23 = t2 + t3
        d23 = t2 - t3
        y0 = (s01 + s23) * 0.5
        y1 = (d01 + d23) * 0.5
        y2 = (s01 - s23) * 0.5
        y3 = (d01 - d23) * 0.5
    else:
        y0, y1, y2, y3 = t0, t1, t2, t3

    tl.store(out_ptr + base + 0, y0, mask=mask_m[:, None])
    tl.store(out_ptr + base + 16, y1, mask=mask_m[:, None])
    tl.store(out_ptr + base + 32, y2, mask=mask_m[:, None])
    tl.store(out_ptr + base + 48, y3, mask=mask_m[:, None])


@triton.jit
def _triton_fused_scale_rot64_bf16_kernel(
    x_ptr,
    d_ptr,
    h16_t_ptr,
    out_ptr,
    M,
    K,
    BLOCK_M: tl.constexpr,
    DO_H4: tl.constexpr,
):
    pid_k = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_c = tl.arange(0, 16)
    k_base = pid_k * 64

    d0 = tl.load(d_ptr + k_base + 0 + offs_c).to(tl.float32)
    d1 = tl.load(d_ptr + k_base + 16 + offs_c).to(tl.float32)
    d2 = tl.load(d_ptr + k_base + 32 + offs_c).to(tl.float32)
    d3 = tl.load(d_ptr + k_base + 48 + offs_c).to(tl.float32)

    base = offs_m[:, None] * K + k_base + offs_c[None, :]
    x0 = (tl.load(x_ptr + base + 0, mask=mask_m[:, None], other=0.0).to(tl.float32) * d0[None, :]).to(tl.bfloat16)
    x1 = (tl.load(x_ptr + base + 16, mask=mask_m[:, None], other=0.0).to(tl.float32) * d1[None, :]).to(tl.bfloat16)
    x2 = (tl.load(x_ptr + base + 32, mask=mask_m[:, None], other=0.0).to(tl.float32) * d2[None, :]).to(tl.bfloat16)
    x3 = (tl.load(x_ptr + base + 48, mask=mask_m[:, None], other=0.0).to(tl.float32) * d3[None, :]).to(tl.bfloat16)

    h16_t = tl.load(h16_t_ptr + offs_c[:, None] * 16 + offs_c[None, :]).to(tl.bfloat16)
    t0 = tl.dot(x0, h16_t, out_dtype=tl.float32)
    t1 = tl.dot(x1, h16_t, out_dtype=tl.float32)
    t2 = tl.dot(x2, h16_t, out_dtype=tl.float32)
    t3 = tl.dot(x3, h16_t, out_dtype=tl.float32)

    if DO_H4:
        s01 = t0 + t1
        d01 = t0 - t1
        s23 = t2 + t3
        d23 = t2 - t3
        y0 = (s01 + s23) * 0.5
        y1 = (d01 + d23) * 0.5
        y2 = (s01 - s23) * 0.5
        y3 = (d01 - d23) * 0.5
    else:
        y0, y1, y2, y3 = t0, t1, t2, t3

    tl.store(out_ptr + base + 0, y0.to(tl.bfloat16), mask=mask_m[:, None])
    tl.store(out_ptr + base + 16, y1.to(tl.bfloat16), mask=mask_m[:, None])
    tl.store(out_ptr + base + 32, y2.to(tl.bfloat16), mask=mask_m[:, None])
    tl.store(out_ptr + base + 48, y3.to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _triton_block16_unfused_bf16_kernel(
    x_ptr,
    h16_t_ptr,
    out_ptr,
    M16,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M16
    offs_c = tl.arange(0, 16)
    h16_t = tl.load(h16_t_ptr + offs_c[:, None] * 16 + offs_c[None, :]).to(tl.bfloat16)
    base = offs_m[:, None] * 16 + offs_c[None, :]
    x = tl.load(x_ptr + base, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    y = tl.dot(x, h16_t, out_dtype=tl.float32)
    tl.store(out_ptr + base, y.to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _triton_nvfp4_g16_quant_dequant_kernel(
    x_ptr,
    g_scale_ptr,
    out_ptr,
    M,
    K,
    BLOCK_G: tl.constexpr,
):
    """Fused single-pass NVFP4_g16 (FP8 E4M3 micro-block scale + FP4 E2M1 quant/dequant).

    Each program handles one row slice of `BLOCK_G` groups of 16 elements (16 * BLOCK_G cols).
    """
    pid_g = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    n_groups = K // 16
    offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
    mask_g = offs_g < n_groups
    offs_c = tl.arange(0, 16)

    g_s = tl.load(g_scale_ptr + pid_m).to(tl.float32)
    ptrs = x_ptr + pid_m * K + offs_g[:, None] * 16 + offs_c[None, :]
    xb = tl.load(ptrs, mask=mask_g[:, None], other=0.0).to(tl.float32)

    b_amax = tl.max(tl.abs(xb), axis=1)[:, None]
    s_raw = tl.minimum(tl.maximum(tl.div_rn(b_amax, 6.0 * g_s), 0.0), 448.0)
    s_fp8 = s_raw.to(tl.float8e4nv).to(tl.float32)
    eff_s = tl.maximum(s_fp8 * g_s, 1e-12)

    y = tl.div_rn(xb, eff_s)
    ay = tl.abs(y)
    q = tl.where(ay >= 0.25, 0.5, 0.0)
    q = tl.where(ay >= 0.75, 1.0, q)
    q = tl.where(ay >= 1.25, 1.5, q)
    q = tl.where(ay >= 1.75, 2.0, q)
    q = tl.where(ay >= 2.50, 3.0, q)
    q = tl.where(ay >= 3.50, 4.0, q)
    q = tl.where(ay >= 5.00, 6.0, q)
    yq = tl.where(y < 0.0, -q, q)

    out_ptrs = out_ptr + pid_m * K + offs_g[:, None] * 16 + offs_c[None, :]
    tl.store(out_ptrs, yq * eff_s, mask=mask_g[:, None])


@triton.jit
def _triton_bw16_int_cvp_kernel(
    x_ptr,
    g_scale_ptr,
    rm14_ptr,
    out_ptr,
    z_out_ptr,
    M,
    K,
    BLOCK_G: tl.constexpr,
    SAVE_Z: tl.constexpr,
):
    """Fused in-register 32-coset BW_16^int = 2*D_16 + RM(1,4) lattice CVP quantizer.

    Zero (N, 32, 16) global memory allocation: evaluates all 32 cosets strictly in registers!
    """
    pid_g = tl.program_id(0).to(tl.int64)
    pid_m = tl.program_id(1).to(tl.int64)
    n_groups = K // 16
    offs_g = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
    mask_g = offs_g < n_groups
    offs_c = tl.arange(0, 16)

    r_lat: tl.constexpr = 11.772549813552003  # exact 7.0 * 2^(12/16)
    g_s = tl.load(g_scale_ptr + pid_m).to(tl.float32)
    ptrs = x_ptr + pid_m * K + offs_g[:, None] * 16 + offs_c[None, :]
    xb = tl.load(ptrs, mask=mask_g[:, None], other=0.0).to(tl.float32)

    b_amax = tl.max(tl.abs(xb), axis=1)[:, None]
    s_raw = tl.minimum(tl.maximum(b_amax / (r_lat * g_s), 0.0), 448.0)
    s_fp8 = s_raw.to(tl.float8e4nv).to(tl.float32)
    eff_s = tl.maximum(s_fp8 * g_s, 1e-12)
    y = tl.minimum(tl.maximum(xb / eff_s, -r_lat), r_lat)

    best_dist = tl.full((BLOCK_G,), 1e30, dtype=tl.float32)
    best_cand = tl.zeros((BLOCK_G, 16), dtype=tl.float32)

    for c_idx in range(32):
        cw = tl.load(rm14_ptr + c_idx * 16 + offs_c).to(tl.float32)  # (16,)
        u = (y - cw[None, :]) * 0.5
        # Round-to-nearest-even via libdevice rint (matches torch.round exact IEEE RNE)
        f = tl_libdevice.rint(u)
        f_sum = tl.sum(f, axis=1).to(tl.int32)
        is_odd = (f_sum & 1) != 0

        err = tl.abs(u - f)
        idx_max = tl.argmax(err, axis=1)  # (BLOCK_G,)
        is_max = offs_c[None, :] == idx_max[:, None]
        step = tl.where(u >= f, 1.0, -1.0)
        z = tl.where(is_odd[:, None] & is_max, f + step, f)

        cand = 2.0 * z + cw[None, :]
        diff = y - cand
        dist = tl.sum(diff * diff, axis=1)
        better = dist < best_dist
        best_dist = tl.where(better, dist, best_dist)
        best_cand = tl.where(better[:, None], cand, best_cand)

    out_ptrs = out_ptr + pid_m * K + offs_g[:, None] * 16 + offs_c[None, :]
    tl.store(out_ptrs, best_cand * eff_s, mask=mask_g[:, None])
    if SAVE_Z:
        z_ptrs = z_out_ptr + pid_m * K + offs_g[:, None] * 16 + offs_c[None, :]
        tl.store(z_ptrs, best_cand, mask=mask_g[:, None])


# ---------------------------------------------------------------------------
# Steady 20 Hz NVML Monitor & ABBABAAB Thue-Morse Harness
# ---------------------------------------------------------------------------

class SteadyNvmlMonitor:
    def __init__(self, device_index: int = 0, poll_hz: float = 20.0) -> None:
        self.device_index = device_index
        self.interval_s = 1.0 / poll_hz
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float]] = []
        self._t0 = 0.0
        self._t1 = 0.0
        self._pynvml: Any = None
        self._handle: Any = None
        self._fn_thr: Any = None
        self._initialized = False
        self.gpu_name = "unknown"
        self.poll_ok = 0
        self.poll_fail = 0
        self.thr_ok = 0
        self.thr_fail = 0
        self.throttle_mask_or = 0
        self.peak_temp_c = 0.0
        self.max_mem_used_gib = 0.0

    def start(self) -> None:
        import pynvml

        self._pynvml = pynvml
        pynvml.nvmlInit()
        self._initialized = True
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
        raw_name = pynvml.nvmlDeviceGetName(self._handle)
        self.gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        fn_thr = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
        if fn_thr is None:
            fn_thr = getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
        require(fn_thr is not None, "NVML_NO_THROTTLE_FN", "Missing NVML throttle reason getter")
        self._fn_thr = fn_thr
        self._samples = []
        self._stop_evt.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._poll_loop, name="bw-nvml-20hz", daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_evt.is_set():
            ts = time.monotonic()
            try:
                p_mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
                temp = float(self._pynvml.nvmlDeviceGetTemperature(self._handle, self._pynvml.NVML_TEMPERATURE_GPU))
                mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                mem_gib = float(mem.used) / (1024.0 ** 3)
                with self._lock:
                    self._samples.append((ts, float(p_mw) / 1000.0))
                    self.poll_ok += 1
                    self.peak_temp_c = max(self.peak_temp_c, temp)
                    self.max_mem_used_gib = max(self.max_mem_used_gib, mem_gib)
            except Exception:
                with self._lock:
                    self.poll_fail += 1
            try:
                mask = int(self._fn_thr(self._handle))
                with self._lock:
                    self.throttle_mask_or |= mask
                    self.thr_ok += 1
            except Exception:
                with self._lock:
                    self.thr_fail += 1
            self._stop_evt.wait(self.interval_s)

    def stop(self, *, steps: int, total_tokens: int, total_gb: float) -> dict[str, Any]:
        self._stop_evt.set()
        thr = self._thread
        if thr is not None:
            thr.join(timeout=3.0)
        with self._lock:
            self._t1 = time.monotonic()
            samples = list(self._samples)
            if self._initialized and self._pynvml is not None and (thr is None or not thr.is_alive()):
                self._pynvml.nvmlShutdown()
                self._initialized = False
            self._thread = None
            poll_ok, poll_fail = self.poll_ok, self.poll_fail
            thr_ok, thr_fail = self.thr_ok, self.thr_fail
            peak_temp_c = self.peak_temp_c
            max_mem_gib = self.max_mem_used_gib
            throttle_mask_or = self.throttle_mask_or

        wall_s = max(self._t1 - self._t0, 1e-9)
        if len(samples) >= 2:
            e_j = samples[0][1] * max(samples[0][0] - self._t0, 0.0)
            for i in range(1, len(samples)):
                dt = max(samples[i][0] - samples[i - 1][0], 0.0)
                e_j += 0.5 * (samples[i - 1][1] + samples[i][1]) * dt
            e_j += samples[-1][1] * max(self._t1 - samples[-1][0], 0.0)
        elif len(samples) == 1:
            e_j = samples[0][1] * wall_s
        else:
            e_j = 0.0

        mean_w = e_j / wall_s if samples else 0.0
        telemetry_complete = bool(
            poll_ok >= 35 and poll_fail == 0 and thr_ok >= 35 and thr_fail == 0 and wall_s >= 1.9
        )
        return {
            "gpu_name": self.gpu_name,
            "wall_s": _nz(wall_s, 4),
            "steps": int(steps),
            "total_tokens": int(total_tokens),
            "sample_count": len(samples),
            "poll_ok": int(poll_ok),
            "poll_fail": int(poll_fail),
            "thr_ok": int(thr_ok),
            "thr_fail": int(thr_fail),
            "throttle_mask_or": int(throttle_mask_or),
            "telemetry_complete": telemetry_complete,
            "nvml_avg_power_w": _nz(mean_w, 2),
            "energy_joules": _nz(e_j, 3),
            "energy_j_per_tok": float(f"{(e_j / max(total_tokens, 1)):.6e}"),
            "energy_tok_per_j": _nz(float(total_tokens) / max(e_j, 1e-12), 3),
            "gb_per_j": _nz(float(total_gb) / max(e_j, 1e-12), 3),
            "peak_temp_c": _nz(peak_temp_c, 1),
            "max_mem_used_gib": _nz(max_mem_gib, 3),
            "disclaimer": ENERGY_VARIANCE_DISCLAIMER,
        }


def _bench_steady_nvml(
    fn: Callable[[], Any],
    *,
    med_ms_hint: float,
    bytes_per_call: int,
    tokens_per_call: int,
    steady_target_s: float = 2.15,
) -> dict[str, Any]:
    batch_k = max(1, min(128, int(round(10.0 / max(med_ms_hint, 0.02)))))
    gb_per_call = float(bytes_per_call) / 1e9
    nvml = SteadyNvmlMonitor(device_index=0, poll_hz=20.0)
    torch.cuda.synchronize()
    nvml.start()
    t0 = time.monotonic()
    n_calls = 0
    while (time.monotonic() - t0) < steady_target_s or n_calls < 10:
        for _ in range(batch_k):
            fn()
        torch.cuda.synchronize()
        n_calls += batch_k
    return nvml.stop(steps=n_calls, total_tokens=tokens_per_call * n_calls, total_gb=gb_per_call * n_calls)


def _bench_thue_morse_pair(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    *,
    m_rows: int,
    rw_bytes_a: int,
    rw_bytes_b: int,
    warmup: int = 10,
    slot_reps: int = 25,
    steady_target_s: float = 2.15,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    slot_medians: list[float] = []
    for ch in THUE_MORSE_SCHEDULE:
        fn = fn_a if ch == "A" else fn_b
        times_ms: list[float] = []
        for _ in range(slot_reps):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(float(ev0.elapsed_time(ev1)))
        slot_medians.append(_nz(statistics.median(times_ms), 5))

    a_slots = [slot_medians[i] for i, ch in enumerate(THUE_MORSE_SCHEDULE) if ch == "A"]
    b_slots = [slot_medians[i] for i, ch in enumerate(THUE_MORSE_SCHEDULE) if ch == "B"]
    a_tm_ms = statistics.mean(a_slots)
    b_tm_ms = statistics.mean(b_slots)
    speedup_x = a_tm_ms / b_tm_ms
    fused_gb_s = (float(rw_bytes_b) / 1e9) / (b_tm_ms / 1000.0)
    unfused_gb_s = (float(rw_bytes_a) / 1e9) / (a_tm_ms / 1000.0)

    nvml_a = _bench_steady_nvml(fn_a, med_ms_hint=a_tm_ms, bytes_per_call=rw_bytes_a, tokens_per_call=m_rows, steady_target_s=steady_target_s)
    nvml_b = _bench_steady_nvml(fn_b, med_ms_hint=b_tm_ms, bytes_per_call=rw_bytes_b, tokens_per_call=m_rows, steady_target_s=steady_target_s)
    return {
        "schedule": THUE_MORSE_SCHEDULE,
        "slot_median_ms": slot_medians,
        "unfused_tm_ms": _nz(a_tm_ms, 5),
        "fused_tm_ms": _nz(b_tm_ms, 5),
        "speedup_x": _nz(speedup_x, 4),
        "rw_bytes_unfused": int(rw_bytes_a),
        "rw_bytes_fused": int(rw_bytes_b),
        "unfused_gb_per_s": _nz(unfused_gb_s, 2),
        "fused_gb_per_s": _nz(fused_gb_s, 2),
        "nvml_unfused": nvml_a,
        "nvml_fused": nvml_b,
        "tok_per_j_ratio_fused_over_unfused": _nz(
            nvml_b["energy_tok_per_j"] / max(nvml_a["energy_tok_per_j"], 1e-12), 4
        ),
    }


# ---------------------------------------------------------------------------
# Triton PTX / Cubin SASS Disassembly Auditor
# ---------------------------------------------------------------------------

def audit_triton_compiled_kernel(compiled: Any, name: str, out_dir: Path, sm_arch: str) -> dict[str, Any]:
    ptx_str = compiled.asm.get("ptx", "")
    cubin_bytes = compiled.asm.get("cubin", b"")
    ptx_path = out_dir / f"{name}_{sm_arch}.ptx"
    cubin_path = out_dir / f"{name}_{sm_arch}.cubin"
    sass_path = out_dir / f"{name}_{sm_arch}.sass.txt"
    ptx_path.write_text(ptx_str, encoding="utf-8")
    if isinstance(cubin_bytes, bytes) and len(cubin_bytes) > 0:
        cubin_path.write_bytes(cubin_bytes)

    def _find_tool(t: str) -> str:
        for cand in (f"/usr/local/cuda-13.2/bin/{t}", f"/usr/local/cuda/bin/{t}", f"/opt/cuda/bin/{t}", f"/usr/bin/{t}"):
            if Path(cand).is_file():
                return cand
        return t

    ptxas = _find_tool("ptxas")
    cuobjdump = _find_tool("cuobjdump")

    # Run ptxas -v on Triton-emitted PTX for exact register & spill accounting
    ptxas_cubin = out_dir / f"{name}_{sm_arch}_ptxas.cubin"
    r_p = subprocess.run(
        [ptxas, f"-arch={sm_arch}", "-v", str(ptx_path), "-o", str(ptxas_cubin)],
        capture_output=True, text=True, check=False,
    )
    plog = (r_p.stdout + "\n" + r_p.stderr).strip()
    m_reg = re.search(r"Used\s+(\d+)\s+registers", plog)
    m_stk = re.search(r"(\d+)\s+bytes\s+stack\s+frame", plog)
    m_ss = re.search(r"(\d+)\s+bytes\s+spill\s+stores", plog)
    m_sl = re.search(r"(\d+)\s+bytes\s+spill\s+loads", plog)

    target_cubin = cubin_path if cubin_path.is_file() else ptxas_cubin
    sass_stats: dict[str, Any] = {}
    if target_cubin.is_file():
        r_s = subprocess.run([cuobjdump, "--dump-sass", str(target_cubin)], capture_output=True, text=True, check=False)
        if r_s.returncode == 0:
            sass_text = r_s.stdout
            sass_path.write_text(sass_text, encoding="utf-8")
            insn_lines = [ln for ln in sass_text.splitlines() if re.search(r"/\*[0-9a-fA-F]+\*/", ln)]
            joined = "\n".join(insn_lines)
            sass_stats = {
                "total_sass_insns": len(insn_lines),
                "LDL": len(re.findall(r"\bLDL\b", joined)),
                "STL": len(re.findall(r"\bSTL\b", joined)),
                "HMMA_or_MMA": len(re.findall(r"\b(?:H|Q|U|I|F)?MMA\b|\bHMMA\.", joined)),
                "FFMA": len(re.findall(r"\bFFMA\b", joined)),
                "sass_sha256": hashlib.sha256(sass_text.encode("utf-8")).hexdigest(),
            }

    return {
        "name": name,
        "sm_arch": sm_arch,
        "triton_n_regs": int(getattr(compiled, "n_regs", -1)),
        "triton_n_spills": int(getattr(compiled, "n_spills", -1)),
        "ptxas_rc": r_p.returncode,
        "ptxas_registers": int(m_reg.group(1)) if m_reg else int(getattr(compiled, "n_regs", -1)),
        "ptxas_stack_bytes": int(m_stk.group(1)) if m_stk else 0,
        "ptxas_spill_stores_bytes": int(m_ss.group(1)) if m_ss else 0,
        "ptxas_spill_loads_bytes": int(m_sl.group(1)) if m_sl else 0,
        "ptx_sha256": hashlib.sha256(ptx_str.encode("utf-8")).hexdigest(),
        "sass_stats": sass_stats,
    }


def launch_dstar_u64_bf16(x: torch.Tensor, d: torch.Tensor, h16_t: torch.Tensor, out: torch.Tensor, do_h4: bool = True) -> Any:
    m, k = int(x.shape[0]), int(x.shape[1])
    return _triton_fused_scale_rot64_bf16_kernel[(k // 64, triton.cdiv(m, 128))](
        x, d, h16_t, out, m, k, BLOCK_M=128, DO_H4=do_h4, num_warps=4, num_stages=2
    )


def launch_dstar_u64_f32(x: torch.Tensor, d: torch.Tensor, h16_t: torch.Tensor, out: torch.Tensor, do_h4: bool = True) -> Any:
    m, k = int(x.shape[0]), int(x.shape[1])
    return _triton_fused_scale_rot64_f32_kernel[(k // 64, triton.cdiv(m, 64))](
        x, d, h16_t, out, m, k, BLOCK_M=64, DO_H4=do_h4, num_warps=4, num_stages=2
    )


def launch_nvfp4_g16(x: torch.Tensor, g_scale: torch.Tensor, out: torch.Tensor) -> Any:
    m, k = int(x.shape[0]), int(x.shape[1])
    n_groups = k // 16
    return _triton_nvfp4_g16_quant_dequant_kernel[(triton.cdiv(n_groups, 16), m)](
        x, g_scale, out, m, k, BLOCK_G=16, num_warps=4
    )


# ---------------------------------------------------------------------------
# Native Blackwell sm_120 CUDA BW_16^int 32-Coset Lattice CVP Kernel
# (1 thread owns all 16 coords in registers -> 0 warp-shuffle divergence, 100% membership!)
# ---------------------------------------------------------------------------

BW16_CUDA_SRC = r"""
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

extern "C" __global__ void bw16_int_cvp_kernel(
    const float* __restrict__ x_ptr,
    const float* __restrict__ g_scale_ptr,
    float* __restrict__ out_ptr,
    float* __restrict__ z_out_ptr,
    int M,
    int K,
    int save_z
) {
    const int n_groups = K >> 4;
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total_groups = (int64_t)M * (int64_t)n_groups;
    if (tid >= total_groups) return;

    const int row = (int)(tid / n_groups);
    const int grp = (int)(tid - (int64_t)row * n_groups);
    const int64_t base = (int64_t)row * (int64_t)K + ((int64_t)grp << 4);
    const float r_lat = 11.772549813552003f; // exact 7.0 * 2^(12/16)
    const float g_s = g_scale_ptr[row];

    float xb[16];
    float b_amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = x_ptr[base + j];
        xb[j] = v;
        float av = fabsf(v);
        if (av > b_amax) b_amax = av;
    }

    float s_raw = __fdiv_rn(b_amax, r_lat * g_s);
    if (s_raw < 0.0f) s_raw = 0.0f;
    if (s_raw > 448.0f) s_raw = 448.0f;
    __nv_fp8_e4m3 s_fp8_val(s_raw);
    float eff_s = static_cast<float>(s_fp8_val) * g_s;
    if (eff_s < 1e-12f) eff_s = 1e-12f;

    float y[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = __fdiv_rn(xb[j], eff_s);
        if (v < -r_lat) v = -r_lat;
        if (v > r_lat) v = r_lat;
        y[j] = v;
    }

    float best_dist = 1e30f;
    float best_cand[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) best_cand[j] = 0.0f;

    for (int mask = 0; mask < 32; ++mask) {
        float f_arr[16];
        float u_arr[16];
        float cw_arr[16];
        int parity = 0;
        int idx_max = 0;
        float max_err = -1.0f;

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int cw_bit = ((mask >> 0) & 1)
                       ^ (((mask >> 1) & 1) & ((j >> 0) & 1))
                       ^ (((mask >> 2) & 1) & ((j >> 1) & 1))
                       ^ (((mask >> 3) & 1) & ((j >> 2) & 1))
                       ^ (((mask >> 4) & 1) & ((j >> 3) & 1));
            float cw = (float)cw_bit;
            cw_arr[j] = cw;
            float u = (y[j] - cw) * 0.5f;
            u_arr[j] = u;
            float f = rintf(u);
            f_arr[j] = f;
            parity ^= ((int)f) & 1;
            float err = fabsf(u - f);
            if (err > max_err) {
                max_err = err;
                idx_max = j;
            }
        }
        if (parity != 0) {
            f_arr[idx_max] += (u_arr[idx_max] >= f_arr[idx_max]) ? 1.0f : -1.0f;
        }
        float dist = 0.0f;
        float cand[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float c = 2.0f * f_arr[j] + cw_arr[j];
            cand[j] = c;
            float d = y[j] - c;
            dist = fmaf(d, d, dist);
        }
        if (dist < best_dist) {
            best_dist = dist;
            #pragma unroll
            for (int j = 0; j < 16; ++j) best_cand[j] = cand[j];
        }
    }

    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        out_ptr[base + j] = best_cand[j] * eff_s;
        if (save_z) z_out_ptr[base + j] = best_cand[j];
    }
}
"""

_BW16_CUDA_STATE: dict[str, Any] = {}


def _ensure_bw16_cuda_kernel(sm_arch: str, out_dir: Path | None = None) -> dict[str, Any]:
    if "fn" in _BW16_CUDA_STATE:
        return _BW16_CUDA_STATE

    def _find_tool(t: str) -> str:
        for cand in (f"/usr/local/cuda-13.2/bin/{t}", f"/usr/local/cuda/bin/{t}", f"/opt/cuda/bin/{t}", f"/usr/bin/{t}"):
            if Path(cand).is_file():
                return cand
        return t

    nvcc = _find_tool("nvcc")
    ptxas = _find_tool("ptxas")
    cuobjdump = _find_tool("cuobjdump")

    cache_dir = out_dir if out_dir is not None else Path(os.environ.get("TMPDIR", "/tmp")) / "bw16_cuda_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cu_path = cache_dir / f"bw16_int_cvp_{sm_arch}.cu"
    ptx_path = cache_dir / f"bw16_int_cvp_{sm_arch}.ptx"
    cubin_path = cache_dir / f"bw16_int_cvp_{sm_arch}.cubin"
    sass_path = cache_dir / f"bw16_int_cvp_{sm_arch}.sass.txt"
    cu_path.write_text(BW16_CUDA_SRC, encoding="utf-8")

    subprocess.run([nvcc, "-O3", f"-arch={sm_arch}", "--ptx", str(cu_path), "-o", str(ptx_path)], check=True, capture_output=True, text=True)
    r_p = subprocess.run([ptxas, f"-arch={sm_arch}", "-v", str(ptx_path), "-o", str(cubin_path)], check=True, capture_output=True, text=True)
    plog = (r_p.stdout + "\n" + r_p.stderr).strip()
    m_reg = re.search(r"Used\s+(\d+)\s+registers", plog)
    m_stk = re.search(r"(\d+)\s+bytes\s+stack\s+frame", plog)
    m_ss = re.search(r"(\d+)\s+bytes\s+spill\s+stores", plog)
    m_sl = re.search(r"(\d+)\s+bytes\s+spill\s+loads", plog)

    r_s = subprocess.run([cuobjdump, "--dump-sass", str(cubin_path)], check=True, capture_output=True, text=True)
    sass_text = r_s.stdout
    sass_path.write_text(sass_text, encoding="utf-8")
    insn_lines = [ln for ln in sass_text.splitlines() if re.search(r"/\*[0-9a-fA-F]+\*/", ln)]
    joined = "\n".join(insn_lines)

    # Load into active PyTorch CUDA context via libcuda.so.1
    torch.cuda.init()
    _ = torch.empty((1,), device="cuda:0")
    lib = ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p()
    rc = lib.cuModuleLoad(ctypes.byref(mod), str(cubin_path).encode("utf-8"))
    require(rc == 0, "BW16_CUMOD_LOAD", f"cuModuleLoad rc={rc}")
    fn = ctypes.c_void_p()
    rc = lib.cuModuleGetFunction(ctypes.byref(fn), mod, b"bw16_int_cvp_kernel")
    require(rc == 0, "BW16_CUGETFN", f"cuModuleGetFunction rc={rc}")

    _BW16_CUDA_STATE.update({
        "lib": lib,
        "mod": mod,
        "fn": fn,
        "audit": {
            "name": "bw16_int_cuda_sm120",
            "sm_arch": sm_arch,
            "ptxas_rc": 0,
            "ptxas_registers": int(m_reg.group(1)) if m_reg else -1,
            "ptxas_stack_bytes": int(m_stk.group(1)) if m_stk else 0,
            "ptxas_spill_stores_bytes": int(m_ss.group(1)) if m_ss else 0,
            "ptxas_spill_loads_bytes": int(m_sl.group(1)) if m_sl else 0,
            "ptx_sha256": hashlib.sha256(ptx_path.read_bytes()).hexdigest(),
            "cubin_sha256": hashlib.sha256(cubin_path.read_bytes()).hexdigest(),
            "sass_stats": {
                "total_sass_insns": len(insn_lines),
                "LDL": len(re.findall(r"\bLDL\b", joined)),
                "STL": len(re.findall(r"\bSTL\b", joined)),
                "FFMA": len(re.findall(r"\bFFMA\b", joined)),
                "sass_sha256": hashlib.sha256(sass_text.encode("utf-8")).hexdigest(),
            },
        },
    })
    return _BW16_CUDA_STATE


def launch_bw16_int(x: torch.Tensor, g_scale: torch.Tensor, rm14: torch.Tensor, out: torch.Tensor, z_out: torch.Tensor, save_z: bool = False, sass_dir: Path | None = None) -> Any:
    cc = torch.cuda.get_device_capability(x.device)
    sm_arch = f"sm_{cc[0]}{cc[1]}"
    st = _ensure_bw16_cuda_kernel(sm_arch, out_dir=sass_dir)
    m, k = int(x.shape[0]), int(x.shape[1])
    total_groups = m * (k // 16)
    block_x = 128
    grid_x = (total_groups + block_x - 1) // block_x
    p_x = ctypes.c_uint64(x.data_ptr())
    p_g = ctypes.c_uint64(g_scale.data_ptr())
    p_o = ctypes.c_uint64(out.data_ptr())
    p_z = ctypes.c_uint64(z_out.data_ptr())
    p_m = ctypes.c_int32(m)
    p_k = ctypes.c_int32(k)
    p_s = ctypes.c_int32(1 if save_z else 0)
    params = [p_x, p_g, p_o, p_z, p_m, p_k, p_s]
    arr = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
    stream = ctypes.c_void_p(torch.cuda.current_stream(x.device).cuda_stream)
    rc = st["lib"].cuLaunchKernel(
        st["fn"],
        ctypes.c_uint(grid_x), ctypes.c_uint(1), ctypes.c_uint(1),
        ctypes.c_uint(block_x), ctypes.c_uint(1), ctypes.c_uint(1),
        ctypes.c_uint(0), stream, arr, ctypes.c_void_p(0),
    )
    require(rc == 0, "BW16_LAUNCH_FAIL", f"cuLaunchKernel rc={rc}")
    return st["audit"]


def run_ncu_target(target: str) -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(20261203)
    m, k = 8192, 14336
    h16_t_f32 = torch.from_numpy(build_had163_np().T.copy()).to(device=device, dtype=torch.float32)
    h16_t_bf16 = h16_t_f32.to(torch.bfloat16)
    rm14_t = torch.from_numpy(build_rm14_np()).to(device=device, dtype=torch.float32)

    x_bf16 = torch.randn((m, k), device=device, dtype=torch.bfloat16)
    d_f32 = torch.exp(torch.randn((k,), device=device, dtype=torch.float32) * 0.4)

    if target == "dstar_u64_bf16":
        out = torch.empty((m, k), device=device, dtype=torch.bfloat16)
        launch_dstar_u64_bf16(x_bf16, d_f32, h16_t_bf16, out, do_h4=True)
    elif target == "dstar_had163_bf16":
        out = torch.empty((m, k), device=device, dtype=torch.bfloat16)
        launch_dstar_u64_bf16(x_bf16, d_f32, h16_t_bf16, out, do_h4=False)
    elif target == "dstar_u64_f32":
        out = torch.empty((m, k), device=device, dtype=torch.float32)
        launch_dstar_u64_f32(x_bf16, d_f32, h16_t_f32, out, do_h4=True)
    elif target == "nvfp4_g16":
        xf = x_bf16.to(torch.float32)
        g_s = torch.clamp(xf.abs().amax(dim=-1) / (6.0 * 448.0), min=1e-12).contiguous()
        out = torch.empty_like(xf)
        launch_nvfp4_g16(xf, g_s, out)
    elif target == "bw16_int":
        m_bw, k_bw = 2048, 5120
        xf = torch.randn((m_bw, k_bw), device=device, dtype=torch.float32)
        r_lat = 7.0 * (2.0 ** (12.0 / 16.0))
        g_s = torch.clamp(xf.abs().amax(dim=-1) / (r_lat * 448.0), min=1e-12).contiguous()
        out = torch.empty_like(xf)
        z_out = torch.empty_like(xf)
        launch_bw16_int(xf, g_s, rm14_t, out, z_out, save_z=False)
    else:
        raise ValueError(f"Unknown --ncu-target: {target}")
    torch.cuda.synchronize()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ncu-target", type=str, default="")
    args = ap.parse_args()

    if args.ncu_target:
        run_ncu_target(args.ncu_target)
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    cc = torch.cuda.get_device_capability(device)
    sm_arch = f"sm_{cc[0]}{cc[1]}"
    gpu_name = torch.cuda.get_device_name(device)
    vram_gib = torch.cuda.get_device_properties(device).total_memory / (1024.0 ** 3)

    h16_np = build_had163_np()
    h4_np = build_walsh_np(4)
    u64_np = np.kron(h4_np, h16_np)
    gsr64_np = build_haar_orth_np(64, seed=20260401)
    h16_walsh_np = build_walsh_np(16)
    rm14_np = build_rm14_np()

    h16_t_f32 = torch.from_numpy(h16_np.T.copy()).to(device=device, dtype=torch.float32)
    h16_t_bf16 = h16_t_f32.to(torch.bfloat16)
    u64_t_f32 = torch.from_numpy(u64_np.T.copy()).to(device=device, dtype=torch.float32)
    u64_t_bf16 = u64_t_f32.to(torch.bfloat16)
    gsr64_t_f32 = torch.from_numpy(gsr64_np.T.copy()).to(device=device, dtype=torch.float32)
    gsr64_t_bf16 = gsr64_t_f32.to(torch.bfloat16)
    walsh16_t_f32 = torch.from_numpy(h16_walsh_np.T.copy()).to(device=device, dtype=torch.float32)
    walsh16_t_bf16 = walsh16_t_f32.to(torch.bfloat16)
    rm14_t = torch.from_numpy(rm14_np).to(device=device, dtype=torch.float32)

    # 1. Exact Numerical Parity & SASS Audit
    torch.manual_seed(20261203)
    xp = torch.randn((512, 1024), device=device, dtype=torch.bfloat16)
    dp = torch.exp(torch.randn((1024,), device=device, dtype=torch.float32) * 0.4)
    dp_inv = 1.0 / dp

    xp_f32 = xp.to(torch.float32)
    ref_u64 = ((xp_f32 * dp[None, :]).reshape(-1, 64) @ u64_t_f32).reshape(512, 1024)
    ref_h16 = ((xp_f32 * dp[None, :]).reshape(-1, 16) @ h16_t_f32).reshape(512, 1024)

    out_u64_f32 = torch.empty((512, 1024), device=device, dtype=torch.float32)
    out_h16_f32 = torch.empty((512, 1024), device=device, dtype=torch.float32)
    out_u64_bf16 = torch.empty((512, 1024), device=device, dtype=torch.bfloat16)
    out_h16_bf16 = torch.empty((512, 1024), device=device, dtype=torch.bfloat16)

    c_u64_f32 = launch_dstar_u64_f32(xp, dp, h16_t_f32, out_u64_f32, do_h4=True)
    c_h16_f32 = launch_dstar_u64_f32(xp, dp, h16_t_f32, out_h16_f32, do_h4=False)
    c_u64_bf16 = launch_dstar_u64_bf16(xp, dp, h16_t_bf16, out_u64_bf16, do_h4=True)
    c_h16_bf16 = launch_dstar_u64_bf16(xp, dp, h16_t_bf16, out_h16_bf16, do_h4=False)

    # Roundtrip exact check: Had.16.3 is non-symmetric (U_64 @ U_64^T = I), so inverse passes H16 (not H16^T)!
    h16_f32 = h16_t_f32.T.contiguous()
    ones_d = torch.ones_like(dp)
    rt_u64 = torch.empty_like(out_u64_f32)
    launch_dstar_u64_f32(out_u64_f32, ones_d, h16_f32, rt_u64, do_h4=True)
    rt_u64 = rt_u64 * dp_inv[None, :]

    # NVFP4_g16 parity
    g_s_nv = torch.clamp(xp_f32.abs().amax(dim=-1) / (6.0 * 448.0), min=1e-12).contiguous()
    out_nv = torch.empty_like(xp_f32)
    c_nvfp4 = launch_nvfp4_g16(xp_f32, g_s_nv, out_nv)
    ref_nv = quantize_nvfp4_g16_ref(xp_f32)

    # BW_16^int parity & exact lattice membership (native sm_120 CUDA 1-thread-per-16D kernel!)
    sass_dir = args.out_dir / "triton_sass"
    sass_dir.mkdir(parents=True, exist_ok=True)
    r_lat = 7.0 * (2.0 ** (12.0 / 16.0))
    g_s_bw = torch.clamp(xp_f32.abs().amax(dim=-1) / (r_lat * 448.0), min=1e-12).contiguous()
    out_bw = torch.empty_like(xp_f32)
    z_bw = torch.empty_like(xp_f32)
    bw16_cuda_audit = launch_bw16_int(xp_f32, g_s_bw, rm14_t, out_bw, z_bw, save_z=True, sass_dir=sass_dir)
    ref_bw, ref_z_bw = quantize_bw16_g16_ref(xp_f32, rm14_t)
    bw16_member_rate = verify_bw16_membership(z_bw.reshape(-1, 16), rm14_t)
    # Also run Triton 2D (8,16) diagnostic to document the live Blackwell sm_120 Triton 3.6 warp-slice finding!
    out_bw_tri = torch.empty_like(xp_f32)
    z_bw_tri = torch.empty_like(xp_f32)
    _triton_bw16_int_cvp_kernel[(1024 // 16 // 8, 512)](xp_f32, g_s_bw, rm14_t, out_bw_tri, z_bw_tri, 512, 1024, BLOCK_G=8, SAVE_Z=True, num_warps=4)
    bw16_triton_member_rate = verify_bw16_membership(z_bw_tri.reshape(-1, 16), rm14_t)
    bw16_dist_diff = float(((out_bw - xp_f32).pow(2).reshape(-1, 16).sum(-1) - (ref_bw - xp_f32).pow(2).reshape(-1, 16).sum(-1)).abs().max().item())

    parity = {
        "bf16_ortho_errors": bf16_ortho_errors(),
        "f32_ieee_dstar_u64_max_abs_err": float(f"{float((out_u64_f32 - ref_u64).abs().max().item()):.6e}"),
        "f32_ieee_dstar_had163_max_abs_err": float(f"{float((out_h16_f32 - ref_h16).abs().max().item()):.6e}"),
        "f32_ieee_dstar_u64_roundtrip_max_abs_err": float(f"{float((rt_u64 - xp_f32).abs().max().item()):.6e}"),
        "bf16_io_dstar_u64_vs_f32_max_abs_err": float(f"{float((out_u64_bf16.to(torch.float32) - ref_u64).abs().max().item()):.6e}"),
        "bf16_io_dstar_had163_vs_f32_max_abs_err": float(f"{float((out_h16_bf16.to(torch.float32) - ref_h16).abs().max().item()):.6e}"),
        "nvfp4_g16_triton_vs_ref_max_abs_err": float(f"{float((out_nv - ref_nv).abs().max().item()):.6e}"),
        "bw16_int_cuda_vs_ref_max_abs_err": float(f"{float((out_bw - ref_bw).abs().max().item()):.6e}"),
        "bw16_int_cuda_vs_ref_sqdist_max_diff": float(f"{bw16_dist_diff:.6e}"),
        "bw16_int_cuda_exact_lattice_membership_rate": _nz(bw16_member_rate, 6),
        "bw16_int_triton36_sm120_warp_slice_diag_membership_rate": _nz(bw16_triton_member_rate, 6),
    }
    require(parity["f32_ieee_dstar_u64_max_abs_err"] <= 1e-5, "PARITY_U64", str(parity))
    require(parity["f32_ieee_dstar_had163_max_abs_err"] <= 1e-5, "PARITY_H16", str(parity))
    require(parity["f32_ieee_dstar_u64_roundtrip_max_abs_err"] <= 1e-5, "PARITY_RT", str(parity))
    require(parity["nvfp4_g16_triton_vs_ref_max_abs_err"] <= 1e-5, "PARITY_NVFP4", str(parity))
    require(parity["bw16_int_cuda_exact_lattice_membership_rate"] == 1.0, "BW16_MEMBERSHIP", str(parity))
    require(parity["bw16_int_cuda_vs_ref_sqdist_max_diff"] <= 1e-4, "BW16_DIST_PARITY", str(parity))

    sass_audits = {
        "dstar_u64_f32": audit_triton_compiled_kernel(c_u64_f32, "dstar_u64_f32", sass_dir, sm_arch),
        "dstar_had163_f32": audit_triton_compiled_kernel(c_h16_f32, "dstar_had163_f32", sass_dir, sm_arch),
        "dstar_u64_bf16": audit_triton_compiled_kernel(c_u64_bf16, "dstar_u64_bf16", sass_dir, sm_arch),
        "dstar_had163_bf16": audit_triton_compiled_kernel(c_h16_bf16, "dstar_had163_bf16", sass_dir, sm_arch),
        "nvfp4_g16": audit_triton_compiled_kernel(c_nvfp4, "nvfp4_g16", sass_dir, sm_arch),
        "bw16_int_cuda": bw16_cuda_audit,
    }

    # 2. ABBABAAB Thue-Morse Co-Timing + 20 Hz NVML Across Realistic Shapes
    benchmarks: dict[str, dict[str, Any]] = {}
    for m, k in KERNEL_SHAPES:
        shape_key = f"{m}x{k}"
        x_b = torch.randn((m, k), device=device, dtype=torch.bfloat16)
        d_f = torch.exp(torch.randn((k,), device=device, dtype=torch.float32) * 0.4)
        d_b = d_f.to(torch.bfloat16)
        tmp_b = torch.empty_like(x_b)
        out_b = torch.empty_like(x_b)
        out_b2 = torch.empty_like(x_b)
        tmp_f = torch.empty((m, k), device=device, dtype=torch.float32)
        out_f = torch.empty((m, k), device=device, dtype=torch.float32)
        out_f2 = torch.empty((m, k), device=device, dtype=torch.float32)

        def unfused_gsr64_bf16() -> torch.Tensor:
            torch.mul(x_b, d_b, out=tmp_b)
            torch.matmul(tmp_b.view(-1, 64), gsr64_t_bf16, out=out_b.view(-1, 64))
            return out_b

        def unfused_sameop_u64_bf16() -> torch.Tensor:
            torch.mul(x_b, d_b, out=tmp_b)
            torch.matmul(tmp_b.view(-1, 64), u64_t_bf16, out=out_b.view(-1, 64))
            return out_b

        def fused_u64_bf16() -> torch.Tensor:
            launch_dstar_u64_bf16(x_b, d_f, h16_t_bf16, out_b2, do_h4=True)
            return out_b2

        def unfused_h16_bf16() -> torch.Tensor:
            torch.mul(x_b, d_b, out=tmp_b)
            m16 = m * (k // 16)
            _triton_block16_unfused_bf16_kernel[(triton.cdiv(m16, 256),)](
                tmp_b, walsh16_t_bf16, out_b, m16, BLOCK_M=256, num_warps=8
            )
            return out_b

        def fused_h16_bf16() -> torch.Tensor:
            launch_dstar_u64_bf16(x_b, d_f, h16_t_bf16, out_b2, do_h4=False)
            return out_b2

        def unfused_gsr64_f32() -> torch.Tensor:
            torch.mul(x_b.to(torch.float32), d_f, out=tmp_f)
            torch.matmul(tmp_f.view(-1, 64), gsr64_t_f32, out=out_f.view(-1, 64))
            return out_f

        def fused_u64_f32() -> torch.Tensor:
            launch_dstar_u64_f32(x_b, d_f, h16_t_f32, out_f2, do_h4=True)
            return out_f2

        n_el = m * k
        benchmarks[shape_key] = {
            "bf16_dstar_u64_vs_gsr64": _bench_thue_morse_pair(
                unfused_gsr64_bf16, fused_u64_bf16, m_rows=m, rw_bytes_a=n_el * 8, rw_bytes_b=n_el * 4
            ),
            "bf16_dstar_u64_vs_unfused_u64": _bench_thue_morse_pair(
                unfused_sameop_u64_bf16, fused_u64_bf16, m_rows=m, rw_bytes_a=n_el * 8, rw_bytes_b=n_el * 4
            ),
            "bf16_dstar_had163_vs_block16": _bench_thue_morse_pair(
                unfused_h16_bf16, fused_h16_bf16, m_rows=m, rw_bytes_a=n_el * 8, rw_bytes_b=n_el * 4
            ),
            "f32_dstar_u64_vs_gsr64": _bench_thue_morse_pair(
                unfused_gsr64_f32, fused_u64_f32, m_rows=m, rw_bytes_a=n_el * 14, rw_bytes_b=n_el * 6
            ),
        }

    # 3. Quantizer Kernel Benchmarks (NVFP4_g16 & BW_16^int on 2048x5120 and 8192x14336)
    quant_benchmarks: dict[str, Any] = {}
    for m_q, k_q in ((2048, 5120), (8192, 14336)):
        sk = f"{m_q}x{k_q}"
        xf = torch.randn((m_q, k_q), device=device, dtype=torch.float32)
        g_s_nv = torch.clamp(xf.abs().amax(dim=-1) / (6.0 * 448.0), min=1e-12).contiguous()
        out_nv_q = torch.empty_like(xf)
        quant_benchmarks[f"nvfp4_g16_{sk}"] = _bench_thue_morse_pair(
            lambda: quantize_nvfp4_g16_ref(xf),
            lambda: launch_nvfp4_g16(xf, g_s_nv, out_nv_q),
            m_rows=m_q, rw_bytes_a=m_q * k_q * 8, rw_bytes_b=m_q * k_q * 8,
        )
    # BW_16^int on 2048x5120 (10.5M elems = 655,360 16D lattice CVP solves per call!)
    m_bw, k_bw = 2048, 5120
    xf_bw = torch.randn((m_bw, k_bw), device=device, dtype=torch.float32)
    g_s_bw2 = torch.clamp(xf_bw.abs().amax(dim=-1) / (r_lat * 448.0), min=1e-12).contiguous()
    out_bw2 = torch.empty_like(xf_bw)
    z_bw2 = torch.empty_like(xf_bw)
    quant_benchmarks["bw16_int_2048x5120"] = _bench_thue_morse_pair(
        lambda: quantize_bw16_g16_ref(xf_bw, rm14_t)[0],
        lambda: launch_bw16_int(xf_bw, g_s_bw2, rm14_t, out_bw2, z_bw2, save_z=False),
        m_rows=m_bw, rw_bytes_a=m_bw * k_bw * 8, rw_bytes_b=m_bw * k_bw * 8,
        warmup=3, slot_reps=7, steady_target_s=2.15,
    )

    geomeans = {
        pair: _nz(_geomean([benchmarks[f"{m}x{k}"][pair]["speedup_x"] for m, k in KERNEL_SHAPES]), 4)
        for pair in (
            "bf16_dstar_u64_vs_gsr64",
            "bf16_dstar_u64_vs_unfused_u64",
            "bf16_dstar_had163_vs_block16",
            "f32_dstar_u64_vs_gsr64",
        )
    }

    receipt = {
        "schema": "arm_a_blackwell_kernels.v1",
        "hardware": {
            "gpu_name": gpu_name,
            "sm_arch": sm_arch,
            "compute_cap": f"{cc[0]}.{cc[1]}",
            "vram_gib": _nz(vram_gib, 2),
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "cuda_version": torch.version.cuda,
        },
        "parity": parity,
        "sass_audits": sass_audits,
        "thue_morse_geomeans": geomeans,
        "benchmarks": benchmarks,
        "quant_benchmarks": quant_benchmarks,
    }
    out_json = args.out_dir / "arm_a_blackwell_kernels_receipt.json"
    out_json.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[arm_a] PASS {gpu_name} ({sm_arch}) geomeans={geomeans} parity_u64={parity['f32_ieee_dstar_u64_max_abs_err']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
