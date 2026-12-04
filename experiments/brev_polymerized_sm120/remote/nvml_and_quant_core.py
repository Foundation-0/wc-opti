#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Shared NVML telemetry, TRUE bit-packed INT4_g64 / NVFP4_g16 quantizers,
exact Walsh/Had.16.3/bent4/RM(1,4) builders, ActGram-EF Cholesky feedback,
and LIVE non-dead Sinkhorn-JVP (bilinear + entropic OT).

Zero bare asserts. 100% clean-room mathematical operators.
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
from typing import Any

import numpy as np
import torch

ENERGY_VARIANCE_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

THUE_MORSE_SCHEDULE = "ABBABAAB"
RATE_SLOPE_DB_PER_BIT = 20.0 * math.log10(2.0)

# Class-III Hadamard matrix Had.16.3 (row negation bitmasks, t=6 minimax -3/7)
HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

# Exact FP4 E2M1 positive levels (0..7) and signed 16-entry LUT (bit3=sign)
FP4_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
FP4_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[{code}] {msg}")


def nz(val: float, ndigits: int = 6) -> float:
    f = float(val)
    require(math.isfinite(f), "NONFINITE_VAL", f"Non-finite value: {val!r}")
    r = round(f, ndigits)
    return 0.0 if r == 0.0 else r


def geomean_list(vals: list[float]) -> float:
    require(len(vals) > 0 and all(v > 0.0 and math.isfinite(v) for v in vals), "BAD_GEOMEAN", f"vals={vals}")
    return math.exp(sum(math.log(v) for v in vals) / float(len(vals)))


# ---------------------------------------------------------------------------
# Steady 20 Hz NVML Telemetry Monitor (Thread-Safe, Fail-Closed)
# ---------------------------------------------------------------------------

class SteadyNvmlMonitor:
    def __init__(self, device_index: int = 0, poll_hz: float = 20.0) -> None:
        self.device_index = int(device_index)
        self.poll_hz = float(poll_hz)
        self.interval_s = 1.0 / self.poll_hz
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float]] = []
        self._temps: list[float] = []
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
        try:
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
        except Exception:
            if self._initialized:
                try:
                    pynvml.nvmlShutdown()
                except Exception:
                    pass
                self._initialized = False
            raise
        self._samples = []
        self._temps = []
        self._stop_evt.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._poll_loop, name="poly-nvml-20hz", daemon=True)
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
                    self._temps.append(temp)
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

    def stop(self, *, steps: int, total_tokens: int, total_gb: float = 0.0) -> dict[str, Any]:
        self._stop_evt.set()
        thr = self._thread
        if thr is not None:
            thr.join(timeout=3.0)
        with self._lock:
            self._t1 = time.monotonic()
            samples = list(self._samples)
            temps = list(self._temps)
            thread_alive = bool(thr is not None and thr.is_alive())
            if self._initialized and self._pynvml is not None and not thread_alive:
                try:
                    self._pynvml.nvmlShutdown()
                finally:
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
        temp_mean_c = (sum(temps) / float(len(temps))) if temps else 0.0
        eff_hz = float(poll_ok) / wall_s
        e_wh = e_j / 3600.0
        tok_s = float(total_tokens) / wall_s if total_tokens > 0 else 0.0
        j_per_tok = e_j / float(total_tokens) if total_tokens > 0 else 0.0
        tok_per_j = float(total_tokens) / max(e_j, 1e-12) if (total_tokens > 0 and e_j > 0.0) else 0.0
        gb_per_s = float(total_gb) / wall_s if total_gb > 0.0 else 0.0
        gb_per_j = float(total_gb) / max(e_j, 1e-12) if (total_gb > 0.0 and e_j > 0.0) else 0.0

        telemetry_complete = bool(
            not thread_alive
            and self._fn_thr is not None
            and poll_ok >= 35
            and poll_fail == 0
            and thr_ok >= 35
            and thr_fail == 0
            and steps > 0
            and wall_s >= 1.8
            and 0.0 < temp_mean_c <= peak_temp_c <= 115.0
            and 1.0 <= mean_w <= 700.0
        )
        return {
            "gpu_name": self.gpu_name,
            "wall_s": nz(wall_s, 4),
            "steps": int(steps),
            "total_tokens": int(total_tokens),
            "total_gb": nz(total_gb, 4),
            "sample_count": int(len(samples)),
            "poll_ok": int(poll_ok),
            "poll_fail": int(poll_fail),
            "thr_ok": int(thr_ok),
            "thr_fail": int(thr_fail),
            "effective_poll_hz": nz(eff_hz, 2),
            "throttle_mask_or": int(throttle_mask_or),
            "temp_mean_c": nz(temp_mean_c, 2),
            "peak_temp_c": nz(peak_temp_c, 2),
            "max_mem_used_gib": nz(max_mem_gib, 3),
            "nvml_avg_power_w": nz(mean_w, 3),
            "energy_j_run": nz(e_j, 4),
            "energy_wh_run": nz(e_wh, 6),
            "energy_j_per_tok": nz(j_per_tok, 9),
            "energy_tok_per_j": nz(tok_per_j, 4),
            "tok_per_s": nz(tok_s, 2),
            "gb_per_s": nz(gb_per_s, 3),
            "gb_per_j": nz(gb_per_j, 4),
            "telemetry_complete": telemetry_complete,
            "disclaimer": ENERGY_VARIANCE_DISCLAIMER,
        }


# ---------------------------------------------------------------------------
# Exact Combinatorial / Orthogonal Matrix Builders (RM(1,4), bent4, Had.16.3, U_64)
# ---------------------------------------------------------------------------

def bent4_bits_list() -> list[int]:
    """Exact quadratic bent function f(x0,x1,x2,x3) = (x0 & x1) ^ (x2 & x3) on GF(2)^4."""
    out: list[int] = []
    for x in range(16):
        b = (((x >> 0) & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1))
        out.append(b)
    return out


def bent4_bitmask_u16() -> int:
    mask = 0
    for idx, bit in enumerate(bent4_bits_list()):
        if bit:
            mask |= (1 << idx)
    return mask


def bent6_bits_list() -> list[int]:
    """Exact 6-var bent function f6(x0..x5) = (x0&x1)^(x2&x3)^(x4&x5) on GF(2)^6."""
    out: list[int] = []
    for x in range(64):
        b = (
            (((x >> 0) & 1) & ((x >> 1) & 1))
            ^ (((x >> 2) & 1) & ((x >> 3) & 1))
            ^ (((x >> 4) & 1) & ((x >> 5) & 1))
        )
        out.append(b)
    return out


def build_walsh_int_np(n: int) -> np.ndarray:
    h = np.array([[1]], dtype=np.int64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def build_walsh_np(n: int) -> np.ndarray:
    return build_walsh_int_np(n).astype(np.float64) / math.sqrt(float(n))


def build_had163_int_np() -> np.ndarray:
    h = np.ones((16, 16), dtype=np.int64)
    for r, mask in enumerate(HAD163_ROW_NEG_MASKS):
        for c in range(16):
            if (mask >> c) & 1:
                h[r, c] = -1
    return h


def build_had163_np() -> np.ndarray:
    return build_had163_int_np().astype(np.float64) / 4.0


def build_rm14_codewords_bits() -> np.ndarray:
    """All 32 codewords of first-order Reed-Muller code RM(1,4) in {0, 1}^{32 x 16}."""
    gens = (
        [1] * 16,
        [(j >> 0) & 1 for j in range(16)],
        [(j >> 1) & 1 for j in range(16)],
        [(j >> 2) & 1 for j in range(16)],
        [(j >> 3) & 1 for j in range(16)],
    )
    rows: list[list[int]] = []
    for mask in range(32):
        cw = [0] * 16
        for bit in range(5):
            if (mask >> bit) & 1:
                for j in range(16):
                    cw[j] ^= gens[bit][j]
        rows.append(cw)
    return np.array(rows, dtype=np.int64)


def build_u64_bent4_np() -> np.ndarray:
    """Exact orthogonal 64x64 transform U_64 @ (I_4 (x) D_bent4)."""
    u64 = build_walsh_np(64)
    signs16 = np.array([(-1.0 if b else 1.0) for b in bent4_bits_list()], dtype=np.float64)
    d64 = np.tile(signs16, 4)
    return u64 * d64[None, :]


def build_u64_bent6_np() -> np.ndarray:
    """Exact orthogonal 64x64 transform U_64 @ D_bent6."""
    u64 = build_walsh_np(64)
    d64 = np.array([(-1.0 if b else 1.0) for b in bent6_bits_list()], dtype=np.float64)
    return u64 * d64[None, :]


def build_i4_had163_np() -> np.ndarray:
    """Exact orthogonal 64x64 block-diagonal transform I_4 (x) Had.16.3."""
    h163 = build_had163_np()
    return np.kron(np.eye(4, dtype=np.float64), h163)


def build_haar_orth_np(n: int, seed: int = 20261204) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n), dtype=np.float64)
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    return q * d[None, :]


def exact_wht64_int_vec(vec: list[int]) -> list[int]:
    """Bit-exact 32-bit signed two's-complement Walsh-Hadamard U_64 matching Lean PTX."""
    require(len(vec) == 64, "WHT64_LEN", f"Expected 64 ints, got {len(vec)}")

    def _s32(x: int) -> int:
        x &= 0xFFFFFFFF
        return x - 0x100000000 if (x & 0x80000000) else x

    a = [_s32(v) for v in vec]
    for stride in (1, 2, 4, 8, 16, 32):
        nxt = [0] * 64
        for i in range(64):
            partner = a[i ^ stride]
            val = a[i]
            if (i & stride) == 0:
                nxt[i] = _s32(partner + val)
            else:
                nxt[i] = _s32(partner - val)
        a = nxt
    return a


def exact_tier1_quant_scale_shift_s8(x: int, scale: int, bias: int, lo: int, hi: int) -> int:
    """Exact .s32 reference for holo_tier1_quant_scale_shift_s8."""
    def _s32(v: int) -> int:
        v &= 0xFFFFFFFF
        return v - 0x100000000 if (v & 0x80000000) else v

    p = _s32(_s32(x) * _s32(scale))
    s = _s32(p + _s32(bias))
    sh = s >> 8  # arithmetic right shift
    mx = max(sh, _s32(lo))
    return min(mx, _s32(hi))


def exact_a16_folded_parity_compat(w: int) -> int:
    w32 = w & 0xFFFFFFFF
    return (((w32 >> 1) ^ (w32 >> 2) ^ (w32 >> 3)) & 1)


# ---------------------------------------------------------------------------
# TRUE Bit-Level Packed INT4_g64 & NVFP4_g16 Quantizers (Exact Roundtrip Verified!)
# ---------------------------------------------------------------------------

def pack_int4_g64(w: torch.Tensor) -> dict[str, Any]:
    """TRUE bit-packed symmetric INT4_g64:
    - 2 signed 4-bit integers (q in [-7, 7], biased +8 -> u in [1, 15]) packed per uint8 byte
    - Per-group-64 FP16 scale -> exact 4.0 + 16/64 = 4.25 bpw!
    """
    require(w.ndim == 2, "INT4_RANK", f"Expected 2D matrix, got shape {tuple(w.shape)}")
    m, k = int(w.shape[0]), int(w.shape[1])
    require(k % 64 == 0, "INT4_K_MULT", f"K={k} must be divisible by 64")
    ng = k // 64
    wg = w.to(torch.float32).reshape(m, ng, 64)
    amax = wg.abs().amax(dim=-1)  # [m, ng]
    scales_f16 = torch.clamp(amax / 7.0, min=1e-8).to(torch.float16)
    scales_f32 = scales_f16.to(torch.float32)
    q_int = torch.clamp(torch.round(wg / scales_f32.unsqueeze(-1)), -7, 7).to(torch.int8)
    u4 = (q_int + 8).to(torch.uint8).reshape(m, k)
    packed_u8 = (u4[:, 0::2] & 0x0F) | ((u4[:, 1::2] & 0x0F) << 4)
    return {
        "format": "int4_g64_packed",
        "shape": (m, k),
        "packed_u8": packed_u8.contiguous(),
        "scales_f16": scales_f16.contiguous(),
        "bpw": 4.25,
        "q_int_ref": q_int.reshape(m, k),
    }


def unpack_int4_g64(blob: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack real uint8 nibble buffer + FP16 scales -> (q_int8, w_dequant_f32)."""
    m, k = blob["shape"]
    packed_u8: torch.Tensor = blob["packed_u8"]
    scales_f16: torch.Tensor = blob["scales_f16"]
    require(tuple(packed_u8.shape) == (m, k // 2) and packed_u8.dtype == torch.uint8, "INT4_PACK_SHAPE", "Bad uint8 shape")
    require(tuple(scales_f16.shape) == (m, k // 64) and scales_f16.dtype == torch.float16, "INT4_SCALE_SHAPE", "Bad f16 scale")
    lo = (packed_u8 & 0x0F).to(torch.int8) - 8
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int8) - 8
    q_unpacked = torch.empty((m, k), dtype=torch.int8, device=packed_u8.device)
    q_unpacked[:, 0::2] = lo
    q_unpacked[:, 1::2] = hi
    w_deq = (q_unpacked.reshape(m, k // 64, 64).to(torch.float32) * scales_f16.to(torch.float32).unsqueeze(-1)).reshape(m, k)
    return q_unpacked, w_deq


def quantize_int4_g64_packed_verify(w: torch.Tensor, verify_roundtrip: bool = True) -> tuple[torch.Tensor, dict[str, Any]]:
    blob = pack_int4_g64(w)
    q_unp, w_deq = unpack_int4_g64(blob)
    bit_mismatches = 0
    max_deq_diff = 0.0
    if verify_roundtrip:
        bit_mismatches = int((q_unp != blob["q_int_ref"]).sum().item())
        w_ref = (
            blob["q_int_ref"].reshape(blob["shape"][0], blob["shape"][1] // 64, 64).to(torch.float32)
            * blob["scales_f16"].to(torch.float32).unsqueeze(-1)
        ).reshape(blob["shape"])
        max_deq_diff = float((w_deq - w_ref).abs().max().item())
        require(bit_mismatches == 0, "INT4_BIT_MISMATCH", f"INT4 bit mismatches={bit_mismatches}")
        require(max_deq_diff == 0.0, "INT4_DEQ_DIFF", f"INT4 dequant diff={max_deq_diff}")
    meta = {
        "format": "int4_g64_packed",
        "bpw": 4.25,
        "packed_bytes": int(blob["packed_u8"].numel() + blob["scales_f16"].numel() * 2),
        "raw_bf16_bytes": int(w.numel() * 2),
        "bit_mismatches": bit_mismatches,
        "max_dequant_diff": max_deq_diff,
    }
    return w_deq, meta


def pack_nvfp4_g16(w: torch.Tensor) -> dict[str, Any]:
    """TRUE bit-packed NVFP4_g16:
    - Per-row global FP32 scale (32/K bpw metadata, included in packed_bytes)
    - Per-group-16 FP8 E4M3 (`torch.float8_e4m3fn`) micro-block scale (0.5 bpw)
    - 2 FP4 E2M1 4-bit codes packed per uint8 byte (4.0 bpw)
    -> 4.50 bpw packed payload + FP8 block scales; true storage rate = 4.50 + 32/K bpw
       (metadata key `"bpw": 4.50` retained to match frozen live receipt schema).
    """
    require(w.ndim == 2, "NVFP4_RANK", f"Expected 2D matrix, got shape {tuple(w.shape)}")
    m, k = int(w.shape[0]), int(w.shape[1])
    require(k % 16 == 0, "NVFP4_K_MULT", f"K={k} must be divisible by 16")
    ng = k // 16
    wf = w.to(torch.float32)
    row_amax = wf.abs().amax(dim=-1, keepdim=True)  # [m, 1]
    # Choose global scale so group scales fit comfortably in FP8 E4M3 (max 448.0)
    g_scale = torch.clamp(row_amax / (6.0 * 240.0), min=1e-12).squeeze(-1)  # [m]
    wg = wf.reshape(m, ng, 16)
    blk_amax = wg.abs().amax(dim=-1)  # [m, ng]
    raw_bscale = torch.clamp(blk_amax / (6.0 * g_scale.unsqueeze(-1)), min=1.0 / 512.0, max=448.0)
    bscale_fp8 = raw_bscale.to(torch.float8_e4m3fn)
    eff_scale = (bscale_fp8.to(torch.float32) * g_scale.unsqueeze(-1)).clamp(min=1e-30)
    yn = wg / eff_scale.unsqueeze(-1)
    sign_bit = (yn < 0).to(torch.uint8) << 3
    ay = yn.abs()
    # Map |yn| to 3-bit FP4 E2M1 magnitude code 0..7 via exact midpoints
    mag_code = torch.zeros_like(sign_bit)
    for idx, mid in enumerate(FP4_E2M1_MIDPOINTS, start=1):
        mag_code = torch.where(ay >= mid, torch.full_like(mag_code, idx), mag_code)
    codes4 = (sign_bit | mag_code).reshape(m, k)
    packed_u8 = (codes4[:, 0::2] & 0x0F) | ((codes4[:, 1::2] & 0x0F) << 4)
    return {
        "format": "nvfp4_g16_packed",
        "shape": (m, k),
        "packed_u8": packed_u8.contiguous(),
        "bscale_fp8": bscale_fp8.contiguous(),
        "g_scale_f32": g_scale.contiguous(),
        "bpw": 4.50,
        "codes4_ref": codes4,
    }


def unpack_nvfp4_g16(blob: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack real uint8 FP4-E2M1 nibbles + FP8 E4M3 micro-scales + FP32 global scales."""
    m, k = blob["shape"]
    packed_u8: torch.Tensor = blob["packed_u8"]
    bscale_fp8: torch.Tensor = blob["bscale_fp8"]
    g_scale: torch.Tensor = blob["g_scale_f32"]
    require(tuple(packed_u8.shape) == (m, k // 2) and packed_u8.dtype == torch.uint8, "NVFP4_PACK_SHAPE", "Bad uint8 shape")
    require(tuple(bscale_fp8.shape) == (m, k // 16) and bscale_fp8.dtype == torch.float8_e4m3fn, "NVFP4_SCALE_SHAPE", "Bad fp8")
    lo = packed_u8 & 0x0F
    hi = (packed_u8 >> 4) & 0x0F
    codes = torch.empty((m, k), dtype=torch.uint8, device=packed_u8.device)
    codes[:, 0::2] = lo
    codes[:, 1::2] = hi
    lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=packed_u8.device)
    vals = lut[codes.to(torch.long)].reshape(m, k // 16, 16)
    eff_scale = bscale_fp8.to(torch.float32) * g_scale.unsqueeze(-1)
    w_deq = (vals * eff_scale.unsqueeze(-1)).reshape(m, k)
    return codes, w_deq


def quantize_nvfp4_g16_packed_verify(w: torch.Tensor, verify_roundtrip: bool = True) -> tuple[torch.Tensor, dict[str, Any]]:
    blob = pack_nvfp4_g16(w)
    codes_unp, w_deq = unpack_nvfp4_g16(blob)
    bit_mismatches = 0
    max_deq_diff = 0.0
    if verify_roundtrip:
        bit_mismatches = int((codes_unp != blob["codes4_ref"]).sum().item())
        lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=w.device)
        eff_scale = blob["bscale_fp8"].to(torch.float32) * blob["g_scale_f32"].unsqueeze(-1)
        w_ref = (lut[blob["codes4_ref"].to(torch.long)].reshape(blob["shape"][0], blob["shape"][1] // 16, 16) * eff_scale.unsqueeze(-1)).reshape(blob["shape"])
        max_deq_diff = float((w_deq - w_ref).abs().max().item())
        require(bit_mismatches == 0, "NVFP4_BIT_MISMATCH", f"NVFP4 bit mismatches={bit_mismatches}")
        require(max_deq_diff == 0.0, "NVFP4_DEQ_DIFF", f"NVFP4 dequant diff={max_deq_diff}")
    meta = {
        "format": "nvfp4_g16_packed",
        "bpw": 4.50,
        "packed_bytes": int(blob["packed_u8"].numel() + blob["bscale_fp8"].numel() + blob["g_scale_f32"].numel() * 4),
        "raw_bf16_bytes": int(w.numel() * 2),
        "bit_mismatches": bit_mismatches,
        "max_dequant_diff": max_deq_diff,
    }
    return w_deq, meta


def apply_packed_quant(w: torch.Tensor, qname: str, verify_roundtrip: bool = True) -> tuple[torch.Tensor, dict[str, Any]]:
    if qname == "int4_g64":
        return quantize_int4_g64_packed_verify(w, verify_roundtrip=verify_roundtrip)
    if qname == "nvfp4_g16":
        return quantize_nvfp4_g16_packed_verify(w, verify_roundtrip=verify_roundtrip)
    raise RuntimeError(f"[UNKNOWN_QNAME] Unsupported packed format {qname!r}")


# ---------------------------------------------------------------------------
# Block-64 Orthogonal Transform Helpers & Cholesky ActGram-EF (Zero-Permutation)
# ---------------------------------------------------------------------------

def rot64(w: torch.Tensor, u64_t: torch.Tensor) -> torch.Tensor:
    m, k = int(w.shape[0]), int(w.shape[1])
    require(k % 64 == 0, "ROT64_K", f"K={k} not divisible by 64")
    return (w.reshape(m, k // 64, 64) @ u64_t).reshape(m, k)


def unrot64(w: torch.Tensor, u64: torch.Tensor, wrong_inv: bool = False) -> torch.Tensor:
    m, k = int(w.shape[0]), int(w.shape[1])
    if wrong_inv:
        # Deliberate wrong permutation/transpose R5 control
        u_bad = torch.roll(u64, shifts=1, dims=0)
        return (w.reshape(m, k // 64, 64) @ u_bad).reshape(m, k)
    return (w.reshape(m, k // 64, 64) @ u64).reshape(m, k)


def actgram_ef_packed_quant(
    w_f32: torch.Tensor,
    x_cal_f32: torch.Tensor,
    u64: torch.Tensor,
    qname: str,
    damp_frac: float = 0.05,
    block_size: int = 64,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Zero-permutation Cholesky Activation-Gram Error Feedback (ActGram-EF)
    in the rotated basis `U_64` / `I_4 (x) Had.16.3`, using TRUE bit-packed quant!

    Runs exact GPTQ/OBQ column-by-column Cholesky error feedback inside each
    block_size=64 block (updating remaining columns via U_inv = chol(H^{-1}, upper=True)),
    using fixed per-group scales matching INT4_g64 (group=64) / NVFP4_g16 (group=16),
    then packs & roundtrip-verifies the resulting rotated matrix through the TRUE
    bit-level packer (`pack_int4_g64` / `pack_nvfp4_g16`)!
    """
    m, k = int(w_f32.shape[0]), int(w_f32.shape[1])
    require(k % 64 == 0 and block_size % 64 == 0, "ACTGRAM_K", f"K={k}, block_size={block_size}")
    dev = w_f32.device

    # Rotate weights and calibration activations into exact orthogonal basis U
    w_rot = rot64(w_f32, u64.T).clone()
    x_rot = rot64(x_cal_f32, u64.T)
    n_tok = max(int(x_rot.shape[0]), 1)

    # Regularized Activation Gram matrix H = (X_rot^T X_rot) / N + damp * mean(diag) * I in FP64
    h_mat = (x_rot.to(torch.float64).T @ x_rot.to(torch.float64)) / float(n_tok)
    diag_mean = float(torch.diagonal(h_mat).mean().item())
    damp = max(damp_frac * max(diag_mean, 1e-12), 1e-6)
    idx = torch.arange(k, device=dev)
    h_mat[idx, idx] += damp
    # Upper-triangular Cholesky of H^{-1}: H^{-1} = U^T U (exact OBQ/GPTQ factor!)
    chol_h = torch.linalg.cholesky(h_mat)
    h_inv = torch.cholesky_inverse(chol_h)
    u_inv = torch.linalg.cholesky(h_inv, upper=True).to(torch.float32)

    q_rot = torch.empty_like(w_rot)
    lut_fp4 = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=dev)
    row_amax_all = w_rot.abs().amax(dim=-1, keepdim=True)
    g_scale_all = torch.clamp(row_amax_all / (6.0 * 240.0), min=1e-12).squeeze(-1)

    for i1 in range(0, k, block_size):
        i2 = min(i1 + block_size, k)
        cnt = i2 - i1
        w_blk = w_rot[:, i1:i2].clone()
        q_blk = torch.empty_like(w_blk)
        err_blk = torch.empty_like(w_blk)
        u_bb = u_inv[i1:i2, i1:i2]

        # Precompute exact group scales for this 64-col block
        if qname == "int4_g64":
            sc_g = torch.clamp(w_blk.abs().amax(dim=-1) / 7.0, min=1e-8).to(torch.float16).to(torch.float32)
        else:
            # 4 sub-groups of 16 for NVFP4_g16
            sc_sub = []
            for sg in range(4):
                blk_am = w_blk[:, sg * 16 : (sg + 1) * 16].abs().amax(dim=-1)
                raw_bs = torch.clamp(blk_am / (6.0 * g_scale_all), min=1.0 / 512.0, max=448.0).to(torch.float8_e4m3fn)
                sc_sub.append((raw_bs.to(torch.float32) * g_scale_all).clamp(min=1e-30))

        for j in range(cnt):
            wj = w_blk[:, j]
            if qname == "int4_g64":
                qj = torch.clamp(torch.round(wj / sc_g), -7.0, 7.0) * sc_g
            else:
                sc16 = sc_sub[j // 16]
                yn = wj / sc16
                sb = (yn < 0).to(torch.long) << 3
                ay = yn.abs()
                mc = torch.zeros_like(sb)
                for c_idx, mid in enumerate(FP4_E2M1_MIDPOINTS, start=1):
                    mc = torch.where(ay >= mid, torch.full_like(mc, c_idx), mc)
                qj = lut_fp4[sb | mc] * sc16
            q_blk[:, j] = qj
            dj = max(float(u_bb[j, j].item()), 1e-12)
            ej = (wj - qj) / dj
            err_blk[:, j] = ej
            if j + 1 < cnt:
                w_blk[:, j + 1 :] -= ej.unsqueeze(1) * u_bb[j, j + 1 :].unsqueeze(0)

        q_rot[:, i1:i2] = q_blk
        if i2 < k:
            w_rot[:, i2:] -= err_blk @ u_inv[i1:i2, i2:]

    # Final TRUE bit-level pack + unpack roundtrip verification on q_rot!
    q_rot_packed, qm = apply_packed_quant(q_rot, qname, verify_roundtrip=True)
    w_eff = unrot64(q_rot_packed, u64)
    return w_eff, {
        "method": "actgram_ef_packed",
        "qname": qname,
        "bit_mismatches": int(qm["bit_mismatches"]),
        "max_dequant_diff": float(qm["max_dequant_diff"]),
        "damp": nz(damp, 9),
    }


# ---------------------------------------------------------------------------
# LIVE Non-Dead Sinkhorn-JVP: (1) Two-Sided Bilinear Balancing, (2) Exact Entropic OT
# ---------------------------------------------------------------------------

def compute_sinkhorn_jvp_bilinear(
    w_f32: torch.Tensor,
    sigma_in: torch.Tensor,
    h_out: torch.Tensor,
    iters: int = 20,
    max_ratio: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """LIVE two-sided Sinkhorn-JVP balancing for bilinear pairs (e.g. up->down, V->O).

    Computes positive diagonal scalings (L, R) balancing A = W^2 against input covariance
    sigma_in and downstream JVP sensitivity h_out, and asserts non-trivial scaling!
    """
    a_mat = torch.clamp(w_f32.to(torch.float64).pow(2), min=1e-30)
    s_in = torch.clamp(sigma_in.to(torch.float64), min=1e-30)
    h_o = torch.clamp(h_out.to(torch.float64), min=1e-30)
    m, n = int(a_mat.shape[0]), int(a_mat.shape[1])
    u = torch.ones(m, device=a_mat.device, dtype=torch.float64)
    v = torch.ones(n, device=a_mat.device, dtype=torch.float64)
    prev_diff = 0.0
    for _ in range(iters):
        av = torch.clamp(a_mat @ v, min=1e-30)
        u_new = torch.sqrt(h_o / av)
        u_new = u_new / torch.exp(torch.log(torch.clamp(u_new, min=1e-30)).mean())
        atu = torch.clamp(a_mat.T @ u_new, min=1e-30)
        v_new = torch.sqrt(s_in / atu)
        v_new = v_new / torch.exp(torch.log(torch.clamp(v_new, min=1e-30)).mean())
        prev_diff = float(((u_new - u).abs().max() + (v_new - v).abs().max()).item())
        u, v = u_new, v_new

    l_scale = torch.clamp(torch.sqrt(u), min=1.0 / max_ratio, max=max_ratio).to(torch.float32)
    r_scale = torch.clamp(torch.sqrt(v), min=1.0 / max_ratio, max=max_ratio).to(torch.float32)
    dev_l = float((l_scale - 1.0).abs().max().item())
    dev_r = float((r_scale - 1.0).abs().max().item())
    return l_scale, r_scale, {
        "iters": int(iters),
        "conv_diff": nz(prev_diff, 8),
        "max_dev_l_from_1": nz(dev_l, 6),
        "max_dev_r_from_1": nz(dev_r, 6),
        "non_identity": bool(max(dev_l, dev_r) > 1e-4),
    }


def compute_sinkhorn_jvp_ot(
    cost_mat: torch.Tensor,
    eps: float = 0.05,
    iters: int = 400,
    tol: float = 1e-9,
    tangent_cost: torch.Tensor | None = None,
    relative_eps: bool = True,
) -> dict[str, Any]:
    """LIVE Log-Domain Entropic Optimal Transport + Envelope-Theorem Directional Derivative.

    Solves min_{P in U(a,b)} <C, P> + eps_eff * KL(P || a b^T) in FP64 log-domain for
    numerical stability, logs the fixed-eps envelope-theorem directional derivative <P*, dC>
    (exact when median(C) <= 1 so d(eps_eff)/dC = 0; archived diagnostic only), and verifies P* != I/n.
    """
    c_mat = cost_mat.to(torch.float64)
    n, m = int(c_mat.shape[0]), int(c_mat.shape[1])
    dev = c_mat.device
    log_a = torch.full((n,), -math.log(float(n)), dtype=torch.float64, device=dev)
    log_b = torch.full((m,), -math.log(float(m)), dtype=torch.float64, device=dev)
    eps_f = float(eps)
    require(eps_f > 0.0, "BAD_SINKHORN_EPS", f"eps={eps_f}")

    c_scale = max(float(torch.median(c_mat).item()), 1e-6) if relative_eps else 1.0
    eps_eff = eps_f * max(c_scale, 1.0)
    f_pot = torch.zeros(n, dtype=torch.float64, device=dev)
    g_pot = torch.zeros(m, dtype=torch.float64, device=dev)
    k_log = -c_mat / eps_eff

    marg_err = 1.0
    iters_used = 0
    for it in range(1, iters + 1):
        f_pot = eps_eff * (log_a - torch.logsumexp(k_log + g_pot[None, :] / eps_eff, dim=1))
        g_pot = eps_eff * (log_b - torch.logsumexp(k_log + f_pot[:, None] / eps_eff, dim=0))
        iters_used = it
        if it % 10 == 0 or it == iters:
            log_p = k_log + (f_pot[:, None] + g_pot[None, :]) / eps_eff
            p_cur = torch.exp(log_p)
            err_r = float((p_cur.sum(dim=1) - (1.0 / float(n))).abs().max().item())
            err_c = float((p_cur.sum(dim=0) - (1.0 / float(m))).abs().max().item())
            marg_err = max(err_r, err_c)
            if marg_err < tol:
                break

    log_p = k_log + (f_pot[:, None] + g_pot[None, :]) / eps_eff
    p_star = torch.exp(log_p)
    err_r = float((p_star.sum(dim=1) - (1.0 / float(n))).abs().max().item())
    err_c = float((p_star.sum(dim=0) - (1.0 / float(m))).abs().max().item())
    marg_err = max(err_r, err_c)

    ot_cost = float((p_star * c_mat).sum().item())
    # Frobenius deviation from uniform-diagonal identity I/n (when square) or uniform 1/(nm)
    if n == m:
        eye_n = torch.eye(n, dtype=torch.float64, device=dev) / float(n)
        frob_dev_from_id = float(torch.linalg.norm(p_star - eye_n, ord="fro").item())
        diag_mass = float(torch.diagonal(p_star).sum().item())
    else:
        unif = torch.full((n, m), 1.0 / float(n * m), dtype=torch.float64, device=dev)
        frob_dev_from_id = float(torch.linalg.norm(p_star - unif, ord="fro").item())
        diag_mass = 0.0

    # Fixed-eps Envelope-Theorem directional derivative <P*, dC> (exact when median(C) <= 1; diagnostic only)
    if tangent_cost is None:
        dc = c_mat - c_mat.mean()
    else:
        dc = tangent_cost.to(torch.float64)
    jvp_envelope = float((p_star * dc).sum().item())

    return {
        "P": p_star,
        "ot_cost": ot_cost,
        "ot_w2": math.sqrt(max(ot_cost, 0.0)),
        "marginal_err": marg_err,
        "iters_used": int(iters_used),
        "frob_dev_from_id": frob_dev_from_id,
        "diag_mass": diag_mass,
        "jvp_envelope": jvp_envelope,
        "non_identity_verified": bool(frob_dev_from_id > 1e-3),
    }


def compute_sinkhorn_divergence_w2(x: torch.Tensor, y: torch.Tensor, eps: float = 0.05, iters: int = 400) -> dict[str, Any]:
    """Primal Sinkhorn Divergence S_eps(x, y) = max(OT(x,y) - 0.5*OT(x,x) - 0.5*OT(y,y), 0).

    Note: calls compute_sinkhorn_jvp_ot with default relative_eps=True, so each term uses its
    own adaptive eps_eff = eps * max(median(C), 1.0) rather than a single shared epsilon.
    """
    xf = x.to(torch.float64)
    yf = y.to(torch.float64)
    if xf.ndim == 1:
        xf = xf.unsqueeze(-1)
    if yf.ndim == 1:
        yf = yf.unsqueeze(-1)
    c_xy = torch.cdist(xf, yf, p=2.0).pow(2)
    c_xx = torch.cdist(xf, xf, p=2.0).pow(2)
    c_yy = torch.cdist(yf, yf, p=2.0).pow(2)
    r_xy = compute_sinkhorn_jvp_ot(c_xy, eps=eps, iters=iters)
    r_xx = compute_sinkhorn_jvp_ot(c_xx, eps=eps, iters=iters)
    r_yy = compute_sinkhorn_jvp_ot(c_yy, eps=eps, iters=iters)
    s_div = max(r_xy["ot_cost"] - 0.5 * r_xx["ot_cost"] - 0.5 * r_yy["ot_cost"], 0.0)
    return {
        "sinkhorn_div_sq": nz(s_div, 8),
        "sinkhorn_w2": nz(math.sqrt(s_div), 6),
        "raw_ot_w2": nz(r_xy["ot_w2"], 6),
        "marginal_err": nz(max(r_xy["marginal_err"], r_xx["marginal_err"], r_yy["marginal_err"]), 10),
        "frob_dev_from_id": nz(r_xy["frob_dev_from_id"], 6),
        "diag_mass": nz(r_xy["diag_mass"], 6),
        "jvp_envelope": nz(r_xy["jvp_envelope"], 6),
        "non_identity_verified": bool(r_xy["non_identity_verified"]),
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_core_cpu_selftest() -> dict[str, Any]:
    """Local CPU self-test (ZERO GPU) verifying every core primitive."""
    # 1. bent4 flat spectrum & RM(1,4) maximal distance d=6
    b4 = bent4_bits_list()
    mask_u16 = bent4_bitmask_u16()
    require(mask_u16 == 0x7888, "BENT4_MASK", f"Expected 0x7888, got {hex(mask_u16)}")
    s_b4 = np.array([(-1 if bit else 1) for bit in b4], dtype=np.int64)
    w_b4 = build_walsh_int_np(16) @ s_b4
    require(all(abs(int(v)) == 4 for v in w_b4), "BENT4_SPEC", f"Non-flat spectrum: {w_b4.tolist()}")
    rm14 = build_rm14_codewords_bits()
    dists = sorted({int(np.sum(cw != np.array(b4, dtype=np.int64))) for cw in rm14})
    require(dists == [6, 10], "BENT4_RM14_DIST", f"Expected [6, 10], got {dists}")

    # 2. Orthogonal transforms check
    for name, mat in [
        ("u64", build_walsh_np(64)),
        ("u64_bent4", build_u64_bent4_np()),
        ("u64_bent6", build_u64_bent6_np()),
        ("i4_had163", build_i4_had163_np()),
    ]:
        err = float(np.max(np.abs(mat.T @ mat - np.eye(64))))
        require(err < 1e-13, "ORTHO_FAIL", f"{name} err={err}")

    # 3. TRUE bit-packed INT4_g64 & NVFP4_g16 roundtrip
    gen = torch.Generator(device="cpu").manual_seed(20261204)
    w = torch.randn((128, 256), generator=gen, dtype=torch.float32)
    w[:, 7] *= 18.0  # outlier channel
    w_i4, m_i4 = quantize_int4_g64_packed_verify(w, verify_roundtrip=True)
    w_fp4, m_fp4 = quantize_nvfp4_g16_packed_verify(w, verify_roundtrip=True)
    require(m_i4["bit_mismatches"] == 0 and m_fp4["bit_mismatches"] == 0, "PACK_FAIL", "Bit mismatch")
    require(m_i4["packed_bytes"] < m_i4["raw_bf16_bytes"], "INT4_SIZE", "Not compressed")
    require(m_fp4["packed_bytes"] < m_fp4["raw_bf16_bytes"], "NVFP4_SIZE", "Not compressed")

    # 4. ActGram-EF Cholesky packed check
    x_cal = torch.randn((512, 256), generator=gen, dtype=torch.float32)
    x_cal[:, 7] *= 9.0
    u64_t = torch.from_numpy(build_walsh_np(64)).to(torch.float32)
    w_ef, m_ef = actgram_ef_packed_quant(w, x_cal, u64_t, "int4_g64")
    require(m_ef["bit_mismatches"] == 0, "EF_PACK_FAIL", "ActGram-EF mismatch")
    err_plain = float(((x_cal @ (w_i4 - w).T).pow(2).sum()).item())
    err_ef = float(((x_cal @ (w_ef - w).T).pow(2).sum()).item())
    require(err_ef < err_plain, "EF_NO_GAIN", f"ActGram-EF err={err_ef} >= plain={err_plain}")

    # 5. Live Sinkhorn-JVP bilinear & entropic OT non-identity check
    sig = x_cal.pow(2).mean(dim=0)
    h_out = torch.linspace(1.0, 20.0, 128, dtype=torch.float32)
    l_s, r_s, sk_bi = compute_sinkhorn_jvp_bilinear(w, sig, h_out, iters=20)
    require(sk_bi["non_identity"] and float(l_s.min().item()) > 0.0 and float(r_s.min().item()) > 0.0, "SK_BI_DEAD", str(sk_bi))

    pts_a = torch.randn((32, 8), generator=gen, dtype=torch.float64)
    perm_b = torch.randperm(32, generator=gen)
    pts_b = (pts_a + 0.5 + 0.3 * torch.randn((32, 8), generator=gen, dtype=torch.float64))[perm_b]
    sk_ot = compute_sinkhorn_divergence_w2(pts_a, pts_b, eps=1.0, iters=400)
    require(sk_ot["non_identity_verified"] and sk_ot["marginal_err"] < 1e-6, "SK_OT_FAIL", str(sk_ot))

    return {
        "core_cpu_selftest_pass": True,
        "bent4_bitmask_hex": hex(mask_u16),
        "bent4_rm14_dists": dists,
        "int4_packed_bytes": m_i4["packed_bytes"],
        "nvfp4_packed_bytes": m_fp4["packed_bytes"],
        "actgram_ef_err_ratio": nz(err_ef / max(err_plain, 1e-30), 4),
        "sinkhorn_bilinear_dev": max(sk_bi["max_dev_l_from_1"], sk_bi["max_dev_r_from_1"]),
        "sinkhorn_ot_frob_dev_from_id": sk_ot["frob_dev_from_id"],
        "sinkhorn_ot_w2": sk_ot["sinkhorn_w2"],
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_core_cpu_selftest(), indent=2))
