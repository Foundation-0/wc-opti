# SPDX-License-Identifier: Apache-2.0
"""P2a K%128==0 NVFP4/MXFP8 dequantizer curing HALO's K=1152 eager fallback."""
from __future__ import annotations

import os
from typing import Any
import torch

E8M0_BIAS, E8M0_NAN = 127, 255
_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_BLOCK_SIZE = {"nvfp4": 16, "mxfp8": 32}

try:
    import triton, triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None  # type: ignore[assignment]

if triton is not None:
    @triton.jit
    def _mul_rn(a, b):
        return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _pow2_f32(exp_i32):
        return tl.where(exp_i32 == -127, 0x00400000, (exp_i32 + 127) << 23).to(tl.float32, bitcast=True)

    @triton.jit
    def _e2m1_decode(code):
        mag = code & 7
        exp, mant = mag >> 1, (mag & 1).to(tl.float32)
        val = tl.where(exp == 0, mant * 0.5, (1.0 + mant * 0.5) * _pow2_f32(exp - 1))
        return val * tl.where(code >= 8, -1.0, 1.0)

    @triton.jit(do_not_specialize=["rows_per_scale"], do_not_specialize_on_alignment=["global_ptr"])
    def _nvfp4_bank_k128_kernel(data_ptr, scales_ptr, global_ptr, out_ptr, rows_per_scale, K: tl.constexpr, BLOCK_K: tl.constexpr):
        row, col0 = tl.program_id(0).to(tl.int64), tl.program_id(1) * BLOCK_K
        packed = tl.load(data_ptr + row * (K // 2) + col0 // 2 + tl.arange(0, BLOCK_K // 2)).to(tl.int32)
        elems = tl.reshape(tl.join(_e2m1_decode(packed & 0x0F), _e2m1_decode(packed >> 4)), [BLOCK_K // 16, 16])
        scales = tl.load(scales_ptr + row * (K // 16) + col0 // 16 + tl.arange(0, BLOCK_K // 16)).to(tl.float32)
        scales = _mul_rn(scales, tl.load(global_ptr + row // rows_per_scale))
        tl.store(out_ptr + row * K + col0 + tl.arange(0, BLOCK_K), tl.reshape(_mul_rn(elems, scales[:, None]), [BLOCK_K]).to(tl.bfloat16))

    @triton.jit(do_not_specialize_on_alignment=["scales_ptr"])
    def _mxfp8_bank_k128_kernel(data_ptr, scales_ptr, out_ptr, K: tl.constexpr, BLOCK_K: tl.constexpr):
        row, col0 = tl.program_id(0).to(tl.int64), tl.program_id(1) * BLOCK_K
        elems = tl.load(data_ptr + row * K + col0 + tl.arange(0, BLOCK_K)).to(tl.float32)
        codes = tl.load(scales_ptr + row * (K // 32) + col0 // 32 + tl.arange(0, BLOCK_K // 32)).to(tl.int32)
        scales = tl.where(codes == 255, float("nan"), _pow2_f32(codes - 127))
        tl.store(out_ptr + row * K + col0 + tl.arange(0, BLOCK_K), tl.reshape(_mul_rn(tl.reshape(elems, [BLOCK_K // 32, 32]), scales[:, None]), [BLOCK_K]).to(tl.bfloat16))

def select_dequant_block_k(in_features: int, quant_format: str = "nvfp4") -> int:
    """Choose fused Triton tile width: 256 if 256|K, 128 if 128|K (cures K=1152=9*128)."""
    if type(in_features) is not int or in_features <= 0 or quant_format not in _BLOCK_SIZE:
        raise ValueError(f"Invalid in_features={in_features!r} or quant_format={quant_format!r}")
    if in_features % 256 == 0:
        return 256
    if in_features % 128 == 0:
        return 128
    raise ValueError(f"K={in_features} is not divisible by 128 (required for fused K128/K256 path)")

def supports_fused_dequant_k128(data: torch.Tensor, in_features: int) -> bool:
    """True on CUDA when K % 128 == 0 (adds K=1152 = 9*128 to upstream K % 256 == 0)."""
    return bool(data.is_cuda and type(in_features) is int and in_features > 0 and in_features % 128 == 0)

def _validate_bank(data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None, quant_format: str) -> tuple[int, int, int, int]:
    if quant_format not in _BLOCK_SIZE or data.ndim != 3:
        raise ValueError(f"Expected 3D [E, N, K_packed] tensor and nvfp4/mxfp8, got {quant_format!r}, shape={tuple(data.shape)}")
    num_e, out_n, packed_k = (int(d) for d in data.shape)
    in_k, blk = packed_k * (2 if quant_format == "nvfp4" else 1), _BLOCK_SIZE[quant_format]
    if in_k <= 0 or in_k % blk != 0 or tuple(scales.shape) != (num_e, out_n, in_k // blk):
        raise ValueError(f"Invalid K={in_k} or scales shape {tuple(scales.shape)} for {quant_format}")
    if quant_format == "nvfp4":
        if global_scale is None or global_scale.shape[:1] != (num_e,) or global_scale.ndim not in (1, 2):
            raise ValueError("NVFP4 requires global_scale of shape [E] or [E, G]")
        groups = int(global_scale.shape[1]) if global_scale.ndim == 2 else 1
        if groups <= 0 or out_n % groups != 0:
            raise ValueError(f"NVFP4 global_scale groups={groups} must divide N={out_n}")
        return num_e, out_n, in_k, groups
    if global_scale is not None:
        raise ValueError("MXFP8 forbids global_scale")
    return num_e, out_n, in_k, 1

def dequantize_bank_tiled_cpu(
    data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None, quant_format: str, *,
    block_k: int | None = None, out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact K-tiled (256/128 or padded-128) CPU/reference NVFP4/MXFP8 bank dequant (Delta=0)."""
    num_e, out_n, in_k, groups = _validate_bank(data, scales, global_scale, quant_format)
    blk = _BLOCK_SIZE[quant_format]
    tile_k = select_dequant_block_k(in_k, quant_format) if (block_k is None and in_k % 128 == 0) else (128 if block_k is None else int(block_k))
    if tile_k <= 0 or tile_k % blk != 0:
        raise ValueError(f"block_k={tile_k} must be a positive multiple of {blk}")
    pad_k = ((in_k + tile_k - 1) // tile_k) * tile_k
    out = torch.empty((num_e, out_n, in_k), dtype=out_dtype, device=data.device)
    if quant_format == "nvfp4":
        lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=data.device)
        gs = global_scale.float().reshape(num_e, groups, 1).repeat_interleave(out_n // groups, dim=1)  # type: ignore[union-attr]
        for k0 in range(0, pad_k, tile_k):
            k1 = min(k0 + tile_k, in_k)
            w = k1 - k0
            p_sl = data[:, :, k0 // 2 : k1 // 2].to(torch.int64)
            el = torch.stack((lut[p_sl & 0x0F], lut[(p_sl >> 4) & 0x0F]), dim=-1).reshape(num_e, out_n, w // 16, 16)
            sc = scales[:, :, k0 // 16 : k1 // 16].float() * gs
            out[:, :, k0:k1] = (el * sc.unsqueeze(-1)).reshape(num_e, out_n, w).to(out_dtype)
        return out
    for k0 in range(0, pad_k, tile_k):
        k1 = min(k0 + tile_k, in_k)
        w = k1 - k0
        el = data[:, :, k0:k1].float().reshape(num_e, out_n, w // 32, 32)
        codes = scales[:, :, k0 // 32 : k1 // 32].to(torch.int32)
        sc = torch.where(codes == E8M0_NAN, torch.tensor(float("nan"), device=data.device), torch.ldexp(torch.ones_like(codes, dtype=torch.float32), codes - E8M0_BIAS))
        out[:, :, k0:k1] = (el * sc.unsqueeze(-1)).reshape(num_e, out_n, w).to(out_dtype)
    return out

def dequantize_bank_k128(
    data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None, quant_format: str, *, out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dispatch CUDA K%128==0 banks to fused Triton (BLOCK_K=256|128); exact tiled fallback otherwise."""
    num_e, out_n, in_k, groups = _validate_bank(data, scales, global_scale, quant_format)
    if supports_fused_dequant_k128(data, in_k) and triton is not None and out_dtype == torch.bfloat16:
        block_k = select_dequant_block_k(in_k, quant_format)
        out = torch.empty((num_e, out_n, in_k), dtype=torch.bfloat16, device=data.device)
        grid = (num_e * out_n, in_k // block_k)
        if quant_format == "nvfp4":
            _nvfp4_bank_k128_kernel[grid](data.contiguous(), scales.contiguous(), global_scale.float().contiguous(), out, out_n // groups, K=in_k, BLOCK_K=block_k)  # type: ignore[union-attr]
        else:
            _mxfp8_bank_k128_kernel[grid](data.contiguous(), scales.contiguous(), out, K=in_k, BLOCK_K=block_k)
        return out
    return dequantize_bank_tiled_cpu(data, scales, global_scale, quant_format, out_dtype=out_dtype)

def maybe_patch_dequant_k128(dequant_mod: Any, frozen_mod: Any | None = None) -> bool:
    """Latch K%128==0 fused dequant into HALO dequant_triton/frozen_bank (cures K=1152 fallback)."""
    if os.environ.get("HALO_OPT_DEQUANT_K128", "1").strip().lower() in ("0", "false", "off", "no", ""):
        return False
    if getattr(dequant_mod, "_wc_opti_k128", False):
        return False
    dequant_mod.supports_fused_dequant, dequant_mod.dequantize_bank_triton = supports_fused_dequant_k128, dequantize_bank_k128
    dequant_mod._wc_opti_k128 = True
    if frozen_mod is not None:
        frozen_mod.supports_fused_dequant, frozen_mod.dequantize_bank_triton = supports_fused_dequant_k128, dequantize_bank_k128
    return True
