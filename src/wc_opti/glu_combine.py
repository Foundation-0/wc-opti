# SPDX-License-Identifier: Apache-2.0
"""1-GEMM [gate|up] fusion (#267) & fused softcapped SwiGLU / GeGLU operators."""
from __future__ import annotations

import math, os
from typing import Any

try:
    import torch, torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = F = None  # type: ignore[assignment]
try:
    import triton, triton.language as tl
    from triton.language.extra.libdevice import tanh as _tl_tanh
except ImportError:  # pragma: no cover
    triton = tl = _tl_tanh = None  # type: ignore[assignment]


def _softcap_enabled() -> bool:
    return os.environ.get("HALO_OPT_GLU_SOFTCAP", "1").strip().lower() not in ("0", "false", "off")


def deinterleave_concat_gate_up(interleaved: Any) -> Any:
    """One-time adoption: [g0,u0,g1,u1,...] -> contiguous [all_gate | all_up]."""
    if torch is not None and isinstance(interleaved, torch.Tensor):
        if interleaved.shape[-1] % 2 != 0:
            raise ValueError(f"Expected even last dim, got {interleaved.shape[-1]}")
        return torch.cat((interleaved[..., ::2], interleaved[..., 1::2]), dim=-1).contiguous()
    if len(interleaved) % 2 != 0:
        raise ValueError(f"Expected even length, got {len(interleaved)}")
    return list(interleaved[0::2]) + list(interleaved[1::2])


def softcapped_silu_scalar(gate: float, up: float, gate_cap: float = 4.0, up_cap: float = 25.0) -> float:
    """Exact Inkling2SoftcappedSwiGLU scalar: softcap(g, cg) * sigmoid(g) * softcap(u, cu)."""
    if gate_cap <= 0.0 or up_cap <= 0.0:
        raise ValueError("Softcap bounds must be strictly positive")
    sig = 1.0 / (1.0 + math.exp(-gate)) if gate >= 0.0 else math.exp(gate) / (1.0 + math.exp(gate))
    return (gate_cap * math.tanh(gate / gate_cap)) * sig * (up_cap * math.tanh(up / up_cap))


def softcapped_silu_grad_scalar(
    gate: float, up: float, dout: float, gate_cap: float = 4.0, up_cap: float = 25.0
) -> tuple[float, float]:
    """Exact closed-form analytic derivatives (dgate, dup) for Inkling2SoftcappedSwiGLU."""
    tg, tu = math.tanh(gate / gate_cap), math.tanh(up / up_cap)
    scg, scu = gate_cap * tg, up_cap * tu
    sg = 1.0 / (1.0 + math.exp(-gate)) if gate >= 0.0 else math.exp(gate) / (1.0 + math.exp(gate))
    return dout * scu * sg * ((1.0 - tg * tg) + scg * (1.0 - sg)), dout * (scg * sg) * (1.0 - tu * tu)


if triton is not None:
    @triton.jit(do_not_specialize=["n_rows"])
    def _softcapped_silu_fwd_kernel(
        gu_ptr, out_ptr, n_rows, width, stride_gu, gate_cap, up_cap, BLOCK_M: tl.constexpr, ROWS: tl.constexpr
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        cmask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = cmask & (row < n_rows)
            base = gu_ptr + row * stride_gu
            g = tl.load(base + cols, mask=mask).to(tl.float32)
            u = tl.load(base + width + cols, mask=mask).to(tl.float32)
            tl.store(out_ptr + row * width + cols, (gate_cap * _tl_tanh(g / gate_cap)) * tl.sigmoid(g) * (up_cap * _tl_tanh(u / up_cap)), mask=mask)

    @triton.jit(do_not_specialize=["n_rows"])
    def _softcapped_silu_bwd_kernel(
        gu_ptr, dout_ptr, dgu_ptr, n_rows, width, stride_gu, gate_cap, up_cap, BLOCK_M: tl.constexpr, ROWS: tl.constexpr
    ):
        row0 = tl.program_id(0).to(tl.int64) * ROWS
        cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        cmask = cols < width
        for r in tl.static_range(ROWS):
            row = row0 + r
            mask = cmask & (row < n_rows)
            base, dbase = gu_ptr + row * stride_gu, dgu_ptr + row * (2 * width)
            g = tl.load(base + cols, mask=mask).to(tl.float32)
            u = tl.load(base + width + cols, mask=mask).to(tl.float32)
            do = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
            tg, tu, sg = _tl_tanh(g / gate_cap), _tl_tanh(u / up_cap), tl.sigmoid(g)
            scg, scu = gate_cap * tg, up_cap * tu
            tl.store(dbase + cols, do * scu * sg * ((1.0 - tg * tg) + scg * (1.0 - sg)), mask=mask)
            tl.store(dbase + width + cols, do * (scg * sg) * (1.0 - tu * tu), mask=mask)


def softcapped_silu_eager(gate: Any, up: Any, gate_cap: float = 4.0, up_cap: float = 25.0) -> Any:
    """Reference FP32 Inkling2SoftcappedSwiGLU matching halo v1.3.0 semantics."""
    if torch is None:
        raise RuntimeError("PyTorch is required for tensor softcapped_silu_eager")
    g, u = gate.float(), up.float()
    return ((gate_cap * torch.tanh(g / gate_cap)) * torch.sigmoid(g) * (up_cap * torch.tanh(u / up_cap))).to(gate.dtype)


if torch is not None:
    class _SoftcappedSwiGLUPackedFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
            shape, width = gate_up.shape, gate_up.shape[-1] // 2
            rows2d = gate_up.contiguous().view(-1, 2 * width)
            ctx.save_for_backward(rows2d)
            ctx.caps, ctx.shape = (gate_cap, up_cap), shape
            if rows2d.is_cuda and triton is not None and rows2d.shape[0] > 0:
                n_rows, bm, rows = rows2d.shape[0], (1024 if width <= 1024 else 512), (4 if width <= 1024 else 8)
                out = torch.empty((n_rows, width), device=rows2d.device, dtype=rows2d.dtype)
                _softcapped_silu_fwd_kernel[(triton.cdiv(n_rows, rows), triton.cdiv(width, bm))](
                    rows2d, out, n_rows, width, rows2d.stride(0), gate_cap, up_cap, BLOCK_M=bm, ROWS=rows)
                return out.view(*shape[:-1], width)
            return softcapped_silu_eager(rows2d[:, :width], rows2d[:, width:], gate_cap, up_cap).view(*shape[:-1], width)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
            (rows2d,), (gate_cap, up_cap) = ctx.saved_tensors, ctx.caps
            n_rows, width = rows2d.shape[0], rows2d.shape[1] // 2
            dout2d = grad_out.contiguous().view(n_rows, width)
            if rows2d.is_cuda and triton is not None and n_rows > 0:
                dgu, bm, rows = torch.empty_like(rows2d), (1024 if width <= 1024 else 512), (4 if width <= 1024 else 8)
                _softcapped_silu_bwd_kernel[(triton.cdiv(n_rows, rows), triton.cdiv(width, bm))](
                    rows2d, dout2d, dgu, n_rows, width, rows2d.stride(0), gate_cap, up_cap, BLOCK_M=bm, ROWS=rows)
                return dgu.view(ctx.shape), None, None
            g, u, do = rows2d[:, :width].float(), rows2d[:, width:].float(), dout2d.float()
            tg, tu, sg = torch.tanh(g / gate_cap), torch.tanh(u / up_cap), torch.sigmoid(g)
            scg, scu = gate_cap * tg, up_cap * tu
            dg, du = do * scu * sg * ((1.0 - tg * tg) + scg * (1.0 - sg)), do * (scg * sg) * (1.0 - tu * tu)
            return torch.cat((dg, du), dim=-1).to(rows2d.dtype).view(ctx.shape), None, None


def softcapped_silu_packed(gate_up: Any, gate_cap: float = 4.0, up_cap: float = 25.0) -> Any:
    """Packed [gate|up] Inkling-2 SwiGLU saving only raw gate_up for backward."""
    if torch is None:
        raise RuntimeError("PyTorch is required for tensor softcapped_silu_packed")
    if _softcap_enabled():
        return _SoftcappedSwiGLUPackedFn.apply(gate_up, float(gate_cap), float(up_cap))
    return softcapped_silu_eager(*gate_up.chunk(2, dim=-1), gate_cap, up_cap)


def gptoss_glu_packed(gate_up: Any, alpha: float = 1.702, limit: float = 7.0) -> Any:
    """Packed [gate|up] GptOss clamped SwiGLU paired with 1-GEMM adoption (#267)."""
    gate, up = gate_up.chunk(2, dim=-1)
    g = gate.clamp(max=limit)
    return (up.clamp(min=-limit, max=limit) + 1.0) * (g * torch.sigmoid(g * alpha))


def geglu_tanh_packed(gate_up: Any) -> Any:
    """Packed [gate|up] tanh-GeGLU matching Gemma 4 expert activations."""
    gate, up = gate_up.chunk(2, dim=-1)
    return F.gelu(gate, approximate="tanh") * up
