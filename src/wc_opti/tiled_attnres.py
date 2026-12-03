# SPDX-License-Identifier: Apache-2.0
"""P2b: Column-tiled Triton (+ exact CPU fallback) Inkling-2 AttnRes & MsgGate."""
from __future__ import annotations

import math, os
from typing import Any
import torch
from wc_opti.attnres_triton import attnres_triton_bwd, attnres_triton_fwd

try:
    import triton, triton.language as tl
    from triton.language.extra.libdevice import tanh as _tl_tanh
    from wc_opti.attnres_triton import _tiled_attnres_bwd_kernel, _tiled_attnres_fwd_kernel
except ImportError:  # pragma: no cover
    triton = tl = _tl_tanh = _tiled_attnres_fwd_kernel = _tiled_attnres_bwd_kernel = None  # type: ignore[assignment]

if triton is not None:
    @triton.jit(do_not_specialize=["n_elems"])
    def _tiled_msggate_fwd_kernel(h_ptr, m_ptr, fg_ptr, mg_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
        off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = off < n_elems
        h, m = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32), tl.load(m_ptr + off, mask=mask, other=0.0).to(tl.float32)
        fg, mg = _tl_tanh(tl.load(fg_ptr + off, mask=mask, other=0.0).to(tl.float32)), _tl_tanh(tl.load(mg_ptr + off, mask=mask, other=0.0).to(tl.float32))
        tl.store(out_ptr + off, (1.0 - fg) * h + mg * m, mask=mask)

    @triton.jit(do_not_specialize=["n_elems"])
    def _tiled_msggate_bwd_kernel(h_ptr, m_ptr, fg_ptr, mg_ptr, do_ptr, dh_ptr, dm_ptr, dfg_ptr, dmg_ptr, n_elems, BLOCK: tl.constexpr):
        off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = off < n_elems
        h, m, do = tl.load(h_ptr + off, mask=mask, other=0.0).to(tl.float32), tl.load(m_ptr + off, mask=mask, other=0.0).to(tl.float32), tl.load(do_ptr + off, mask=mask, other=0.0).to(tl.float32)
        fg, mg = _tl_tanh(tl.load(fg_ptr + off, mask=mask, other=0.0).to(tl.float32)), _tl_tanh(tl.load(mg_ptr + off, mask=mask, other=0.0).to(tl.float32))
        tl.store(dh_ptr + off, do * (1.0 - fg), mask=mask)
        tl.store(dm_ptr + off, do * mg, mask=mask)
        tl.store(dfg_ptr + off, -do * h * (1.0 - fg * fg), mask=mask)
        tl.store(dmg_ptr + off, do * m * (1.0 - mg * mg), mask=mask)

def attnres_min_tokens() -> int:
    return max(int(os.environ.get("HALO_OPT_ATTNRES_MIN_TOKENS", "0")), 0)

def attnres_eager(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, norm_weight: torch.Tensor | None = None, eps: float = 1e-6, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Reference eager FP32 Inkling-2 block attention residual (inkling2.py:48-60)."""
    stacked = torch.cat((block_states, partial.unsqueeze(-2)), dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps)
    if norm_weight is not None: normed = normed * norm_weight.float()
    weights = ((normed @ query.float().T) * (stacked.shape[-1] ** -0.5)).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ normed).to(block_states.dtype if out_dtype is None else out_dtype)

class _TiledAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, nw: torch.Tensor | None, eps: float, tile_n: int, out_dtype: torch.dtype) -> torch.Tensor:
        lead, k_prev, h_dim, q_dim = block_states.shape[:-2], block_states.shape[-2], block_states.shape[-1], query.shape[0]
        n_tok = math.prod(lead) if lead else 1
        ctx.save_for_backward(block_states, partial, query, *([nw] if nw is not None else []))
        ctx.meta = (eps, tile_n, lead, k_prev, h_dim, q_dim, nw is not None)
        b_flat, p_flat = block_states.reshape(n_tok, k_prev, h_dim), partial.reshape(n_tok, h_dim)
        if partial.is_cuda and triton is not None and n_tok > 0 and k_prev <= 31 and q_dim <= 16:
            return attnres_triton_fwd(b_flat, p_flat, query, nw, eps, out_dtype).view(*lead, q_dim, h_dim)
        qf, nwf, scale = query.float(), (None if nw is None else nw.float()), h_dim ** -0.5
        out = torch.empty((n_tok, q_dim, h_dim), device=partial.device, dtype=out_dtype)
        for t0 in range(0, n_tok, tile_n):
            t1 = min(t0 + tile_n, n_tok)
            s = torch.cat((b_flat[t0:t1], p_flat[t0:t1].unsqueeze(1)), dim=1).float()
            x = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
            if nwf is not None: x = x * nwf
            out[t0:t1] = (((x @ qf.T) * scale).softmax(dim=1).transpose(1, 2) @ x).to(out_dtype)
        return out.view(*lead, q_dim, h_dim)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        saved = ctx.saved_tensors
        block_states, partial, query = saved[0], saved[1], saved[2]
        eps, tile_n, lead, k_prev, h_dim, q_dim, has_nw = ctx.meta
        nw = saved[3] if has_nw else None
        n_tok, scale = (math.prod(lead) if lead else 1), h_dim ** -0.5
        b_flat, p_flat, dy_flat = block_states.reshape(n_tok, k_prev, h_dim), partial.reshape(n_tok, h_dim), grad_out.reshape(n_tok, q_dim, h_dim)
        if partial.is_cuda and triton is not None and n_tok > 0 and k_prev <= 31 and q_dim <= 16:
            db, dp, dq, dnw = attnres_triton_bwd(b_flat, p_flat, query, nw, dy_flat, eps, bool(ctx.needs_input_grad[2]), bool(has_nw and ctx.needs_input_grad[3]))
            return db.view_as(block_states), dp.view_as(partial), dq, dnw, None, None, None
        qf, nwf = query.float(), (None if nw is None else nw.float())
        db, dp, dq = torch.empty_like(b_flat), torch.empty_like(p_flat), torch.zeros_like(qf, dtype=torch.float64)
        dnw = torch.zeros_like(nwf, dtype=torch.float64) if nwf is not None else None
        for t0 in range(0, n_tok, tile_n):
            t1 = min(t0 + tile_n, n_tok)
            s = torch.cat((b_flat[t0:t1], p_flat[t0:t1].unsqueeze(1)), dim=1).float()
            inv_rms = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
            x, dy = s * inv_rms * (1.0 if nwf is None else nwf), dy_flat[t0:t1].float()
            w = ((x @ qf.T) * scale).softmax(dim=1)
            dw = x @ dy.transpose(1, 2)
            dlog = w * (dw - (dw * w).sum(dim=1, keepdim=True)) * scale
            dx = (w @ dy) + (dlog @ qf)
            dq.add_(torch.einsum("nkq,nkh->qh", dlog, x).double())
            if dnw is not None: dnw.add_((dx * s * inv_rms).sum(dim=(0, 1)).double())
            g = dx if nwf is None else dx * nwf
            ds = inv_rms * (g - s * (inv_rms * inv_rms) * (g * s).mean(dim=-1, keepdim=True))
            db[t0:t1], dp[t0:t1] = ds[:, :-1, :].to(block_states.dtype), ds[:, -1, :].to(partial.dtype)
        return db.view_as(block_states), dp.view_as(partial), dq.to(query.dtype), (None if dnw is None else dnw.to(nw.dtype)), None, None, None

def tiled_attnres(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, norm_weight: torch.Tensor | None = None, *, eps: float = 1e-6, tile_tokens: int = 256, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Memory-bounded Triton/tiled AttnRes breaking full [N, K, H] FP32 activation OOM."""
    dtype = block_states.dtype if out_dtype is None else out_dtype
    if partial.numel() // max(partial.shape[-1], 1) < attnres_min_tokens():
        return attnres_eager(block_states, partial, query, norm_weight, eps, out_dtype=dtype)
    return _TiledAttnResFn.apply(block_states, partial, query, norm_weight, float(eps), max(int(tile_tokens), 1), dtype)

def msg_gate_combine_eager(hidden: torch.Tensor, message: torch.Tensor, forget_pre: torch.Tensor, msg_pre: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Reference eager FP32 Inkling-2 message gate combine (inkling2.py:75-77)."""
    out = (1.0 - torch.tanh(forget_pre.float())) * hidden.float() + torch.tanh(msg_pre.float()) * message.float()
    return out.to(hidden.dtype if out_dtype is None else out_dtype)

class _FusedMsgGateCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, m: torch.Tensor, fg_pre: torch.Tensor, mg_pre: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
        ctx.save_for_backward(h, m, fg_pre, mg_pre)
        if h.is_cuda and triton is not None and h.numel() > 0:
            hc, mc, fc, gc = h.contiguous(), m.contiguous(), fg_pre.contiguous(), mg_pre.contiguous()
            out = torch.empty(hc.shape, device=hc.device, dtype=out_dtype)
            _tiled_msggate_fwd_kernel[(triton.cdiv(hc.numel(), 1024),)](hc, mc, fc, gc, out, hc.numel(), BLOCK=1024)
            return out
        return msg_gate_combine_eager(h, m, fg_pre, mg_pre, out_dtype=out_dtype)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[Any, ...]:
        h, m, fg_pre, mg_pre = ctx.saved_tensors
        if h.is_cuda and triton is not None and h.numel() > 0:
            hc, mc, fc, gc, doc = h.contiguous(), m.contiguous(), fg_pre.contiguous(), mg_pre.contiguous(), dout.contiguous()
            dh, dm, df, dg = torch.empty_like(hc), torch.empty_like(mc), torch.empty_like(fc), torch.empty_like(gc)
            _tiled_msggate_bwd_kernel[(triton.cdiv(hc.numel(), 1024),)](hc, mc, fc, gc, doc, dh, dm, df, dg, hc.numel(), BLOCK=1024)
            return dh, dm, df, dg, None
        hf, mf, dof, fg, mg = h.float(), m.float(), dout.float(), torch.tanh(fg_pre.float()), torch.tanh(mg_pre.float())
        return ((dof * (1.0 - fg)).to(h.dtype), (dof * mg).to(m.dtype), (-dof * hf * (1.0 - fg * fg)).to(fg_pre.dtype), (dof * mf * (1.0 - mg * mg)).to(mg_pre.dtype), None)

def fused_msg_gate_combine(hidden: torch.Tensor, message: torch.Tensor, forget_pre: torch.Tensor, msg_pre: torch.Tensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    """Fused FP32-register (1 - tanh(fg)) * h + tanh(mg) * m with exact Triton/CPU bwd."""
    return _FusedMsgGateCombineFn.apply(hidden, message, forget_pre, msg_pre, hidden.dtype if out_dtype is None else out_dtype)
