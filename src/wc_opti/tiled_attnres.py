# SPDX-License-Identifier: Apache-2.0
"""P2b: Column-tiled Triton (+ exact CPU fallback) Inkling-2 AttnRes & MsgGate."""
from __future__ import annotations

import math
from typing import Any
import torch

try:
    import triton, triton.language as tl
    from triton.language.extra.libdevice import tanh as _tl_tanh
except ImportError:  # pragma: no cover
    triton = tl = _tl_tanh = None  # type: ignore[assignment]

if triton is not None:
    @triton.jit(do_not_specialize=["n_tokens"])
    def _tiled_attnres_fwd_kernel(
        s_ptr, q_ptr, nw_ptr, out_ptr, n_tokens, K: tl.constexpr, Q: tl.constexpr,
        K_PAD: tl.constexpr, Q_PAD: tl.constexpr, H: tl.constexpr, eps, BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        if tok >= n_tokens:
            return
        ki, qi = tl.arange(0, K_PAD), tl.arange(0, Q_PAD)
        km, qm = ki < K, qi < Q
        inv_rms, logits = tl.zeros((K_PAD,), dtype=tl.float32), tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            nw = tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)
            st = tl.load(s_ptr + (tok * K + ki[:, None]) * H + h[None, :], mask=km[:, None] & hm[None, :], other=0.0).to(tl.float32)
            qt = tl.load(q_ptr + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
            inv_rms += tl.sum(st * st, axis=1)
            logits += tl.sum((st * nw[None, :])[:, None, :] * qt[None, :, :], axis=2)
        inv_rms = tl.where(km, tl.rsqrt(inv_rms / H + eps), 0.0)
        logits = tl.where(km[:, None] & qm[None, :], logits * inv_rms[:, None] * (1.0 / tl.sqrt(float(H))), -1.0e30)
        probs = tl.exp(logits - tl.max(logits, axis=0)[None, :])
        w_t = tl.trans((probs / tl.sum(probs, axis=0)[None, :]) * inv_rms[:, None])
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            nw = tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)
            st = tl.load(s_ptr + (tok * K + ki[:, None]) * H + h[None, :], mask=km[:, None] & hm[None, :], other=0.0).to(tl.float32)
            acc = tl.sum(w_t[:, :, None] * st[None, :, :], axis=1) * nw[None, :]
            tl.store(out_ptr + (tok * Q + qi[:, None]) * H + h[None, :], acc, mask=qm[:, None] & hm[None, :])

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


def attnres_eager(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, norm_weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Reference eager FP32 Inkling-2 block attention residual (inkling2.py:48-60)."""
    stacked = torch.cat((block_states, partial.unsqueeze(-2)), dim=-2).float()
    normed = stacked * torch.rsqrt(stacked.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_weight.float()
    weights = ((normed @ query.float().T) * (stacked.shape[-1] ** -0.5)).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ normed).to(block_states.dtype)


class _TiledAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, nw: torch.Tensor, eps: float, tile_n: int) -> torch.Tensor:
        lead, k_prev, h_dim, q_dim = block_states.shape[:-2], block_states.shape[-2], block_states.shape[-1], query.shape[0]
        n_tok = math.prod(lead) if lead else 1
        ctx.save_for_backward(block_states, partial, query, nw)
        ctx.meta = (eps, tile_n, lead, k_prev, h_dim, q_dim)
        b_flat, p_flat = block_states.reshape(n_tok, k_prev, h_dim), partial.reshape(n_tok, 1, h_dim)
        qf, nwf, scale = query.float(), nw.float(), h_dim ** -0.5
        out = torch.empty((n_tok, q_dim, h_dim), device=block_states.device, dtype=block_states.dtype)
        for t0 in range(0, n_tok, tile_n):
            t1 = min(t0 + tile_n, n_tok)
            s = torch.cat((b_flat[t0:t1], p_flat[t0:t1]), dim=1).float()
            x = s * torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps) * nwf
            out[t0:t1] = (((x @ qf.T) * scale).softmax(dim=1).transpose(1, 2) @ x).to(block_states.dtype)
        return out.view(*lead, q_dim, h_dim)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None, None]:
        block_states, partial, query, nw = ctx.saved_tensors
        eps, tile_n, lead, k_prev, h_dim, q_dim = ctx.meta
        n_tok, scale = (math.prod(lead) if lead else 1), h_dim ** -0.5
        b_flat, p_flat = block_states.reshape(n_tok, k_prev, h_dim), partial.reshape(n_tok, 1, h_dim)
        dy_flat, qf, nwf = grad_out.reshape(n_tok, q_dim, h_dim), query.float(), nw.float()
        db, dp = torch.empty_like(b_flat), torch.empty_like(p_flat)
        dq, dnw = torch.zeros_like(qf, dtype=torch.float64), torch.zeros_like(nwf, dtype=torch.float64)
        for t0 in range(0, n_tok, tile_n):
            t1 = min(t0 + tile_n, n_tok)
            s = torch.cat((b_flat[t0:t1], p_flat[t0:t1]), dim=1).float()
            inv_rms = torch.rsqrt(s.pow(2).mean(dim=-1, keepdim=True) + eps)
            x, dy = s * inv_rms * nwf, dy_flat[t0:t1].float()
            w = ((x @ qf.T) * scale).softmax(dim=1)
            dw = x @ dy.transpose(1, 2)
            dlog = w * (dw - (dw * w).sum(dim=1, keepdim=True)) * scale
            dx = (w @ dy) + (dlog @ qf)
            dq.add_(torch.einsum("nkq,nkh->qh", dlog, x).double())
            dnw.add_((dx * s * inv_rms).sum(dim=(0, 1)).double())
            g = dx * nwf
            ds = inv_rms * (g - s * (inv_rms * inv_rms) * (g * s).mean(dim=-1, keepdim=True))
            db[t0:t1], dp[t0:t1] = ds[:, :-1, :].to(block_states.dtype), ds[:, -1:, :].to(partial.dtype)
        return db.view_as(block_states), dp.view_as(partial), dq.to(query.dtype), dnw.to(nw.dtype), None, None

def tiled_attnres(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, norm_weight: torch.Tensor, *, eps: float = 1e-6, tile_tokens: int = 256) -> torch.Tensor:
    """Memory-bounded tiled AttnRes breaking full [N, K, H] FP32 activation OOM."""
    return _TiledAttnResFn.apply(block_states, partial, query, norm_weight, float(eps), max(int(tile_tokens), 1))

def msg_gate_combine_eager(hidden: torch.Tensor, message: torch.Tensor, forget_pre: torch.Tensor, msg_pre: torch.Tensor) -> torch.Tensor:
    """Reference eager FP32 Inkling-2 message gate combine (inkling2.py:75-77)."""
    return ((1.0 - torch.tanh(forget_pre.float())) * hidden.float() + torch.tanh(msg_pre.float()) * message.float()).to(hidden.dtype)

class _FusedMsgGateCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, m: torch.Tensor, fg_pre: torch.Tensor, mg_pre: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(h, m, fg_pre, mg_pre)
        if h.is_cuda and triton is not None and h.numel() > 0:
            hc, mc, fc, gc = h.contiguous(), m.contiguous(), fg_pre.contiguous(), mg_pre.contiguous()
            out = torch.empty_like(hc)
            _tiled_msggate_fwd_kernel[(triton.cdiv(hc.numel(), 256),)](hc, mc, fc, gc, out, hc.numel(), BLOCK=256)
            return out
        return msg_gate_combine_eager(h, m, fg_pre, mg_pre)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, m, fg_pre, mg_pre = ctx.saved_tensors
        if h.is_cuda and triton is not None and h.numel() > 0:
            hc, mc, fc, gc, doc = h.contiguous(), m.contiguous(), fg_pre.contiguous(), mg_pre.contiguous(), dout.contiguous()
            dh, dm, df, dg = torch.empty_like(hc), torch.empty_like(mc), torch.empty_like(fc), torch.empty_like(gc)
            _tiled_msggate_bwd_kernel[(triton.cdiv(hc.numel(), 256),)](hc, mc, fc, gc, doc, dh, dm, df, dg, hc.numel(), BLOCK=256)
            return dh, dm, df, dg
        hf, mf, dof, fg, mg = h.float(), m.float(), dout.float(), torch.tanh(fg_pre.float()), torch.tanh(mg_pre.float())
        return ((dof * (1.0 - fg)).to(h.dtype), (dof * mg).to(m.dtype), (-dof * hf * (1.0 - fg * fg)).to(fg_pre.dtype), (dof * mf * (1.0 - mg * mg)).to(mg_pre.dtype))

def fused_msg_gate_combine(hidden: torch.Tensor, message: torch.Tensor, forget_pre: torch.Tensor, msg_pre: torch.Tensor) -> torch.Tensor:
    """Fused FP32-register (1 - tanh(fg)) * h + tanh(mg) * m with exact Triton/CPU bwd."""
    return _FusedMsgGateCombineFn.apply(hidden, message, forget_pre, msg_pre)
