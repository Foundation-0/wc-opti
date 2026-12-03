# SPDX-License-Identifier: Apache-2.0
"""P2b Triton kernels: zero-cat column-tiled FP32-register AttnRes fwd & bwd."""
from __future__ import annotations

import torch

try:
    import triton, triton.language as tl
except ImportError:  # pragma: no cover
    triton = tl = None  # type: ignore[assignment]

if triton is not None:
    @triton.jit(do_not_specialize=["n_tokens"])
    def _tiled_attnres_fwd_kernel(
        b_ptr, p_ptr, q_ptr, nw_ptr, out_ptr, n_tokens,
        K_PREV: tl.constexpr, K: tl.constexpr, Q: tl.constexpr, K_PAD: tl.constexpr, Q_PAD: tl.constexpr,
        H: tl.constexpr, HAS_NW: tl.constexpr, eps, scale, BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        if tok >= n_tokens: return
        ki, qi = tl.arange(0, K_PAD), tl.arange(0, Q_PAD)
        km, qm, is_b, is_p = ki < K, qi < Q, ki < K_PREV, ki == K_PREV
        sum_sq, dot_sq = tl.zeros((K_PAD,), dtype=tl.float32), tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
        b_base, p_base = b_ptr + tok * K_PREV * H, p_ptr + tok * H
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            b_val = tl.load(b_base + ki[:, None] * H + h[None, :], mask=is_b[:, None] & hm[None, :], other=0.0).to(tl.float32)
            p_row = tl.load(p_base + h, mask=hm, other=0.0).to(tl.float32)
            st = tl.where(is_b[:, None], b_val, tl.where(is_p[:, None], p_row[None, :], 0.0))
            qt = tl.load(q_ptr + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
            sum_sq += tl.sum(st * st, axis=1)
            st_n = st
            if HAS_NW:
                st_n = st * tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)[None, :]
            dot_sq += tl.sum(st_n[:, None, :] * qt[None, :, :], axis=2)
        inv_rms = tl.where(km, tl.rsqrt(sum_sq / H + eps), 0.0)
        logits = tl.where(km[:, None] & qm[None, :], dot_sq * inv_rms[:, None] * scale, -1.0e30)
        probs = tl.where(km[:, None] & qm[None, :], tl.exp(logits - tl.max(logits, axis=0)[None, :]), 0.0)
        denom = tl.sum(probs, axis=0)[None, :]
        w_rms = tl.where(km[:, None] & qm[None, :], probs / tl.where(denom > 0.0, denom, 1.0), 0.0) * inv_rms[:, None]
        out_base = out_ptr + tok * Q * H
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            b_val = tl.load(b_base + ki[:, None] * H + h[None, :], mask=is_b[:, None] & hm[None, :], other=0.0).to(tl.float32)
            p_row = tl.load(p_base + h, mask=hm, other=0.0).to(tl.float32)
            st = tl.where(is_b[:, None], b_val, tl.where(is_p[:, None], p_row[None, :], 0.0))
            acc = tl.sum(w_rms[:, :, None] * st[:, None, :], axis=0)
            if HAS_NW:
                acc = acc * tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)[None, :]
            tl.store(out_base + qi[:, None] * H + h[None, :], acc, mask=qm[:, None] & hm[None, :])

    @triton.jit(do_not_specialize=["n_tokens"])
    def _tiled_attnres_bwd_kernel(
        b_ptr, p_ptr, q_ptr, nw_ptr, dy_ptr, db_ptr, dp_ptr, dq_ptr, dnw_ptr, n_tokens,
        K_PREV: tl.constexpr, K: tl.constexpr, Q: tl.constexpr, K_PAD: tl.constexpr, Q_PAD: tl.constexpr,
        H: tl.constexpr, HAS_NW: tl.constexpr, NEED_Q: tl.constexpr, NEED_NW: tl.constexpr,
        N_PART: tl.constexpr, eps, scale, BLOCK_H: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        if tok >= n_tokens: return
        ki, qi = tl.arange(0, K_PAD), tl.arange(0, Q_PAD)
        km, qm, is_b, is_p = ki < K, qi < Q, ki < K_PREV, ki == K_PREV
        sum_sq = tl.zeros((K_PAD,), dtype=tl.float32)
        dot_sq, dot_sdy = tl.zeros((K_PAD, Q_PAD), dtype=tl.float32), tl.zeros((K_PAD, Q_PAD), dtype=tl.float32)
        b_base, p_base, dy_base = b_ptr + tok * K_PREV * H, p_ptr + tok * H, dy_ptr + tok * Q * H
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            b_val = tl.load(b_base + ki[:, None] * H + h[None, :], mask=is_b[:, None] & hm[None, :], other=0.0).to(tl.float32)
            p_row = tl.load(p_base + h, mask=hm, other=0.0).to(tl.float32)
            st = tl.where(is_b[:, None], b_val, tl.where(is_p[:, None], p_row[None, :], 0.0))
            qt = tl.load(q_ptr + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
            dy = tl.load(dy_base + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
            sum_sq += tl.sum(st * st, axis=1)
            st_n = st
            if HAS_NW:
                st_n = st * tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)[None, :]
            dot_sq += tl.sum(st_n[:, None, :] * qt[None, :, :], axis=2)
            dot_sdy += tl.sum(st_n[:, None, :] * dy[None, :, :], axis=2)
        inv_rms = tl.where(km, tl.rsqrt(sum_sq / H + eps), 0.0)
        logits = tl.where(km[:, None] & qm[None, :], dot_sq * inv_rms[:, None] * scale, -1.0e30)
        probs = tl.where(km[:, None] & qm[None, :], tl.exp(logits - tl.max(logits, axis=0)[None, :]), 0.0)
        denom = tl.sum(probs, axis=0)[None, :]
        w = tl.where(km[:, None] & qm[None, :], probs / tl.where(denom > 0.0, denom, 1.0), 0.0)
        dw = dot_sdy * inv_rms[:, None]
        dlog = tl.where(km[:, None] & qm[None, :], w * (dw - tl.sum(dw * w, axis=0)[None, :]) * scale, 0.0)
        gs_mean = tl.sum(w * dot_sdy + dlog * dot_sq, axis=1) / H
        db_base, dp_base = db_ptr + tok * K_PREV * H, dp_ptr + tok * H
        part_id = tok % N_PART
        dq_base, dnw_base = dq_ptr + part_id * Q * H, dnw_ptr + part_id * H
        for h0 in range(0, H, BLOCK_H):
            h = h0 + tl.arange(0, BLOCK_H)
            hm = h < H
            b_val = tl.load(b_base + ki[:, None] * H + h[None, :], mask=is_b[:, None] & hm[None, :], other=0.0).to(tl.float32)
            p_row = tl.load(p_base + h, mask=hm, other=0.0).to(tl.float32)
            st = tl.where(is_b[:, None], b_val, tl.where(is_p[:, None], p_row[None, :], 0.0))
            qt = tl.load(q_ptr + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
            dy = tl.load(dy_base + qi[:, None] * H + h[None, :], mask=qm[:, None] & hm[None, :], other=0.0).to(tl.float32)
            dx = tl.sum(w[:, :, None] * dy[None, :, :] + dlog[:, :, None] * qt[None, :, :], axis=1)
            if HAS_NW:
                nw = tl.load(nw_ptr + h, mask=hm, other=0.0).to(tl.float32)
                g, st_x = dx * nw[None, :], st * inv_rms[:, None] * nw[None, :]
            else:
                g, st_x = dx, st * inv_rms[:, None]
            ds = inv_rms[:, None] * (g - st * (inv_rms * inv_rms * gs_mean)[:, None])
            tl.store(db_base + ki[:, None] * H + h[None, :], ds, mask=is_b[:, None] & hm[None, :])
            tl.store(dp_base + h, tl.sum(tl.where(is_p[:, None], ds, 0.0), axis=0), mask=hm)
            if NEED_Q:
                tl.atomic_add(dq_base + qi[:, None] * H + h[None, :], tl.sum(dlog[:, :, None] * st_x[:, None, :], axis=0), mask=qm[:, None] & hm[None, :])
            if NEED_NW:
                tl.atomic_add(dnw_base + h, tl.sum(dx * st * inv_rms[:, None], axis=0), mask=hm)

def attnres_triton_fwd(b_flat: torch.Tensor, p_flat: torch.Tensor, q_2d: torch.Tensor, nw: torch.Tensor | None, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    n_tok, k_prev, h_dim = b_flat.shape
    q_dim, k_tot = q_2d.shape[0], k_prev + 1
    k_pad, q_pad = max(triton.next_power_of_2(k_tot), 2), max(triton.next_power_of_2(q_dim), 2)
    bh = 64 if (k_pad * q_pad) >= 32 else 128
    bc, pc, qc = (p_flat if k_prev == 0 else b_flat.contiguous()), p_flat.contiguous(), q_2d.contiguous()
    nwc = pc if nw is None else nw.contiguous()
    out = torch.empty((n_tok, q_dim, h_dim), device=pc.device, dtype=out_dtype)
    _tiled_attnres_fwd_kernel[(n_tok,)](bc, pc, qc, nwc, out, n_tok, k_prev, k_tot, q_dim, k_pad, q_pad, h_dim, nw is not None, float(eps), float(h_dim ** -0.5), BLOCK_H=bh)
    return out

def attnres_triton_bwd(
    b_flat: torch.Tensor, p_flat: torch.Tensor, q_2d: torch.Tensor, nw: torch.Tensor | None,
    dy_flat: torch.Tensor, eps: float, need_q: bool, need_nw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    n_tok, k_prev, h_dim = b_flat.shape
    q_dim, k_tot = q_2d.shape[0], k_prev + 1
    k_pad, q_pad = max(triton.next_power_of_2(k_tot), 2), max(triton.next_power_of_2(q_dim), 2)
    bh, n_part = (64 if (k_pad * q_pad) >= 32 else 128), min(64, max(n_tok, 1))
    bc, pc, qc, dyc = (p_flat if k_prev == 0 else b_flat.contiguous()), p_flat.contiguous(), q_2d.contiguous(), dy_flat.contiguous()
    nwc = pc if nw is None else nw.contiguous()
    db, dp = torch.empty_like(b_flat), torch.empty_like(pc)
    db_arg = pc if k_prev == 0 else db
    dq_part = torch.zeros((n_part, q_dim, h_dim), device=pc.device, dtype=torch.float32) if need_q else pc
    dnw_part = torch.zeros((n_part, h_dim), device=pc.device, dtype=torch.float32) if (need_nw and nw is not None) else pc
    _tiled_attnres_bwd_kernel[(n_tok,)](
        bc, pc, qc, nwc, dyc, db_arg, dp, dq_part, dnw_part, n_tok, k_prev, k_tot, q_dim, k_pad, q_pad, h_dim,
        nw is not None, need_q, bool(need_nw and nw is not None), n_part, float(eps), float(h_dim ** -0.5), BLOCK_H=bh,
    )
    return db, dp, (dq_part.sum(dim=0).to(q_2d.dtype) if need_q else None), (dnw_part.sum(dim=0).to(nw.dtype) if (need_nw and nw is not None) else None)
