# SPDX-License-Identifier: Apache-2.0
"""Row-0 batch-independence & boundary-tile parity audit for quantized linear/NVFP4 kernels."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import torch
from wc_opti.frozen_bank_k128 import dequantize_bank_tiled_cpu

@dataclass(frozen=True)
class Row0AuditResult:
    """Fail-closed startup audit telemetry for quantized Triton/NVFP4 linear operators."""

    passed: bool
    bitwise_deterministic: bool
    row0_batch_invariant: bool
    row0_singleton_invariant: bool
    all_finite: bool
    row0_ref_max_abs: float
    boundary_tile_max_abs: float
    failure_codes: tuple[str, ...]

def _make_probe_inputs(
    in_features: int, batch_size: int, alt_batch_size: int, tile_k: int, seed: int, dtype: torch.dtype, device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    xa = torch.randn((batch_size, in_features), generator=gen, dtype=torch.float32).to(dtype=dtype, device=device)
    xb = (torch.randn((alt_batch_size, in_features), generator=gen, dtype=torch.float32) * 3.5).to(dtype=dtype, device=device)
    xb[0] = xa[0]
    tail_w = min(max(int(tile_k), 1), in_features)
    x_tail = torch.zeros((max(batch_size, 2), in_features), dtype=torch.float32)
    x_tail[:, in_features - tail_w :] = torch.randn((max(batch_size, 2), tail_w), generator=gen, dtype=torch.float32)
    x_tail[0, 0] = 1.25
    return xa, xb, xa[:1].clone(), x_tail.to(dtype=dtype, device=device)

def _match_tensor(a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> bool:
    if atol == 0.0 and rtol == 0.0:
        return bool(torch.equal(a, b))
    return bool(torch.allclose(a.float(), b.float(), atol=atol, rtol=rtol))

def audit_quant_linear_row0(
    quant_linear_fn: Callable[[torch.Tensor], torch.Tensor], *,
    in_features: int, ref_linear_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    batch_size: int = 8, alt_batch_size: int = 16, tile_k: int = 128,
    atol: float = 0.0, rtol: float = 0.0, seed: int = 2026,
    dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cpu",
) -> Row0AuditResult:
    """Verify bitwise determinism, row-0 batch invariance, and row-0/boundary-tile parity."""
    if any(type(v) is not int for v in (in_features, batch_size, alt_batch_size, tile_k)):
        raise ValueError("in_features, batch_size, alt_batch_size, and tile_k must be ints")
    if in_features <= 0 or batch_size < 2 or alt_batch_size < 2 or tile_k <= 0:
        raise ValueError("Invalid dimensions for row-0 audit")
    xa, xb, x1, x_tail = _make_probe_inputs(in_features, batch_size, alt_batch_size, tile_k, seed, dtype, device)
    with torch.no_grad():
        ya1, ya2, yb, y1, yt = quant_linear_fn(xa), quant_linear_fn(xa), quant_linear_fn(xb), quant_linear_fn(x1), quant_linear_fn(x_tail)

    codes: list[str] = []
    all_fin = bool(all(torch.isfinite(t).all().item() for t in (ya1, ya2, yb, y1, yt)))
    if not all_fin:
        codes.append("NON_FINITE_OUTPUT")
    det_ok = bool(all_fin and torch.equal(ya1, ya2))
    if not det_ok:
        codes.append("NON_DETERMINISTIC")
    b_inv = bool(all_fin and torch.equal(ya1[0], yb[0]))
    if not b_inv:
        codes.append("ROW0_BATCH_DRIFT")
    s_inv = bool(all_fin and torch.equal(ya1[0], y1[0]))
    if not s_inv:
        codes.append("ROW0_SINGLETON_DRIFT")

    row0_err, tile_err = 0.0, 0.0
    if ref_linear_fn is not None:
        with torch.no_grad():
            ra, rt = ref_linear_fn(xa), ref_linear_fn(x_tail)
        if not (torch.isfinite(ra).all().item() and torch.isfinite(rt).all().item()):
            codes.append("NON_FINITE_REFERENCE")
            row0_err, tile_err = float("inf"), float("inf")
        elif all_fin:
            row0_err = float((ya1[0].float() - ra[0].float()).abs().max().item())
            tile_err = float((yt.float() - rt.float()).abs().max().item())
            if not _match_tensor(ya1[0], ra[0], atol, rtol):
                codes.append("ROW0_SCALE_PARITY_FAIL")
            if not _match_tensor(yt, rt, atol, rtol):
                codes.append("BOUNDARY_TILE_PARITY_FAIL")
    return Row0AuditResult(len(codes) == 0, det_ok, b_inv, s_inv, all_fin, row0_err, tile_err, tuple(codes))

def audit_nvfp4_bank_row0(
    data: torch.Tensor, scales: torch.Tensor, global_scale: torch.Tensor | None,
    dequant_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None, str], torch.Tensor], *,
    quant_format: str = "nvfp4", tile_k: int = 128, atol: float = 0.0, rtol: float = 0.0, seed: int = 2026,
) -> Row0AuditResult:
    """Audit an NVFP4/MXFP8 bank dequantizer on row-0 scale integrity & boundary K-tiles."""
    w_cand = dequant_fn(data, scales, global_scale, quant_format)
    w_ref = dequantize_bank_tiled_cpu(data, scales, global_scale, quant_format, out_dtype=w_cand.dtype)
    in_k, e_last = int(w_ref.shape[-1]), int(w_ref.shape[0]) - 1
    def _proj(wb: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        w0, we = wb[0], wb[e_last]
        return lambda x: torch.cat((torch.matmul(x, w0.transpose(0, 1)), torch.matmul(x, we.transpose(0, 1))), dim=-1)

    res = audit_quant_linear_row0(
        _proj(w_cand), in_features=in_k, ref_linear_fn=_proj(w_ref),
        tile_k=tile_k, atol=atol, rtol=rtol, seed=seed, dtype=w_cand.dtype, device=w_cand.device,
    )
    extra = list(res.failure_codes)
    tail_k0 = max(in_k - tile_k, 0)
    cand_fin = bool(torch.isfinite(w_cand).all().item())
    if not cand_fin and "NON_FINITE_OUTPUT" not in extra:
        extra.append("NON_FINITE_OUTPUT")
    if cand_fin and not _match_tensor(w_cand[:, 0, :], w_ref[:, 0, :], atol, rtol) and "ROW0_SCALE_PARITY_FAIL" not in extra:
        extra.append("ROW0_SCALE_PARITY_FAIL")
    if cand_fin and not _match_tensor(w_cand[:, :, tail_k0:], w_ref[:, :, tail_k0:], atol, rtol) and "BOUNDARY_TILE_PARITY_FAIL" not in extra:
        extra.append("BOUNDARY_TILE_PARITY_FAIL")
    r0_err = max(res.row0_ref_max_abs, float((w_cand[:, 0, :].float() - w_ref[:, 0, :].float()).abs().max().item())) if cand_fin else float("inf")
    bt_err = max(res.boundary_tile_max_abs, float((w_cand[:, :, tail_k0:].float() - w_ref[:, :, tail_k0:].float()).abs().max().item())) if cand_fin else float("inf")
    return Row0AuditResult(len(extra) == 0, res.bitwise_deterministic, res.row0_batch_invariant, res.row0_singleton_invariant, res.all_finite and cand_fin, r0_err, bt_err, tuple(extra))
