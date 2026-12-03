# SPDX-License-Identifier: Apache-2.0
"""Day-2 toggleable HALO runtime hooks for P2a FrozenBank v2 & P2b tiled AttnRes/MsgGate."""
from __future__ import annotations

import atexit, logging, os
from typing import Any

from wc_opti.frozen_bank_cache import BankCacheKey
from wc_opti.frozen_bank_k128 import maybe_patch_dequant_k128
from wc_opti.frozen_bank_v2 import TwoTierFrozenBankCache
from wc_opti.tiled_attnres import fused_msg_gate_combine, tiled_attnres

logger = logging.getLogger(__name__)
_CACHE_V2: TwoTierFrozenBankCache | None = None
_FWD_STEP_COUNT: dict[BankCacheKey, int] = {}
_KNOWN_MULT: dict[BankCacheKey, int] = {}
_LAST_PHASE: str = "fwd"
DAY2_HOOK_STATS = {"frozen_v2": 0, "attnres": 0, "msggate": 0}


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "off", "no", "")


def get_global_frozen_bank_v2(tier1_bytes: int | None = None) -> TwoTierFrozenBankCache:
    """Process-wide P2a TwoTierFrozenBankCache (default 24 GiB Kirchhoff Tier-1 + 2-slot Tier-0)."""
    global _CACHE_V2
    if _CACHE_V2 is None or tier1_bytes is not None:
        mb = int(os.environ.get("HALO_OPT_FROZEN_V2_TIER1_MB", "24576"))
        slots = int(os.environ.get("HALO_OPT_FROZEN_V2_TIER0_SLOTS", "2"))
        cap = int(tier1_bytes) if tier1_bytes is not None else max(mb, 0) * (1 << 20)
        _CACHE_V2 = TwoTierFrozenBankCache(tier1_budget_bytes=cap, tier0_slots=max(slots, 0), min_loop_multiplicity=2)
    return _CACHE_V2


def maybe_patch_frozen_bank_v2(mod: Any) -> bool:
    """Patch HALO _FrozenBankGroupedMM with P2a 2-Tier LIFO + 3x-loop Kirchhoff cache."""
    if not _env_on("HALO_OPT_FROZEN_V2", "0") or getattr(mod, "_wc_opti_cache_v2", False):
        return False
    import torch, torch.nn.functional as F
    from halo.kernels.grouped_mm import grouped_mm_grads

    cache = get_global_frozen_bank_v2()

    def _key_for(bank: Any, dtype: torch.dtype) -> BankCacheKey:
        gptr = 0 if bank.global_scale is None else bank.global_scale.data_ptr()
        dig = f"{bank.data.data_ptr():x}:{bank.scales.data_ptr():x}:{gptr:x}:{bank.data._version}:{tuple(bank.data.shape)}"
        return BankCacheKey(f"bank:{bank.data.data_ptr():x}", dig, str(bank.quant_format), str(dtype), True)

    def _fetch(bank: Any, dtype: torch.dtype, phase: str) -> torch.Tensor:
        global _LAST_PHASE
        key = _key_for(bank, dtype)
        if phase == "fwd":
            if _LAST_PHASE == "bwd":
                _FWD_STEP_COUNT.clear()
            cnt = _FWD_STEP_COUNT.get(key, 0) + 1
            _FWD_STEP_COUNT[key] = cnt
            if cnt > _KNOWN_MULT.get(key, 1):
                _KNOWN_MULT[key] = cnt
        _LAST_PHASE = phase
        mult = _KNOWN_MULT.get(key, 1)
        return cache.get_or_dequant(
            key, lambda: bank.dequantize_linear().to(dtype).transpose(1, 2), phase=phase, loop_multiplicity=mult
        )

    class _TwoTierFrozenBankGroupedMM(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: Any) -> torch.Tensor:
            offs = None if offs is None else offs.to(torch.int32)
            ctx.bank = bank
            ctx.save_for_backward(offs)
            phase = "recompute" if mat_a.requires_grad else "fwd"
            return F.grouped_mm(mat_a, _fetch(bank, mat_a.dtype, phase), offs=offs)

        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, None, None]:
            (offs,) = ctx.saved_tensors
            grad_a, _ = grouped_mm_grads(
                None, _fetch(ctx.bank, grad_output.dtype, "bwd"), grad_output, offs,
                needs_a=ctx.needs_input_grad[0], needs_b=False,
            )
            return grad_a, None, None

    mod._FrozenBankGroupedMM = _TwoTierFrozenBankGroupedMM
    mod._wc_opti_cache_v2 = True
    try:
        import halo.kernels.lowp.dequant_triton as _dq_mod
        maybe_patch_dequant_k128(_dq_mod, mod)
    except ImportError:
        pass
    DAY2_HOOK_STATS["frozen_v2"] += 1
    logger.info(f"[wc-opti] latched P2a TwoTierFrozenBankCache (tier1_mb={cache.tier1_budget_bytes >> 20}, tier0_slots={cache.tier0_slots})")
    atexit.register(lambda: print(f"[wc-opti] P2a stats: calls={cache.stats.total_calls} t1_hits={cache.stats.tier1_hits} t0_hits={cache.stats.tier0_hits} misses={cache.stats.misses} evict={cache.stats.tier1_evictions} t1_peak_mb={cache.stats.tier1_peak_bytes >> 20}", flush=True))
    return True


def maybe_patch_inkling2_attnres(ink_mod: Any) -> bool:
    """Patch Inkling-2 Block/Message AttnRes & MessageGate to P2b Triton kernels."""
    if not _env_on("HALO_OPT_TILED_ATTNRES", "0") or getattr(ink_mod, "_wc_opti_attnres", False):
        return False
    import torch
    import transformers.models.inkling2.modeling_inkling2 as m_ink
    import transformers.models.inkling2_loop.modeling_inkling2_loop as m_loop

    def _eps(mod: Any) -> float:
        return float(getattr(getattr(mod, "norm", None), "eps", 1e-6))

    def _nw(mod: Any) -> Any:
        return getattr(getattr(mod, "norm", None), "weight", None)

    def _tiled_block_ar(self: Any, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> tuple[torch.Tensor, ...]:
        DAY2_HOOK_STATS["attnres"] += 1
        q = self.query.view(-1, partial_block_states.shape[-1])
        return tiled_attnres(block_states, partial_block_states, q, _nw(self), eps=_eps(self), out_dtype=torch.float32).unbind(-2)

    def _tiled_msg_ar(self: Any, block_states: torch.Tensor, partial_block_states: torch.Tensor, loop_layer_idx: int) -> torch.Tensor:
        DAY2_HOOK_STATS["attnres"] += 1
        return tiled_attnres(block_states, partial_block_states, self.query[loop_layer_idx], _nw(self), eps=_eps(self), out_dtype=torch.float32)

    orig_gate_proj = getattr(ink_mod, "_gate_projection", None)
    def _fused_msg_gate(self: Any, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        DAY2_HOOK_STATS["msggate"] += 1
        hf, mf = hidden_states.float(), message.float()
        gh = torch.cat([self.norm(hf), self.norm(mf)], dim=-1)
        gh = self.down_proj(gh.to(self.down_proj.weight.dtype)).float()
        fg = orig_gate_proj(self.forget_gate_proj, gh) if orig_gate_proj else self.forget_gate_proj(gh.to(self.forget_gate_proj.weight.dtype)).float()
        mg = orig_gate_proj(self.message_gate_proj, gh) if orig_gate_proj else self.message_gate_proj(gh.to(self.message_gate_proj.weight.dtype)).float()
        return fused_msg_gate_combine(hf, mf, fg, mg, out_dtype=torch.float32)

    ink_mod._block_attention_residual_forward = _tiled_block_ar
    ink_mod._message_attention_residual_forward = _tiled_msg_ar
    ink_mod._message_gate_forward = _fused_msg_gate
    for cls, fn in (
        (getattr(m_ink, "Inkling2BlockAttentionResidual", None), _tiled_block_ar),
        (getattr(m_loop, "Inkling2LoopBlockAttentionResidual", None), _tiled_block_ar),
        (getattr(m_loop, "Inkling2LoopMessageAttentionResidual", None), _tiled_msg_ar),
        (getattr(m_loop, "Inkling2LoopMessageGate", None), _fused_msg_gate),
    ):
        if cls is not None:
            cls.forward = fn
    ink_mod._wc_opti_attnres = True
    DAY2_HOOK_STATS["attnres"] += 1
    DAY2_HOOK_STATS["msggate"] += 1
    logger.info("[wc-opti] latched P2b Triton tiled_attnres + fused_msg_gate_combine")
    atexit.register(lambda: print(f"[wc-opti] P2b stats: attnres_calls={DAY2_HOOK_STATS['attnres']} msggate_calls={DAY2_HOOK_STATS['msggate']}", flush=True))
    return True
