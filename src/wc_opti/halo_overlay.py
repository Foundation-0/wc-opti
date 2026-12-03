# SPDX-License-Identifier: Apache-2.0
"""Toggleable runtime overlay hooks wiring wc_opti modules into HALO v1.3.0."""
from __future__ import annotations

import logging, os
from typing import Any

from wc_opti import OptiFlags
from wc_opti.frozen_bank_cache import BankCacheKey, FrozenBankCache
from wc_opti.glu_combine import deinterleave_concat_gate_up, softcapped_silu_eager, softcapped_silu_packed
from wc_opti.silitok_pack import pack_bfd_arrow

logger = logging.getLogger(__name__)
_FROZEN_CACHE: FrozenBankCache | None = None
HOOK_STATS = {"inkling2_latched": 0, "inkling2_rejected": 0, "gptoss_1gemm": 0, "frozen_cache": 0, "arrow_bfd": 0}


def get_global_frozen_bank_cache(max_bytes: int | None = None) -> FrozenBankCache:
    """Process-wide VRAM-budgeted FrozenBankCache (default 16 GiB cap)."""
    global _FROZEN_CACHE
    if _FROZEN_CACHE is None or max_bytes is not None:
        mb = int(os.environ.get("HALO_OPT_FROZEN_CACHE_MB", "16384"))
        _FROZEN_CACHE = FrozenBankCache(max_bytes=int(max_bytes) if max_bytes is not None else max(mb, 0) * (1 << 20), enabled=OptiFlags.from_env().frozen_cache)
    return _FROZEN_CACHE


def _num_cap(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return next((float(s) for a in ("cap", "softcap", "max_val", "limit", "value") if isinstance((s := getattr(val, a, None)), (int, float)) and not isinstance(s, bool)), None)


def _extract_softcaps(act_fn: Any, original_layer: Any) -> tuple[float, float]:
    cfg = getattr(original_layer, "config", None)
    gcap = next((v for s in (act_fn, cfg) for a in ("gate_softcap", "mlp_gate_softcap", "gate_cap") if (v := _num_cap(getattr(s, a, None))) is not None), 4.0)
    ucap = next((v for s in (act_fn, cfg) for a in ("up_softcap", "mlp_up_softcap", "up_cap") if (v := _num_cap(getattr(s, a, None))) is not None), 25.0)
    return gcap, ucap


def _verify_softcap_parity(act_fn: Any, gate_cap: float, up_cap: float) -> bool:
    import torch
    g = torch.tensor([-8.0, -1.0, 0.0, 1.5, 6.0], dtype=torch.float32)
    u = torch.tensor([-30.0, -2.0, 0.0, 5.0, 35.0], dtype=torch.float32)
    with torch.no_grad():
        ref, got = act_fn(g, u), softcapped_silu_eager(g, u, gate_cap, up_cap)
    return bool(ref.shape == got.shape and (ref.float() - got.float()).abs().max().item() < 1e-5)


def maybe_patch_inkling2(layer_cls: type) -> bool:
    """Latch fused Triton softcapped_silu into EPInkling2MoELayer if enabled."""
    if not OptiFlags.from_env().glu_softcap or getattr(layer_cls, "_wc_opti_glu", False):
        return False
    from halo.kernels.fused_glu import GluCombine

    class _SoftcappedGluCombine(GluCombine):
        def __init__(self, gate_cap: float, up_cap: float) -> None:
            super().__init__(activation=3)
            object.__setattr__(self, "gate_cap", float(gate_cap))
            object.__setattr__(self, "up_cap", float(up_cap))
        @property
        def name(self) -> str: return "softcapped_silu"
        def packed(self, gate_up: Any) -> Any: return softcapped_silu_packed(gate_up, self.gate_cap, self.up_cap)
        def __call__(self, gate: Any, up: Any) -> Any:
            import torch
            return softcapped_silu_packed(torch.cat((gate, up), dim=-1), self.gate_cap, self.up_cap)

    orig_adopt = layer_cls._adopt_expert_compute
    def _patched_adopt(self: Any, original_layer: Any, experts: Any) -> None:
        orig_adopt(self, original_layer, experts)
        gcap, ucap = _extract_softcaps(experts.act_fn, original_layer)
        if _verify_softcap_parity(experts.act_fn, gcap, ucap):
            self._fused_glu_mul = _SoftcappedGluCombine(gcap, ucap)
            HOOK_STATS["inkling2_latched"] += 1
            if HOOK_STATS["inkling2_latched"] == 1:
                logger.info(f"[wc-opti] latched fused Triton softcapped_silu (gate_cap={gcap}, up_cap={ucap})")
        else:
            HOOK_STATS["inkling2_rejected"] += 1
            logger.warning(f"[wc-opti] parity probe rejected softcapped_silu (gate_cap={gcap}, up_cap={ucap})")
    layer_cls._adopt_expert_compute, layer_cls._wc_opti_glu = _patched_adopt, True
    return True


def maybe_patch_gptoss(layer_cls: type) -> bool:
    """Collapse EPGptOssMoELayer dual grouped_mm to 1-GEMM [gate|up] (#267)."""
    if not OptiFlags.from_env().gptoss_1gemm or getattr(layer_cls, "_wc_opti_1gemm", False):
        return False
    import torch.nn as nn
    orig_params, orig_ffn = layer_cls._adopt_expert_params, layer_cls._grouped_expert_ffn

    def _patched_params(self: Any, experts: Any, weights_already_sharded: bool = False) -> None:
        orig_params(self, experts, weights_already_sharded=weights_already_sharded)
        if self.expert_tp_size == 1 and self._use_grouped_mm and hasattr(self, "gate_proj_gmm"):
            start, end = self._local_expert_range(weights_already_sharded)
            self.gate_up_proj_gmm = nn.Parameter(deinterleave_concat_gate_up(experts.gate_up_proj.data[start:end]))
            for attr in ("gate_proj_gmm", "up_proj_gmm"): delattr(self, attr)
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_gmm_bias = nn.Parameter(deinterleave_concat_gate_up(experts.gate_up_proj_bias.data[start:end]))
                for attr in ("gate_proj_gmm_bias", "up_proj_gmm_bias"): delattr(self, attr)
            HOOK_STATS["gptoss_1gemm"] += 1

    def _patched_ffn(self: Any, sorted_tokens: Any, offs: Any, eids: Any, out_dtype: Any) -> Any:
        if not hasattr(self, "gate_up_proj_gmm"): return orig_ffn(self, sorted_tokens, offs, eids, out_dtype)
        gu = self._grouped_proj_with_bias(sorted_tokens, "gate_up_proj_gmm", offs, out_dtype, eids)
        return self._grouped_proj_with_bias(self._gptoss_glu.packed(gu).to(out_dtype), "down_proj", offs, out_dtype, eids)
    layer_cls._adopt_expert_params, layer_cls._grouped_expert_ffn, layer_cls._wc_opti_1gemm = _patched_params, _patched_ffn, True
    return True


def maybe_patch_frozen_bank(mod: Any) -> bool:
    """Replace halo.kernels.lowp.frozen_bank._FrozenBankGroupedMM with cached version."""
    if not OptiFlags.from_env().frozen_cache or getattr(mod, "_wc_opti_cache", False):
        return False
    import torch, torch.nn.functional as F
    from halo.kernels.grouped_mm import grouped_mm_grads

    def _cached_weight(bank: Any, dtype: torch.dtype) -> torch.Tensor:
        gptr = 0 if bank.global_scale is None else bank.global_scale.data_ptr()
        dig = f"{bank.data.data_ptr():x}:{bank.scales.data_ptr():x}:{gptr:x}:{bank.data._version}:{tuple(bank.data.shape)}"
        key = BankCacheKey(f"bank:{bank.data.data_ptr():x}", dig, str(bank.quant_format), str(dtype), True)
        return get_global_frozen_bank_cache().get_or_dequant(key, lambda: bank.dequantize_linear().to(dtype).transpose(1, 2))

    class _CachedFrozenBankGroupedMM(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: Any) -> torch.Tensor:
            offs = None if offs is None else offs.to(torch.int32)
            ctx.bank = bank
            ctx.save_for_backward(offs)
            return F.grouped_mm(mat_a, _cached_weight(bank, mat_a.dtype), offs=offs)
        @staticmethod
        def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, None, None]:
            (offs,) = ctx.saved_tensors
            grad_a, _ = grouped_mm_grads(None, _cached_weight(ctx.bank, grad_output.dtype), grad_output, offs, needs_a=ctx.needs_input_grad[0], needs_b=False)
            return grad_a, None, None
    mod._FrozenBankGroupedMM, mod._wc_opti_cache = _CachedFrozenBankGroupedMM, True
    HOOK_STATS["frozen_cache"] += 1
    return True


def maybe_patch_coordinated_map(packers: dict[str, Any]) -> bool:
    """Swap HALO BFD packer for bit-exact vectorized Arrow/NumPy pack_bfd_arrow."""
    if not OptiFlags.from_env().arrow_tok or "bfd" not in packers or getattr(packers["bfd"], "_wc_opti_pack", False):
        return False
    orig_bfd = packers["bfd"]
    def _arrow_bfd(examples: Any, seq_length: int) -> Any:
        return orig_bfd(examples, seq_length) if getattr(examples, "column_names", None) != ["input_ids"] else pack_bfd_arrow(examples, seq_length, batch_rows=max(len(examples), 1))
    _arrow_bfd._wc_opti_pack = True  # type: ignore[attr-defined]
    packers["bfd"] = _arrow_bfd
    HOOK_STATS["arrow_bfd"] += 1
    return True
