# SPDX-License-Identifier: Apache-2.0
"""Modular, toggleable (<150 LoC/module) optimization overlay for HALO opt-*.

Uses PEP 562 lazy module exports so pure-stdlib CPU safety gates
(`wc_opti.orthtriad_qsi_gate`, `OptiFlags`) import cleanly with ZERO PyTorch/GPU deps.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import os
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ArrowTokStats": ("wc_opti.arrow_tok_pack", "ArrowTokStats"),
    "pinned_worker_env": ("wc_opti.arrow_tok_pack", "pinned_worker_env"),
    "reference_three_pass_tokenize_pack": ("wc_opti.arrow_tok_pack", "reference_three_pass_tokenize_pack"),
    "tokenize_and_pack_arrow": ("wc_opti.arrow_tok_pack", "tokenize_and_pack_arrow"),
    "BankCacheKey": ("wc_opti.frozen_bank_cache", "BankCacheKey"),
    "CacheStats": ("wc_opti.frozen_bank_cache", "CacheStats"),
    "FrozenBankCache": ("wc_opti.frozen_bank_cache", "FrozenBankCache"),
    "dequantize_bank_k128": ("wc_opti.frozen_bank_k128", "dequantize_bank_k128"),
    "dequantize_bank_tiled_cpu": ("wc_opti.frozen_bank_k128", "dequantize_bank_tiled_cpu"),
    "maybe_patch_dequant_k128": ("wc_opti.frozen_bank_k128", "maybe_patch_dequant_k128"),
    "select_dequant_block_k": ("wc_opti.frozen_bank_k128", "select_dequant_block_k"),
    "supports_fused_dequant_k128": ("wc_opti.frozen_bank_k128", "supports_fused_dequant_k128"),
    "TwoTierFrozenBankCache": ("wc_opti.frozen_bank_v2", "TwoTierFrozenBankCache"),
    "TwoTierStats": ("wc_opti.frozen_bank_v2", "TwoTierStats"),
    "deinterleave_concat_gate_up": ("wc_opti.glu_combine", "deinterleave_concat_gate_up"),
    "geglu_tanh_packed": ("wc_opti.glu_combine", "geglu_tanh_packed"),
    "gptoss_glu_packed": ("wc_opti.glu_combine", "gptoss_glu_packed"),
    "softcapped_silu_eager": ("wc_opti.glu_combine", "softcapped_silu_eager"),
    "softcapped_silu_packed": ("wc_opti.glu_combine", "softcapped_silu_packed"),
    "GrpoTreePlan": ("wc_opti.grpo_tree_plan", "GrpoTreePlan"),
    "build_causal_tree_mask": ("wc_opti.grpo_tree_plan", "build_causal_tree_mask"),
    "build_grpo_tree_plan": ("wc_opti.grpo_tree_plan", "build_grpo_tree_plan"),
    "build_single_group_tree_plan": ("wc_opti.grpo_tree_plan", "build_single_group_tree_plan"),
    "score_completion_logprobs_tree": ("wc_opti.grpo_tree_plan", "score_completion_logprobs_tree"),
    "tree_causal_attention": ("wc_opti.grpo_tree_plan", "tree_causal_attention"),
    "ENERGY_VARIANCE_DISCLAIMER": ("wc_opti.nvml_harness", "ENERGY_VARIANCE_DISCLAIMER"),
    "NvmlTelemetryHarness": ("wc_opti.nvml_harness", "NvmlTelemetryHarness"),
    "e2e_geomean_speedup": ("wc_opti.nvml_harness", "e2e_geomean_speedup"),
    "AnchorCheckpointManager": ("wc_opti.orthtriad_qsi_gate", "AnchorCheckpointManager"),
    "AnchorRollbackEvent": ("wc_opti.orthtriad_qsi_gate", "AnchorRollbackEvent"),
    "DyadicTwoWayConfig": ("wc_opti.orthtriad_qsi_gate", "DyadicTwoWayConfig"),
    "DyadicTwoWayStoppingGate": ("wc_opti.orthtriad_qsi_gate", "DyadicTwoWayStoppingGate"),
    "DyadicVarianceEstimate": ("wc_opti.orthtriad_qsi_gate", "DyadicVarianceEstimate"),
    "ExactTokenBucketLimiter": ("wc_opti.orthtriad_qsi_gate", "ExactTokenBucketLimiter"),
    "MultiChannelQSIConfig": ("wc_opti.orthtriad_qsi_gate", "MultiChannelQSIConfig"),
    "OrthTriadError": ("wc_opti.orthtriad_qsi_gate", "OrthTriadError"),
    "OrthTriadSafetyEngine": ("wc_opti.orthtriad_qsi_gate", "OrthTriadSafetyEngine"),
    "OrthTriadWiringConfig": ("wc_opti.orthtriad_qsi_gate", "OrthTriadWiringConfig"),
    "P441CascadeConfig": ("wc_opti.orthtriad_qsi_gate", "P441CascadeConfig"),
    "PacedWhiteCircleGate": ("wc_opti.orthtriad_qsi_gate", "PacedWhiteCircleGate"),
    "PreQuenchD3Sensor": ("wc_opti.orthtriad_qsi_gate", "PreQuenchD3Sensor"),
    "ZoneAirlockGate": ("wc_opti.orthtriad_qsi_gate", "ZoneAirlockGate"),
    "ZoneAirlockReceipt": ("wc_opti.orthtriad_qsi_gate", "ZoneAirlockReceipt"),
    "detreduce_sum_vectors": ("wc_opti.orthtriad_qsi_gate", "detreduce_sum_vectors"),
    "exact_q_dyadic_two_way_variance": ("wc_opti.orthtriad_qsi_gate", "exact_q_dyadic_two_way_variance"),
    "schmitt_step_int": ("wc_opti.orthtriad_qsi_gate", "schmitt_step_int"),
    "verify_dyadic_swap_symmetry_q": ("wc_opti.orthtriad_qsi_gate", "verify_dyadic_swap_symmetry_q"),
    "verify_dyadic_variance_conservation_q": ("wc_opti.orthtriad_qsi_gate", "verify_dyadic_variance_conservation_q"),
    "Row0AuditResult": ("wc_opti.quant_row0_audit", "Row0AuditResult"),
    "audit_nvfp4_bank_row0": ("wc_opti.quant_row0_audit", "audit_nvfp4_bank_row0"),
    "audit_quant_linear_row0": ("wc_opti.quant_row0_audit", "audit_quant_linear_row0"),
    "GEMMA4_CONTRACT": ("wc_opti.silitok_pack", "GEMMA4_CONTRACT"),
    "GPTOSS_CONTRACT": ("wc_opti.silitok_pack", "GPTOSS_CONTRACT"),
    "INKLING2_CONTRACT": ("wc_opti.silitok_pack", "INKLING2_CONTRACT"),
    "TokenizerContract": ("wc_opti.silitok_pack", "TokenizerContract"),
    "halo_digest_rows": ("wc_opti.silitok_pack", "halo_digest_rows"),
    "pack_bfd_arrow": ("wc_opti.silitok_pack", "pack_bfd_arrow"),
    "pack_bfd_reference": ("wc_opti.silitok_pack", "pack_bfd_reference"),
    "validate_docs_contract": ("wc_opti.silitok_pack", "validate_docs_contract"),
    "attnres_eager": ("wc_opti.tiled_attnres", "attnres_eager"),
    "fused_msg_gate_combine": ("wc_opti.tiled_attnres", "fused_msg_gate_combine"),
    "msg_gate_combine_eager": ("wc_opti.tiled_attnres", "msg_gate_combine_eager"),
    "tiled_attnres": ("wc_opti.tiled_attnres", "tiled_attnres"),
}


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


@dataclass(frozen=True)
class OptiFlags:
    """Toggleable waterfall switches matching docs/BRAINSTORM_OPTI.md & SYNTHESIS_ROADMAP.md."""

    glu_softcap: bool = True
    gptoss_1gemm: bool = True
    frozen_cache: bool = True
    arrow_tok: bool = True
    tiled_attnres: bool = True
    grpo_tree_plan: bool = True
    orthtriad_qsi: bool = True

    @classmethod
    def from_env(cls) -> OptiFlags:
        return cls(
            glu_softcap=_env_flag("HALO_OPT_GLU_SOFTCAP", True),
            gptoss_1gemm=_env_flag("HALO_OPT_GPTOSS_1GEMM", True),
            frozen_cache=_env_flag("HALO_OPT_FROZEN_CACHE", True),
            arrow_tok=_env_flag("HALO_OPT_ARROW_TOK", True),
            tiled_attnres=_env_flag("HALO_OPT_TILED_ATTNRES", True),
            grpo_tree_plan=_env_flag("HALO_OPT_GRPO_TREE_PLAN", True),
            orthtriad_qsi=_env_flag("HALO_OPT_ORTHTRIAD_QSI", True),
        )


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    for export_name, (exp_mod, exp_attr) in _LAZY_EXPORTS.items():
        if exp_mod == mod_name:
            globals()[export_name] = getattr(mod, exp_attr)
    return globals()[name]


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = sorted(["OptiFlags", *_LAZY_EXPORTS.keys()])
