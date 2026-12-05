# SPDX-License-Identifier: Apache-2.0
"""Modular, toggleable (<150 LoC/module) optimization overlay for HALO opt-*."""

from __future__ import annotations

import os
from dataclasses import dataclass

from wc_opti.arrow_tok_pack import (
    ArrowTokStats,
    pinned_worker_env,
    reference_three_pass_tokenize_pack,
    tokenize_and_pack_arrow,
)
from wc_opti.frozen_bank_cache import BankCacheKey, CacheStats, FrozenBankCache
from wc_opti.frozen_bank_k128 import (
    dequantize_bank_k128,
    dequantize_bank_tiled_cpu,
    maybe_patch_dequant_k128,
    select_dequant_block_k,
    supports_fused_dequant_k128,
)
from wc_opti.frozen_bank_v2 import TwoTierFrozenBankCache, TwoTierStats
from wc_opti.glu_combine import (
    deinterleave_concat_gate_up,
    geglu_tanh_packed,
    gptoss_glu_packed,
    softcapped_silu_eager,
    softcapped_silu_packed,
)
from wc_opti.grpo_tree_plan import (
    GrpoTreePlan,
    build_causal_tree_mask,
    build_grpo_tree_plan,
    build_single_group_tree_plan,
    score_completion_logprobs_tree,
    tree_causal_attention,
)
from wc_opti.nvml_harness import (
    ENERGY_VARIANCE_DISCLAIMER,
    NvmlTelemetryHarness,
    e2e_geomean_speedup,
)
from wc_opti.orthtriad_qsi_gate import (
    AnchorCheckpointManager,
    AnchorRollbackEvent,
    DyadicTwoWayConfig,
    DyadicTwoWayStoppingGate,
    DyadicVarianceEstimate,
    ExactTokenBucketLimiter,
    MultiChannelQSIConfig,
    OrthTriadError,
    OrthTriadSafetyEngine,
    OrthTriadWiringConfig,
    P441CascadeConfig,
    PacedWhiteCircleGate,
    PreQuenchD3Sensor,
    ZoneAirlockGate,
    ZoneAirlockReceipt,
    detreduce_sum_vectors,
    exact_q_dyadic_two_way_variance,
    verify_dyadic_swap_symmetry_q,
    verify_dyadic_variance_conservation_q,
)
from wc_opti.quant_row0_audit import Row0AuditResult, audit_nvfp4_bank_row0, audit_quant_linear_row0
from wc_opti.silitok_pack import (
    GEMMA4_CONTRACT,
    GPTOSS_CONTRACT,
    INKLING2_CONTRACT,
    TokenizerContract,
    halo_digest_rows,
    pack_bfd_arrow,
    pack_bfd_reference,
    validate_docs_contract,
)
from wc_opti.tiled_attnres import (
    attnres_eager,
    fused_msg_gate_combine,
    msg_gate_combine_eager,
    tiled_attnres,
)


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


__all__ = [
    "AnchorCheckpointManager",
    "AnchorRollbackEvent",
    "ArrowTokStats",
    "BankCacheKey",
    "CacheStats",
    "DyadicTwoWayConfig",
    "DyadicTwoWayStoppingGate",
    "DyadicVarianceEstimate",
    "ENERGY_VARIANCE_DISCLAIMER",
    "ExactTokenBucketLimiter",
    "FrozenBankCache",
    "GEMMA4_CONTRACT",
    "GPTOSS_CONTRACT",
    "GrpoTreePlan",
    "INKLING2_CONTRACT",
    "MultiChannelQSIConfig",
    "NvmlTelemetryHarness",
    "OptiFlags",
    "OrthTriadError",
    "OrthTriadSafetyEngine",
    "OrthTriadWiringConfig",
    "P441CascadeConfig",
    "PacedWhiteCircleGate",
    "PreQuenchD3Sensor",
    "Row0AuditResult",
    "TokenizerContract",
    "TwoTierFrozenBankCache",
    "TwoTierStats",
    "ZoneAirlockGate",
    "ZoneAirlockReceipt",
    "attnres_eager",
    "audit_nvfp4_bank_row0",
    "audit_quant_linear_row0",
    "build_causal_tree_mask",
    "build_grpo_tree_plan",
    "build_single_group_tree_plan",
    "deinterleave_concat_gate_up",
    "dequantize_bank_k128",
    "dequantize_bank_tiled_cpu",
    "detreduce_sum_vectors",
    "e2e_geomean_speedup",
    "exact_q_dyadic_two_way_variance",
    "fused_msg_gate_combine",
    "geglu_tanh_packed",
    "gptoss_glu_packed",
    "halo_digest_rows",
    "maybe_patch_dequant_k128",
    "msg_gate_combine_eager",
    "pack_bfd_arrow",
    "pack_bfd_reference",
    "pinned_worker_env",
    "reference_three_pass_tokenize_pack",
    "score_completion_logprobs_tree",
    "select_dequant_block_k",
    "softcapped_silu_eager",
    "softcapped_silu_packed",
    "supports_fused_dequant_k128",
    "tiled_attnres",
    "tokenize_and_pack_arrow",
    "tree_causal_attention",
    "validate_docs_contract",
    "verify_dyadic_swap_symmetry_q",
    "verify_dyadic_variance_conservation_q",
]
