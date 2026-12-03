# SPDX-License-Identifier: Apache-2.0
"""Modular, toggleable (<150 LoC/module) optimization overlay for HALO opt-*."""

from __future__ import annotations

import os
from dataclasses import dataclass

from wc_opti.frozen_bank_cache import BankCacheKey, CacheStats, FrozenBankCache
from wc_opti.glu_combine import (
    deinterleave_concat_gate_up,
    geglu_tanh_packed,
    gptoss_glu_packed,
    softcapped_silu_eager,
    softcapped_silu_packed,
)
from wc_opti.nvml_harness import (
    ENERGY_VARIANCE_DISCLAIMER,
    NvmlTelemetryHarness,
    e2e_geomean_speedup,
)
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


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


@dataclass(frozen=True)
class OptiFlags:
    """Toggleable waterfall switches matching docs/BRAINSTORM_OPTI.md."""

    glu_softcap: bool = True
    gptoss_1gemm: bool = True
    frozen_cache: bool = True
    arrow_tok: bool = True

    @classmethod
    def from_env(cls) -> OptiFlags:
        return cls(
            glu_softcap=_env_flag("HALO_OPT_GLU_SOFTCAP", True),
            gptoss_1gemm=_env_flag("HALO_OPT_GPTOSS_1GEMM", True),
            frozen_cache=_env_flag("HALO_OPT_FROZEN_CACHE", True),
            arrow_tok=_env_flag("HALO_OPT_ARROW_TOK", True),
        )


__all__ = [
    "BankCacheKey",
    "CacheStats",
    "ENERGY_VARIANCE_DISCLAIMER",
    "FrozenBankCache",
    "GEMMA4_CONTRACT",
    "GPTOSS_CONTRACT",
    "INKLING2_CONTRACT",
    "NvmlTelemetryHarness",
    "OptiFlags",
    "TokenizerContract",
    "deinterleave_concat_gate_up",
    "e2e_geomean_speedup",
    "geglu_tanh_packed",
    "gptoss_glu_packed",
    "halo_digest_rows",
    "pack_bfd_arrow",
    "pack_bfd_reference",
    "softcapped_silu_eager",
    "softcapped_silu_packed",
    "validate_docs_contract",
]
