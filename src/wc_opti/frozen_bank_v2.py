# SPDX-License-Identifier: Apache-2.0
"""P2a: 2-Tier FrozenBank (0 B LIFO recompute->bwd ring + 3x-loop Kirchhoff arena)."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from wc_opti.frozen_bank_cache import BankCacheKey, tensor_nbytes

_VALID_PHASES = frozenset({"fwd", "recompute", "bwd"})


@dataclass
class _Tier1Entry:
    value: Any
    nbytes: int
    multiplicity: int
    crf: float
    last_tick: int


@dataclass
class TwoTierStats:
    """Telemetry for Tier-0 LIFO handoff and Tier-1 Kirchhoff loop pinning."""

    tier0_hits: int = 0
    tier1_hits: int = 0
    misses: int = 0
    tier1_evictions: int = 0
    tier0_live_bytes: int = 0
    tier0_peak_bytes: int = 0
    max_inter_layer_tier0_bytes: int = 0
    tier1_live_bytes: int = 0
    tier1_peak_bytes: int = 0
    total_calls: int = 0

    @property
    def dequants_saved(self) -> int:
        return self.tier0_hits + self.tier1_hits

    @property
    def dequant_reduction_ratio(self) -> float:
        return 0.0 if self.total_calls == 0 else self.dequants_saved / self.total_calls


class TwoTierFrozenBankCache:
    """Tier-0 (0 B cross-layer LIFO) + Tier-1 (Kirchhoff m>=2 loop arena, Delta=0)."""

    def __init__(
        self, tier1_budget_bytes: int, *, tier0_slots: int = 2,
        min_loop_multiplicity: int = 2, crf_decay: float = 1.0 / 128.0,
    ) -> None:
        if tier1_budget_bytes < 0 or tier0_slots < 0 or min_loop_multiplicity < 1:
            raise ValueError("Invalid negative budget/slots or multiplicity < 1")
        self.tier1_budget_bytes, self.tier0_slots = int(tier1_budget_bytes), int(tier0_slots)
        self.min_loop_multiplicity, self.crf_decay = int(min_loop_multiplicity), float(crf_decay)
        self._tick, self._tier0, self._tier1 = 0, [], {}  # type: ignore[var-annotated]
        self.stats = TwoTierStats()

    def _priority(self, e: _Tier1Entry) -> tuple[int, float, int]:
        return (e.multiplicity, e.multiplicity * e.crf * math.exp(-self.crf_decay * (self._tick - e.last_tick)), e.last_tick)

    def _pop_tier0(self, key: BankCacheKey) -> Any | None:
        for idx in range(len(self._tier0) - 1, -1, -1):
            k, val, nbytes = self._tier0[idx]
            if k == key:
                del self._tier0[idx]
                self.stats.tier0_live_bytes -= nbytes
                return val
        return None

    def _push_tier0(self, key: BankCacheKey, value: Any, nbytes: int) -> None:
        if self.tier0_slots <= 0:
            return
        self._pop_tier0(key)
        while len(self._tier0) >= self.tier0_slots:
            self.stats.tier0_live_bytes -= self._tier0.pop(0)[2]
        self._tier0.append((key, value, nbytes))
        self.stats.tier0_live_bytes += nbytes
        self.stats.tier0_peak_bytes = max(self.stats.tier0_peak_bytes, self.stats.tier0_live_bytes)

    def _try_admit_tier1(self, key: BankCacheKey, value: Any, nbytes: int, mult: int) -> bool:
        if mult < self.min_loop_multiplicity or nbytes > self.tier1_budget_bytes:
            return False
        need = self.stats.tier1_live_bytes + nbytes - self.tier1_budget_bytes
        if need > 0:
            eligible = sorted((self._priority(e), k, e.nbytes) for k, e in self._tier1.items() if e.multiplicity <= mult)
            victims, freed = [], 0
            for _, vk, vbytes in eligible:
                victims.append(vk)
                freed += vbytes
                if freed >= need:
                    break
            if freed < need:
                return False
            for vk in victims:
                self.stats.tier1_live_bytes -= self._tier1.pop(vk).nbytes
                self.stats.tier1_evictions += 1
        self._pop_tier0(key)
        self._tier1[key] = _Tier1Entry(value, nbytes, mult, 1.0, self._tick)
        self.stats.tier1_live_bytes += nbytes
        self.stats.tier1_peak_bytes = max(self.stats.tier1_peak_bytes, self.stats.tier1_live_bytes)
        return True

    def get_or_dequant(
        self, key: BankCacheKey, dequant_fn: Callable[[], Any], *,
        phase: str = "fwd", loop_multiplicity: int = 1, size_fn: Callable[[Any], int] = tensor_nbytes,
    ) -> Any:
        """Fetch cached weight (Tier-1 -> Tier-0) or dequantize & place fail-closed."""
        if phase not in _VALID_PHASES or loop_multiplicity < 1:
            raise ValueError(f"Invalid phase={phase!r} or loop_multiplicity={loop_multiplicity}")
        self._tick += 1
        self.stats.total_calls += 1
        if (entry := self._tier1.get(key)) is not None:
            entry.crf = 1.0 + entry.crf * math.exp(-self.crf_decay * (self._tick - entry.last_tick))
            entry.last_tick = self._tick
            self.stats.tier1_hits += 1
            return entry.value
        if phase == "bwd" and (cached := self._pop_tier0(key)) is not None:
            self.stats.tier0_hits += 1
            return cached
        self.stats.misses += 1
        value = dequant_fn()
        nbytes = int(size_fn(value))
        if not self._try_admit_tier1(key, value, nbytes, loop_multiplicity) and phase == "recompute":
            self._push_tier0(key, value, nbytes)
        return value

    def end_layer_backward(self) -> int:
        """Record Tier-0 bytes at layer boundary (0 B when LIFO handoff is balanced)."""
        live = self.stats.tier0_live_bytes
        self.stats.max_inter_layer_tier0_bytes = max(self.stats.max_inter_layer_tier0_bytes, live)
        return live

    def verify_kirchhoff_invariants(self, *, require_zero_boundary: bool = True) -> None:
        """Fail-closed check of budget conservation, disjointness, and m-priority floor."""
        t1_sum, t0_sum = sum(e.nbytes for e in self._tier1.values()), sum(nb for _, _, nb in self._tier0)
        if t1_sum != self.stats.tier1_live_bytes or t1_sum > self.tier1_budget_bytes:
            raise RuntimeError(f"Tier-1 Kirchhoff budget violation: {t1_sum} vs cap {self.tier1_budget_bytes}")
        if t0_sum != self.stats.tier0_live_bytes or not set(self._tier1).isdisjoint(k for k, _, _ in self._tier0):
            raise RuntimeError("Tier-0 accounting or disjointness violation")
        if any(e.multiplicity < self.min_loop_multiplicity for e in self._tier1.values()):
            raise RuntimeError("Non-looped bank leaked into Tier-1 Kirchhoff arena")
        if require_zero_boundary and self.stats.max_inter_layer_tier0_bytes != 0:
            raise RuntimeError(f"Tier-0 leaked {self.stats.max_inter_layer_tier0_bytes} B across layer boundary")
