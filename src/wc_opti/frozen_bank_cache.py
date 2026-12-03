# SPDX-License-Identifier: Apache-2.0
"""Content-keyed, VRAM-budgeted FrozenExpertBank dequantization cache."""

from __future__ import annotations

import hashlib
import os
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_LUT = tuple(v if c < 8 else -v for c in range(16) for v in (_E2M1_MAG[c & 7],))


def _default_cache_enabled() -> bool:
    return os.environ.get("HALO_OPT_FROZEN_CACHE", "1").strip().lower() not in ("0", "false", "off")


@dataclass(frozen=True)
class BankCacheKey:
    """Exact invalidation key: weight identity + content digest + format/dtype/layout."""

    bank_id: str
    content_digest: str
    quant_format: str
    out_dtype: str
    transposed: bool = False


@dataclass
class CacheStats:
    """Telemetry counters for ablation and headroom monitoring."""

    hits: int = 0
    misses: int = 0
    evictions: int = 0
    bypassed_oversize: int = 0
    current_bytes: int = 0
    max_bytes: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return 0.0 if total == 0 else self.hits / total


def compute_bank_digest(data_bytes: bytes, scales_bytes: bytes, global_bytes: bytes = b"") -> str:
    """Deterministic SHA-256 prefix over packed buffers so any mutation invalidates cache."""
    sha = hashlib.sha256()
    for part in (data_bytes, scales_bytes, global_bytes):
        sha.update(len(part).to_bytes(8, "little"))
        sha.update(part)
    return sha.hexdigest()[:16]


def tensor_nbytes(obj: Any) -> int:
    """Byte footprint of a torch.Tensor, numpy.ndarray, bytes, or flat list."""
    if hasattr(obj, "element_size") and hasattr(obj, "numel"):
        return int(obj.element_size() * obj.numel())
    if hasattr(obj, "nbytes"):
        return int(obj.nbytes)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    return len(obj) * 8 if hasattr(obj, "__len__") else 64


class FrozenBankCache:
    """LRU cache eliminating 2-3x redundant FrozenExpertBank dequantizations per step."""

    def __init__(self, max_bytes: int, *, enabled: bool | None = None) -> None:
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
        self.enabled = _default_cache_enabled() if enabled is None else bool(enabled)
        self.max_bytes = int(max_bytes)
        self._entries: OrderedDict[BankCacheKey, tuple[Any, int]] = OrderedDict()
        self.stats = CacheStats(max_bytes=self.max_bytes)

    def get_or_dequant(
        self,
        key: BankCacheKey,
        dequant_fn: Callable[[], Any],
        *,
        size_fn: Callable[[Any], int] = tensor_nbytes,
    ) -> Any:
        if self.enabled and key in self._entries:
            self._entries.move_to_end(key)
            self.stats.hits += 1
            return self._entries[key][0]
        self.stats.misses += 1
        value = dequant_fn()
        if not self.enabled:
            return value
        nbytes = int(size_fn(value))
        if nbytes > self.max_bytes:
            self.stats.bypassed_oversize += 1
            return value
        while self._entries and (self.stats.current_bytes + nbytes > self.max_bytes):
            _, (_, evicted_bytes) = self._entries.popitem(last=False)
            self.stats.current_bytes -= evicted_bytes
            self.stats.evictions += 1
        self._entries[key] = (value, nbytes)
        self.stats.current_bytes += nbytes
        return value

    def invalidate(self, bank_id: str | None = None) -> int:
        """Drop all cached entries (or those belonging to bank_id)."""
        if bank_id is None:
            removed = len(self._entries)
            self._entries.clear()
            self.stats.current_bytes = 0
            return removed
        victim_keys = [k for k in self._entries if k.bank_id == bank_id]
        for k in victim_keys:
            _, nbytes = self._entries.pop(k)
            self.stats.current_bytes -= nbytes
        return len(victim_keys)

    def __len__(self) -> int:
        return len(self._entries)


def dequantize_nvfp4_row(packed_nibbles: bytes, block_scales: list[float], global_scale: float) -> list[float]:
    """Reference NVFP4 row decode (block_size=16, low nibble first) matching dequant_triton.py."""
    n_elems = len(packed_nibbles) * 2
    if n_elems % 16 != 0 or len(block_scales) != n_elems // 16:
        raise ValueError("NVFP4 row requires 16-element blocks and matching block_scales length")
    out = [0.0] * n_elems
    for i, byte in enumerate(packed_nibbles):
        lo_idx, hi_idx = 2 * i, 2 * i + 1
        scale = block_scales[lo_idx // 16] * global_scale
        out[lo_idx] = _E2M1_LUT[byte & 0x0F] * scale
        out[hi_idx] = _E2M1_LUT[(byte >> 4) & 0x0F] * scale
    return out
