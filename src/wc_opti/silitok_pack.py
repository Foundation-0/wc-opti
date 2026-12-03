# SPDX-License-Identifier: Apache-2.0
"""silitok-contract vectorized Arrow/NumPy BFD sequence packer for *-cpu16."""
from __future__ import annotations

import bisect
import heapq
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from wc_opti.pack_parity import halo_digest_rows, pack_bfd_reference

try:
    import numpy as np, pyarrow as pa
except ImportError:  # pragma: no cover
    np = pa = None  # type: ignore[assignment]


@dataclass(frozen=True)
class TokenizerContract:
    """Fail-closed tokenizer contract aligned with Moissanite-Labs/silitok."""

    name: str
    vocab_size: int
    bos_token_id: int | None
    eos_token_ids: tuple[int, ...]
    require_bos: bool = False
    padded_vocab_size: int | None = None

    @property
    def max_vocab(self) -> int:
        return self.padded_vocab_size if self.padded_vocab_size is not None else self.vocab_size


GEMMA4_CONTRACT = TokenizerContract("gemma4", 262144, 2, (1, 106), require_bos=True)
INKLING2_CONTRACT = TokenizerContract("inkling2", 200058, None, (200006,), False, 201024)
GPTOSS_CONTRACT = TokenizerContract("gpt_oss", 201088, None, (200002,), require_bos=False)


def validate_docs_contract(docs: Sequence[Sequence[int]], contract: TokenizerContract) -> int:
    """Fail-closed BOS and [0, max_vocab) validator for Python sequence inputs."""
    total, vmax = 0, contract.max_vocab
    for idx, doc in enumerate(docs):
        if not doc:
            raise ValueError(f"{contract.name}: empty token sequence at row {idx}")
        if contract.require_bos and doc[0] != contract.bos_token_id:
            raise ValueError(f"{contract.name}: row {idx} missing BOS={contract.bos_token_id} (got {doc[0]})")
        for tid in doc:
            if isinstance(tid, bool) or tid < 0 or tid >= vmax:
                raise ValueError(f"{contract.name}: token {tid!r} out of [0, {vmax}) at row {idx}")
        total += len(doc)
    return total


def validate_arrow_contract(offsets: Any, values: Any, contract: TokenizerContract) -> int:
    """Zero-copy NumPy O(N) contract check over flattened Arrow offsets/values."""
    lengths = np.diff(offsets)
    if lengths.size and int(lengths.min()) <= 0:
        raise ValueError(f"{contract.name}: empty token sequence detected in Arrow batch")
    if values.size and (int(values.min()) < 0 or int(values.max()) >= contract.max_vocab):
        raise ValueError(f"{contract.name}: token IDs outside [0, {contract.max_vocab})")
    if contract.require_bos and lengths.size:
        firsts = values[offsets[:-1]]
        if not bool(np.all(firsts == contract.bos_token_id)):
            bad = int(np.flatnonzero(firsts != contract.bos_token_id)[0])
            raise ValueError(f"{contract.name}: row {bad} missing BOS={contract.bos_token_id} (got {int(firsts[bad])})")
    return int(values.size)


def _bfd_assign_bins(lengths: Sequence[int], seq_length: int) -> tuple[list[list[int]], list[list[int]]]:
    """C-backed bisect Best-Fit Decreasing with exact lowest-index min-heap tie-break."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    active_caps: list[int] = []
    buckets: dict[int, list[int]] = {}
    bin_docs: list[list[int]] = []
    bin_lens: list[list[int]] = []
    bisect_left, insort = bisect.bisect_left, bisect.insort
    heappop, heappush = heapq.heappop, heapq.heappush

    for doc_idx in order:
        dlen = lengths[doc_idx]
        pos = bisect_left(active_caps, dlen)
        if pos < len(active_caps):
            cap = active_caps[pos]
            heap = buckets[cap]
            b = heappop(heap)
            if not heap:
                del active_caps[pos]
                del buckets[cap]
            bin_docs[b].append(doc_idx)
            bin_lens[b].append(dlen)
            rem = cap - dlen
        else:
            b, rem = len(bin_docs), seq_length - dlen
            bin_docs.append([doc_idx])
            bin_lens.append([dlen])
        if rem > 0:
            rem_heap = buckets.get(rem)
            if rem_heap is None:
                buckets[rem] = [b]
                insort(active_caps, rem)
            else:
                heappush(rem_heap, b)
    return bin_docs, bin_lens


def pack_bfd_arrow(
    table: Any, seq_length: int, *, batch_rows: int = 1000, contract: TokenizerContract | None = None
) -> Any:
    """Zero-copy PyArrow/NumPy BFD packer producing bit-identical HALO digests."""
    if pa is None or np is None:
        raise RuntimeError("pyarrow and numpy are required for pack_bfd_arrow")
    col = table.column("input_ids").combine_chunks()
    offsets = col.offsets.to_numpy(zero_copy_only=False)
    offsets = offsets - offsets[0]
    values = col.flatten().to_numpy(zero_copy_only=False)
    if contract is not None:
        validate_arrow_contract(offsets, values, contract)
    raw_lens = np.minimum(np.diff(offsets), seq_length)
    out_vals = np.empty(int(raw_lens.sum()), dtype=values.dtype)
    out_row_offsets, out_seq_lens, out_seq_offsets, cursor = [0], [], [0], 0
    for start in range(0, len(offsets) - 1, batch_rows):
        bin_docs, bin_lens = _bfd_assign_bins(raw_lens[start : start + batch_rows].tolist(), seq_length)
        for docs_in_bin, blens in zip(bin_docs, bin_lens):
            for local_idx, dlen in zip(docs_in_bin, blens):
                s0 = int(offsets[start + local_idx])
                out_vals[cursor : cursor + dlen] = values[s0 : s0 + dlen]
                cursor += dlen
            out_row_offsets.append(cursor)
            out_seq_lens.extend(blens)
            out_seq_offsets.append(len(out_seq_lens))
    return pa.table({
        "input_ids": pa.ListArray.from_arrays(pa.array(out_row_offsets, type=pa.int32()), pa.array(out_vals)),
        "seq_lengths": pa.ListArray.from_arrays(pa.array(out_seq_offsets, type=pa.int32()), pa.array(out_seq_lens, type=pa.int32())),
    })


__all__ = [
    "GEMMA4_CONTRACT", "GPTOSS_CONTRACT", "INKLING2_CONTRACT", "TokenizerContract",
    "_bfd_assign_bins", "halo_digest_rows", "pack_bfd_arrow", "pack_bfd_reference",
    "validate_arrow_contract", "validate_docs_contract",
]
