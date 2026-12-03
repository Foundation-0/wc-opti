# SPDX-License-Identifier: Apache-2.0
"""Reference BFD packer & exact HALO digest_rows() parity helper."""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Sequence
from typing import Any

try:
    import pyarrow as pa
except ImportError:  # pragma: no cover
    pa = None  # type: ignore[assignment]


def pack_bfd_reference(
    docs: Sequence[Sequence[int]], seq_length: int, batch_rows: int = 1000
) -> tuple[list[list[int]], list[list[int]]]:
    """HALO/TRL-style per-batch Python list BFD packer (lowest-index best-fit tie-break)."""
    out_ids: list[list[int]] = []
    out_lens: list[list[int]] = []
    for start in range(0, len(docs), batch_rows):
        chunk = [list(d[:seq_length]) for d in docs[start : start + batch_rows]]
        order = sorted(range(len(chunk)), key=lambda i: (-len(chunk[i]), i))
        bins_ids: list[list[int]] = []
        bins_lens: list[list[int]] = []
        free: list[int] = []
        for idx in order:
            seq = chunk[idx]
            dlen = len(seq)
            best_b, best_rem = -1, seq_length + 1
            for b, rem in enumerate(free):
                if dlen <= rem < best_rem:
                    best_b, best_rem = b, rem
            if best_b >= 0:
                bins_ids[best_b].extend(seq)
                bins_lens[best_b].append(dlen)
                free[best_b] -= dlen
            else:
                bins_ids.append(list(seq))
                bins_lens.append([dlen])
                free.append(seq_length - dlen)
        out_ids.extend(bins_ids)
        out_lens.extend(bins_lens)
    return out_ids, out_lens


def halo_digest_rows(input_ids: Any, seq_lengths: Any, block_rows: int = 256) -> dict[str, Any]:
    """Exact replica of halo scripts/benchmarks/reference/preparation.py:digest_rows."""
    is_arrow = pa is not None and isinstance(input_ids, (pa.Array, pa.ChunkedArray))
    n_rows = len(input_ids)
    total_sha, blocks, tokens = hashlib.sha256(), [], 0
    if is_arrow:
        cols = []
        for name, arr in (("input_ids", input_ids.combine_chunks()), ("seq_lengths", seq_lengths.combine_chunks())):
            off = arr.offsets.to_numpy(zero_copy_only=False)
            cols.append((name, off - off[0], arr.flatten().to_numpy(zero_copy_only=False).astype("<i8", copy=False)))
        for b0 in range(0, n_rows, block_rows):
            bsha = hashlib.sha256()
            for r in range(b0, min(b0 + block_rows, n_rows)):
                for name, off, vals in cols:
                    s0, s1 = int(off[r]), int(off[r + 1])
                    hdr, pay = f"{name}|({s1 - s0},)".encode(), vals[s0:s1].tobytes()
                    total_sha.update(hdr)
                    total_sha.update(pay)
                    bsha.update(hdr)
                    bsha.update(pay)
                    if name == "input_ids":
                        tokens += s1 - s0
            blocks.append(bsha.hexdigest()[:16])
    else:
        for b0 in range(0, n_rows, block_rows):
            bsha = hashlib.sha256()
            for r in range(b0, min(b0 + block_rows, n_rows)):
                for name, seq in (("input_ids", input_ids[r]), ("seq_lengths", seq_lengths[r])):
                    hdr = f"{name}|({len(seq)},)".encode()
                    pay = struct.pack(f"<{len(seq)}q", *seq)
                    total_sha.update(hdr)
                    total_sha.update(pay)
                    bsha.update(hdr)
                    bsha.update(pay)
                    if name == "input_ids":
                        tokens += len(seq)
            blocks.append(bsha.hexdigest()[:16])
    return {"content_sha256": total_sha.hexdigest(), "batch_digests": {"0": blocks}, "rows": n_rows, "tokens": tokens}
