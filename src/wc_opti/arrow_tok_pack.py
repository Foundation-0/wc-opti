# SPDX-License-Identifier: Apache-2.0
"""P1: Single-pass B=2048 inline-filtered Arrow tokenization + silitok + BFD pack."""
from __future__ import annotations

from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from wc_opti.pack_parity import pack_bfd_reference
from wc_opti.silitok_pack import TokenizerContract, pack_bfd_arrow, validate_arrow_contract

try:
    import numpy as np
    import pyarrow as pa
except ImportError:  # pragma: no cover
    np = pa = None  # type: ignore[assignment]


@dataclass(frozen=True)
class ArrowTokStats:
    """Telemetry for single-pass vs three-pass CPU preparation parity."""

    input_rows: int
    kept_rows: int
    rejected_rows: int
    output_rows: int
    total_tokens: int
    tokenizer_calls: int
    arrow_passes: int


def pinned_worker_env() -> dict[str, str]:
    """Pin tokenizer Rust threads to 1 so num_proc=16 honors PINNED_CPU_LIMIT<=1.05."""
    return {"TOKENIZERS_PARALLELISM": "false", "RAYON_NUM_THREADS": "1"}


def _eos_id(tokenizer: Any) -> int | None:
    eos = getattr(tokenizer, "eos_token_id", None)
    return int(eos) if isinstance(eos, int) and not isinstance(eos, bool) else None


def _encode_one(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode_one"):
        return list(tokenizer.encode_one(text))
    if hasattr(tokenizer, "encode_batch") and hasattr(tokenizer, "encode"):
        enc = tokenizer.encode(text, add_special_tokens=False)
        return list(enc.ids if hasattr(enc, "ids") else enc)
    out = tokenizer(text, add_special_tokens=False, truncation=False)
    return list(out["input_ids"] if isinstance(out, Mapping) else out)


def _encode_batch(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    if not texts: return []
    if hasattr(tokenizer, "encode_batch"):
        encs = tokenizer.encode_batch(texts, add_special_tokens=False) if hasattr(tokenizer, "encode") else tokenizer.encode_batch(texts)
        return [list(e.ids) if hasattr(e, "ids") else list(e) for e in encs]
    raw_tok = getattr(tokenizer, "_tokenizer", None)
    if raw_tok is not None and hasattr(raw_tok, "encode_batch"):
        return [list(e.ids) for e in raw_tok.encode_batch(texts, add_special_tokens=False)]
    out = tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)
    return [list(row) for row in (out["input_ids"] if isinstance(out, Mapping) else out)]

def reference_three_pass_tokenize_pack(
    texts: Sequence[Any], tokenizer: Any, max_length: int, *,
    append_eos: bool = True, pack_sequences: bool = True, pack_batch_rows: int = 1000,
) -> tuple[Any, ArrowTokStats]:
    """Halo v1.3.0 baseline: unbatched map + dead mask + 2nd Arrow filter + list BFD."""
    if pa is None or np is None: raise RuntimeError("pyarrow and numpy are required")
    eos_id, truncate, tok_calls = _eos_id(tokenizer), not pack_sequences, 0
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else -1
    raw_ids, raw_masks = [], []
    for text in texts:
        if not isinstance(text, str) or not text:
            raw_ids.append([])
            raw_masks.append([])
            continue
        tok_calls += 1
        ids = _encode_one(tokenizer, text)
        if cap >= 0 and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids = ids + [eos_id]
        raw_ids.append(ids)
        raw_masks.append([1] * len(ids))
    tbl1 = pa.table({
        "input_ids": pa.array(raw_ids, type=pa.list_(pa.int32())),
        "attention_mask": pa.array(raw_masks, type=pa.list_(pa.int8())),
    })
    tbl2 = tbl1.filter(pa.array([len(r) > 0 for r in raw_ids], type=pa.bool_()))
    kept, rejected = tbl2.num_rows, len(texts) - tbl2.num_rows
    if pack_sequences:
        p_ids, p_lens = pack_bfd_reference(tbl2.column("input_ids").to_pylist(), seq_length=max_length, batch_rows=pack_batch_rows)
        out_tbl = pa.table({"input_ids": pa.array(p_ids, type=pa.list_(pa.int32())), "seq_lengths": pa.array(p_lens, type=pa.list_(pa.int32()))})
        return out_tbl, ArrowTokStats(len(texts), kept, rejected, out_tbl.num_rows, sum(len(r) for r in p_ids), tok_calls, 3)
    tot = len(tbl2.column("input_ids").combine_chunks().flatten()) if kept else 0
    return tbl2, ArrowTokStats(len(texts), kept, rejected, kept, tot, tok_calls, 2)


def tokenize_and_pack_arrow(
    texts: Sequence[Any], tokenizer: Any, max_length: int, *,
    batch_size: int = 2048, append_eos: bool = True, pack_sequences: bool = True,
    pack_batch_rows: int = 1000, contract: TokenizerContract | None = None,
) -> tuple[Any, ArrowTokStats]:
    """P1 single-pass B=2048 inline-filtered Arrow tokenize + silitok + heap-BFD."""
    if pa is None or np is None:
        raise RuntimeError("pyarrow and numpy are required")
    if batch_size <= 0 or max_length <= 0:
        raise ValueError("batch_size and max_length must be positive")
    eos_id, truncate = _eos_id(tokenizer), not pack_sequences
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else -1
    rejected, tok_calls = 0, 0
    flat_vals = array("i")
    offsets_list = array("i", [0])

    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        valid = [t for t in chunk if isinstance(t, str) and t]
        rejected += len(chunk) - len(valid)
        if not valid:
            continue
        tok_calls += 1
        for ids in _encode_batch(tokenizer, valid):
            if cap >= 0 and len(ids) > cap:
                ids = ids[:cap]
            if add_eos:
                ids.append(eos_id)  # type: ignore[arg-type]
            if not ids:
                rejected += 1
                continue
            flat_vals.extend(ids)
            offsets_list.append(len(flat_vals))

    offsets = np.frombuffer(offsets_list, dtype=np.int32)
    values = np.frombuffer(flat_vals, dtype=np.int32)
    if contract is not None:
        validate_arrow_contract(offsets, values, contract)
    ids_arr = pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(values, type=pa.int32()))
    kept = len(offsets) - 1
    if pack_sequences:
        packed = pack_bfd_arrow(pa.table({"input_ids": ids_arr}), seq_length=max_length, batch_rows=pack_batch_rows)
        tot = len(packed.column("input_ids").combine_chunks().flatten()) if packed.num_rows else 0
        return packed, ArrowTokStats(len(texts), kept, rejected, packed.num_rows, tot, tok_calls, 1)
    mask_arr = pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(np.ones(len(values), dtype=np.int8), type=pa.int8()))
    return pa.table({"input_ids": ids_arr, "attention_mask": mask_arr}), ArrowTokStats(len(texts), kept, rejected, kept, int(values.size), tok_calls, 1)
