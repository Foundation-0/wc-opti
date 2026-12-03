# Submission

<!-- One page at most. Keep strictly in step with competition/submission.yaml in the same commit; state no number here that the manifest does not hold. -->

## Track

- Track: `opt-inkling` (see `simulated_submission/submission_opt_gpu.yaml` / `submission_opt_cpu16.yaml`)
- Model: `thinkingmachines/Inkling-2-Mini` (GPU SFT) / `thinkingmachines/Inkling-2-Small` (CPU-16 data processing)
- Category (optimization tracks): `sft-step-time` (GPU) / `data-processing` (CPU-16)
- Reference row (optimization tracks): `inkling2-mini-sft-lora-1gpu` / `inkling2-small-data-processing-cpu16`
- Best-use tracks: `modal` (GPU manifest) / `none` (CPU-16 manifest)
- Team lead: `@ahrazzle`
- Branch of the public fork that holds the final code: `opt-inkling` (staged in `Foundation-0/wc-opti`; to be ported 1:1 to `<lead>/halo-private` and `<lead>/halo`)

## What changed and why

1. **Fused Softcapped SwiGLU + Shape-Guarded Chunked LM Head (`opt-inkling` GPU):** Replaced eager FP32 `Inkling2SoftcappedSwiGLU` with a packed `[gate | up]` Triton kernel (`src/wc_opti/glu_combine.py`) and gated Liger chunked softcapped LM head + cross-entropy at `>= 4096` tokens (`src/wc_opti/fused_head.py`), avoiding small-batch launch overhead while freeing `17.01 GiB` reserved VRAM at `8192x1`.
2. **Day-2 `P2` 2-Tier `FrozenBank` & Tiled `AttnRes`/`MsgGate` (`src/wc_opti/frozen_bank_v2.py`, `tiled_attnres.py`):** Stages a `0 B` cross-layer LIFO `recompute->bwd` ring (`-33.3%` dequants) plus a `3x`-loop Kirchhoff arena (`-88.9%` on `L6..17`) and column-tiled FP32-register `AttnRes`/`MsgGate` kernels to break the `12.8k` OOM wall.
3. **Day-2 `P1` Single-Pass Arrow Tokenization & Packing (`src/wc_opti/arrow_tok_pack.py`):** Collapses Halo's 3-pass unbatched text tokenization, rejected-row filter, dead `attention_mask` allocation, and Python-list BFD packer into one `B=2048` zero-copy PyArrow pass with bit-identical `digest_rows()` SHA-256.

## Result

- **GPU SFT (`inkling2-mini-sft-lora-1gpu`, `1x NVIDIA H200`, `HALO_OPT_FUSED_HEAD_MIN_TOKENS=4096`, seed `42`, Day-1 preliminary `repeats=2`):**
  - Headline (`seq 8192, batch 1`): `2746.30 -> 3062.87 tok/s/GPU` (`1.1153x`, `-17.01 GiB` reserved VRAM, `0.018%` mean loss delta, exact `batch_digests`).
  - `seq 1024, batch 1`: `1019.76 -> 1076.05 tok/s/GPU` (`1.0552x`).
- **CPU-16 (`inkling2-small-data-processing-cpu16`):** Official `100,000`-row `compare.py run --repeats 3` numbers pending port onto `<lead>/halo-private` (`baseline: null`, `value: null` in simulated manifest).

## How to reproduce

```bash
# GPU SFT point (1x NVIDIA H200, ~15 minutes including cold load)
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1

# CPU-16 data-processing row (16 pinned CPUs, ~4 minutes)
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

## What it builds on

- `https://github.com/whitecircle/halo` (`v1.3.0`, `competition` commit `2e91de0e3aab1387d608845ecc3ec119c7924775`)
- `https://github.com/linkedin/Liger-Kernel` (chunked linear cross-entropy backend used by `fused_head.py`)

## Limits

- Preliminary Day-1 GPU numbers cover `1024x1` and `8192x1` (`repeats=2`); full `compare.py run --repeats 3` across `1k..32k` (`b=1` and `b=max`) plus Day-2 `P2` GPU ablations and `P1` 100k CPU-16 runs are required before setting `final_review: true`.
- `fused_head` is disabled below `4096` tokens because eager BF16 `lm_head` is faster at `1024` tokens.

## Acknowledgment

- Rules read and accepted by: `@ahrazzle`, `2026-12-03` *(template placeholder; confirm in `<lead>/halo-private` first commit after GitHub App installation)*
