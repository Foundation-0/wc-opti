# HALO `v1.3.0` Baseline Audit (`opt-*` Play A)

Read-only static and protocol audit of upstream **`whitecircle/halo@competition`** (`whitehalo==1.3.0`) conducted to ground our modular `<150 LoC` `src/wc_opti/` optimization overlay and cloud benchmark harness.

## 1. Pinned Upstream Reference & Evaluation Environment

| Field | Verified Value |
|---|---|
| Upstream Repo & Branch | `https://github.com/whitecircle/halo` (`competition`) |
| Pinned Base Commit SHA | `2e91de0e3aab1387d608845ecc3ec119c7924775` |
| Package Version | `halo==1.3.0` (`requires-python >=3.12,<3.13`) |
| Base Container Images | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`H100`/`H200`), `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`B200`/`B300`) |
| PyTorch / CUDA Pin | `PyTorch 2.11.0+cu130` over NGC `nvcr.io/nvidia/pytorch:26.03-py3` (`nvidia-cublas==13.8.0.4`) |
| Reference Benchmark Driver | `python scripts/benchmarks/reference/compare.py list \| show <row> \| data <row> \| run <row> \| measure <row> \| rl <row> \| report <dir>` |
| Rerun Compliance Budget | `< 30 min` end-to-end (`>= 2` base + `>= 2` head launches on judge rerun; `MIN_REPEATS=3` standard in `judging.py`, `FLOOR=2` only for 4 Muse rows in `competition/relaxed_repeats.py`) |
| Scoring / Noise Rules (`judging.py`) | `NOISE_MARGIN=0.01` (`4 * repeat_deviation`), `STEP1_LOSS_FLOOR=0.01`, `LOSS_MEAN_FLOOR=0.005`, `geometric_mean` across required grid points (`1k..32k` at `b=1, b=max`), `0` edits to `scripts/benchmarks/reference/`, `0` `pyproject.toml` installs |

## 2. Verified `v1.3.0` Bottlenecks Targeted by `src/wc_opti/`

### 2.1 `GluCombine.softcapped_silu` (`opt-inkling` — `Inkling-2-Mini` & `Inkling-2-Small`)
- **Upstream Files:** `halo/kernels/fused_glu.py` (lines `23-25`, `119-205`, `306-362`), `halo/distributed/expert_parallel/families/inkling2.py` (lines `33-38`), `agent-docs/models/inkling2.md` (lines `13`, `61`, `164`).
- **Observed Gap:** `GluCombine` implements Triton kernels only for `_SILU = 0`, `_GELU_TANH = 1`, and `_CLAMPED_SILU = 2` (`gptoss`, `clamped_silu`, `silu_then_clamp`). It omits `Inkling2SoftcappedSwiGLU`:
  ```text
  act(gate, up) = softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)
  where softcap(x, c) = c * tanh(x / c)   (computed in FP32)
  ```
  Consequently, `EPInkling2MoELayer` latches eager `experts.act_fn.forward`, incurring 6+ extra HBM round-trips and holding intermediate FP32 autograd activations per expert call.
- **High-Leverage Memory Finding (`agent-docs/models/inkling2.md:164`):** On `inkling2-mini-sft-lora-1gpu` (`1x H200`, `94 GiB` allocator cap, `48` effective layer calls via `3`-pass loop on layers `6..17`), stock HALO peaks at `81.5 GiB` (`7,326` tok), `91.5 GiB` (`9,843` tok), and **OOMs at `12.8k` tokens specifically inside the expert GLU**.
- **Our Module (`src/wc_opti/glu_combine.py`):** Fused packed `[gate | up]` operator saving only raw BF16 `gate_up` for backward and recomputing FP32 `tanh`/`sigmoid` + exact analytic derivatives in registers, eliminating both HBM round-trips and eager GLU intermediate allocations.

### 2.2 `EPGptOssMoELayer` Single Grouped-GEMM `[gate | up]` (`whitecircle/halo#267`, `opt-gpt-oss`)
- **Upstream Files:** `halo/distributed/expert_parallel/families/gpt_oss.py` (lines `30-49`, `139-159`), `halo/models/moe/expert_layout.py` (lines `79-88`).
- **Observed Gap:** Because `gate_up_proj` arrives interleaved (`[g0, u0, g1, u1, ...]`) and stride-2 slicing on grouped GEMM causes NaN gradients, `_adopt_expert_params` splits into two separate parameters (`gate_proj_gmm`, `up_proj_gmm`) and `_grouped_expert_ffn` launches **two** `F.grouped_mm` + **two** `MoEExpertBiasGather` calls per MoE layer before calling `self._gptoss_glu(gate, up)`.
- **Our Module (`src/wc_opti/glu_combine.py`):** De-interleaves once at parameter adoption into contiguous `[all_gate | all_up]` (`gate_up_proj_gmm` and `gate_up_proj_gmm_bias`), cutting two grouped GEMMs + two bias gathers to **one** grouped GEMM + **one** bias gather straight into `GluCombine.gptoss.packed(...)`.

### 2.3 `FrozenExpertBank` Dequantization Cache (`9s / 19s` Gap — `opt-meta` & `opt-inkling`)
- **Upstream Files:** `halo/kernels/lowp/frozen_bank.py` (lines `83-122`, `163-181`), `halo/kernels/lowp/dequant_triton.py` (lines `32-98`), `halo/distributed/expert_parallel/moe_layer/frozen_banks.py` (lines `77-83`), `agent-docs/models/muse-spark.md` (line `111`), `agent-docs/models/inkling2.md` (lines `129`, `176`).
- **Observed Gap:** `_FrozenBankGroupedMM.forward` calls `bank.dequantize_linear().to(mat_a.dtype).transpose(1, 2)` and `_FrozenBankGroupedMM.backward` repeats the exact same full-bank `[E, N, K]` Triton dequantization + `.to(dtype)` cast from scratch (plus a 3rd dequantization under activation checkpointing!).
  - **Muse Spark (`muse-spark-open-sft-lora-ep8`):** `6.50 ms/layer` on B300 × `60` packed layers × `8` micro-batches × `3` passes = **`~9 s` out of a `19 s` training step**.
  - **Inkling-2-Small (`inkling2-small-sft-lora-ep4`):** `0.69 ms/bank` per 16-expert `[4608, 4608]` NVFP4 bank on B300 (`7.6 GiB` dequantized scratch for gate/up during backward).
- **Our Module (`src/wc_opti/frozen_bank_cache.py`):** Content/version-keyed `FrozenBankCache` with strict VRAM budget (`max_bytes`) + LRU eviction and zero-copy dtype matching, eliminating redundant forward/recompute/backward dequantizations while guaranteeing zero OOM escalation when headroom is tight.

### 2.4 `*-cpu16` Offline Tokenization & BFD Packing (All 7 Model Tracks)
- **Upstream Files:** `halo/data/preprocessed/tokenization.py` (lines `234-241`), `halo/data/pipeline/text_rows.py` (lines `155-182`), `halo/data/pipeline/coordinated_map.py` (lines `45-68`, `426-477`), `scripts/benchmarks/reference/preparation.py` (lines `128-171`).
- **Observed Gap:**
  1. `tokenize_dataset` invokes `build_text_row_processor` **unbatched** row-by-row across 100,000 rows (`coordinated_map` default `batched=False`).
  2. `coordinated_pack` invokes TRL `_pack_bfd` per `_PACK_BATCH_ROWS=1000` slice with Python list conversions and per-row dict overhead.
  3. Every `*-cpu16` row is judged by **`digest_rows()` SHA-256** (`scripts/benchmarks/reference/preparation.py:141-171`) over exact `(input_ids, seq_lengths)` rows in order, so any packer speedup must be **100% bit-identical**.
- **Official `rows.yaml` `*-cpu16` Baselines (`100,000` FineWeb-Edu rows, `max_length=4096`, `HALO_DATASET_NUM_PROC=16`):**

| Reference Row ID | Category | Official `v1.3.0` Baseline (`rows.yaml`) | Output Volume |
|---|---|---:|---|
| `gemma4-26b-a4b-data-processing-cpu16` | `data-processing` | `3,639 rows/s` (`27.5 s` bake) | `22,159` packed rows (`90.46M` tok) |
| `gemma4-26b-a4b-tokenization-cpu16` | `tokenization` | `4.44 M tok/s` (`23.3 s` stage) | `103.53M` tokens |
| `inkling2-small-data-processing-cpu16` | `data-processing` | `4,409 rows/s` (`22.7 s` bake) | `23,469` packed rows (`95.78M` tok) |
| `inkling2-small-tokenization-cpu16` | `tokenization` | `5.73 M tok/s` (`19.3 s` stage) | `110.43M` tokens |
| `gpt-oss-20b-data-processing-cpu16` | `data-processing` | `4,531–4,672 rows/s` (`21.4–22.1 s` bake) | `21,652` packed rows (`88.35M` tok) |
| `gpt-oss-20b-tokenization-cpu16` | `tokenization` | `4.98–5.71 M tok/s` (`17.6–20.2 s` stage) | `100.67M` tokens |
| `qwen3-4b-data-processing-cpu16` | `data-processing` | `3,936 rows/s` (`25.4 s` bake) | `22,199` packed rows (`90.59M` tok) |
| `qwen3-4b-tokenization-cpu16` | `tokenization` | `4.36 M tok/s` (`23.8 s` stage) | `104.00M` tokens |
| `mistral-small-4-data-processing-cpu16` | `data-processing` | `4,996 rows/s` (`20.0 s` bake) | `22,345` packed rows (`91.19M` tok) |
| `nemotron-3.5-lightning-data-processing-cpu16` | `data-processing` | `4,830 rows/s` (`20.7 s` bake) | `22,345` packed rows (`91.19M` tok) |
| `muse-glimmer-30b-data-processing-cpu16` | `data-processing` | `4,298 rows/s` (`23.3 s` bake) | `21,713` packed rows (`88.60M` tok) |

- **Our Module (`src/wc_opti/silitok_pack.py`):** Zero-copy PyArrow `ListArray` buffer slicing + vectorized NumPy `silitok` contract validation (`BOS=2` for Gemma 4, `[0, vocab_size)` bounds) + deterministic `O(N log N)` segment-tree BFD packing with bit-identical `digest_rows()` SHA-256 parity.

### 2.5 `opt-gemma` (`Gemma 4 26B-A4B`) Secondary Roofline Notes (`agent-docs/models/gemma4.md:86-96`)
- `gemma4-26b-a4b-sft-ep2` (`2x GPU`, `14,980 tok/s @ 2k`, `16,204 tok/s @ 16k` on 2× B300) uses compiled FlexAttention on sliding layers (`head_dim=256`, `window=1024`) and matmul attention on global layers (`head_dim=512`) up to a `2 GiB` saved-scores cutoff (`16` heads × `4,096` tok), beyond which it falls back to mem-efficient SDPA (`6.53 ms -> 19.7 ms`).
- **Recommendation for First Cloud GPU Fire:** Start with **`inkling2-mini-sft-lora-1gpu`** (`1x H200/B200`, fastest `<30m` iteration, directly exercises `GluCombine.softcapped_silu` + 12.8k OOM unlock), followed immediately by **`gpt-oss-20b-sft-ep2`** (`#267` 1-GEMM) and **`gemma4-26b-a4b-sft-ep2`** + `*-cpu16` tracks.
