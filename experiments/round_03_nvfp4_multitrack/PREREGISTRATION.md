# Preregistration: Round 03 — Multi-Track NVFP4 Stacked Waterfall & Full `*-cpu16` Sweep (`Big Run 1`)

## 1. Scope, Motivation & Pinned Provenance
- **Repository:** `Foundation-0/wc-opti` (`main`)
- **Pinned Upstream HALO:** `whitecircle/halo@competition` (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`)
- **Container Images:**
  - Hopper (`H100`, `H200`): `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`)
  - Blackwell (`B200`, `B300`): `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`
- **Hardware & Cache Reuse:** Modal / Nebius cloud `H200` / `B300` GPUs (`1x`, `2x`, `4x`, `8x`) + `16-vCPU` (`>=32 GiB` RAM) CPU workers; persistent weight/dataset cache reused across runs (`0` local GPU usage).
- **Round-02 Convergence Unlock:**
  - Round 02 proved `+glu_combine +fused_head +P2b` delivers **`1.3004x` (`+30.04%`)** and **`-25.002 GiB`** reserved VRAM (`-21.96%` J/step) on BF16 `inkling2-mini-sft-lora-1gpu` (`8192x1`), while isolated `P2a` `TwoTierFrozenBankCache` delivered **`6.011x`** steady (`3.714x` Step 1, `Δ=0.0`) across 48 real H200 NVFP4 banks — AND exposed two concrete gaps:
    1. `inkling2-mini-sft-lora-1gpu` loaded BF16 weights (`P2a calls=0`), whereas `frozen_quantized_experts: true` recipes (`inkling2-small-sft-lora-ep4`, `muse-spark-open-nvfp4-ep4-lora`, `muse-spark-open-sft-lora-ep8`) run live NVFP4 banks on every step.
    2. Upstream HALO `dequant_triton.py` required `K % 256 == 0`, forcing `Inkling-2-Mini` `down_proj` (`K=1152 = 9 * 128`) onto the slow eager path.
  - Round 03 deploys the cured **`K % 128 == 0` fused Triton dequantizer** (`src/wc_opti/frozen_bank_k128.py`, `BLOCK_K=128` for `K=1152`), the startup **row-0 & boundary-tile parity audit** (`src/wc_opti/quant_row0_audit.py`), and the full stacked **`P1 + P2a + P2b + P3 + Day-1`** overlay across live NVFP4 multi-GPU tracks and all `*-cpu16` tracks.

---

## 2. Primary Benchmark Arms & Hypotheses

### Arm A — Live NVFP4 Stacked Waterfall (`P2a 6.011x` + `K=1152` + `P2b +30.04%` + `fused_head -25 GiB` All Firing Live)
1. **`opt-inkling` (`inkling2-small-sft-lora-ep4`, `4x H200` / `4x B300`, `frozen_quantized_experts: true`):**
   - **Baseline:** Stock HALO `2e91de0e3aab` (`all HALO_OPT_* = 0`).
   - **Ablation Ladder:** `base -> +glu_combine +fused_head(>=4096) -> +P2a (Tier-0 + Tier-1 Kirchhoff + K128) -> +P2b (tiled_attnres + fused_msg_gate)`.
   - **Hypothesis A1:** All four GPU optimizations (`+glu_combine`, `+fused_head`, `+P2a` Kirchhoff NVFP4 cache, `+P2b` Triton AttnRes/MsgGate) fire simultaneously (`P2a calls > 0`, `attnres_calls > 0`, `msggate_calls > 0`), pushing `8192x1` / `16384x1` E2E speedup to **`>= 1.40x`** while preserving `>= 20 GiB/GPU` VRAM headroom and unlocking `b=max` / `12.8k+` cells (`points_fit_on_head_only`).
2. **`opt-inkling` (`inkling2-mini-sft-lora-1gpu`, `1x H200` / `1x B300`, Full Official Shape Grid + NVFP4 `K=1152` Ablation):**
   - Run full `compare.py run inkling2-mini-sft-lora-1gpu --repeats 3` across official `1k..32k` (`b=1`, `b=max`) to confirm `points_fit_on_head_only` unlock at `12.8k`+ from `-25.00 GiB` VRAM cut.
   - Run isolated H200/B300 `K=1152` NVFP4 bank benchmark comparing upstream eager fallback (`FUSED_DEQUANT_BLOCK=256`) vs `frozen_bank_k128.py` (`BLOCK_K=128`) + `TwoTierFrozenBankCache` + `audit_nvfp4_bank_row0` startup audit.
   - **Hypothesis A2:** `frozen_bank_k128.py` eliminates the `K=1152` eager fallback warning completely, achieves `>= 2.5x` single-dequant speedup on `K=1152` misses with bit-exact `Δ=0.0` parity, and passes `audit_nvfp4_bank_row0` with `0` failure codes.
3. **`opt-meta` (`muse-spark-open-nvfp4-ep4-lora` / `muse-spark-open-sft-lora-ep8`, `4x`/`8x H200` or `B300`, `frozen_quantized_experts: true`):**
   - Deploy `P2a` **Tier-0 LIFO `recompute->bwd` ring (`0 B` cross-layer VRAM)** + `K128` fused dequant (`HALO_OPT_FROZEN_V2_TIER1_MB=0` when VRAM-tight, or sized strictly inside `fused_head` headroom).
   - **Hypothesis A3:** Cuts redundant NVFP4 dequants `3 -> 2` (`-33.3%`) across 60 layers at `0 B` inter-layer VRAM delta, recovering `>= 1.12x` E2E step-time speedup on `9s / 19s` dequant-bound steps.
4. **`opt-gpt-oss` (`gpt-oss-20b-sft-ep2` + `gpt-oss-20b-offline-grpo-ep8`) & `opt-gemma` (`gemma4-26b-a4b-sft-ep2` + `gemma4-26b-a4b-offline-grpo-ep8`):**
   - Stack `#267` single grouped-GEMM `[gate | up]` (`src/wc_opti/glu_combine.py`) + `P3` `GrpoTreePlan` (`src/wc_opti/grpo_tree_plan.py`).
   - **Hypothesis A4:** `>= 1.04x` E2E on `gpt-oss-20b-sft-ep2` (`#267` 1-GEMM) and `>= 1.35x` scoring speedup with `0.0` sibling cross-talk and `max|Δlogp| <= 5e-4` (BF16) on `offline-grpo`.

---

### Arm B — All `14` Primary `*-cpu16` Tracks (+ `2` Muse Spark = `16` Official `rows.yaml` `*-cpu16` Rows)
Deploy `P1` single-pass `B=2048` inline-filtered Arrow tokenization + `silitok` contract validation + heap-BFD packing (`src/wc_opti/arrow_tok_pack.py`) with persistent 16-worker pools (`HALO_DATASET_NUM_PROC=16`, `TOKENIZERS_PARALLELISM=false`, `RAYON_NUM_THREADS=1`, verifying `PINNED_CPU_LIMIT <= 1.05`) across all `14` primary `*-cpu16` rows (plus `2` Muse Spark rows):

| # | Track | Official `rows.yaml` Row ID | Category | Contract / Guard |
|---:|---|---|---|---|
| 1 | `opt-gpt-oss` | `gpt-oss-20b-data-processing-cpu16` | `data-processing` | `GPTOSS_CONTRACT`, bit-exact `digest_rows()` |
| 2 | `opt-gpt-oss` | `gpt-oss-20b-tokenization-cpu16` | `tokenization` | `GPTOSS_CONTRACT`, bit-exact `digest_rows()` |
| 3 | `opt-gemma` | `gemma4-26b-a4b-data-processing-cpu16` | `data-processing` | `GEMMA4_CONTRACT` (`BOS=2` required) |
| 4 | `opt-gemma` | `gemma4-26b-a4b-tokenization-cpu16` | `tokenization` | `GEMMA4_CONTRACT` (`BOS=2` required) |
| 5 | `opt-mistral` | `mistral-small-4-data-processing-cpu16` | `data-processing` | Bit-exact `digest_rows()` |
| 6 | `opt-mistral` | `mistral-small-4-tokenization-cpu16` | `tokenization` | Bit-exact `digest_rows()` |
| 7 | `opt-nemotron` | `nemotron-3.5-lightning-data-processing-cpu16` | `data-processing` | Bit-exact `digest_rows()` |
| 8 | `opt-nemotron` | `nemotron-3.5-lightning-tokenization-cpu16` | `tokenization` | Bit-exact `digest_rows()` |
| 9 | `opt-inkling` | `inkling2-small-data-processing-cpu16` | `data-processing` | `INKLING2_CONTRACT` (`eos=200006`) |
| 10 | `opt-inkling` | `inkling2-small-tokenization-cpu16` | `tokenization` | `INKLING2_CONTRACT` (`eos=200006`) |
| 11 | `opt-hf` | `qwen3-4b-data-processing-cpu16` | `data-processing` | Bit-exact `digest_rows()` |
| 12 | `opt-hf` | `qwen3-4b-tokenization-cpu16` | `tokenization` | Bit-exact `digest_rows()` |
| 13 | `opt-meta` | `muse-glimmer-30b-data-processing-cpu16` | `data-processing` | Bit-exact `digest_rows()` |
| 14 | `opt-meta` | `muse-glimmer-30b-tokenization-cpu16` | `tokenization` | Bit-exact `digest_rows()` |
| 15* | `opt-meta` | `muse-spark-open-data-processing-cpu16` | `data-processing` | Extended `opt-meta` row, bit-exact `digest_rows()` |
| 16* | `opt-meta` | `muse-spark-open-tokenization-cpu16` | `tokenization` | Extended `opt-meta` row, bit-exact `digest_rows()` |

- **Hypothesis B1:** Amortizing worker startup inside HALO's `datasets.map(num_proc=16)` (eliminating Round-02's synthetic fresh-pool spawn overhead) delivers **`>= 1.50x`** geomean speedup across all `14` primary (`16` total) `*-cpu16` rows with **100% bit-exact `digest_rows()` SHA-256** and **`PINNED_CPU_LIMIT <= 1.05`**.

---

## 3. Hard Kill Gates, Parity Contracts & Budget Discipline
Every run is **fail-closed** against the following preregistered kill gates before promoting any commit to `<lead>/halo-private`:

1. **HALO Official Judging Parity (`scripts/benchmarks/reference/judging.py`):**
   - **KILL** if `step1_loss_rel_diff > 1.0%`, `mean_loss_rel_diff > 0.5%`, `signals > 1.25%`, `batch_digests != exact match`, or `data_verification != exact match`.
   - **KILL** if `scripts/benchmarks/reference/` has any diff or any `pip install` appears in runtime/submission manifests.
2. **Startup Row-0 & Boundary-Tile Quant Audit (`src/wc_opti/quant_row0_audit.py`):**
   - **KILL** any quantized Triton/NVFP4 linear or dequant kernel that fails `audit_quant_linear_row0` / `audit_nvfp4_bank_row0` (`NON_FINITE_OUTPUT`, `NON_DETERMINISTIC`, `ROW0_BATCH_DRIFT`, `ROW0_SINGLETON_DRIFT`, `ROW0_SCALE_PARITY_FAIL`, or `BOUNDARY_TILE_PARITY_FAIL`).
3. **`K=1152` Fused Dequant & Kirchhoff Invariants (`src/wc_opti/frozen_bank_k128.py`, `frozen_bank_v2.py`):**
   - **KILL** if `K=1152` emits any eager fallback warning on CUDA, exhibits `max|Δout| > 0.0` or `max|Δgrad| > 0.0`, violates `max_inter_layer_tier0_bytes == 0`, or allows `m=1` entries into Tier-1.
4. **Anti-Regression & Shape-Guard Floor:**
   - **KILL / SHAPE-GUARD** any cell whose repeat-median speedup falls below `0.99x` (`-1%` HALO noise margin) relative to `base_commit`; never average away a regression without explicit shape gating.
5. **CPU-16 Determinism & Pinned-Core Guard:**
   - **KILL** any `*-cpu16` optimization with even `1` SHA-256 `digest_rows()` mismatch, missing `BOS=2` on Gemma-4, or `PINNED_CPU_LIMIT > 1.05` oversubscription.
6. **Hard Budget & Telemetry Rules:**
   - Pre-flight every container with a `<= $0.10` CPU-only cache & hook verification pass before allocating multi-GPU nodes.
   - Enforce per-invocation wall timeouts (`<= 25 min`, `< 30 min` HALO rerun rule), per-arm cloud spend caps (Arm B `16x cpu16 <= $2.00`; Arm A `1x H200 <= $3.50`, `EP2/EP4 <= $12.00`, `EP8 <= $20.00`), `0` local GPU usage, and `20 Hz` `pynvml` energy logging with the verbatim disclaimer:
     > *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*
7. **Post-Run Verification Gate:**
   - Every completed Round-03 arm MUST commit `{REPORT.md, results.json, verify.py}` passing `3x -I -B` (`-I -B`, `-I -O -B`, `-I -B -W error`), `scripts/check_submission_readiness.py`, and `lake build` + `leanchecker --fresh` (`0` forbidden axioms).
