# Brainstorming & Attack Directions — HALO `opt-*` (Play A)

This document collects our highest-leverage optimization directions against **`whitecircle/halo` (`competition` branch, `v1.3.0`)**. Every direction below is structured as a **self-contained, toggleable `<150 LoC` module** so we can:
1. Benchmark each idea independently in a clean ablation waterfall.
2. Drop any component that fails `compare.py report` parity or hurts any `(batch, seqlen)` grid point.
3. Maximize both **E2E Geomean (`35%`)** + **Single-Step (`15%`)** + **LoC/Modularity (`15%`)** + **Uniqueness (`20%`)**.

Open team votes and counter-proposals belong in [Issue #1](https://github.com/Foundation-0/wc-opti/issues/1) and [Issue #2](https://github.com/Foundation-0/wc-opti/issues/2).

---

## 1. Kernel Fusion (`whitecircle/halo#267` + `GluCombine.softcapped_silu`)

### 1A. `EPGptOssMoELayer` Single Grouped-GEMM `[gate | up]` Fusion (`halo#267`, `opt-gpt-oss`)
- **Upstream Anchor:** [`whitecircle/halo#267`](https://github.com/whitecircle/halo/issues/267) (`halo/distributed/expert_parallel/families/gpt_oss.py`, `halo/kernels/fused_glu.py`).
- **Bottleneck:** Stock `EPGptOssMoELayer` keeps `gate` and `up` weights separated to prevent stride-2 gradient NaNs on interleaved `gate_up_proj` layouts, forcing **two separate `F.grouped_mm` launches** on identical routed token indices every MoE layer.
- **Attack (`<150 LoC` toggleable):**
  - De-interleave `gate_up_proj` **once** during parameter adoption into contiguous `[all_gate | all_up]` blocks.
  - Replace the two `F.grouped_mm` calls with **one unified `F.grouped_mm`**, feeding **`GluCombine.gptoss.packed(...)`** directly in a single Triton pass.
  - Guard backward grad layout and verify bit-identical / sub-`bf16`-noise gradients vs. the dual-GEMM reference.

### 1B. `GluCombine.softcapped_silu` + Fused Head Softcap (`opt-inkling`)
- **Upstream Anchor:** `halo/kernels/fused_glu.py`, `halo/models/families/inkling2.py`, `agent-docs/models/inkling2.md`.
- **Bottleneck:** Stock `GluCombine` parameterizes `silu`, `gelu_tanh`, `clamped_silu`, `silu_then_clamp`, and `gptoss` inside `_glu_fwd_kernel` / `_glu_bwd_kernel` via `tl.constexpr`, **but omits `Inkling-2`'s softcapped SwiGLU** (`mlp_gate_softcap=4`, `mlp_up_softcap=25` in FP32) and final-head logit softcap. As a result, `Inkling-2` falls back to multi-launch eager PyTorch elementwise ops with 6+ extra HBM round-trips per layer.
- **Attack (`<150 LoC` toggleable):**
  - Add `GluCombine.softcapped_silu(gate_cap, up_cap)` directly into `_glu_fwd_kernel` / `_glu_bwd_kernel` (computing `cap * tanh(x / cap)` in FP32 and its exact analytic derivative `(1 - tanh(x / cap)^2)` in backward).
  - Separately benchmark fusing the final logit softcap (`vocab` projection epilogue / Triton chunked softcap) to cut peak activation memory on long sequences.
  - Investigate fusing `BlockAttentionResidual` / `MessageAttentionResidual` backward matmuls on `Inkling-2-Mini` (reported at `~14.6 ms` at 8k tokens in `inkling2.md`).

---

## 2. Cold/Recompute Gap Elimination (`FrozenExpertBank` Cache — `9s / 19s` Gap)

- **Upstream Anchor:** `halo/kernels/lowp/frozen_bank.py`, `halo/kernels/lowp/dequant_triton.py`, `halo/distributed/expert_parallel/moe_layer/frozen_banks.py`, `agent-docs/models/muse-spark.md`.
- **Bottleneck:** `_FrozenBankGroupedMM` calls `bank.dequantize_linear().to(dtype).transpose(1, 2)` inside `forward()` **and recomputes it inside `backward()`** (plus gradient checkpointing = **2–3 full Triton dequantizations per layer per step**, allocating full BF16 `[E, N, K]` scratch tensors repeatedly).
  - On **Muse Spark (`opt-meta`)**, `dequant_triton` accounts for **`9 s` out of a `19 s` training step (`6.50 ms/layer`)**, driving 4k VRAM to `264.8 / 268.6 GiB` and causing 8k OOMs.
  - On **Inkling-2 (`opt-inkling`)**, repeated dequantization costs `0.69 ms/bank` per call.
- **Attack Tiers (`<150 LoC` toggleable + strict VRAM guard):**
  1. **Zero-Cast Fused Output Dtype:** Fold target `out_dtype` (and transposed/layout-matched write where helpful) directly inside `dequantize_bank_triton`, eliminating the redundant `.to(mat_a.dtype)` copy.
  2. **VRAM-Budgeted Microbatch / Layer-Scoped Reuse:** When free VRAM exceeds a safe headroom margin (checked dynamically per GPU SKU so `Muse Spark` never OOMs), retain/reuse the dequantized bank between forward and backward within the same microbatch or activation-checkpoint span rather than dequantizing 2–3x.
  3. **Direct Block-Tiled / Epilogue-Fused Dequant-GEMM (Stretch):** Tile NVFP4/MXFP8 dequantization in SRAM/registers inside a fused grouped GEMM for active experts (`k`-routed sparse subset rather than materializing inactive experts!).

---

## 3. CPU Pipeline Unblocking (`*-cpu16` Across All 7 Families)

- **Upstream Anchor:** `halo/data/preprocessed/tokenization.py`, `halo/data/preprocessed/preparation.py`, `halo/data/collators/packing.py`, `scripts/benchmarks/reference/compare.py`.
- **Why This Has Massive Leverage:** HALO reference benchmarks explicitly include **`*-tokenization-cpu16` and `*-data-processing-cpu16` across ALL 7 model tracks** (`opt-hf`, `opt-inkling`, `opt-gemma`, `opt-gpt-oss`, `opt-meta`, `opt-mistral`, `opt-nemotron`). Because `compare.py` computes E2E geomean across the benchmark suite and enforces a **CPU time guard**, unblocking CPU16 speeds up every track simultaneously with **zero GPU cost**.
- **Attack (`silitok`-informed, zero new `pyproject.toml` dependencies):**
  - Replace row-wise Python closure overhead and redundant HF `Dataset.map` serialization round-trips with **vectorized PyArrow + NumPy chunk processing** (zero-copy buffer views where safe, preallocated `int32`/`uint32` offset tables).
  - Enforce **fail-closed `BOS` boundary parity** (directly motivated by [`Moissanite-Labs/silitok`](https://github.com/Moissanite-Labs/silitok) catching silent `Gemma4Tokenizer` `BOS=2` drops that corrupt NLL/loss parity).
  - Implement deterministic **`O(N log N)` Longest-Processing-Time-First (LPT) / exact-fit bin packing** in NumPy/C-backed PyArrow so sequence lengths pack tightly with zero variance vs. reference `batch_digests` / packing invariants (respecting per-family `padding_free` vs. dense-packing rules!).

---

## 4. Target Architecture Focus & Open Team Votes

We are prioritizing **two flagship optimization targets** plus one high-leverage cross-track play, while keeping architecture selection open for team votes in [Issue #1](https://github.com/Foundation-0/wc-opti/issues/1):

| Candidate Track | Why Target It? | Key Technical Surface | Open Team Question |
|---|---|---|---|
| **`opt-inkling`** (`Inkling-2-Small 32B-A3B` & `Inkling-2-Mini`) | **Brand-new Thinking Machines architecture** with fewer public baseline tweaks -> huge **`20%` Uniqueness** upside + Thinking Machines Special Prize | `GluCombine.softcapped_silu`, head softcap, `FrozenExpertBank` cache, `BlockAttentionResidual` / `MessageAttentionResidual` fusion, looped depth schedule | Which GPU SKU (`H200` vs `B200`) shows the cleanest geomean win across `1k..32k`? |
| **`opt-gemma`** (`Gemma 4`: `E2B / E4B / 26B-A4B / 31B`) | Hybrid sliding (`512`) / global attention (`head_dim=512`), `L15+` KV-sharing, PLE/CPU loading, Google DeepMind Special Prize | Global `head_dim=512` `2 GiB` workspace fallback to mem-efficient SDPA, `padding_free` boundaries, `silitok` `BOS=2` + Arrow CPU16 pipeline | Can chunked/tiled global attention or workspace tuning prevent SDPA fallback at `16k–32k`? |
| **`opt-gpt-oss` / `opt-meta` / `opt-hf`** | Immediate surgical kernel wins (`#267` 1-GEMM, `Muse Spark` `9s/19s` `FrozenBank`) & shared `cpu16` gains | `EPGptOssMoELayer` `[gate\|up]`, `FrozenExpertBank`, `torch.compile(fullgraph=True)` across `cu130` (`H100`/`H200`/`B200`/`B300`/`RTX 6000 PRO`) | Which secondary tracks fit inside our GPU hour budget after `opt-inkling` / `opt-gemma`? |

### `torch.compile(fullgraph=True)` & `PyTorch 2.11 + cu130` Kernel Hygiene
- Audit graph breaks in `halo/` hot loops (`inkling2.py`, `gemma4.py`, `frozen_bank.py`) using `TORCH_LOGS="graph_breaks,recompiles"` on `H100`/`B200` so Triton/Inductor fuses surrounding RMSNorm/RoPE/residual ops cleanly.
- Watch GPU-specific traps:
  - **`RTX 6000 PRO` (PCIe):** Lacks NVLink — requires `--attn_implementation=sdpa` and no DeepEP. Keep single-GPU optimization scripts compatible.
  - **`B300` (`1,100 W` TDP):** Documented clock/power throttling (`~1,800 -> ~1,400 TFLOP/s` in `halo` throughput docs) — always verify sustained interleaved warm runs, never cherry-picked cold bursts!

---

## 5. The "Whoa Factor" — Engineering & Formal Rigor Package

What separates a lucky micro-benchmark hack from a **Tier-1 HALO winner (`15%` LoC/Modularity + `15%` Writeup + `20%` Uniqueness)**?

1. **`<150-LoC` Toggleable Waterfall:** Every optimization sits behind a clean config/env flag (`HALO_OPT_GLU_SOFTCAP`, `HALO_OPT_GPTOSS_1GEMM`, `HALO_OPT_FROZEN_CACHE`, `HALO_OPT_ARROW_TOK`) so judges can replay the exact baseline -> `+tok` -> `+glu` -> `+cache` waterfall in one `<30m` rerun.
2. **Exact Numerical Equivalence Telemetry:** Automated `max|Δloss|`, `max|Δgrad|`, `cosine_sim`, and `scripts/benchmarks/reference/compare.py report` JSON proofs across all tested shapes.
3. **`20 Hz` NVML `J/step` & Power Telemetry:** Measure true energy-per-step (`W`, `J/step`, `tok/J`) alongside wall time using read-only NVML sampling (`silisense`-style guardrails, always carrying the physical variance disclaimer for thermal/ambient/power limits).
4. **Static Kernel & Workqueue Verification (`sm_90`/`sm_100` Template):** Adapt our static SASS/PTX spill-and-barrier verification pattern ([`sm86-workqueue-verifier`](https://github.com/Foundation-0/ground0/blob/main/08-inference-kernels-and-silicon-architectures/README.md)) to verify zero unexpected register spills or unsafe barriers in custom Triton/CUDA kernels on Hopper (`sm_90`) and Blackwell (`sm_100/103`). *(Note: existing `sm_86` Ampere PTX rules themselves are NOT portable to HALO GPUs and serve strictly as the verification template.)*
5. **Pure-`Init` Lean 4.36.0 Equivalence & Invariant Proof Certificates:** Attach lightweight, zero-dependency (`packages = []`, axioms `<= [propext, Quot.sound]`) Lean 4 certificates proving core algebraic rewrites — e.g.:
   - De-interleaved `[gate | up]` 1-GEMM equivalence (`W_merged · x` equals `(W_gate · x) || (W_up · x)`).
   - Analytic softcapped-SiLU forward/backward derivative identity.
   - `O(N log N)` bin-packing multiset & total-token conservation (`sum(packed) == sum(input)`, zero sequence truncation, `BOS` prefix preservation).
   - Cache key soundness (frozen weights + unchanged tensor version/dtype guarantees algebraic equivalence to fresh dequantization).
   - **Open Invitation:** See [`docs/HARNESS_AND_BENCHMARK_PROTOCOL.md`](HARNESS_AND_BENCHMARK_PROTOCOL.md) and [Issue #3](https://github.com/Foundation-0/wc-opti/issues/3) for the clean boundary interface so team mathematicians using Mathlib or custom Lean harnesses can cross-check and extend our Pure-`Init` specs cleanly!
