# `HALO ⊗ SiliStack` Day-2 Synthesis Roadmap (`Foundation-0/wc-opti`)

Actionable engineering roadmap for `Foundation-0/wc-opti` (`whitecircle/halo@competition`, `v1.3.0`, pinned `base_commit=2e91de0e3aab1387d608845ecc3ec119c7924775`), combining our Day-1 live H200 empirical waterfall with the Day-2 **`P1` + `P2` + `P3`** cross-stack synthesis operators and clean 1:1 porting onto `<lead>/halo-private` track branches before **Dec 10, 2026 at 22:59 UTC**.

---

## 1. Day-1 Live `1× H200` Empirical Baseline (`9d77c37b3e39`)

Verified on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `1× NVIDIA H200 141 GiB`, `~$1.42` total across 2 Modal GPU invocations, `0` local GPU usage) on reference row `inkling2-mini-sft-lora-1gpu` (`8192x1`, steps `6..25`):

| Stage | Tok/s/GPU | Speedup | Med Step (ms) | Peak Alloc / Res (GiB) | VRAM Δ | Mean Loss Δ (`2..25`) | `20 Hz` NVML J/step |
|---|---:|---:|---:|---|---:|---:|---:|
| `baseline_warm` | `2,746.30` | `1.0000x` | `2,981.28` | `84.212 / 87.707` | `0.00 GiB` | `0.000%` | `2,188.16 J` |
| `+glu_combine` | `3,053.02` | `1.1117x` | `2,681.20` | `84.212 / 87.668` | `0.00 GiB` | `0.027%` | `2,049.75 J` (`-6.3%`) |
| **`+glu_combine +fused_head`** (`MIN_TOKENS=4096`) | **`3,062.87`** | **`1.1153x`** | **`2,665.78`** (`-315.5 ms`) | **`70.508 / 70.695`** | **`-13.70 / -17.01 GiB`** | **`0.018%`** | **`2,010.34 J` (`-8.1%`)** |

- **Remaining H200 Step Headroom Exposed by Day-1 Profiling:**
  1. Isolated `dequantize_bank_triton` (`NVFP4 [64, 4608, 2304]`) measured **`1.662 ms/dequant`** — across `288` redundant dequants/step (`3` passes × `96` effective bank calls), **`~478 ms/step` (`~18%` of remaining `2,665.8 ms` step time)** is sitting on the table!
  2. Eager FP32 `Inkling2` `AttnRes` (`[B, K, S, H]` = `8.02 GiB` at `8k`) and `MsgGate` (`10` eager FP32 ops × `36` calls/step) drive the `12.8k` OOM cliff (`points_fit_on_head_only` bonus in `judging.py`).
  3. `tokenize_dataset` runs `batched=False` across `100,000` rows with dead `[1]*L` Python lists and a redundant 2nd Arrow filter pass across all `*-cpu16` rows.

> *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

---

## 2. Priority-Ranked Day-2 Synthesis Operators (`P1`, `P2`, `P3`)

Ranked by pure-$\mathbb{Q}$ Smith ratio (`EV / Cost`) targeting maximum rubric leverage across E2E geomean (`35%`), Uniqueness (`20%`), Single-step (`15%`), LoC/Modularity (`15%`, `<150 LoC`/module), and Writeup (`15%`):

| Priority | Operator & Module | Target Tracks & Rows | Smith Ratio | Key Mechanism & Unlock |
|---:|---|---|---:|---|
| **1 (`P1`)** | **Single-Pass `B=2048` Arrow Tokenize + `silitok` + BFD Pack** (`src/wc_opti/arrow_tok_pack.py`) | **All 7 `opt-*` tracks** (`14` primary + `2` Muse Spark = `16` `*-cpu16` rows) | **`11.20`** (`28 / 2.5h`) | Collapses 3 Arrow passes (`batched=False` map → `_drop_rejected_rows` filter → drop `attention_mask` → list BFD) into 1 batched `B=2048` inline-filtered zero-copy Arrow pass with `TOKENIZERS_PARALLELISM=false` (`PINNED_CPU_LIMIT <= 1.05`) and **bit-identical `digest_rows()` SHA-256**. |
| **2 (`P2a`)** | **2-Tier `FrozenBank` (LIFO + `3x`-Loop Kirchhoff)** (`src/wc_opti/frozen_bank_v2.py`) | `opt-inkling`, `opt-meta`, `opt-gpt-oss`, `opt-mistral`, `opt-hf` | **`9.33`** (`42 / 4.5h`, w/ `P2b`) | **Tier-0** 2-slot LIFO `recompute→bwd` ring cuts dequants **`3→2` (`-33.3%`)** at **`0 B` cross-layer VRAM** (safe on memory-tight Muse Spark `48–60L`). **Tier-1** multiplicity-weighted Kirchhoff arena pins `Inkling-2` `L6..17` (`3×` loop) strictly inside Day-1's `-17.0 GiB` `fused_head` headroom (`9→1`, **`-88.9%` dequants**, `Δ=0` parity, zero `m=1` thrashing). |
| **2 (`P2b`)** | **Column-Tiled FP32-Register `AttnRes` & `MsgGate`** (`src/wc_opti/tiled_attnres.py`) | `opt-inkling` (`Inkling-2-Mini` & `Inkling-2-Small`) | *(joint w/ `P2a`)* | Eliminates eager `[B, K, S, H]` FP32 `AttnRes` (`8.02 GiB` @ `8k`) and 10-op FP32 `MsgGate` materializations using `BLOCK_H=128` Triton register tiling (matching `hyper_connection.py`) with exact CPU fallback; breaks `8k`/`12.8k` OOM cliff $N^*$ to unlock `points_fit_on_head_only` + expand Tier-1 headroom to `>25 GiB`. |
| **3 (`P3`)** | **Depth-1 `NodeTable` GRPO Prefix-Tree Scoring** (`src/wc_opti/grpo_tree_plan.py`) | `opt-{gpt-oss,gemma,mistral,meta,hf}` (`offline-grpo`/`async-rl`) **& `wc-spec` RLVR** | **`7.43`** (`26 / 3.5h`) | Lifts Halo's native `NodeTable` `tree_plan` from SFT into GRPO: packs `[prompt, comp_1..G]` with `parents=[-1, 0..0]` (`N_tree = P + Σ L_g`) and runs `lm_head` only on leaf positions. Cuts prompt+completion tokens **`2.40x`** at `G=8, P=1024, L=512` (`12,288 → 5,120`) with exact causal equivalence (`max|Δ| < 1e-5` FP32, `0.0` sibling cross-talk). |

---

## 3. Explicit `NO_FORCED_BRIDGE` Walls (Hard Rejections)

Every cross-stack candidate must pass hardware ISA, numerical parity, and Halo judging-rule commutativity before implementation. The following are explicitly **rejected**:

| Candidate Idea | Exact Obstruction | Verdict |
|---|---|---|
| **`sm_86` Ampere PTX (`dp4a`/`IMMA`) & `AVX-512` SWAR127 Inference** | HALO restricts GPU evals to Hopper (`sm_90`) & Blackwell (`sm_100/103`); Ampere SASS/register tables do not transfer to `wgmma`/`tcgen05` (only abstract LIFO ticket conservation transfers). | **`NO_FORCED_BRIDGE` (`ISA_MISMATCH`)** |
| **Alternative Weight Codecs (`A_16` SECDED / `FWHT_256` / `Had.16.3`) in `opt-*` `FrozenExpertBank`** | `FrozenExpertBank` consumes exact checkpoint `NVFP4` (`e2m1` + `1×16 e4m3`) / `MXFP8` (`1×32 e8m0`). Changing codecs in `opt-*` breaks `judging.py` `step1_loss <= 1%`, `loss_mean <= 0.5%`, `signals <= 1.25%`. | **`NO_FORCED_BRIDGE` (`PARITY_VIOLATION`)** |
| **Layer-Freeze `PrefixHoistCache` Inside `opt-*` Reference SFT Benchmarks** | `scripts/benchmarks/reference/judging.py:check_update` tracks `stepped_parameters` & gradient signals (`<= 1.25%`). Freezing `L0..k` inside `opt-*` is an immediate disqualifier! Restrict layer-freeze hoisting strictly to **`ft-*`** (`wc-spec`); use lossless `P3` `tree_plan` in `opt-*` GRPO. | **`NO_FORCED_BRIDGE` (`JUDGE_DISQUALIFIER`)** |
| **`SU(2) ≅ S^3` Unitary Spinor Transport vs Sinkhorn-Knopp Mixing** | `hyper_connection.py:sinkhorn_knopp` projects positive matrices onto the Birkhoff polytope $\mathcal{B}_N$ (doubly-stochastic, $\ell_2$-contractive), which is structurally incompatible with norm-preserving $SU(2)$ rotations. | **`NO_FORCED_BRIDGE` (`GROUP_VS_POLYTOPE`)** |
| **Pre-Newton-Schulz `Double-GS` Projection in `Muon` (`ft-*` bridge note)** | `halo/optimizers/muon.py` runs 5 quintic NS iterations in BF16 after Nesterov lerp, leaking $\mathcal{O}(5\kappa^2 \epsilon_{\text{bf16}}) \sim 10^{-2}$ into protected subspaces unless projected **post-NS in FP32**. | **`NON_COMMUTATIVE_BF16_TRAP`** |
| **Non-`halo launch` Analytical Weight Editing / Standalone Steering** | Competition Terms §4.2 require models trained via `halo launch` (3-seed AWS reproducible). | **`NO_FORCED_BRIDGE` (`TERMS_4_2`)** |

---

## 4. Collaborator Ownership, Experiment Checklists & `1:1` Branch Porting

### 4.1 Ownership & Active Workstreams
- **CPU `*-cpu16` Sweep (`P1` — `src/wc_opti/arrow_tok_pack.py`):**
  - [x] CPU 1-pass `B=2048` inline-filtered Arrow pipeline + bit-exact `digest_rows()` SHA-256 parity test (`tests/test_opti_synth_v2.py`).
  - [ ] Wire into `halo/data/preprocessed/tokenization.py` + `coordinated_map.py` on `<lead>/halo-private` branch `opt/arrow-tok-cpu16` and run `compare.py run <row> --repeats 3` across `inkling2-small-*`, `gpt-oss-20b-*`, `gemma4-26b-a4b-*` (`KILL` if `PINNED_CPU_LIMIT > 1.05` or geomean `< 2.0x`).
- **Inkling-2 & MoE GPU Waterfall (`P2a` + `P2b` — `frozen_bank_v2.py`, `tiled_attnres.py`):**
  - [x] CPU autograd lifecycle simulation (`0 B` cross-layer Tier-0 invariant, `m=1` never evicts `m=3` Tier-1 Kirchhoff invariant, `Δ=0` parity) + Triton/CPU `AttnRes` & `MsgGate` fwd/bwd parity.
  - [ ] Modal `1× H200` Day-2 run (`<= $3.00` cap): test `+glu_combine +fused_head(>=4096) +frozen_bank_v2 +tiled_attnres` on `inkling2-mini-sft-lora-1gpu` across `1024x1`, `4096x1`, `8192x1`, `12800x1` (OOM cliff!) with `compare.py run --repeats 3`.
  - [ ] Multi-GPU probe (`EP2`/`EP4`): `gpt-oss-20b-sft-ep2` (`#267` 1-GEMM + Tier-0) and `inkling2-small-sft-lora-ep4` / `muse-spark` (`Tier-0` `-33%` dequants at `0 B` cross-layer VRAM).
- **GRPO Tree-Attention Bridge (`P3` — `src/wc_opti/grpo_tree_plan.py`):**
  - [x] Depth-1 `NodeTable` GRPO schedule (`2.40x` token cut at `G=8, P=1024, L=512`), exact causal tree mask + leaf-only logprob parity (`max|Δ| < 1e-5` FP32, `0.0` sibling leak), import-ready for `wc-spec`.
  - [ ] Wire into `halo/trainers/grpo/packed_forward.py` & `offline/reference.py` for `tree_attention`-capable families (`opt-gpt-oss`, `opt-gemma`, `opt-mistral`, `opt-hf`) and validate `max|Δlogp| <= 5e-4` BF16 & `>= 1.35x` scoring gain.
- **Formal Verification & Submission Hygiene (`lean/`, `simulated_submission/`, `scripts/check_submission_readiness.py`):**
  - [x] Pure-`Init` Lean `4.36.0` `OptiEquiv.lean` (`14/14` theorems `<= [propext, Quot.sound]`, `0` Mathlib).
  - [x] Exact `schema: 1` simulated submission templates (`simulated_submission/`) + automated readiness gate (`scripts/check_submission_readiness.py`).
  - [ ] Extend `OptiEquiv.lean` with `batched_inline_filter_pack_equiv`, Tier-0/Tier-1 Kirchhoff conservation, and depth-1 star-tree causal mask invariance before Day-7 freeze.

### 4.2 Clean `1:1` Port Plan to `<lead>/halo-private` (`<= 50` Branch Cap)
1. Never branch from `main`; fork every submission branch cleanly from `whitecircle/halo@competition` (`2e91de0e3aab1387d608845ecc3ec119c7924775`).
2. Maintain **one curated branch per entered track** (`opt-inkling`, `opt-gpt-oss`, `opt-gemma`, `opt-meta`, `opt-hf`), keeping total branches `<= 12` (strictly under the `50`-branch GitHub App snapshot cap).
3. Run `python3 -I -B scripts/check_submission_readiness.py` before every push to confirm `<10 MB`/file, `<100 MB` diff, `0` new `pip` installs, exact `schema: 1` YAML keys, `final_review: false` during dev, and `0` forbidden patterns.
4. Keep `scripts/benchmarks/reference/` **100% unmodified** on every branch; gate all toggles via `HALO_OPT_*` env vars so `base_commit` ignores them cleanly under `compare.py run`.
