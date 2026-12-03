# `Foundation-0/wc-opti` — White Circle HALO Optimization Hub (Play A)

Team coordination, engineering design, and formal-verification workspace for the **White Circle HALO Optimization Track (`opt-*`)** (`whitecircle/halo@competition`, `v1.3.0`), targeting high-leverage, modular, mathematically verified speedups before the **December 10, 2026 at 22:59 UTC** cutoff.

> [!IMPORTANT]
> **Security, Visibility & Scope Boundaries**
> - This repository (`Foundation-0/wc-opti`) is a **private team collaboration hub**. Never commit API keys, credit redemption codes, promo codes, claim URLs, invite links, model weights (`>10 MB`), or local machine paths.
> - **Hardware Gate:** Official HALO evaluations run exclusively on `x86_64` Linux with NVIDIA driver `R580+`, `PyTorch 2.11.0+cu130`, `whitehalo==1.3.0`, and **Hopper (`H100`, `H200`) or Blackwell (`B200`, `B300`, `RTX 6000 PRO`)** GPUs. Local Ampere/Ada/Apple systems are strictly for CPU unit logic, tokenizer/packing tests, and formal proofs — never cite non-supported hardware timings as HALO numbers.

---

## 1. Why This Team Setup Can Win `opt-*`

HALO ranks each `opt-*` submission **per GPU tier** (`H100`, `H200`, `B200`, `B300`, `RTX 6000 PRO`) on a `100`-point rubric:

| Rubric Component | Weight | What Actually Scores | Our Strategy |
|---|---:|---|---|
| **E2E Geomean Speedup** | **35%** | Geometric mean across all required shape grid points (`1k..32k` at `b=1, b=max`, plus `64k/128k` where defined) and `*-cpu16` preprocessing; noise-floor gains score `0`, regressions hurt geomean | Target verified `v1.3.0` bottlenecks (`#267`, `FrozenBank` `9s/19s` dequant gap, `Inkling-2` softcapped SwiGLU, `cpu16` Arrow tokenization/packing) and prune any shape regression |
| **Uniqueness / Priority** | **20%** | **`halo-competition` GitHub App** snapshots up to **`50` branches** in `<user>/halo-private` every **~30 minutes** to timestamp code hashes & priority | Land clean, working, modular optimizations early (`Days 1–4`) rather than hoarding monoliths until Dec 10; keep `<50` active branches cleanly curated |
| **Single-Step Time** | **15%** | Pure warm training step wall time | Eliminate repeated Triton dequantization materializations, dual grouped-GEMM launches, and unfused eager softcap ops; chase `torch.compile(fullgraph=True)` |
| **LoC & Modularity** | **15%** | Upstream-quality abstractions, small diff footprint, zero hacks | Keep every kernel/loader improvement `<150 LoC`, toggleable, and cleanly isolated outside `scripts/benchmarks/reference/` |
| **Technical Writeup** | **15%** | Bottleneck diagnosis, roofline/trace evidence, honest ablations & failure modes | Deliver a **toggleable speedup waterfall**, exact numerical parity (`max|Δloss|`, `max|Δgrad|`), `20 Hz` NVML `J/step` telemetry, static kernel checks, and **Pure-`Init` Lean 4.36.0 equivalence certificates** |

---

## 2. Active Starter Discussion Issues (Jump In Here!)

1. **Issue #1 — Track, Hardware & Branch Governance:**
   [`[Track & Hardware] Target Models (opt-gemma / opt-inkling / others), GPU Tier Allocation & 50-Branch GitHub App Strategy`](https://github.com/Foundation-0/wc-opti/issues/1)
2. **Issue #2 — Optimization Waterfall & Kernel/CPU Attacks:**
   [`[Brainstorm] Optimization Waterfall — GluCombine 1-GEMM (#267), FrozenBank Cache (9s/19s), silitok (*-cpu16) + Team Ideas`](https://github.com/Foundation-0/wc-opti/issues/2)
3. **Issue #3 — Cross-Harness Lean & Numerical Parity Verification:**
   [`[Verification & Lean] Cross-Harness Equivalence Proofs & Numerical Parity Gates (Aletheia Pure-Init Lean 4.36.0 × Team Lean Harnesses)`](https://github.com/Foundation-0/wc-opti/issues/3)

---

## 3. Repository Layout

| Path | Purpose |
|---|---|
| [`experiments/`](experiments/INDEX.md) | Self-verifying `weft-loom` experiment ledger (`3x -I -B` verified): `Round 01 (+11.53% / -17.01 GiB) -> Round 02 (+30.04% / -25.00 GiB) -> Round 03 (2.4836x NVFP4 / 1.2637x BF16, -32.074 to -79.695 GiB, 16/16 cpu16 bit-exact direct sweep) -> Round 04 (14B–31B U_64 / BW_16^int Q_16 / W_white Σ^{1/4} / mxfp8 8/8+6/6+steady NVML, $0.2345) -> Round 05 (14B/26B-A4B/31B D^*=Σ^{1/4}|W|^{-1/2} 27/27 (-7.8%..-44.2% all-27; D^*+U_64 -12.4%..-44.2%), cal-frozen selector 189/189 vs Id & L2_gate +5.77 dB, FP32-exact Triton D^*⊗U_64/Had.16.3 vs GSR-64/Block-H16 3.17x w/ Thue-Morse ABBABAAB, 4/7 PROMOTE, $0.2326)` |
| [`docs/SYNTHESIS_ROADMAP.md`](docs/SYNTHESIS_ROADMAP.md) | Day-2 `HALO ⊗ SiliStack` synthesis roadmap (`P1/P2/P3`), live H200 waterfall, `NO_FORCED_BRIDGE` walls, and `<lead>/halo-private` 1:1 port checklist |
| [`docs/CONVERGENCE_PR6_HADAMARD_GS.md`](docs/CONVERGENCE_PR6_HADAMARD_GS.md) | Unnormalized integer $H_4$/$H_{16}$ dyadic (`2^{-1}`, `2^{-2}`, `0.0` BF16 error) & fraction-free Gram-Schmidt conditioning convergence map |
| [`simulated_submission/`](simulated_submission/) | Exact `whitecircle/halo@competition` `schema: 1` simulated submission manifests (`submission_opt_gpu.yaml`, `submission_opt_cpu16.yaml`, `SUBMISSION_TEMPLATE.md`) gated by [`scripts/check_submission_readiness.py`](scripts/check_submission_readiness.py) |
| [`docs/BASELINE_AUDIT.md`](docs/BASELINE_AUDIT.md) | Pinned `whitecircle/halo@competition` (`2e91de0e3aab1387d608845ecc3ec119c7924775`, `v1.3.0`) audit, official `rows.yaml` `cpu16` baselines, and verified kernel/memory bottlenecks |
| [`src/wc_opti/`](src/wc_opti/) | Toggleable `<150 LoC` Apache-2.0 optimization overlay: Day-1 (`glu_combine.py`, `fused_head.py`, `frozen_bank_cache.py`, `silitok_pack.py`, `pack_parity.py`, `nvml_harness.py`, `halo_overlay.py`) + Day-2/3 convergence (`arrow_tok_pack.py` `P1`, `frozen_bank_v2.py` `P2a`, `frozen_bank_k128.py` `K=1152` cure, `quant_row0_audit.py` row-0 audit, `tiled_attnres.py` + `attnres_triton.py` `P2b`, `day2_hooks.py`, `round3_hooks.py`, `grpo_tree_plan.py` `P3`) |
| [`infra/`](infra/) | Cloud GPU/CPU waterfall launchers: [`modal_opti_bench.py`](infra/modal_opti_bench.py), [`modal_day2_bench.py`](infra/modal_day2_bench.py), [`modal_day2_suite.py`](infra/modal_day2_suite.py), [`modal_round3_h200.py`](infra/modal_round3_h200.py), [`modal_round3_h200_suite.py`](infra/modal_round3_h200_suite.py), [`modal_round3_cpu16.py`](infra/modal_round3_cpu16.py), [`modal_round3_cpu16_suite.py`](infra/modal_round3_cpu16_suite.py), [`modal_round4_h200.py`](infra/modal_round4_h200.py), [`modal_kernel_suite.py`](infra/modal_kernel_suite.py), & [`nebius_run.sh`](infra/nebius_run.sh) |
| [`lean/`](lean/) | Pure-`Init` Lean `4.36.0` equivalence certificates ([`OptiEquiv.lean`](lean/OptiEquiv.lean), [`VerifyAxioms.lean`](lean/VerifyAxioms.lean); **`33/33` theorems** `<= [propext, Quot.sound]`, `18` strictly `0`-axiom incl. unnormalized $H_4$/$H_{16}$ & quotient/pack invariants, `0` Mathlib, `0` `Classical.choice`, `0` `sorryAx`) |
| [`results/`](results/) | Verified Day-1/2 CPU & live H200 waterfall metrics ([`DAY1_CPU_PACK_AND_PARITY.md`](results/DAY1_CPU_PACK_AND_PARITY.md), [`DAY1_MODAL_GPU_BENCH.md`](results/DAY1_MODAL_GPU_BENCH.md), [`day1_modal_gpu_metrics.json`](results/day1_modal_gpu_metrics.json), [`day2_synth_cpu_metrics.json`](results/day2_synth_cpu_metrics.json)) |
| [`tests/`](tests/) | Deterministic `3x -I -B` unit, numerical parity, R5 negative-control, LoC budget (`<150 LoC`), and readiness suites ([`test_opti_v1.py`](tests/test_opti_v1.py), [`test_opti_synth_v2.py`](tests/test_opti_synth_v2.py), [`test_opti_converge_v3.py`](tests/test_opti_converge_v3.py), [`test_opti_r3.py`](tests/test_opti_r3.py)) |
| [`docs/BRAINSTORM_OPTI.md`](docs/BRAINSTORM_OPTI.md) | Concrete optimization directions (`GluCombine.softcapped_silu`, `halo#267` 1-GEMM `[gate\|up]`, `FrozenBank` cache, `silitok`-inspired `*-cpu16` tokenization/packing, `opt-gemma`, `opt-inkling`, `torch.compile`, and the verification "Whoa Factor") |
| [`docs/PRIOR_WORK_AND_REFERENCES.md`](docs/PRIOR_WORK_AND_REFERENCES.md) | Verified public links to `whitecircle/halo` (`v1.3.0`), Moissanite Labs SiliStack (`silitok`, `siliquant`, `weft`, `silikernels`, `holosphere`, `transverse-interp`), `Foundation-0` Lean repos (`ground0`, `continuum`, `math0`, `aletheia`), and public `ahrazzle` Hugging Face artifacts |
| [`docs/HARNESS_AND_BENCHMARK_PROTOCOL.md`](docs/HARNESS_AND_BENCHMARK_PROTOCOL.md) | Official `<30m` rerun compliance, `compare.py` parity gates, `<=50`-branch GitHub App hygiene, NVML energy protocol, and Pure-`Init` Lean × Collaborator Lean interface |
| [`docs/DAY1_TO_DAY8_ROADMAP.md`](docs/DAY1_TO_DAY8_ROADMAP.md) | Day 1–8 sprint schedule (`Dec 2 -> Dec 10, 22:59 UTC`) and non-sensitive compute/credit allocation plan |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Peer-to-peer GitHub workflow, branch naming, zero-leak checklist, and PR expectations |
| [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/) | Templates for [`opt_proposal.md`](.github/ISSUE_TEMPLATE/opt_proposal.md) and [`ablation_report.md`](.github/ISSUE_TEMPLATE/ablation_report.md) |

### Local Verification Quickstart (CPU-Only + Lean 4.36.0)

```bash
# Deterministic 3-mode test suites & experiment verifiers (0 GPU)
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_opti_v1.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_opti_synth_v2.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_opti_converge_v3.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B tests/test_opti_r3.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_01_day1_baseline/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_02_modal_h200_day2_waterfall/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_03_nvfp4_multitrack/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_04_h4had16_bw16_nvfp4/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_04_h4had16_bw16_nvfp4/test_round4.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_05_sigma_quarter_selector/verify.py --test --require-top-docs
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_05_sigma_quarter_selector/test_round5.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_05_sigma_quarter_selector/modal_round5_h200.py --cpu-selftest

# Pure-Init Lean 4.36.0 equivalence build, axiom audit & fresh kernel check (zero Mathlib)
(cd lean && lake build && lake env lean VerifyAxioms.lean && lake env leanchecker --fresh OptiEquiv)

# Cloud GPU waterfall dry-run (prints validated Modal / HALO v1.3.0 plan, zero GPU burn)
PYTHONDONTWRITEBYTECODE=1 python3 -I -B infra/modal_opti_bench.py --dry-run --gpu H200
```

---

## 4. Branch & Submission Discipline (`<user>/halo-private` vs `wc-opti`)

- **Use `Foundation-0/wc-opti` (`this repo`)** for architecture notes, kernel prototypes, CPU microbenchmarks, Lean 4 proof packages, ablation tables, and issue discussions.
- **Use `<user>/halo-private` (created via `whitecircle/halo` `competition/setup.sh`)** as the official submission repo watched by the `halo-competition` GitHub App:
  - Keep active branches strictly below **`50`** at all times (recommended steady state `<= 12` feature branches + `work`).
  - Push clean, small, tested commits early to lock **Uniqueness (`20%`)** timestamps before merging into `work`.
  - Never modify `scripts/benchmarks/reference/`, never add `pyproject.toml` runtime installs to `--run.command`, keep every file `<= 10 MB`, and keep total repo git-history growth `< 100 MB`.
