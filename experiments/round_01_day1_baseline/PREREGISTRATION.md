# Preregistration (Retrospective Ledger Backfill): Round 01 — Day-1 Live Modal `1x H200` Baseline Waterfall

> [!NOTE]
> **Provenance Disclosure:** This document is a faithful retrospective backfill into the structured `experiments/round_*/` ledger format from the Day-1 live Modal `1x H200` baseline execution (`Foundation-0/wc-opti@9d77c37b3e393c56445463b4da999c6676bef584`, `results/DAY1_MODAL_GPU_BENCH.md`, `results/day1_modal_gpu_metrics.json`, Issue `#2` comment `7370075674`). All hypotheses, constraints, and measurements reflect the exact Day-1 execution record without retroactive modification.

## 1. Scope & Pinned Baselines
- **Repository:** `Foundation-0/wc-opti` (`main@9d77c37b3e39`)
- **Pinned Upstream HALO:** `whitecircle/halo@competition` (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`)
- **Container Image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`, `NGC 26.03`)
- **Hardware & Volume:** Modal (`mlabs` profile) `1x NVIDIA H200 141 GiB` (`sm_90`, `700 W`, `$4.54/hr`) + CPU-only cache prep container populating persistent volume `wc-opti-cache` (`/vol`, `0` local GPU usage).
- **Reference Row & Model:** `inkling2-mini-sft-lora-1gpu` (`thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, `25` steps, steady window `steps 6..25`).
- **Strict Spend Cap:** `<= $5.00` total live GPU spend (`<= 2` GPU invocations max).

## 2. Primary Hypotheses & Benchmark Arms

### Arm A — End-to-End `inkling2-mini-sft-lora-1gpu` Waterfall (`1024x1` & `8192x1`)
1. **`baseline` / `baseline_warm`:** Stock HALO `2e91de0e3aab` (`all HALO_OPT_* = 0`), checking cross-container determinism across Run 1 and Run 2.
2. **`+glu_combine` (`softcapped_silu`):** Fused Triton `Inkling2SoftcappedSwiGLU` (`gate_cap=4.0`, `up_cap=25.0`) eliminating 6+ eager HBM round-trips and intermediate FP32 autograd tensors.
   - *Hypothesis A1:* Positive E2E throughput gain (`> 1.05x`) at both `1024x1` and `8192x1` with HALO parity (`step1 <= 1.0%`, `mean <= 0.5%`, exact batch digests).
3. **`+all` (`+glu_combine +fused_head`):** Adding chunked fused softcapped LM head CE (`softcap=30.0`, `vocab=200058`) to eliminate the `[1, S, 200058]` FP32 logit/entropy plane.
   - *Hypothesis A2:* Unlocks `>= 10 GiB` peak VRAM savings at `8192x1` while preserving or improving throughput; if short-sequence `1024x1` regresses on launch overhead, report honestly and install a `MIN_TOKENS` shape guard.

### Arm B — Isolated Live `H200` Kernel & In-Container `silitok` Ablations
1. **`glu_combine` (`Inkling2SoftcappedSwiGLU`, `[8192, 4608]` & `[65536, 4608]`):** Verify `cos >= 0.99999` fwd/bwd parity and VRAM cut.
2. **`gptoss_1gemm` (`#267`, `E=32, H=2880, M=2880, T=32768`):** Verify `max|Δfwd| == 0.0` and positive grouped-GEMM speedup.
3. **`fused_head_softcap` (`S=8192, H=2304, V=200058, softcap=30.0`):** Verify `abs_Δloss == 0.0`, `cos >= 0.9999`, and `> 20 GiB` isolated VRAM savings.
4. **`frozen_bank_cache` (`NVFP4` & `MXFP8` banks):** Measure standalone dequant latency and verify bit-exact `0.0 / 0.0` (`Δout / Δgrad`) parity.
5. **`silitok_pack` (`20,000` docs, `max_len=4096`, Gemma-4 `BOS=2`):** Verify 100% bit-exact HALO `digest_rows()` SHA-256 parity and `>= 4x` speedup vs TRL `_pack_bfd`.

## 3. HALO Parity, Anti-Regression & Telemetry Rules
- Official HALO judging floors (`judging.py`): `step1_loss_rel_diff <= 1.0%`, `mean_loss_rel_diff <= 0.5%`, `batch_digests == exact match`, `data_verification == exact match`.
- Anti-regression rule: report every negative delta verbatim and shape-guard any cell below `1.00x`.
- Include verbatim NVML energy disclaimer on all power/energy metrics:
  > *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*
