# Preregistration: Round 02 — Live Modal `1x H200` Day-2 Waterfall (`P1 + P2a + P2b + P3`)

## 1. Scope & Pinned Baselines
- **Repository:** `Foundation-0/wc-opti` (`main`)
- **Pinned Upstream HALO:** `whitecircle/halo@competition` (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`)
- **Container Image:** `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`)
- **Hardware & Volume:** Modal (`mlabs` profile) `1x NVIDIA H200 141 GiB` (`sm_90`, `$4.54/hr`) + `16-vCPU / 32 GiB` CPU container, reusing warm persistent volume `wc-opti-cache` (`/vol`, zero weight re-downloads, zero local GPU usage).
- **Reference Model & Row:** `thinkingmachines/Inkling-2-Mini` (`rev fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, `24L`, `L6..17` `3x` loop, `128` NVFP4 experts, `H=2304`, `I=1152`, `V=200058`, softcap `30.0`), reference row `inkling2-mini-sft-lora-1gpu` (`25` steps, steady window `steps 6..25`).
- **Strict Spend Cap:** `<= $4.00` total Modal spend (`<= 2` GPU runs max, `<= 1140 s` container timeout per GPU run).

## 2. Primary Hypotheses & Benchmark Arms

### Arm A — Stacked End-to-End `inkling2-mini-sft-lora-1gpu` (`8192x1` & `1024x1`)
1. `baseline_warm`: Stock HALO `2e91de0e3aab` (all `HALO_OPT_*` flags `0`).
2. `day1_glu_head`: Day-1 `+glu_combine` (`softcapped_silu`) + shape-guarded `+fused_head` (`HALO_OPT_FUSED_HEAD_MIN_TOKENS=4096`).
   - *Hypothesis A1:* Preserves Day-1 `~1.115x` & `-17.0 GiB` reserved VRAM at `8192x1` AND cures Day-1's `-5.82%` unguarded head regression at `1024x1` (`>= 1.04x` vs baseline).
3. `day2_glu_head_p2a`: `+glu_combine +fused_head +P2a TwoTierFrozenBankCache` (`tier1_mb=24576`, `tier0_slots=2`, auto `phase` & auto `loop_multiplicity`).
   - *Hypothesis A2:* Eliminates redundant NVFP4 expert dequants across `L6..17` (`3x` loop) in Tier-1 and `recompute -> bwd` outer-layer handoffs in Tier-0 (`0 B` inter-layer) with `Δloss` well within HALO judging floors.
4. `day2_stacked`: `+glu_combine +fused_head +P2a +P2b` (`tiled_attnres` + `fused_msg_gate_combine` Triton GPU kernels).
   - *Hypothesis A3:* Eliminates eager `[B, S, K, H]` FP32 AttnRes & MsgGate materializations; if any shape regresses on E2E step time, report honestly and enforce a shape guard.

### Arm B — Isolated Live `H200` Kernel Waterfall (`P2a`, `P2b`, `P3`)
1. **`P2a` `TwoTierFrozenBankCache` (`src/wc_opti/frozen_bank_v2.py`):**
   - Single-bank 9-pass looped `NVFP4 [128, 2304, 2304]` (`T=8192`) + Full 24-layer (`48`-bank, `288`-call) Inkling-2-Mini NVFP4 lifecycle comparing `uncached` (`288` dequants) vs `day1_lru_16g` vs `day2_v2_16g` vs `day2_v2_24g` (Step 1 `72` dequants `-75%`; steady Step 2 `48` dequants `-83.3%`).
   - *Gate B1:* Exact `max|Δout| == 0.0`, `max|Δgrad| == 0.0`, `tier1_evictions == 0` at `24 GiB`, `max_inter_layer_tier0_bytes == 0`.
2. **`P2b` Triton `tiled_attnres` & `fused_msg_gate_combine` (`src/wc_opti/attnres_triton.py`, `tiled_attnres.py`):**
   - `BlockAttnRes` (`K=5, Q=1`) & `MsgAttnRes` (`K=4, Q=4`) & `MsgGate` (`H=2304`) across `N in {1024, 8192, 12800}` (plus `K_prev=0` & weighted FP32 `N=4096` edge cases).
   - *Gate B2:* `fwd_cos >= 0.999999`, `bwd_cos >= 0.99999`, positive VRAM reduction at `N >= 8192`; report any small-`N` latency regression honestly.
3. **`P3` `GrpoTreePlan` (`src/wc_opti/grpo_tree_plan.py`):**
   - `G=8, P=1024, L=512` (`12,288 -> 5,120`, `2.40x` token cut) across 6-layer BF16 Transformer (`H=2304, V=65536`) + FP32 exact check (`H=512, V=4096`).
   - *Gate B3:* Exact `0.0` sibling leak on untouched completion `c_0` when mutating `c_1`, `fp32 max|Δlogp| < 1e-5`, `bf16 max|Δlogp| < 5e-2`, positive wall-clock speedup and VRAM cut vs both naive full-head and naive leaf-head baselines.

### Arm C — Real `16-vCPU` `P1` (`src/wc_opti/arrow_tok_pack.py`) Benchmark
- Real cached `Inkling-2-Mini` fast Rust tokenizer (`max_length=4096`, `pack_batch_rows=1000`, `2%` empty/None rejection) comparing 3-pass reference vs 1-pass `B=2048` inline-filtered Arrow + BFD pack in pinned-1T, 16-worker pinned-1T, and 16T Rayon modes.
- *Gate C1:* 100% bit-exact HALO `digest_rows()` SHA-256 parity (`digest_bit_exact == true`).

## 3. HALO Parity, Anti-Regression & Reporting Rules
- **HALO Judging Floors (`judging.py`):** `step1_loss_rel_diff <= 1.0%`, `mean_loss_rel_diff <= 0.5%`, `batch_digests == exact match`, `data_verification == exact match`.
- **Honest Accounting:** Report every regression, wall-clock variance, container overhead, and exact GPU/CPU dollar spend verbatim without cherry-picking. Include verbatim NVML energy disclaimer on all power/energy metrics.
