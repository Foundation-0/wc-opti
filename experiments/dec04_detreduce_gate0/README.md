# Dec-04 `DetReduce-Core` Fix A/B2 (`CPU-Oracle PASS; sm_120a Hardware Pending`) + `Qwen4-35B-A3B` `sm_120` BW16/PLE Plan

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — CPU-verified Gate-0 deterministic NVFP4 parity oracle (`0` GPU spend, `0` weights, `3x -I` bit-exact, `0` bare asserts). All Gate-0 numbers below come from deterministic CPU NumPy simulation; `sm_120a` hardware CUDA kernel execution and on-silicon HBM pass measurements are pending.

## Key Verified Findings
- **`DetReduce-Core` Fix A (`CPU-Oracle PASS` [hardware `sm_120a` kernel & HBM pass validation pending], `det_sha256: 198a60febb0f7ce9`):**
  - Reproduces all 3 red-team detonators in a CPU reference simulation of Blackwell NVFP4 (`E2M1` + block-16 OCP `FP8 E4M3` + `FP32` global scale): `R1` shared-batch amax drift, `R3` split-K / split-KV dynamic E4M3 drift (`20/20` distinct hashes), and `R2/R3` `2^63` signed `int64` overflow at fixed radix `Q=30`.
  - **Fix A** (`2`-pass per-sequence `ceil_pow2` global amax + adaptive `Q_safe` `O(log |G|)` `int64` balanced tree) achieves **`0`-ULP parity in CPU simulation** (`1/4` batch, `1/6` GEMM splits, `1/5` attention splits, `1/20` random block permutations) across `Clean_1x`, `Outlier_8x`, `Outlier_64x`, and `Extreme_1000x` with `max_dNLL <= 0.002` up to `64x` and **modeled `0` extra HBM passes** in Split-KV attention (fusing `amax(V)` into Pass 1's KV scan; actual `sm_120a` hardware kernel & HBM pass validation pending).
  - **Fix B2** (`1`-pass unit-scale `s_glob=1` tile-invariant block-16 E4M3 + guarded `2^Q` `int64`) provides a fast `1`-pass Split-K GEMM fallback (`<= 64x` regime).
- **`Qwen4-35B-A3B` (`Apache-2.0`) `sm_120` BW16/PLE Plan (`PORTAL_SELENITE_QWEN4_EXCAVATION.md`):** Metadata-only (`WEIGHTS=0`) plan for `sm_120` CPU-PLE (`65.3 GiB BF16 / 19.7 GiB NVFP4`), `5.52M G_diag` + offline `GL(128)^16` `H128` PLE, `Facet BW16 = Lambda_A(RM(1,4))` (`d_min^2=4`) vs true index-2 `BW_16` (`d_min^2=8`).
- **Kill-Gate Probes (`probe_fp4_cayley_bent4.py`, `probe_l20_wm_dnu.py`, `HUNT_LIVE_PROBES.md`):** Honest `L20` falsification + 20-line lossless QR telemetry hook + `bent_4` NVFP4/INT4 parity.

## Local CPU Verification (`3x -I`)
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_detreduce_gate0/test_dec04_detreduce_gate0.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B experiments/dec04_detreduce_gate0/test_dec04_detreduce_gate0.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_detreduce_gate0/test_dec04_detreduce_gate0.py
```

*(Repo-hygiene provenance: `probe_detreduce_gate0.py`, `probe_fp4_cayley_bent4.py`, `probe_l20_wm_dnu.py`, and `test_dec04_detreduce_gate0.py` were hardened in Wave A R2 for fail-closed finiteness/overflow/`N>0` guards, signed `fp32_ulp_diff`, portable `--input-dir`/`L20_INPUT_DIR` input loading, and non-tautological batch/split/MUFU.EX2 parity + R5 negative-control tests. Locked `detreduce_gate0_results.json` remains bit-for-bit identical to canonical upstream `62a4c7216e94b939bd9b6286d05fe0291e43b5ae357c9f38c16e17441d3c08b5`; exact file digests are pinned in `SHA256SUMS`.)*
