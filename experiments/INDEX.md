# Experiment Index (`Foundation-0/wc-opti`)

Structured, self-verifying experiment ledger following strict preregistration, telemetry, parity, and honest-accounting standards against pinned **`whitecircle/halo@competition`** (`v1.3.0`, `2e91de0e3aab1387d608845ecc3ec119c7924775`).

| Round | Target & Hardware | Headline E2E / Kernel Result | Spend | Artifacts |
|---|---|---|---:|---|
| **Round 01** (Day-1) | `1x NVIDIA H200` (Modal, `inkling2-mini-sft-lora-1gpu` + 4 kernels + `silitok`) | `8192x1`: `3,062.87 tok/s` (`1.1153x`), `-17.01 GiB` res VRAM, `-8.13%` J/step; caught `-5.82%` `1k` head regression -> `MIN_TOKENS=4096` | `$1.42` | [DAY1_MODAL_GPU_BENCH.md](../results/DAY1_MODAL_GPU_BENCH.md), [day1_modal_gpu_metrics.json](../results/day1_modal_gpu_metrics.json) |
| **Round 02** (Day-2) | `1x NVIDIA H200` + `16-vCPU` (Modal, `P1 + P2a + P2b + P3` stacked w/ Day-1) | **`8192x1`: `3,564.00 tok/s` (`1.3004x`, `+30.04%`), `-25.00 GiB` res VRAM, `-21.96%` J/step; 2-pt geomean `1.1448x`** (`1.1404x` clamped); `P2a` `6.011x`, `P2b` `2.13–2.49x` (`7.7x` VRAM cut), `P3` `1.709x` (`0.0` leak), `P1` `1.654x` 1T / `8.5k rows/s` 16T | **`$1.1131`** | [PREREGISTRATION.md](round_02_modal_h200_day2_waterfall/PREREGISTRATION.md), [REPORT.md](round_02_modal_h200_day2_waterfall/REPORT.md), [results.json](round_02_modal_h200_day2_waterfall/results.json), [verify.py](round_02_modal_h200_day2_waterfall/verify.py) |
