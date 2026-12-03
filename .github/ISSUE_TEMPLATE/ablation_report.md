---
name: Ablation / Benchmark Report
about: Record an interleaved HALO opt-* benchmark run (including honest negative or shape-regression results)
title: "[Ablation] <component> on <GPU SKU / cpu16>"
labels: benchmark
---

## Environment & Commit Metadata
- **GPU SKU / CPU Tier:** (`H100` / `H200` / `B200` / `B300` / `RTX 6000 PRO` / `cpu16`)
- **Framework:** `whitehalo==1.3.0`, `PyTorch 2.11.0+cu130`, Driver `R580+`
- **`halo-private` branch & SHA:**
- **Toggle Flags:**

## Interleaved `compare.py report` Status
- **Baseline runs (`>=2`):**
- **Modified runs (`>=2`):**
- **Total rerun wall time (`<30 min` required):**
- **`compare.py` checks (`batch_digests`, `loss_band`, `loss_mean`, `CPU guard`):** PASS / FAIL

## Shape Waterfall (`1k..32k`, `b=1` & `b=max`, `cpu16`)
| Shape / Benchmark | Baseline (ms or tok/s) | Modified (ms or tok/s) | Ratio | `max|Δloss|` |
|---|---:|---:|---:|---:|
| | | | | |

## NVML Power & Energy Telemetry (Optional, `20 Hz`)
- **Mean Power (`W`) / `J/step` / `tok/J`:**
- *Disclaimer: Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

## Next Action
- [ ] Merge to `work` / [ ] Scope by shape guard / [ ] Kill & prune branch
