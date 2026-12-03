# Round 04 Report: `(1/2) H_4 ⊗ Had.16.3`, `BW_16^int`, and `W_white` on Real `14B–31B` Weights, NVFP4, and `mxfp8` Backlog Closure

Empirical evaluation on live Modal **`1x NVIDIA H200`** (`sm_90`, `141 GiB` HBM3e) testing our three formally proved exact-operator breakthroughs (`U_64 = (1/2) H_4 ⊗ (1/4) Had.16.3`, `BW_16^int = 2D_16 + RM(1,4)` with `Q_16` automorphism, and `W_white` activation-aware covariance preconditioning) directly on **real `Qwen/Qwen3-14B`, `google/gemma-4-26B-A4B-it`, and `google/gemma-4-31B-it` weights and activations**, plus full closure of Round 03's **`thinkingmachines/Inkling-2-Mini` `mxfp8` row-0/`K=1152` & steady-window `20 Hz` NVML** backlog.

---

## 1. Environment, Provenance, Spend Ledger & Honest Verdict (`Law 4: N0`)

| Field | Verified Value |
|---|---|
| Preregistration SHA-256 Lock | `22a2b6277b53763ffd06b03de176ed980fe64005bc0f940cea8c520f932ea26a` (git-DAG ancestor commit before GPU launch) |
| Container Image & HALO Commit | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`whitecircle/halo@competition` `2e91de0e3aab1387d608845ecc3ec119c7924775`) |
| Cloud Hardware | `1x NVIDIA H200` (`NVIDIA H200, 620.70.06, 143771 MiB, 700.00 W`, `PyTorch 2.11.0+cu130`, `Triton 3.6.0`) |
| Weight Cache Hygiene | `wc-spec-scale-cache` mounted **READ-ONLY** (`HF_HUB_OFFLINE=1`, `$0` download) + `wc-opti-cache`; **`0` local GPU launches** |
| Live Wall Time & Spend | **`185.946 s`** GPU wall (`203.62 s` client) = **`$0.2345`** (`9.4%` of `$2.50` cap, `<= 1500 s`) |
| Overall Preregistered Status | **`MIXED_PARTIAL_FALSIFICATION`** (**`3 / 7` `PROMOTE`**, **`4 / 7` `FALSIFIED`** — zero waivers, zero goal-post moves) |
| Teardown Residual Allocation | `final_gpu_alloc_bytes = 33554944` (`32.0 MiB` persistent cuBLAS handle/workspace after function-frame return across `14.6 GiB` Inkling-2-Mini, `28 GiB` Qwen3-14B, and `62.6 GiB` Gemma-4-31B); `arm_d.post_teardown_alloc_bytes = 734659072` (`700.6 MiB` measured inside `run_arm_d_mxfp8_and_steady_nvml` before frame-local closures cleared on return) |

### Preregistered Kill-Gate Ledger (`G1..G7`, Zero Spin)

| Gate | Arm | Verdict | Quantitative Evidence vs Locked Threshold |
|---|---|---|---|
| `G1_arm_a_u64_accuracy_cov` | Arm A | **`FALSIFIED`** | Wins `INT4_g64` & `NVFP4_g64` SQNR + `cr_peak` on `3/3` models (`+0.434..+0.892 dB` INT4 vs `Identity`, beats `Had.16.3` & `GSR-64`), `bf16_ortho_err = 0.0`, cuts `INT4_g64` cov drift `3/3`; **falsified on 2 clauses**: `NVFP4_g16` micro-block scale dilution (`-0.048..-0.093 dB` vs `Identity` for `U_64`; `-0.042..-0.108 dB` across all rotations `Block-H4..GSR-64`) & `NVFP4_g64` cov drift (`0.0071..0.0113` vs `0.0064..0.0101`). |
| `G2_arm_a_ortho_and_r5_wrong_inv` | Arm A | **`PROMOTE`** | `bf16_ortho_err = 0.0` across all 6 dyadic operators vs `0.01944521` for Haar `GSR-64` (`1.93x` lower real-weight BF16 roundtrip); R5 `U_64_wrong_inv_r5` collapses SQNR by **`19.9–21.0 dB`** (to `-0.520..-0.557 dB`) on `3/3` models × `3` quantizers; `U_64_shuffled_null` recorded on `63/63` matrices. |
| `G3_arm_a_h200_triton_speed` | Arm A | **`FALSIFIED`** | Triton fused Kronecker `U_64` hits **`0.0` bit-exact** BF16 parity vs dense `U_64` (`<= 2e-2`), **`3,033.3 GB/s`** R+W on `[5376,21504]` (`> 1,000 GB/s`), **`11.49x`** over factored PyTorch, and `max U_64/H16 = 1.1468x <= 1.35x`; **falsified on 2 clauses**: (1) **`>= 1.25x` vs cuBLAS dense `GSR-64`** (`0.8699x` geomean; `0.1525` vs `0.1376 ms` because `64x64` rotation is HBM-bandwidth bound at `16 << 206` FLOPs/B on Hopper) and (2) **preregistered FP32 parity `<= 1e-5`** (`triton_vs_dense_f32_max_abs = 0.015526 > 1e-5`, `~1,553x` over threshold because BF16 Triton output `triton_kron_rot_bf16` was compared against FP32 dense cuBLAS with no separate FP32 Triton kernel benchmarked). |
| `G4_arm_b_bw16_lattice_gain` | Arm B | **`PROMOTE`** | On `32,768` real 16-blocks/model (`100%` verified lattice membership): `BW_16^int` beats `2Z^16+RM(1,4)` by **`+0.0535 dB` (`z=+10.13σ`, Qwen3-14B)** and **`+0.0644 dB` (`z=+14.20σ`, Gemma-4-31B)** (matching `+0.0546 dB` Voronoi NSM theorem), and beats `Z^16` by **`+0.8240 / +0.8628 dB`**. |
| `G5_arm_b_q16_automorphism` | Arm B | **`PROMOTE`** | Exact `Q_16 = (1/4) H_16` automorphism invariance on real `14B` & `31B` weights: `BW_16^int` has **`|ΔSQNR| = 0.000e+00 dB`**, `max |Δrel| = 9.02e-17 / 8.33e-17`, **`0.00%`** broken blocks vs `2Z^16+RM(1,4)` **`|ΔSQNR| = 5.87e-3 / 4.32e-3 dB`**, `mean |Δrel| = 3.08e-3 / 3.01e-3`, **`66.86% / 67.45%`** broken blocks. |
| `G6_arm_c_w_white_u64_layer_mse` | Arm C | **`FALSIFIED`** | `W_white_zca64_opt + U_64` (`Σ^{1/4}`) cuts held-out layer-output L2 error **`-35.6%..-36.4%`** on `Gemma-4-31B` (`0.03290 / 0.03722`, unanimous `#1`) and **`-9.3%..-9.8%`** vs `Block-H16`/`U_64` on `Qwen3-14B` (`15/16` sub-clauses pass; full `Σ^{1/2}` degrades, confirming Cauchy-Schwarz duality); **falsified by `+0.00020`** on the single `Qwen3-14B NVFP4_g16` clause (`0.05860` vs `0.05840` unrotated `Σ^{1/4}`, while zero-overhead `W_white_diag_half + U_64` wins `#1` at `0.05790`). |
| `G7_arm_d_mxfp8_and_steady_nvml` | Arm D | **`FALSIFIED`** | **`8/8`** real `mxfp8` banks pass row-0/boundary audit (`Δ=0.0`, full `128`-expert `torch.equal`), **`6/6`** live GPU `mxfp8` R5 faults caught, **`27/27`** steady-window `20 Hz` NVML records pass (`sample_count = 40..55`, `poll_fail = 0`, `thr_fail = 0`, `telemetry_complete = True`), `24L` steady **`37.473x`** (`239.926 tok/J`); **falsified solely on `mxfp8 K=1152` speedup `2.280x < 2.50x`** (`3.7528 -> 1.6462 ms`, `-59.6%` J/call, `0` warnings, matching `K=2304` `1.6428 ms` parity). |

---

## 2. Arm A: Real `14B / 26B-A4B / 31B` Weight Rotation × NVFP4 & INT4 + H200 Kernels

Evaluated across **`63` real BF16 weight matrices** (`3` models × `3` stratified layers × `7` projections `q/k/v/o/gate/up/down_proj`; exact FP64 metrics; hardware-faithful `torch.float8_e4m3fn` two-level NVFP4 scaling).

- **Exact BF16 Matrix Orthogonality (`||Q_bf16 Q_bf16^T - I_64||_F`):** **`0.00000000`** for `identity`, `block_h4`, `block_h16`, `block_h64`, `had163`, and **`u64`** vs **`0.01944521`** for Haar `gsr64`. On real mid-layer `q_proj` BF16 roundtrip, `u64` incurs `0.001600 / 0.001598 / 0.001600` relative L2 error vs `0.003083 / 0.003088 / 0.003084` for `gsr64` (**`1.93x`** lower roundtrip drift).
- **Key Frontier Weight Physics Finding:** Under `block_size = 64` (`INT4_g64` & `NVFP4_g64`), `U_64` strictly beats `Identity`, `Block-H4`, `Block-H16`, `Had.16.3`, **and Haar `GSR-64`** on `3/3` models while slashing `cr_peak` by `29%–49%` and excess kurtosis by `40%–61%`. Under fine-grained `NVFP4_g16`, however, per-16 FP8 scales already track local block variance closely enough that *every* rotation (`Block-H4` through `GSR-64`) loses `-0.042` to `-0.108 dB` (`-0.048` to `-0.093 dB` for `U_64`) to unrotated `Identity` on well-conditioned frontier weights — a direct empirical boundary separating synthetic heavy-tailed Student-t weights from real RMSNorm-trained BF16 weights. Meanwhile, `u64_shuffled_null` lowers `cr_peak` further (`10.729 / 11.454 / 12.791`), revealing mild contiguous-channel outlier clustering, and R5 bug-trap `u64_wrong_inv_r5` collapses SQNR to `-0.52..-0.56 dB` (`-19.9..-21.0 dB` drop, matching analytical `-0.5115 dB`).

### 2.1 Arm A Per-Model Mean Metrics (`21` Real Matrices per Model, `63` Total)

| Model | Operator | Mean `cr_peak` | Mean Kurtosis | `NVFP4_g16` SQNR (dB) | `NVFP4_g16` Cov Drift | `NVFP4_g64` SQNR (dB) | `NVFP4_g64` Cov Drift | `INT4_g64` SQNR (dB) | `INT4_g64` Cov Drift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemma4_26b_a4b` | `identity` | `16.7579` | `2.5650` | `20.5181` | `0.0071` | `19.3556` | `0.0101` | `18.5128` | `0.0218` |
| `gemma4_26b_a4b` | `block_h4` | `12.9705` | `1.4132` | `20.4336` | `0.0069` | `19.4648` | `0.0105` | `19.1500` | `0.0191` |
| `gemma4_26b_a4b` | `block_h16` | `11.8394` | `1.1268` | `20.4101` | `0.0072` | `19.4890` | `0.0112` | `19.3519` | `0.0182` |
| `gemma4_26b_a4b` | `block_h64` | `11.1455` | `1.0563` | `20.4239` | `0.0071` | `19.4935` | `0.0112` | `19.4069` | `0.0180` |
| `gemma4_26b_a4b` | `had163` | `11.8725` | `1.1211` | `20.4111` | `0.0072` | `19.4887` | `0.0112` | `19.3526` | `0.0182` |
| `gemma4_26b_a4b` | `u64` | `11.2706` | `1.0575` | `20.4254` | `0.0071` | `19.4942` | `0.0113` | `19.4045` | `0.0180` |
| `gemma4_26b_a4b` | `gsr64` | `12.2063` | `1.1074` | `20.4324` | `0.0071` | `19.4920` | `0.0110` | `19.3623` | `0.0182` |
| `gemma4_26b_a4b` | `u64_shuffled_null` | `10.7287` | `0.9471` | `20.4248` | `0.0066` | `19.4945` | `0.0107` | `19.4091` | `0.0177` |
| `gemma4_26b_a4b` | `u64_wrong_inv_r5` | `11.2706` | `1.0575` | `-0.5246` | `0.1576` | `-0.5197` | `0.1594` | `-0.5551` | `0.1660` |
| `qwen3_14b` | `identity` | `27.7813` | `2.6726` | `20.4921` | `0.0044` | `19.4243` | `0.0074` | `18.9620` | `0.0173` |
| `qwen3_14b` | `block_h4` | `19.0103` | `1.4130` | `20.4504` | `0.0048` | `19.4784` | `0.0078` | `19.2480` | `0.0165` |
| `qwen3_14b` | `block_h16` | `14.9086` | `1.1027` | `20.4171` | `0.0046` | `19.4888` | `0.0080` | `19.3594` | `0.0163` |
| `qwen3_14b` | `block_h64` | `13.9054` | `1.0300` | `20.4280` | `0.0046` | `19.4930` | `0.0084` | `19.3967` | `0.0162` |
| `qwen3_14b` | `had163` | `14.9888` | `1.1017` | `20.4163` | `0.0045` | `19.4883` | `0.0081` | `19.3593` | `0.0163` |
| `qwen3_14b` | `u64` | `14.0779` | `1.0333` | `20.4278` | `0.0046` | `19.4935` | `0.0083` | `19.3963` | `0.0162` |
| `qwen3_14b` | `gsr64` | `15.2280` | `1.0803` | `20.4330` | `0.0045` | `19.4910` | `0.0088` | `19.3628` | `0.0166` |
| `qwen3_14b` | `u64_shuffled_null` | `11.4542` | `0.9247` | `20.4269` | `0.0045` | `19.4931` | `0.0082` | `19.3985` | `0.0160` |
| `qwen3_14b` | `u64_wrong_inv_r5` | `14.0779` | `1.0333` | `-0.5246` | `0.0907` | `-0.5200` | `0.0919` | `-0.5553` | `0.1005` |
| `gemma4_31b` | `identity` | `19.6793` | `1.3620` | `20.4775` | `0.0033` | `19.4299` | `0.0064` | `18.9087` | `0.0161` |
| `gemma4_31b` | `block_h4` | `15.7347` | `0.9556` | `20.4351` | `0.0033` | `19.4796` | `0.0069` | `19.2559` | `0.0150` |
| `gemma4_31b` | `block_h16` | `14.8820` | `0.8541` | `20.4230` | `0.0033` | `19.4892` | `0.0072` | `19.3570` | `0.0146` |
| `gemma4_31b` | `block_h64` | `15.0380` | `0.8299` | `20.4298` | `0.0031` | `19.4928` | `0.0071` | `19.3827` | `0.0146` |
| `gemma4_31b` | `had163` | `14.5749` | `0.8480` | `20.4230` | `0.0032` | `19.4896` | `0.0072` | `19.3568` | `0.0146` |
| `gemma4_31b` | `u64` | `14.0637` | `0.8221` | `20.4295` | `0.0031` | `19.4919` | `0.0071` | `19.3839` | `0.0147` |
| `gemma4_31b` | `gsr64` | `15.4351` | `0.8440` | `20.4330` | `0.0031` | `19.4911` | `0.0072` | `19.3643` | `0.0147` |
| `gemma4_31b` | `u64_shuffled_null` | `12.7909` | `0.6500` | `20.4291` | `0.0028` | `19.4928` | `0.0068` | `19.3877` | `0.0141` |
| `gemma4_31b` | `u64_wrong_inv_r5` | `14.0637` | `0.8221` | `-0.5263` | `0.0977` | `-0.5217` | `0.1001` | `-0.5572` | `0.1065` |

### 2.2 Real H200 Rotation Kernel Throughput & Steady-Window `20 Hz` NVML (`>= 2.2 s`)

- **Triton Fused Kronecker `U_64` Parity:** `triton_vs_dense_bf16_max_abs = 0.000000` (**bit-exact**, passes `<= 2e-2`), `triton_vs_dense_f32_max_abs = 0.015526` (**independently falsifies `G3`'s preregistered `<= 1e-5` FP32 parity clause** — BF16-output `triton_kron_rot_bf16` compared against FP32 dense cuBLAS reference; no FP32-output Triton kernel was benchmarked), `triton_roundtrip_rel_l2 = 0.001597`, `all_finite = True`.
- **H200 Roofline Finding (`G3 FALSIFIED`):** Triton fused Kronecker `U_64` achieves **`3,033.3 GB/s`** R+W bandwidth (`rw_bytes = 4 B/elem`: 2 B BF16 read + 2 B BF16 write; `0.1525 ms` on `[5376, 21504]`, **`11.49x`** over factored PyTorch `1.7512 ms`, and `max U_64 / Block-H16 = 1.1468x <= 1.35x`). However, standalone `64x64` rotation sits deep in Hopper's HBM-bandwidth regime (`16 FLOPs/B << 206 FLOPs/B` ridge point), where cuBLAS WGMMA dense `GSR-64` reaches `3,360.6 GB/s` (`0.1376 ms`), yielding geomean `U_64 / GSR-64 = 0.8699x` (`< 1.25x`), alongside the independent FP32 parity failure (`0.015526 > 1e-5`). Fusing `U_64` inline inside the NVFP4 quantizer/dequantizer epilogue (removing the standalone `462 MB` HBM round-trip) is therefore the right H200 systems path.

| Shape | Kernel | Median (ms) | R+W `GB/s` (4 B/elem) | Steady NVML Power (W) | Samples (`n`) | Efficiency (`GB/J`) |
|---|---|---:|---:|---:|---:|---:|
| `5120x5120` | `triton_u64_kron` | `0.05501` | `1906.22` | `564.40` | `41` | `5.670` |
| `5120x5120` | `triton_block_h64_kron` | `0.05422` | `1933.79` | `624.91` | `41` | `5.129` |
| `5120x5120` | `triton_block_h16` | `0.06130` | `1710.68` | `542.36` | `40` | `6.880` |
| `5120x5120` | `triton_had163` | `0.05026` | `2086.47` | `614.53` | `40` | `6.082` |
| `5120x5120` | `pytorch_u64_factored` | `0.41440` | `253.03` | `453.46` | `41` | `0.579` |
| `5120x5120` | `pytorch_block_h64_dense` | `0.04413` | `2376.21` | `538.57` | `41` | `6.427` |
| `5120x5120` | `pytorch_gsr64_dense` | `0.04408` | `2378.80` | `601.80` | `41` | `5.760` |
| `17408x5120` | `triton_u64_kron` | `0.12346` | `2887.80` | `656.98` | `40` | `5.380` |
| `17408x5120` | `triton_block_h64_kron` | `0.12470` | `2858.90` | `681.94` | `41` | `5.185` |
| `17408x5120` | `triton_block_h16` | `0.10803` | `3300.09` | `649.54` | `40` | `6.320` |
| `17408x5120` | `triton_had163` | `0.10859` | `3283.08` | `668.89` | `40` | `6.143` |
| `17408x5120` | `pytorch_u64_factored` | `1.35925` | `262.29` | `466.83` | `41` | `0.568` |
| `17408x5120` | `pytorch_block_h64_dense` | `0.11339` | `3144.10` | `560.02` | `40` | `6.542` |
| `17408x5120` | `pytorch_gsr64_dense` | `0.11238` | `3172.30` | `625.70` | `40` | `5.862` |
| `5376x21504` | `triton_u64_kron` | `0.15245` | `3033.31` | `666.18` | `41` | `5.387` |
| `5376x21504` | `triton_block_h64_kron` | `0.15142` | `3053.82` | `693.62` | `42` | `5.166` |
| `5376x21504` | `triton_block_h16` | `0.13294` | `3478.32` | `663.22` | `40` | `6.291` |
| `5376x21504` | `triton_had163` | `0.13184` | `3507.45` | `679.77` | `40` | `6.127` |
| `5376x21504` | `pytorch_u64_factored` | `1.75117` | `264.06` | `463.15` | `41` | `0.575` |
| `5376x21504` | `pytorch_block_h64_dense` | `0.13675` | `3381.46` | `572.47` | `41` | `6.554` |
| `5376x21504` | `pytorch_gsr64_dense` | `0.13760` | `3360.63` | `638.47` | `40` | `5.872` |

---

## 3. Arm B: `BW_16^int` vs `2Z^16 + RM(1,4)` vs `NVFP4` & Exact `Q_16` Automorphism (`G4 & G5 PROMOTE`)

Evaluated in exact FP64 across **`32,768` stratified real 16-blocks per model** (`Qwen/Qwen3-14B` and `google/gemma-4-31B-it`; `100.0%` verified lattice membership on both `W` and `Q_16 W`; unit-covolume `c_rate = 4.0`).

- **Real-Weight Lattice Shaping Gain (`G4 PROMOTE`):** `BW_16^int = 2D_16 + RM(1,4)` beats `Lambda_A(RM(1,4)) = 2Z^16 + RM(1,4)` by **`+0.0535 dB` (`z = +10.134σ`)** on `Qwen3-14B` and **`+0.0644 dB` (`z = +14.199σ`)** on `Gemma-4-31B-it` — confirming on real frontier weights our exact Voronoi NSM duality prediction (`+0.0546 dB` asymptotic gap despite `128x` sphere-packing collapse) — and outperforms scalar `Z^16` by **`+0.8240 dB`** / **`+0.8628 dB`**.
- **Exact `Q_16 = (1/4) H_16` Automorphism Proof on Real Weights (`G5 PROMOTE`):** Under exact `Q_16` rotation, `BW_16^int` exhibits **`|ΔSQNR| = 0.000e+00 dB`** and **`max |Δrel_err| <= 9.02e-17`** (`0 / 32,768` broken blocks on both models), whereas `2Z^16 + RM(1,4)` shatters `Q_16` symmetry on **`66.86%`** (`Qwen3-14B`) and **`67.45%`** (`Gemma-4-31B-it`) of real weight blocks (matching the index-2 odd-parity coset geometry `BW_16^int + 2 e_0`).
- **Clipped 4-Bit Comparison vs Hardware-Faithful `NVFP4_g16`:**
  - `qwen3_14b`: `bw16_int_clipped` = **`21.725 dB`** (`22.058 dB` w/ `Q_16`) vs `lambda_a_rm14_clipped` = `21.672 dB` (`21.996 dB` w/ `Q_16`) vs `nvfp4_g16` = `20.520 dB` (`20.449 dB` w/ `Q_16`) — **`+1.20 dB`** unrotated (**`+1.61 dB`** both `Q_16`-rotated; `+1.54 dB` vs unrotated `NVFP4_g16`).
  - `gemma4_31b`: `bw16_int_clipped` = **`21.777 dB`** (`22.000 dB` w/ `Q_16`) vs `lambda_a_rm14_clipped` = `21.723 dB` (`21.940 dB` w/ `Q_16`) vs `nvfp4_g16` = `20.502 dB` (`20.440 dB` w/ `Q_16`) — **`+1.28 dB`** unrotated (**`+1.56 dB`** both `Q_16`-rotated; `+1.50 dB` vs unrotated `NVFP4_g16`).
- **Offline Verification Scope Note (`Law 4: N0`):** The frozen H200 `results.json` stores `32,768`-block summary moments rather than raw per-block error vectors. `verify.py` deterministically enforces `n_blocks == 32768`, `c_rate == 4.0`, `Q_16` Parseval energy & RMS conservation (`max_q16_rms_diff <= 1e-12`, `sig_pow_orig == sig_pow_q16`), `100%` lattice membership (`valid_count == 32768`), SQNR/gain/clipped-4-bit identities, `z16_scalar` bounds, `1/32768` broken-fraction quantization grid, and Markov/tail inequalities (`broken_frac * 1e-6 <= mean <= broken_frac * max + (1 - broken_frac) * 1e-6`), while exact `paired_z` and per-block `rel_err` moments are bounded rather than independently recomputed from raw block arrays in the frozen payload (and are re-derived directly when sufficient statistics `paired_delta_stats` are emitted by the updated runner).

| Model | Lattice (`c_rate = 4.0`) | SQNR `W` (dB) | SQNR `Q_16 W` (dB) | `|ΔSQNR|` (dB) | Max `|Δrel_err|` | Mean `|Δrel_err|` | Broken Blocks (`>1e-6`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen3_14b` | `bw16_int` | `23.701982` | `23.701982` | `0.000e+00` | `9.021e-17` | `1.203e-17` | `0.00%` |
| `qwen3_14b` | `lambda_a_rm14` | `23.648449` | `23.642582` | `5.868e-03` | `5.801e-02` | `3.079e-03` | `66.86%` |
| `qwen3_14b` | `z16_scalar` | `22.877957` | `22.840699` | `3.726e-02` | `7.601e-02` | `9.398e-03` | `99.48%` |
| `gemma4_31b` | `bw16_int` | `23.698367` | `23.698367` | `0.000e+00` | `8.327e-17` | `1.196e-17` | `0.00%` |
| `gemma4_31b` | `lambda_a_rm14` | `23.633942` | `23.638259` | `4.317e-03` | `3.121e-02` | `3.010e-03` | `67.45%` |
| `gemma4_31b` | `z16_scalar` | `22.835593` | `22.836780` | `1.187e-03` | `5.043e-02` | `9.150e-03` | `99.73%` |

---

## 4. Arm C: `W_white ⊗ U_64` Activation-Aware Held-Out Layer-Output Test (`G6 FALSIFIED` by `+0.00020` on 1 of 16 Sub-Clauses)

Evaluated on strictly disjoint real text prompts (`16` calibration prompts = `2,048` tokens vs `8` held-out test prompts = `1,024` tokens, `BOS = 2` enforced on `Gemma-4-31B-it`) across `12` projections per model (`3` layers × `{q_proj, o_proj, gate_proj, down_proj}`, `BF16` forward reference).

- **Cauchy-Schwarz `Σ^{1/4}` vs `Σ^{1/2}` Duality Confirmed on Real `14B` & `31B` Activations:** Full `Σ^{1/2}` whitening (`w_white_zca64`, `w_white_zca64_u64`, `w_white_diag`) amplifies small-eigenvalue noise modes and **degrades** held-out layer-output L2 error on both models. By contrast, Cauchy-Schwarz-optimal half-whitening (`Σ^{1/4}`) composed with `U_64` delivers massive held-out error reductions:
  - **`Gemma-4-31B-it` (`w_white_zca64_opt_u64` unanimous `#1`):** cuts held-out L2 error by **`-36.2%`** (`0.05158 -> 0.03290`, `+3.99 dB`) on `NVFP4_g16` and **`-35.6%`** (`0.05779 -> 0.03722`, `+3.86 dB`) on `NVFP4_g64` vs `Block-H16` (and up to **`-62.3%`** on `NVFP4_g64` `L57_o_proj`: `0.0952 -> 0.0359`).
  - **`Qwen3-14B`:** `w_white_zca64_opt_u64` beats `Block-H16` by **`-9.8%`** (`0.06497 -> 0.05860`) on `NVFP4_g16` and **`-9.3%`** (`0.07202 -> 0.06531`) on `NVFP4_g64` (winning `11/12` layers; only early extreme-spike `L2_down_proj` with `kappa_64 = 3.79e8` degrades slightly on `NVFP4_g64`: `0.0623 -> 0.0700`), while **zero-overhead fuseable `w_white_diag_half_u64`** (`diag(Σ)^{1/4} ⊗ U_64`) achieves **`#1` overall on `Qwen3-14B`** (`0.05790` `NV16` / `0.06459` `NV64`, `-10.9% / -10.3%` vs `Block-H16`).
  - **Honest `G6` Falsification Cause:** On `Qwen3-14B NVFP4_g16`, `w_white_zca64_opt_u64` (`0.05860`) trailed unrotated `w_white_zca64_opt` (`0.05840`) by `+0.00020` (`+0.33%`) due to the same `NVFP4_g16` micro-block dilution effect discovered in Arm A. Both controls behaved fail-closed: R5 `w_white_zca64_opt_u64_wrong_inv_r5` exploded L2 error to `0.758 / 0.636`, and `w_white_diag_shuffled_null` degraded to `0.109–0.181`.

| Model | Method | `NVFP4_g16` Rel Out L2 | `NVFP4_g16` Out SQNR (dB) | `NVFP4_g64` Rel Out L2 | `NVFP4_g64` Out SQNR (dB) |
|---|---|---:|---:|---:|---:|
| `qwen3_14b` | `identity` | `0.063027` | `24.9971` | `0.071689` | `23.8647` |
| `qwen3_14b` | `block_h16` | `0.064971` | `24.3857` | `0.072020` | `23.5551` |
| `qwen3_14b` | `u64` | `0.064849` | `24.3704` | `0.072375` | `23.4237` |
| `qwen3_14b` | `w_white_diag` | `0.070794` | `24.6421` | `0.095725` | `21.8946` |
| `qwen3_14b` | `w_white_diag_u64` | `0.077260` | `23.4310` | `0.084699` | `22.6364` |
| `qwen3_14b` | `w_white_diag_half_u64` | `0.057898` | `25.8332` | `0.064594` | `24.8332` |
| `qwen3_14b` | `w_white_zca64` | `0.081558` | `23.4177` | `0.108631` | `20.6909` |
| `qwen3_14b` | `w_white_zca64_u64` | `0.089053` | `22.0725` | `0.097743` | `21.2581` |
| `qwen3_14b` | `w_white_zca64_opt` | `0.058401` | `26.0443` | `0.069051` | `24.4277` |
| `qwen3_14b` | `w_white_zca64_opt_u64` | `0.058596` | `25.3655` | `0.065312` | `24.4110` |
| `qwen3_14b` | `w_white_diag_shuffled_null` | `0.134350` | `20.3702` | `0.181007` | `17.3871` |
| `qwen3_14b` | `w_white_zca64_opt_u64_wrong_inv_r5` | `0.758443` | `2.6267` | `0.758561` | `2.6253` |
| `gemma4_31b` | `identity` | `0.044831` | `27.3177` | `0.051580` | `26.1131` |
| `gemma4_31b` | `block_h16` | `0.051576` | `26.2872` | `0.057785` | `25.2868` |
| `gemma4_31b` | `u64` | `0.051760` | `26.2742` | `0.057909` | `25.2833` |
| `gemma4_31b` | `w_white_diag` | `0.040451` | `28.2447` | `0.059362` | `24.7886` |
| `gemma4_31b` | `w_white_diag_u64` | `0.048390` | `26.6173` | `0.052830` | `25.8746` |
| `gemma4_31b` | `w_white_diag_half_u64` | `0.034045` | `29.9929` | `0.038085` | `28.9760` |
| `gemma4_31b` | `w_white_zca64` | `0.045322` | `27.1478` | `0.063746` | `24.1241` |
| `gemma4_31b` | `w_white_zca64_u64` | `0.052419` | `25.8559` | `0.057346` | `25.0794` |
| `gemma4_31b` | `w_white_zca64_opt` | `0.033643` | `29.9951` | `0.040577` | `28.2917` |
| `gemma4_31b` | `w_white_zca64_opt_u64` | `0.032900` | `30.2771` | `0.037222` | `29.1422` |
| `gemma4_31b` | `w_white_diag_shuffled_null` | `0.108690` | `20.2494` | `0.163508` | `16.8928` |
| `gemma4_31b` | `w_white_zca64_opt_u64_wrong_inv_r5` | `0.635620` | `3.9764` | `0.636939` | `3.9574` |

---

## 5. Arm D: `wc-opti` R03 `mxfp8` Row-0 / `K=1152` & Steady-Window `20 Hz` NVML Backlog Closure

- **Real `thinkingmachines/Inkling-2-Mini` `MXFP8` Audit (`8 / 8` PASS):** All `8` `mxfp8` banks (`layers 20..23`: `4` `dn:K=1152` + `4` `gu:K=2304`, `128` experts each) pass `audit_nvfp4_bank_row0(..., quant_format='mxfp8', atol=0.0, rtol=0.0)` on the **first `8` experts (`[:8]` vs exact CPU reference)** with **`row0_ref_max_abs = 0.0`**, **`boundary_tile_max_abs = 0.0`**, `0` failure codes, and full `128`-expert GPU `torch.equal(w_stock, w_k128) = True` (`Δ = 0.0`).
- **Live GPU `mxfp8 K=1152` R5 Fault-Injection Controls:** **`6 / 6` (`100%`) CAUGHT** (`ROW0_SCALE_PARITY_FAIL`, `BOUNDARY_TILE_PARITY_FAIL`, `ROW0_BATCH_DRIFT`, `ROW0_SINGLETON_DRIFT`, `NON_DETERMINISTIC`, `NON_FINITE_OUTPUT`).
- **Real `mxfp8 K=1152` Single-Bank Dequant & Honest `G7` Note:** `frozen_bank_k128` eliminates stock HALO's eager fallback warning (`1 -> 0`), matches stock HALO bit-for-bit (`Δ = 0.0`), cuts latency `3.7528 -> 1.6462 ms` (**`2.280x`**, matching `K=2304` `1.6428 ms` within `0.2%`), and slashes energy **`1.3364 -> 0.5401 J/call` (`-59.6%`)**. Single-bank dequant bandwidth below reports **BF16 output write-only `output GB/s`** (`out_bytes = E * O * I * 2`, `2 B/elem`, excluding packed FP8 + E8M0 scale reads), distinct from Arm A's `4 B/elem` R+W rotation bandwidth. Because `mxfp8` eager does not unpack 4-bit nibbles (unlike `nvfp4`'s `20.09 ms` eager -> `11.93x`), `2.280x` sits strictly below the preregistered `>= 2.50x` gate, so `G7` is honestly recorded as **`FALSIFIED`** despite `100%` parity, R5, and NVML closure.
- **Independent-Cache `24L` Steady-Window NVML (`>= 2.2 s`, `sample_count = 42..55`, `poll_fail = 0`, `thr_fail = 0`, `telemetry_complete = True`):** Using fresh independent cache instances per mode (closing R03's shared-cache note) and sustained `>= 2.2 s` steady windows, `p2a_kirchhoff_24g_k128_steady` reaches **`77.766 ms`** (**`37.473x`** vs stock, `48 / 288` actual dequants = `-83.33%`, exact per-pass deltas `tier1_hits = 216, tier0_hits = 24, misses = 48, evictions = 0, max_inter_layer_tier0_bytes = 0`), slashing dequant energy **`1,328.69 -> 34.14 J/step` (`-97.43%`)** and lifting steady efficiency **`6.165 -> 239.926 tok/J`**.

| Benchmark & Mode | Latency (ms) | Speedup vs Stock | Steady NVML Power (W) | Energy / Call or Step (J) | Samples (`n`) | Efficiency (`output GB/s` [2 B/elem] or `tok/J`) |
|---|---:|---:|---:|---:|---:|---:|
| `mxfp8_k1152_stock_eager` | `3.7528` | `1.000x` | `357.97` | `1.3364` | `42` | `181.06 output GB/s` |
| `mxfp8_k1152_k128_triton` | `1.6462` | `2.280x` | `335.11` | `0.5401` | `42` | `412.74 output GB/s` |
| `mxfp8_k2304_triton_ref` | `1.6428` | `2.284x` | `362.51` | `0.5854` | `42` | `827.21 output GB/s` |
| `24l_stock_uncached_k256_eager` | `2914.161` | `1.000x` | `455.53` | `1328.69` | `55` | `6.165 tok/J` |
| `24l_uncached_k128_only` | `467.027` | `6.240x` | `468.40` | `218.88` | `43` | `37.426 tok/J` |
| `24l_p2a_kirchhoff_24g_k128_steady` | `77.766` | `37.473x` | `439.17` | `34.14` | `42` | `239.926 tok/J` |

---

## 6. Mandatory Energy Disclaimer & Deterministic Offline Verification

> *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

Reproduce deterministic offline verification (`3x -I -B` bit-identical) and R5 negative-control suite locally (`0` GPU):
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_04_h4had16_bw16_nvfp4/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_04_h4had16_bw16_nvfp4/test_round4.py
```
