# Stage-1 Study Report: `EXP-UFO-GAUGE-RANK-STEELMAN`

- **Integrity Pass:** `True` (`KG1=True`, `KG3_XT05=False`, `KG5_R5=True`, `KG6_Modal=True`)
- **Scientific Verdicts (Honest Law 4):** `MissingControls=FROZEN_UPDATES0_PARTIAL_GROKKING_AT_WD0` | `XT-04=FALSIFIED` | `XT-05 AUROC=0.8262` (`pre-80%=0.7649`) | `XT-06=PARTIAL`
- **Modal Execution Receipt:** profile `ahraz-arifuddin`, single `H100` (`NVIDIA H100 80GB HBM3`), sweep `693.812s` (total `3975.812s` incl. calibration), est `$4.3623` (`conservative $4.9698` <= `$5.00`), **`ACTIVE_CONTAINERS=0`**
- **Canonical Verdict SHA-256:** `payload=31aec160b1912705786859c9c64780af683b06333ce3bf0648456d7911ffb812` | `cert=440ec0b2be07793dd588e4cc878ceb8c40ccea05a3c84c2b45bdf451c63bb861`

## 1. Full 16-Arm x 8-Seed Results (`128` Live Mod-97 Runs)

| Arm | WD | Grok>=95% | KM Med95 | Grok>=99% | KM Med99 | Final Acc% | MLP r_eff | MLP S_epi | C_GS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wd003_baseline` | `0.03` | `5/8` | `92000` | `5/8` | `92000` | `91.93` | `118.20` | `6.782` | `0.515` |
| `wd000_baseline` | `0.0` | `0/8` | `censored` | `0/8` | `censored` | `1.84` | `137.50` | `6.854` | `0.358` |
| `wd003_inter_attn_scheduled` | `0.03` | `8/8` | `9000` | `7/8` | `11000` | `99.25` | `73.03` | `6.032` | `0.583` |
| `wd003_inter_attn_updates0` | `0.03` | `4/8` | `22000` | `2/8` | `censored` | `88.32` | `119.14` | `6.715` | `0.704` |
| `wd003_inter_attn_updates1` | `0.03` | `1/8` | `censored` | `1/8` | `censored` | `59.92` | `123.87` | `6.809` | `0.524` |
| `wd000_inter_attn_scheduled` | `0.0` | `6/8` | `16000` | `5/8` | `19000` | `85.54` | `83.70` | `6.423` | `0.560` |
| `wd000_inter_attn_updates0` | `0.0` | `1/8` | `censored` | `1/8` | `censored` | `37.21` | `126.52` | `6.663` | `0.684` |
| `wd000_inter_attn_updates1` | `0.0` | `0/8` | `censored` | `0/8` | `censored` | `25.50` | `132.44` | `6.848` | `0.694` |
| `wd003_inter_attn_svd` | `0.03` | `3/8` | `censored` | `2/8` | `censored` | `67.67` | `116.18` | `6.776` | `0.633` |
| `wd000_inter_attn_svd` | `0.0` | `1/8` | `censored` | `0/8` | `censored` | `44.25` | `119.00` | `6.777` | `0.756` |
| `wd003_intra_mlp_scheduled` | `0.03` | `0/8` | `censored` | `0/8` | `censored` | `1.77` | `16.82` | `4.121` | `0.136` |
| `wd000_intra_mlp_scheduled` | `0.0` | `0/8` | `censored` | `0/8` | `censored` | `1.78` | `42.74` | `5.225` | `0.298` |
| `wd003_xt04_intra_mlp_r6` | `0.03` | `0/8` | `censored` | `0/8` | `censored` | `1.86` | `50.43` | `5.604` | `0.243` |
| `wd000_xt04_intra_mlp_r6` | `0.0` | `0/8` | `censored` | `0/8` | `censored` | `1.87` | `49.44` | `5.518` | `0.250` |
| `r5_wrong_sign_hinge` | `0.0` | `0/8` | `censored` | `0/8` | `censored` | `1.51` | `1.05` | `1.778` | `0.000` |
| `r5_shuffled_labels` | `0.03` | `0/8` | `censored` | `0/8` | `censored` | `1.08` | `123.01` | `6.806` | `0.128` |

## 2. Common-Horizon Pairwise Comparisons (`H_common = min(H_a, H_b)`)

- **`wd003_inter_attn_svd` vs `wd003_baseline` (common `24000`):** `3/8` vs `0/8` (full horizons: `3/8` @ `24000` vs `5/8` @ `96000`, cross-horizon imputation forbidden); exact Fisher `p=0.200000`, exact MWU `p=0.200000`.
- **`wd003_inter_attn_scheduled` vs `wd003_baseline`:** common `24000` `8/8` vs `0/8` (Fisher `p=0.000155`, MWU `p=0.000155`); exact uncensored-arm `96000` (`0` censored in scheduled) `8/8` vs `5/8` (Fisher `p=0.200000`, MWU `p=0.000155`).
- **`wd000_inter_attn_scheduled` (common `24000`):** vs `wd000_baseline` (`6/8` vs `0/8`, Fisher `p=0.006993`, MWU `p=0.006993`); vs `wd000_inter_attn_updates0` (`6/8` vs `1/8`, Fisher `p=0.040559`, MWU `p=0.012587`).

## 3. Exact-Q & Live Polymerized Operator Findings (`XT-04..06`)

- **`XT-04` Hinged Entropy-Rank (`r* in [10000/2163, 5000/1081]`):** Exact-Q proofs PASS (`r=2` det `28519/729 > 36`, `r=3` det `21141/256 > 2197/27`, `r=4` boundary `19683/128`, `1531/1000 < t* < 1532/1000`). Live `WD=0` `intra_mlp` grok>=95%: baseline `0/8`, `XT-04 r6=0/8`; `WD=0.03` non-distortion `0/8` vs `0/8` -> **`FALSIFIED`**.
- **`XT-05` `GaugeShadow` + `GL(d_h)` + `CertifiedRankGrowthGate`:** Live FP64 gauge audit across all `16` arms (seed `1` checkpoint per arm): `O(2)` projector drift `<= 1e-12` (axis cos `0.600000`), `GL(d_h)` logit drift `<= 1e-10` while `W_v/W_o` combined L2 norm distorts `> 5x`. Trajectory AUROC (`n=128`): **`GaugeShadow=0.8262`** (`pre-80%=0.7649`, `WD=0=0.8728`) vs naive BBP `0.8896` (`pre-80%=0.5892`), naive `-L2` `0.7266`, naive raw-axis `0.5953`; exploratory lead-time (`C_GS>=0.45`, `BBP>=15.0`): `0.7969` (`29` runs).
- **`XT-06` Guarded Seki-Aitken `Delta^2` (`|1-rho|^-1 <= 7`):** Exact-Q recovery `0/1` + cliff guard PASS. Live Ky-Fan tail (`1950` triples, `n=120` trajectories, `n_paired_iaaft=100`): guard passes `487` (`0.2497`), preventing `1` unguarded divergences (max spike `7.1305`). Mean err: guarded Seki `0.043764` vs linear `0.040888` (paired Wilcoxon `p=0.062601`, paired sign `p=0.022083`, unpaired MWU `p=0.424485`), EMA `0.098661` (paired Wilcoxon `p=2.396e-09`, paired sign `p=1.119e-07`, unpaired MWU `p=1.108e-07`), IAAFT null `0.062798` (paired Wilcoxon `p=0.317043`, paired sign `p=0.271253`, unpaired MWU `p=0.680626`) -> **`PARTIAL`**.
- **R5 Controls & Hygiene:** Offline R5 `19/16` caught (incl. common-horizon censoring guard); AST `40711` nodes (`0` bare asserts, `0` host leaks, `0` CRLF).

## 4. Implementation & Analysis Scope Disclosures

- **LR Warmup 1-Step Lag:** cur_lr starts at lr_at_step(0)=0.0 and updates post-step, so step 1 runs at lr=0.0 and warmup completes at step 11 instead of 10 (uniform across all 16 arms).
- **4k-Step `torch.compile` Skip:** modal_sweep.py compiles arm groups with max_steps>=6000; the two 4k-step R5 control arms ran eager BF16 despite top-level use_compile=true.
- **`XT-05` Exploratory Lead-Time Cutoffs:** C_GS>=0.45 and BBP>=15.0 are fixed, zero-oracle exploratory lead-time cutoffs outside PREREGISTRATION.json (only threshold-free xt05_target_auroc=0.90 and gauge tolerances are preregistered).
- **Gauge Audit Scope:** `16` live FP64 checkpoint audits (`seed_1_checkpoint_per_arm`), while trajectory probes span all `128` runs.
