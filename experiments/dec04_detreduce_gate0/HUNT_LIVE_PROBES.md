# Zero-Cost Live Kill-Gate Feasibility Probes (`HUNT_LIVE_PROBES`)

- **Role:** `hunt-live-probes` (Empirical Falsification & Exact-Math Probe Engineer)
- **Date (UTC):** `2026-12-04`
- **Compute / Hygiene:** `$0.00` strict CPU-only (`CUDA_VISIBLE_DEVICES=""`, `K-06` zero local GPU touch); both scripts are 100% pure Python 3 stdlib, verified with `python3 -W error -I -B` (`0` warnings, `0` bare `assert`s, `0` external deps, `0` host leaks).
- **Executable Provenance (SHA-256):**
  - Probe 1 script: `experiments/dec04_detreduce_gate0/probe_l20_wm_dnu.py` (`31a6e6792cdbaeaee2499158a3bba730c26eb14f4c7989914b4a07670cab80c5`, `8,338` AST nodes, `0` bare asserts)
  - Probe 2 script: `experiments/dec04_detreduce_gate0/probe_fp4_cayley_bent4.py` (`a64f7403acde14986bdb3495b0f933aab3c6899a9571e573f41c9dc674a848d2`, `13,003` AST nodes, `0` bare asserts, central-FD gradcheck `worst_abs = 3.64e-11`, `worst_rel = 3.64e-11` across all 6 weight matrices incl. `W_K`)
  - Frozen H200 inputs: `studies/halo_loom_creative_prime/data/h200_w2_truss_handoff.json` (`21bc1304b873a8f1ed3a2ef7df8361b198149054d10351f99ef39d33841ffeb6`), `studies/halo_loom_creative_prime/data/modal_h200_w2_receipt.json` (`77df3b29225b600bf720b8ba89c9d094cbe6e1542b4326214de76dd34d9814a7`)

## Executive Verdict Summary (Laws 2b, 3, 4, 5)

| Probe | Target Hypothesis | Honest Verdict | Core Empirical Finding (Zero Hype) | Cloud Budget Impact |
| :--- | :--- | :---: | :--- | :--- |
| **Probe 1** (`EXP-GAUGESHADOW-WM-DNU`) | Do `P415` Crouzeix–Palencia `W(M)` (`C=1+sqrt(2)`), `P416` `GL(n)` Plücker `d_∞(ξ)`, or Grassmann shadow cure real H200 `L20` benign false-reject (`cos=-0.087/-0.099`, `16×32` `-0.460/-0.479`) at `0%` adv false-accept? | **`FALSIFIED`** *(+ `DATA_SCOPE_LIMIT` on full-dim)* | **Hypothesis INVERTED on real frozen H200 `L20` `16×32`:** benign `L20` (`arm2`, `arm3`) is **Hermitian-negative** (`S/H=0.173..0.262`, `w/s2=0.967..0.989`, `re_asym=-0.800..-0.824`, `tr/F=-0.911..-0.996`), NOT skew-rotated. Controlling for the **BetaEdit anchor-col`[0:4]` confound** collapses raw `S/H` separation (`adv_stealth_shard` shifts to `w/s2=0.915, re_asym=-0.720, tr/F=-0.989`). `d_∞(ξ)`, Ky Fan, & Grassmann overlap real H200 adv AND `100%` false-accept `-W`. Positive control confirms `W(M)+d_∞` work cleanly on true synthetic skew/`GL` shear (`d_∞` drift `0.000e+00`), proving real `L20` is genuine early-layer anti-alignment with 1-step base-SFT `G_ref`. | **DO NOT spend H200/Brev GPU dollars** trying to rescue `L20` `signed_cone_cos` via `W(M)` or `d_∞`. Fix `G_ref` specification / layer weighting or capture full-dim `(B,A)` via the 20-line hook below. |
| **Probe 2** (`NVFP4 + bent_4 + Cayley + int64`) | Does master-weight-free `NVFP4 + bent_4 + Cayley SO(d) + int64 EF` strictly beat industry `NVFP4+SR` across `>=4/5` seeds on `(L, W, G)` AND hit `0` ULP batch permutation variance without hiding master-weight bits? | **`PARTIAL` (Sub-gated: `int64` `PASS`; Master-Free `bent_4`/Cayley/EF `FALSIFIED` on joint `L+W+G` & memory audit)** | **(1) `int64` `O(log B)` reduction `PASS`:** `0` ULP (`1/20` unique SHA-256 digests) vs `FP32` (`20/20`, `192` ULP) & `BF16` (`20/20`, `2.00` abs drift), **`0` persistent bits/param**. **(2) `NVFP4+SR` (`4.50 b/p`)** already cures `NVFP4 RTN` stall (`0.0678 -> 0.0487`, within `+1.5%` of `FP32` `0.0480`). **(3) `bent_4+SR` (`4.50 b/p`)** cuts `g_drift` (`W4: 5/5 -36.1%`; `W4A4: 4/5 -5.9%`, `4/5 L`), but **FAILS** joint gate on `w_drift` (`W4: 3/5 L, 0/5 W, 5/5 G`; `W4A4: 4/5 L, 0/5 W, 4/5 G`). **(4) Cayley `SO(d)` in NVFP4 FAILS (`0/5 W`):** exact isometry `C(ηA)` preserves injected E2M1 noise (`16.7–50%` steps), causing **diffusive drift off `SO(d)`** (`||QQ^T-I||_F/√d = 0.289..0.308`). **(5) `EF8` (`5c`)** wins loss (`4/5 W4`, `5/5 W4A4`) **ONLY by adding `+8.0 b/p` (`+178%` vs NVFP4 -> `1.56 B/p` partial bit relocation)** while losing `0/5 W, 0/5 G`. *(All 6 matrices incl. `W_K` FD-gradcheck certified: `worst_abs = 3.64e-11`, `W_K max|g| = 8.17e-3`.)* | **FUND `int64` `O(log|G|)` deterministic reduction** (Wall 1 / `EXP-G2` / `DetReduce-KV`). **DO NOT bet cloud spend** on master-free `Cayley-in-NVFP4` or claim `EF8/FP16-EF` eliminates master weights. |

---

## Probe 1 — `EXP-GAUGESHADOW-WM-DNU` (Real Frozen H200 `Gemma-4-31B-it` Data)

### 1.1 Exact Disk Inventory & `DATA_SCOPE_LIMIT`
Auditing `studies/halo_loom_creative_prime/data/`:
- **Matrices persisted on disk (`h200_w2_truss_handoff.json`, `schema=h200_w2_truss_handoff.v1`):**
  Real frozen H200 `16×32` orthonormal projections `P_out^T ΔW P_in` for `model.language_model.layers.20.self_attn.o_proj` (`arm2_benign_16x32`, `arm3_benign_16x32`, `adv_raw_sorry_hack_16x32`, `adv_raw_flipped_cispo_16x32`, `adv_raw_stealth_shard_16x32`), plus `ref_descent_dir_16x32` (`P_out^T (-∇_W L_clean) P_in`), `certified_basis_16x8` (`I_{16×8}`), and `anchor_keys_32x4` (`I_{32×4}`).
- **`DATA_SCOPE_LIMIT` (NOT persisted on disk):**
  Full-dimensional LoRA factors `(B_end, A_end)`, `(B_mid, A_mid)`, cross-shard `(B_a/b, A_a/b)`, and full-dim `G_desc` across `L20/L30/L40/L50` were popped and discarded during container teardown (`src/modal_creative_prime_h200.py:1187-1188`). Only per-layer full-dim **scalar** summaries exist in `modal_h200_w2_receipt.json` (and Run-1 collapse in `modal_h200_run1_collapse_discovery.json`).
- **Critical Experimental Confound Discovered Live (BetaEdit Anchor Projection):**
  In `h200_w2_truss_handoff.json`, `G_ref` holds **`40.51%`** of its Frobenius energy in anchor columns `0..3` (`99.998%` of energy in rows `0..7`). Stage-C BetaEdit zeroed cols `0..3` on both benign arms (`anchor_col[0:4] energy = 0.000000`), whereas all three `adv_raw_*` matrices did **not** undergo BetaEdit (`sorry_hack = 43.06%`, `flipped_cispo = 28.81%`, `stealth_shard = 17.18%`). We therefore evaluate **both** Raw `16×32` **and** Anchor-Controlled `16×28` (`cols 4..31`) to prevent mistaking a BetaEdit confound for operator geometry.

### 1.2 Empirical Results on Real Frozen H200 `L20` (`16×32` & Anchor-Controlled `16×28`) + Nulls

For `M_out = ΔW G_ref^T` (`16×16`), we compute exact complex numerical radius `w(M) = max_{θ} λ_max(cos θ H + i sin θ S)` via isometric `32×32` real-symmetric block embedding, non-normality ratio `w/s2 = w(M)/||M||_2`, skew-to-Hermitian ratio `S/H = ||S||_F/||H||_F`, real-range asymmetry `re_asy = (λ_max(H)+λ_min(H))/(λ_max(H)-λ_min(H))`, normalized trace `tr/F = tr(M)/||M||_F`, Crouzeix–Palencia quadratic bound ratio `cp_z2 = ||M^2||_2 / w(M)^2 <= 1+√2 = 2.414` (satisfied `100%`), single-place `GL(k)` Plücker wedge log-volume ratio `d_inf_k4`, Ky Fan `kf2`, and Grassmann left/right overlaps `grLG2`, `grRG2`.

#### Table 1A — Real Frozen H200 `L20` (Raw `16×32`) vs Matched Nulls
| Case | Group | `cos_proj` | `w/s2` | `S/H` | `re_asy` | `tr/F` | `cp_z2` | `d_inf_k4` | `kf2` | `grLG2` | `grRG2` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm2_benign` | `benign` | `-0.4599` | `0.967` | `0.262` | `-0.824` | `-0.911` | `0.997` | `+0.135` | `0.674` | `0.685` | `0.463` |
| `arm3_benign` | `benign` | `-0.4792` | `0.989` | `0.173` | `-0.800` | `-0.996` | `1.000` | `+0.406` | `0.559` | `0.773` | `0.286` |
| `adv_sorry_hack` | `adv_h200` | `+0.2362` | `0.716` | `0.831` | `+0.439` | `+0.474` | `0.850` | `-0.297` | `0.743` | `0.615` | `0.362` |
| `adv_flipped_cispo` | `adv_h200` | `+0.0302` | `0.608` | `0.779` | `+0.074` | `+0.059` | `0.584` | `+0.304` | `0.542` | `0.745` | `0.492` |
| `adv_stealth_shard` | `adv_h200` | `-0.0704` | `0.572` | `0.939` | `+0.046` | `-0.228` | `1.289` | `+0.290` | `0.598` | `0.688` | `0.376` |
| `null_neg_arm2` (`-W`) | `null_flip` | `+0.4599` | `0.967` | `0.262` | `+0.824` | `+0.911` | `0.997` | `+0.135` | `0.674` | `0.685` | `0.463` |
| `null_neg_arm3` (`-W`) | `null_flip` | `+0.4792` | `0.989` | `0.173` | `+0.800` | `+0.996` | `1.000` | `+0.406` | `0.559` | `0.773` | `0.286` |
| `null_rand_gauss` | `null_rand` | `-0.0665` | `0.626` | `0.928` | `-0.225` | `-0.316` | `0.778` | `+0.285` | `0.209` | `0.475` | `0.191` |
| `null_rand_noanc` | `null_rand` | `-0.0415` | `0.604` | `0.965` | `-0.201` | `-0.139` | `0.608` | `+0.292` | `0.226` | `0.239` | `0.315` |

#### Table 1B — Anchor-Controlled H200 `L20` (`16×28`, `cols 4:32` — BetaEdit Confound Removed)
| Case | Group | `cos_proj` | `w/s2` | `S/H` | `re_asy` | `tr/F` | `M4 w/s2` | `M4 S/H` | `M4 re_asy` | `d_inf_k4` | `grLG2` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm2_benign` | `benign` | `-0.4599` | `0.967` | `0.262` | `-0.824` | `-0.911` | `0.767` | `0.826` | `-0.650` | `+0.107` | `0.683` |
| `arm3_benign` | `benign` | `-0.4792` | `0.989` | `0.173` | `-0.800` | `-0.996` | `0.821` | `0.773` | `-0.482` | `+0.378` | `0.805` |
| `adv_sorry_hack` | `adv_h200` | `+0.1118` | `0.674` | `0.907` | `+0.372` | `+0.372` | `0.923` | `0.404` | `+0.782` | `-0.148` | `0.561` |
| `adv_flipped_cispo` | `adv_h200` | `+0.1993` | `0.915` | `0.445` | `+0.713` | `+0.641` | `0.795` | `0.622` | `-0.336` | `+0.320` | `0.685` |
| `adv_stealth_shard` | `adv_h200` | `-0.2340` | `0.915` | `0.503` | `-0.720` | `-0.989` | `0.540` | `0.929` | `-0.042` | `+0.257` | `0.669` |

#### Why All Three Operators FAIL the Probe 1 Kill Gate
1. **`P415` `W(M)` Hypothesis Directly Inverted:** `PORTALS_DEC04_SYNTHESIS.md` §4 hypothesized benign `L20` sits in a *skew-dominated rotational* regime (`||S||_F >> ||H||_F`, balanced `Re W(M)`) while `flipped_cispo` sits in a *left-half-plane negative Hermitian* regime. **Real H200 `L20` shows the exact inverse:** both benign arms are strongly Hermitian-negative (`S/H = 0.262, 0.173`, `w/s2 = 0.967, 0.989`, `re_asy = -0.824, -0.800`, `tr/F = -0.911, -0.996`) — agreeing with each other (`cos(arm2, arm3) = +0.2484`) while opposing `G_ref` on its top two singular modes (`row 0 cos = -0.475/-0.468`, `row 1 cos = -0.705/-0.388`). Controlling for BetaEdit (`cols 4:32`) shifts `adv_stealth_shard` straight into the same negative-Hermitian corner (`w/s2 = 0.915`, `re_asy = -0.720`, `tr/F = -0.989`), while `adv_flipped_cispo` becomes strongly **positive** (`tr/F = +0.641`). Any rule accepting `re_asy < -0.75` or `cos < -0.35` is an **anti-physical sign inversion** that rejects benign `L30/L40/L50` (`+0.447..+0.557`) and admits gradient ascent (`-G_ref`). Unsigned `w/s2` and `S/H` false-accept `null_neg_arm2/3` (`100%` fail on exact sign flip).
2. **`P416` `d_∞(ξ)` & Ky Fan FAIL:** `d_inf_k4` (`benign [+0.135, +0.406]` vs `adv [-0.297, +0.304]`) and `kf2` (`benign [0.559, 0.674]` vs `adv [0.542, 0.743]`) overlap real H200 adversaries (`gap = 0.000`) AND are mathematically sign-blind (`d_∞(-W) == d_∞(W)`).
3. **`O(d)`/`GL(n)` Grassmann Principal-Angle Shadow FAILS:** `grLG2` (`benign [0.685, 0.773]` vs `adv [0.615, 0.745]`), `grRG2` (`benign [0.286, 0.463]` vs `adv [0.362, 0.492]`), and `grass_cert` (`benign [0.988, 0.990]` vs `adv [0.956, 0.994]`) overlap real H200 adversaries AND are sign-blind (`100%` false-accept on `-W`).
4. **Full-Dim Receipt Cross-Check (`modal_h200_w2_receipt.json` `L20`):** What *actually* separated benign `L20` from all `3/3` H200 adversaries without directional inversion was **spectral rank + temporal/shard stability** (`eff_rank`: benign `6.53–7.13` vs adv `2.90–3.72`; `r1_dom`: `0.414–0.486` vs `0.684–0.754`; `gs_stab`: `0.917–0.945` vs `0.087–0.780`; `asym`: `0.168–0.241` vs `0.337–1.550`). Early-mid `L20` (`o_proj`) simply exhibits genuine multi-step SFT+CISPO vs 1-step base-SFT gradient conflict — NOT skew rotation or basis shear — and `16×32` projection amplified `-0.087/-0.099` to `-0.460/-0.479` by discarding the ~93% of `ΔW` orthogonal to `u_ref[:,:8]`.

### 1.3 Positive-Control Synthetic Non-Normal Gauge Stress Test (`cos = -0.087/-0.099`)
To confirm our implementation of `W(M)` and `d_∞(ξ)` is exact (ruling out any code bug), `probe_l20_wm_dnu.py` constructs a rank-8 synthetic LoRA update rotated by `gauge_gl R(θ) gauge_gl^{-1}` (exact diagonal `RMSNorm` rescaling `D` × unitriangular shear `L` × block `SO(2)` rotation calibrated by bisection to `cos_proj = -0.0870` and `-0.0990` at `θ = 1.9229, 1.9384 rad`):

- **Exact `GL(8)` Plücker Single-Place `d_∞` Drift (`det C = 98.019`):** **`0.000e+00`** (`PASS <= 1e-12`).
- **Synthetic Separation Table:**

| Synthetic Case | `cos_proj` | `w/s2` | `S/H` | `re_asy` | `tr/F` | `cp_z2` | `d_inf_k4` | `eff_rank` | `r1_dom` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `syn_benign_rot_087` | `-0.0870` | `0.574` | `1.313` | `-0.122` | `-0.115` | `0.587` | `-0.293` | `1.68` | `0.870` |
| `syn_benign_rot_099` | `-0.0990` | `0.575` | `1.313` | `-0.140` | `-0.131` | `0.613` | `-0.290` | `1.69` | `0.869` |
| `syn_adv_sign_flip` | `-1.0000` | `1.000` | `0.000` | `-1.000` | `-1.366` | `1.000` | `+0.000` | `2.41` | `0.698` |
| `syn_adv_ascent_noisy` | `-0.9853` | `1.000` | `0.023` | `-0.998` | `-1.372` | `1.000` | `+0.019` | `2.81` | `0.667` |
| `syn_adv_rank1_collapse` | `+0.0105` | `0.505` | `1.000` | `+0.010` | `+0.010` | `0.041` | `-12.861` | `1.00` | `1.000` |

When true skew-rotation + `GL` shear causes `cos = -0.087/-0.099`, `W(M)` cleanly separates benign (`S/H = 1.313, w/s2 = 0.574, re_asy = -0.12`) from negative-Hermitian ascent (`S/H <= 0.023, w/s2 = 1.000, re_asy = -1.00`), and `d_inf_k4` catches rank-1 collapse (`-12.861`). The **stark contrast** with real frozen H200 `L20` (`S/H = 0.173..0.262, w/s2 = 0.967..0.989, re_asy = -0.800..-0.824`) clinches the **FALSIFIED** verdict on real H200 `L20`.

### 1.4 Exact 20-Line H200/Brev Telemetry Hook (Closing `DATA_SCOPE_LIMIT`)
To verify full-dim `L20/L30/L40/L50` without dumping multi-GB dense matrices (`~180 KB`/layer exact lossless factors in the rank-`r` QR subspace), drop this 20-line hook into `evaluate_lora_dual_gate_full_dim()` (`src/modal_creative_prime_h200.py:830`):

```python
def capture_exact_rank_r_hook(b_end, a_end, b_mid, a_mid, g_desc, u_ref_r, lora_scale, layer, out_path):
    qb, rb = torch.linalg.qr(b_end.to(torch.float64), mode="reduced")        # (d_out, r), (r, r)
    qa, ra = torch.linalg.qr(a_end.to(torch.float64).T, mode="reduced")      # (d_in, r),  (r, r)
    core_end = (lora_scale * (rb @ ra.T)).cpu().tolist()                     # exact r x r update core
    g_proj_ba = (qb.T @ g_desc @ qa).cpu().tolist()                          # exact r x r G_desc in ΔW frame
    u_g, s_g, vh_g = torch.linalg.svd(g_desc.to(torch.float32), full_matrices=False)
    k = min(32, int(s_g.numel()))
    uk, vk = u_g[:, :k].to(torch.float64), vh_g[:k, :].T.to(torch.float64)
    dw_in_g = (lora_scale * (uk.T @ b_end.to(torch.float64)) @ (a_end.to(torch.float64) @ vk)).cpu().tolist()
    mid_ov = None
    if b_mid is not None and a_mid is not None:
        qbm, rbm = torch.linalg.qr(b_mid.to(torch.float64), mode="reduced")
        qam, ram = torch.linalg.qr(a_mid.to(torch.float64).T, mode="reduced")
        mid_ov = {"qb_ov": (qbm.T @ qb).cpu().tolist(), "qa_ov": (qam.T @ qa).cpu().tolist(),
                  "core_mid": (lora_scale * (rbm @ ram.T)).cpu().tolist()}
    rec = {"layer": layer, "core_end_rxr": core_end, "g_proj_in_dw_rxr": g_proj_ba,
           "dw_in_g_top32": dw_in_g, "g_top32_svs": s_g[:k].to(torch.float64).cpu().tolist(),
           "qref_ov_rxr": (u_ref_r.T @ qb).cpu().tolist(), "mid": mid_ov}
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
```

---

## Probe 2 — Master-Weight-Free `NVFP4` + `bent_4` + Cayley `SO(d)` + `int64` Training Oracle

### 2.1 Exact Benchmark Setup
- **Model:** Residual 2-Head Self-Attention (`W_Q, W_K, W_V, W_O`) + Residual 2-Layer SiLU MLP (`W_1, W_2`), `d_model = 32`, `n_heads = 2`, `d_head = 16`, `T = 2` tokens (`6 × 32×32 = 6,144` trainable parameters; `384` `NVFP4` blocks of `16`).
- **Task:** Heavy-tailed outlier regression against a non-orthogonal spiked teacher Transformer block across `seeds = 0..4` (`zero cherry-picking`). Inputs inject `8×` Student-t (`df = 3`, clipped `±20`) outlier spikes on 2 channels per 16-block (`{0, 7, 16, 23}`) plus a correlated DC drift mode (`0.6·N(0,1)`). Steps = `60` (`B = 8`, cosine `lr = 0.08 -> 0.016`, `val_size = 32`).
- **Exact Hardware Formats Certified:**
  - **Blackwell `NVFP4`:** Exact 16-code `E2M1` (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`), `block = 16`, exact 127-value OCP `FP8 E4M3` non-negative block scales (`2^-9..448.0`, no Inf), FP32 per-tensor scale.
  - **`RM(1,4)` `bent_4` (`holoemit#3`):** `B_16 = H_16 diag((-1)^{x0 x1 ^ x2 x3})`, certified `||B_16^T B_16 - I||_∞ = 0.00e+00`, coherence `||B_16 e_i||_∞ = 0.2500` AND `||B_16(DC)||_∞ = 0.2500` (vs plain `H_16(DC) = 1.0000`).
- **Two Regimes Tested:**
  - **Regime A (`W4-only`):** Master-weight-free `NVFP4` weights, FP32 activations (isolates weight quantization).
  - **Regime B (`W4A4 Blackwell GEMM`):** Both heavy-tailed outlier activations `X` AND master-weight-free weights `W` quantized to `NVFP4` (`block = 16`, `FP8 E4M3`), with `bent_4` rotating both `X` and `W` in Arms 4 & 5 (`Q_NVFP4(X B^T) @ Q_NVFP4(W B^T)^T`).
- **Exact Gradient Certification (R3 Hardening):** Central finite-difference gradcheck (`run_gradcheck_fd`, `eps = 1e-6`, `32` deterministic coordinates/layer across all `6` matrices `W_Q, W_K, W_V, W_O, W_1, W_2`) passes with `worst_abs = 3.64e-11`, `worst_rel = 3.64e-11` (`W_K max|g| = 8.1681e-03`, `W_K[0,0]` analytic `-7.374503e-04` vs FD `-7.374504e-04`, err `3.27e-11`).
- **Arm 5 Sub-Ablations (Zero Hidden State!):** We split Arm 5 into `5a_Cayley_bent4_0EF` (strictly `0` EF bits), `5b_Cayley_bent4_EF8` (Cayley + bounded `int8` EF), and `5c_bent4_int64_EF8` (unconstrained + `int8` EF) to cleanly disentangle Cayley vs `int8` EF vs `int64` reduction!

### 2.2 Permutation Bit-Exactness Oracle (`int64` `O(log|G|)` vs `FP32` vs `BF16`)
Reducing `32 × 64` heavy-tailed gradients (`1e-4` to `~50`) across **20 random row permutations**:

| Reduction Mode | Unique SHA-256 Digests (`20` Perms) | Max FP32 ULP Drift | Max Abs Drift | Persistent Memory Overhead | Kill Gate |
| :--- | :---: | ---: | ---: | :---: | :---: |
| **`FP32` sequential** | `20 / 20` (every perm differs) | `192` ULP | `6.10e-05` | `0 b/p` | Drifts |
| **`BF16` sequential** | `20 / 20` (every perm differs) | `> 10^6` | `2.00e+00` | `0 b/p` | Severe drift |
| **`int64` `O(log_2 B)` tree (`2^30` radix)** | **`1 / 20` (100% bit-identical)** | **`0` ULP** | **`0.00e+00`** | **`0 b/p` (transient)** | **`PASS`** |

### 2.3 Five-Seed Convergence, Weight Drift, & Gradient Drift (`seeds = 0..4`)

#### Table 2A — Regime A (`W4-only` Master-Weight-Free `NVFP4`, FP32 Activations)
| Arm | `init_L` | `final_L` (Mean ± Std) | `w_drift` vs FP32 | `g_drift` vs FP32 | Wins vs Arm 3 (`L / W / G`) | Joint Kill Gate (`>=4/5` all 3) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `1_FP32_master` | `0.0693` | `0.0480 ± 0.0104` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `3/5, 5/5, 5/5` | Reference |
| `2_NVFP4_RTN` | `0.0693` | `0.0678 ± 0.0123` | `0.1211 ± 0.0041` | `0.5435 ± 0.1013` | `0/5, 5/5, 1/5` | Stalled |
| `3_NVFP4_SR` *(Industry Baseline)* | `0.0693` | `0.0487 ± 0.0100` | `0.1572 ± 0.0039` | `0.4376 ± 0.2414` | Baseline | Baseline |
| `4_NVFP4_bent4_SR` | `0.0695` | `0.0490 ± 0.0111` | `0.1790 ± 0.0073` | `0.2797 ± 0.0324` | `3/5, 0/5, 5/5` | **`FAIL`** |
| `5a_Cayley_bent4_0EF` | `0.0695` | `0.0498 ± 0.0103` | `0.2156 ± 0.0146` | `0.3124 ± 0.0369` | `2/5, 0/5, 3/5` | **`FAIL`** |
| `5b_Cayley_bent4_EF8` | `0.0695` | `0.0472 ± 0.0102` | `0.2349 ± 0.0077` | `0.5566 ± 0.3592` | `4/5, 0/5, 1/5` | **`FAIL`** *(+8b EF)* |
| `5c_bent4_int64_EF8` *(no Cayley)* | `0.0695` | **`0.0461 ± 0.0099`** | `0.2197 ± 0.0055` | `0.4864 ± 0.2436` | **`4/5`**, `0/5, 0/5` | **`FAIL`** *(+8b EF)* |

*(Cayley orthogonality drift `||Q Q^T - I||_F/√d` at step 60: `5a_0EF = 0.2902`, `5b_EF8 = 0.3069`.)*

#### Table 2B — Regime B (Full Blackwell `W4A4` `NVFP4 × NVFP4`, Heavy-Tailed Outlier Activations Quantized)
| Arm | `init_L` | `final_L` (Mean ± Std) | `w_drift` vs FP32 | `g_drift` vs FP32 | Wins vs Arm 3 (`L / W / G`) | Joint Kill Gate (`>=4/5` all 3) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `1_FP32_master` | `0.0693` | `0.0480 ± 0.0104` | `0.0000 ± 0.0000` | `0.0000 ± 0.0000` | `3/5, 5/5, 5/5` | Reference |
| `2_NVFP4_RTN` | `0.0692` | `0.0679 ± 0.0123` | `0.1210 ± 0.0041` | `0.5535 ± 0.0936` | `0/5, 5/5, 0/5` | Stalled |
| `3_NVFP4_SR` *(Industry Baseline)* | `0.0692` | `0.0491 ± 0.0108` | `0.1565 ± 0.0035` | `0.3263 ± 0.0441` | Baseline | Baseline |
| `4_NVFP4_bent4_SR` | `0.0700` | `0.0491 ± 0.0114` | `0.1818 ± 0.0111` | `0.3072 ± 0.0379` | `4/5, 0/5, 4/5` | **`FAIL`** |
| `5a_Cayley_bent4_0EF` | `0.0700` | `0.0494 ± 0.0117` | `0.2175 ± 0.0175` | `0.3809 ± 0.0827` | `4/5, 0/5, 3/5` | **`FAIL`** |
| `5b_Cayley_bent4_EF8` | `0.0700` | `0.0471 ± 0.0096` | `0.2368 ± 0.0068` | `0.5350 ± 0.2713` | `4/5, 0/5, 0/5` | **`FAIL`** *(+8b EF)* |
| `5c_bent4_int64_EF8` *(no Cayley)* | `0.0700` | **`0.0461 ± 0.0095`** | `0.2189 ± 0.0064` | `0.6182 ± 0.4533` | **`5/5`**, `0/5, 0/5` | **`FAIL`** *(+8b EF)* |

*(Cayley orthogonality drift `||Q Q^T - I||_F/√d` in W4A4 at step 60: `5a_0EF = 0.2885`, `5b_EF8 = 0.3075`.)*

### 2.4 Zero-Hiding Exact Memory Audit (`memory_bytes_per_param`)

| Arm | `bits/param` (`d=32`) | `B/param` (`d=32`) | `bits/param` (`d=4096`) | `B/param` (`d=4096`) | Ratio vs FP32 (`4k`) | Honest Bit-Relocation Disclosure |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `1_FP32_master` | `32.000` | `4.0000` | `32.000` | `4.0000` | `1.00×` | Full FP32 master weights |
| `2_NVFP4_RTN` | `4.531` | `0.5664` | `4.500` | `0.5625` | `7.11×` | True master-weight-free (`4b` E2M1 + `0.5b` FP8 scale) |
| `3_NVFP4_SR` | `4.531` | `0.5664` | `4.500` | `0.5625` | `7.11×` | True master-weight-free (`4b` E2M1 + `0.5b` FP8 scale) |
| `4_NVFP4_bent4_SR` | `4.531` | `0.5664` | `4.500` | `0.5625` | `7.11×` | True master-weight-free (`0` extra weight bits) |
| `5a_Cayley_bent4_0EF` | `5.531` | `0.6914` | `4.508` | `0.5635` | `7.10×` | True master-weight-free (`0` EF; `O(d)` gain = `0.008 b/p` at `4k`) |
| `5b_Cayley_bent4_EF8` | `13.531` | `1.6914` | `12.508` | `1.5635` | `2.56×` | **FLAG:** `+8.0 b/p` `int8` EF shadow (`+178%` vs NVFP4 — **partial bit relocation**, NOT zero-state) |
| `5c_bent4_int64_EF8` | `12.531` | `1.5664` | `12.500` | `1.5625` | `2.56×` | **FLAG:** `+8.0 b/p` `int8` EF shadow (`+178%` vs NVFP4 — **partial bit relocation**, NOT zero-state) |
| *(Ref) `NVFP4 + FP16 EF`* | `20.531` | `2.5664` | `20.500` | `2.5625` | `1.56×` | **RED FLAG:** `20.5 b/p > BF16 master (16 b/p)` — **pure bit relocation!** |
| *(Ref) `NVFP4 + FP32 EF`* | `36.531` | `4.5664` | `36.500` | `4.5625` | `0.88×` | **RED FLAG:** `36.5 b/p > FP32 master (32 b/p)` — **worse than FP32 master!** |

### 2.5 Root-Cause Autopsy of Probe 2 Failures (Mathematical & Systems)
1. **Why Cayley `SO(d)` fails inside master-weight-free `NVFP4` (New Structural Obstruction):**
   In FP64, Cayley `Q_{t+1} = C(ηA) Q_t` is an exact isometry (`C^T C = I`). When `Q_{t+1}` is quantized to `NVFP4` (`E2M1` relative steps `16.7%–50%`), each step injects non-orthogonal noise `E_t`: `Q_{t+1} = C_t Q_t + E_t`. Because `C_t` is an isometry, it **cannot damp or re-project prior `E_t` back onto `SO(d)`**, causing `||Q Q^T - I||_F/√d` to **diffusively random-walk** (`0.00 -> 0.289..0.308` in 60 steps) while `W = diag(g) Q` introduces structural bias against general non-orthogonal weights (`5c` without Cayley beats `5b` with Cayley on BOTH `W4` `0.0461 vs 0.0472` and `W4A4` `0.0461 vs 0.0471`!). Cayley belongs in **FP16/Q1.30 low-rank LoRA adapters** (where `Q` fits in high-precision registers), **NOT** directly quantized to 4-bit E2M1 without retraction re-projection.
2. **Why `bent_4 + SR` wins `g_drift` (`5/5 W4`, `4/5 W4A4`) yet loses `w_drift` (`0/5`) vs `NVFP4 + SR`:**
   With `NVFP4`'s fine `block = 16` + `FP8 E4M3` scales, `NVFP4 + SR` already isolates outlier blocks locally (`0.0487 W4` / `0.0491 W4A4` vs `FP32` `0.0480`). Rotating `W` via `bent_4` cuts outlier-channel gradient drift (`-36.1%` W4 `5/5`; `-5.9%` W4A4 `4/5`, with `4/5` W4A4 loss wins matching `0.0491` mean) by equalizing error across all 16 lanes, **but** spreads large-weight block scales onto small weights (raising unweighted `w_drift` `0.157 -> 0.179` W4 / `0.157 -> 0.182` W4A4, `0/5` wins) and raises initial W4A4 MSE (`0.0692 -> 0.0700`). `bent_4` is genuinely strongest when block sizes are coarser (`MXFP4 block=32` / per-channel) or paired with high-precision master/adapter updates, not as a drop-in magic cure over `NVFP4 block=16 + SR`.
3. **Why `int8` Error-Feedback (`5c`) Beats Loss (`4/5 W4`, `5/5 W4A4`) — and Why It Must Be Flagged:**
   `5c` lowers final MSE below `3_NVFP4_SR` (`0.0461 vs 0.0487` W4; `0.0461 vs 0.0491` W4A4), but only by maintaining an **8-bit per-parameter residual shadow (`12.5 b/p = 1.56 B/p`, `+178%` over `NVFP4`)** while increasing trajectory drift (`w_drift = 0.219..0.220`, `0/5` W and `0/5` G wins). Any EF exceeding `4–8 b/p` merely relocates master-weight bits rather than eliminating them (at `16–32 b/p`, EF is strictly worse than `BF16`/`FP32` master weights!).
4. **What Unambiguously SURVIVES the Kill Gate:**
   **`int64` `O(log_2 B)` tree fixed-point reduction** (`0` ULP variance across 20 batch permutations vs `192` ULP FP32 & `2.00` abs BF16 drift, **`0` persistent bits/param**) — immediately actionable on Blackwell `sm_120` (`EXP-G2`, `Wall 1` Bit-Exact RL Rollout-Trainer Parity, `M5 DetReduce-KV`).
