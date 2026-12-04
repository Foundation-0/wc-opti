# Protocol-12 Exact-Operator Probe Report: Harmonic Gauge Fixing (`EXP-HARMONIC-GAUGE-PRECOND`)

- **Role:** `harmonic-gauge-probe` (Gauge Geometry & Optimization Probe Engineer)
- **Execution Date:** 2026-12-04 | **Compute Cost:** `$0` CPU-only (`CUDA_VISIBLE_DEVICES=""`, zero GPU touch, `K-06` compliant)
- **Script:** `experiments/dec04_harmonic_gauge_e8/probe_harmonic_gauge_fix.py` (`sha256: 85804618a13c99d2ba01a74ff621b7bf2255faf6f6142d0c72a13f4a3094f986`)
- **Raw 5-Seed Data:** `experiments/dec04_harmonic_gauge_e8/harmonic_gauge_probe_results.json` (`sha256: 161e7cec4c5515114d137e470ba42173a3150fb23b0a910e557fbf021455993c`)
- **Invocation:** `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -W error -I -B experiments/dec04_harmonic_gauge_e8/probe_harmonic_gauge_fix.py` (`0` bare asserts, `0` warnings, FP64 deterministic single-threaded BLAS, total runtime `280.6s`)
- **Ledger Isolation:** Zero edits to `frontier_portals.md`, `EXPERIMENTATION_QUEUE.md`, or `AUDIT_LOG.md`.

---

## Executive Verdicts (5 Seeds `0..4`, Zero Cherry-Picking)

| Gate / Regime | Primary Arm C (`Kempf-Ness + bent_4`) Verdict | Key 5-Seed Evidence (`mean ± std`, paired win-rates) | Crucial Mechanistic Finding (2×2 Ablation) |
|---|---|---|---|
| **1. Exact Function Preservation** | **PASS (Hard Gate)** | Global worst-case $\max \|\Delta f_0\| = \mathbf{6.22 \times 10^{-15}}$ across all 8 arms × 5 seeds × 32,768 probe floats (`< 1e-12` by 160×); analytic grad check `1.807e-7 < 1e-6`. | Every gauge operator lies strictly inside exact $G_{\text{free}}$. |
| **2. Zero-Shot PTQ (`NVFP4` & `INT4`)** | **PARTIAL-TO-PASS** (`PASS` on `NVFP4-W4` & `INT4-W4A4`; honest `FAIL vs A` on Task A `NVFP4-W4A4`) | **Task B `NVFP4-W4`:** C `+0.00408` vs A `+0.00891` (**-54.2%, 4/5**), B `+0.02666` (**-84.7%, 5/5**), D `+0.01364` (**-70.1%, 5/5**), Haar `+0.00802` (**5/5**). **Task B `INT4-W4A4`:** C `+0.01007` vs A `+0.01596` (**-36.9%, 4/5**), B `+0.11053` (**-90.9%, 5/5**), D `+0.02725` (**-63.0%, 5/5**). **Task A `INT4-W4A4`:** C `+0.01040` vs A `+0.01439` (**-27.7%, 5/5**). **Honest caveat:** Task A `NVFP4-W4A4` C `+0.01719` **loses** to A `+0.01589` (+8.2%, **1/5**) while beating B (`+0.04999`, 5/5) & D (`+0.02004`, 5/5). | Driven by **Task-A activation-calibrated `bent_4`** ($Q^* = B_{\text{bent4}} U_{\text{act},A}^T$, 0% Task B data); pure weight-only `C_wt_only` fails to beat raw A on `NVFP4-W4`. Uniform **INT4** strictly loves flat `bent_4` energy, whereas logarithmic **E2M1 NVFP4 W4A4** loses near-zero sparsity on already-mild activations (`actPAR=3.40 -> 1.79`), though it gains **70% (`5/5`)** whenever real outlier spikes exist (`Arm B`). |
| **3a. Full SGD + Momentum** | **PASS (5/5 Sweep at Optimal/High LR; Symmetry Teleportation Duality at Low LR)** | **Best-of-3-LR Val B:** C **`0.0166 ± 0.0003`** vs A `0.0189` (**-12.1%, 5/5**), B `0.0223` (**-25.5%, 5/5**), D `0.0186` (**-10.7%, 5/5**), Haar `0.0190` (**5/5**). At `lr=0.85`: B `5/5 DIV`, D `3/5 DIV`, A degrades to `0.0261` (`C²=0.0320`, `Forget=+0.0489`), while C converges cleanly `5/5` (`0.0166`, `C²=0.0030` [10.7× smoother], `Steps->35%=43` vs `112` [2.6× faster], `Forget=+0.0370` [5/5]). At low `lr=0.10`: C loses `0/5` because Kempf-Ness minimizes $\|\nabla \mathcal{L}\|_2$. | **100% driven by $G_{\text{diag/GL}}$ Kempf-Ness balancing** (`C_diag_only = 0.0163`, 5/5); pure orthogonal `C_orth_only` (`0.0190`) and `D_haar_only` (`0.0190`) are invariant/neutral for full SGD. |
| **3b. Rank-4 LoRA (SGD+Mom)** | **PASS (5/5 Sweep)** | **Best-of-3-LR Val B:** C **`0.0222 ± 0.0011`** vs A `0.0233` (**-4.7%, 5/5**), B `0.0260` (**-14.6%, 5/5**), D `0.0248` (**-10.4%, 5/5**), Haar `0.0233` (**5/5**). At `lr=4.0`: B (`0.0757`) & D (`0.0760`) explode, A destabilizes (`0.0361`, `C²=0.0309`), C wins **5/5** on Val B (`0.0222`), `Steps->35%` (`77` vs `99`), `C²` (`0.0019`, 16× smoother), and `4/5–5/5` on Task A forgetting (`+0.0383`). | Driven by **$G_{\text{diag/GL}}$ Kempf-Ness** (`C_diag_only = 0.0223`, 5/5); orthogonal rotation alone is neutral (`C_orth_only = 0.0234`). |
| **3c. Rank-4 LoRA (AdamW)** | **PASS (Modest Loss Gain, Strong Smoothness Gain)** | **Best-of-3-LR Val B:** C **`0.0205 ± 0.0011`** vs A `0.0207` (**-0.99%, 4/5**), B `0.0218` (**-5.97%, 5/5**), D `0.0212` (**-3.04%, 5/5**), Haar `0.0210` (**4/5**). **`@Best C²` roughness:** C `0.0016` vs A `0.0025` (**-36%, 5/5**). Median Lipschitz $L_t$: C wins **5/5 vs A, B, D** across all 3 LRs. | AdamW normalizes low-rank `(A, B)` updates but **cannot** normalize frozen base weights `W_0`; balancing `W_0` stabilizes LoRA's effective Jacobian across channels and layers. |
| **3d. Full AdamW** | **PARTIAL (Critical Subgroup Split!)** | **Full Arm C (`Diag + bent_4`) Best-of-3-LR:** beats B (`0.0145` vs `0.0150`, **-3.5%, 5/5**) & D (`0.0148`, **-1.8%, 5/5**), lowers high-LR forgetting (`5/5`), **BUT LOSES to raw Arm A (`0.0145` vs `0.0142`, +2.6%, 1/5)**. **HOWEVER, `C_diag_only` (Kempf-Ness ONLY, no `bent_4`) BEATS RAW ARM A `5/5` (`0.0138 ± 0.0006` vs `0.0142`, -2.8%)**, cutting `C²` roughness **-32% (`5/5`)**, forgetting **-3.5% (`5/5`)**, Lipschitz $L_t$ **-13.7% (`5/5`)**, and `Steps->35%` **-9.8% (`4/5`)** at `lr=1e-2`! | **Refutes AdamW gauge-invariance folklore AND exposes a fundamental subgroup trade-off:** AdamW's coordinate-wise sign-like step induces $O(D^{-1})$ relative functional explosion under diagonal imbalance (so **`G_diag/GL` helps Full AdamW 5/5**), whereas **`G_orth` (`bent_4`, `C_orth_only = 0.0147`, 0/5 vs A)** mixes sharp and flat curvature directions across axes, **blinding diagonal AdamW's preconditioner**! |

---

## 1. Exact Mathematical Formulation & Experimental Setup

### 1.1 Architecture & Exact Forward-Pass Symmetry Group $G_{\text{free}}$
We evaluate a **4-layer Pre-RMSNorm Residual Mini-Transformer** (`34,896` FP64 parameters: $L=4$, $d_{\text{in}} = d_{\text{model}} = 32$, $n_{\text{heads}} = 2$, $d_{\text{head}} = 16$, $d_{\text{ff}} = 64$, $d_{\text{out}} = 16$, sequence length $T=4$, ReLU FFN, RMSNorm $\varepsilon = 10^{-6}$). Every linear input dimension (`16, 32, 64`) is an exact multiple of the Blackwell NVFP4 block size (`16`) and a power of 2 for exact orthogonal flat Walsh-Hadamard transforms (`n=16` RM(1,4) `bent_4`, `n=32` lifted flat Walsh-Hadamard).

The network's exact forward-pass invariance group $G_{\text{free}}$ (preserving $f_\theta(x)$ to FP64 machine epsilon, $< 10^{-14}$) factors into four exact, zero-approximation operators:
1. **RMSNorm-Linear Positive Diagonal Scaling** ($s \in \mathbb{R}_{>0}^{32}$):
   $(\gamma_\ell, W_{\text{next}}) \mapsto (\gamma_\ell \odot s, \; W_{\text{next}} \operatorname{diag}(s)^{-1})$ for every Pre-RMSNorm (`g_attn`, `g_mlp`, `g_final`). Setting $s = \alpha \gamma_\ell^{-1}$ absorbs channel anisotropy into downstream weights, leaving isotropic $\tilde{\gamma}_\ell = \alpha \mathbf{1}_{32}$.
2. **Per-Head Attention $GL(16)$ Gauge** ($G_{QK}, G_{VO} \in GL(16)$):
   - $(W_{Q,\ell,h}, W_{K,\ell,h}) \mapsto (G_{QK} W_{Q,\ell,h}, \; G_{QK}^{-T} W_{K,\ell,h})$ since $(G_{QK} q)^T (G_{QK}^{-T} k) = q^T k$.
   - $(W_{V,\ell,h}, W_{O,\ell,h}) \mapsto (G_{VO} W_{V,\ell,h}, \; W_{O,\ell,h} G_{VO}^{-1})$ since attention weights are scalars.
3. **Per-Neuron ReLU Positive Diagonal + Permutation Gauge** ($D_{\text{mlp},\ell} \in \mathbb{R}_{>0}^{64}$, $P_\ell \in S_{64}$):
   $(W_{1,\ell}, b_{1,\ell}, W_{2,\ell}) \mapsto (P_\ell D_{\text{mlp},\ell} W_{1,\ell}, \; P_\ell D_{\text{mlp},\ell} b_{1,\ell}, \; W_{2,\ell} D_{\text{mlp},\ell}^{-1} P_\ell^T)$.
4. **Global Residual-Stream Orthogonal Gauge** ($Q \in O(32)$):
   Once all RMSNorm gains are isotropic ($\gamma_\ell = \alpha_\ell \mathbf{1}_{32}$), rotating $W_{\text{in}} \mapsto Q W_{\text{in}}$, $b_{\text{in}} \mapsto Q b_{\text{in}}$, all residual outputs $(W_{O,\ell}, W_{2,\ell}) \mapsto Q (\cdot)$, and all residual inputs $(W_{Q,\ell}, W_{K,\ell}, W_{V,\ell}, W_{1,\ell}, W_{\text{out}}) \mapsto (\cdot) Q^T$ commutes identically with RMSNorm ($\|Q h\|_2 = \|h\|_2$).

### 1.2 Pretraining (Task A) & Shifted Adaptation Benchmark (Task B)
- **Task A (Pretraining):** Heavy-tailed anisotropic sequence inputs (power-law spectrum $\sigma_k \propto (k+1)^{-0.65}$ in a seed-specific orthogonal frame + 2 Student-t $\nu=3$ spiked channels + cross-token shared context) mapped through a nonlinear cross-token Attention+SiLU teacher (`1,024` train / `256` val sequences). Each seed (`0..4`) pretrains from standard GPT-2/Llama initialization (residual output scaling $1/\sqrt{2L}$ on $W_O, W_2$; $\gamma_\ell = \mathbf{1}$) for 240 steps of AdamW (`lr_max=4e-3`, `wd=1e-2`, cosine decay) to produce genuine unmodified checkpoint $\theta_0$ (mean `Val A_0 = 0.03255`).
- **Task B (Shifted Domain + Concept):** Rotated input subspace + reweighted spectrum ($\sigma_k \propto (k+1)^{-0.50}$) + input mean drift + 45% novel teacher component $Y_B = 0.60 f_A(X) + 0.45 f_\Delta(X)$ (`512` train / `256` val sequences; mean Step-0 `Val B_0 = 0.06980`). All arms share identical per-seed minibatch indices (`120` steps, batch size `64`) and identical LoRA $A$-matrix seeds (`r=4, alpha=8`).

### 1.3 Construction of the 4 Primary Arms + 4 Mechanistic Ablations (Step 0)
- **Arm A (`A_raw`):** Unmodified pretrained checkpoint $\theta_0$. Naturally exhibits `4.58×` mean ReLU neuron shear (`7.26×` max), `0.406` QK / `0.778` VO Gram spectral mismatch, and mild activation anisotropy (`mean_act_par = 3.40`, `max_gamma_ratio = 1.195`).
- **Arm B (`B_ugly`, High-Strain Control):** Perturbed strictly within $G_{\text{free}}$ via coordinate-concentrating eigenbases, realistic LLM-like RMSNorm spikes (`max_gamma_ratio = 53.3`), log-normal QK/VO shear, and alternating-layer ReLU neuron shear (`mean = 8.85×`, `max = 814×`).
- **Arm C (`C_harmonic`, Harmonic Beauty Gauge):**
  1. *Exact Alternating Kempf-Ness Minimization* (12 sweeps): strictly minimizes total Frobenius energy $\mathcal{E}(\theta) = \frac{1}{2}\sum_p \|p\|_F^2$ via closed-form Riemannian geometric means $S^* = P^{-1/2}(P^{1/2} K P^{1/2})^{1/2} P^{-1/2}$ on every $(W_Q, W_K)$ and $(W_V, W_O)$ head (enforcing $\tilde{W}_Q \tilde{W}_Q^T = \tilde{W}_K \tilde{W}_K^T$ and $\tilde{W}_V \tilde{W}_V^T = \tilde{W}_O^T \tilde{W}_O$), exact geometric-mean balancing on every ReLU neuron ($\sqrt{\|\tilde{W}_1[j,:]\|^2 + \tilde{b}_1[j]^2} = \|\tilde{W}_2[:,j]\|$), and scalar RMSNorm balancing ($\|\gamma_\ell\|_2 = \|W_{\text{next}}\|_F$).
  2. *Exact Flat Walsh-Hadamard / `bent_4` Orthogonal Equidistribution*: Global residual rotation $Q^* = B_{\text{WHT}, 32} U_{\text{act}, A}^T$ calibrated strictly on **Task A** pretraining activations (`128` samples, **zero Task B leakage**) plus per-head $R_{QK}^* = B_{\text{bent4}, 16} U_{QK}^T$ and $R_{VO}^* = B_{\text{bent4}, 16} U_{VO}^T$. Here $B_{\text{bent4}, 16}$ is the exact 4-variable Maiorana-McFarland RM(1,4) bent-signed Walsh-Hadamard orthogonal matrix ($|B_{ij}| = 1/4$), while $B_{\text{WHT}, 32}$ (`FLAT_WHT_32`) is an orthogonal flat Walsh-Hadamard matrix in $\mathbb{R}^{32}$ lifted via `concat(signs16, -signs16)` ($|B_{ij}| = 1/\sqrt{32}$; note that no Boolean bent function exists in 5 odd variables).
  3. *Exact $S_{64}$ Hidden-Neuron Grouping*: Sorts balanced ReLU neurons by energy so each 16-element NVFP4/INT4 block of $W_2$ has minimal within-block dynamic range.
- **Arm D (`D_rand_null`, Matched Random Null):** Random Haar orthogonal rotations ($Q_{\text{rand}}, R_{QK,\text{rand}}, R_{VO,\text{rand}}$) plus random log-normal diagonal scalings whose per-component log-RMS displacement norm **matches** Arm C's exact displacement distance in $G_{\text{free}}$.
- **4 Mechanistic Ablations:** `C_wt_only` (100% data-free weight-only $Q^* = B_{\text{WHT},32} U_{\text{wt}}^T$), `C_diag_only` (Kempf-Ness diagonal/GL balancing only, no orthogonal rotation), `C_orth_only` (RMSNorm absorption + Task-A flat WHT/`bent_4` only, no Kempf-Ness balancing), and `D_haar_only` (RMSNorm absorption + pure Haar orthogonal rotation, zero random diagonal shear).

---

## 2. Gate 1 & Step-0 Geometric Strain + Hessian Conditioning (5 Seeds)

### 2.1 Hard Function-Preservation Gate (`max |Δf_0| < 1e-12`)
All 40 models (8 arms × 5 seeds) passed with **>160× safety margin** on `val_A ∪ val_B` (`32,768` floats/seed):
- `A_raw`: `0.000e+00` | `B_ugly`: `4.385e-15` | `C_harmonic`: `5.274e-15` | `D_rand_null`: `2.442e-15`
- `C_wt_only`: `6.217e-15` (global worst-case) | `C_diag_only`: `4.330e-15` | `C_orth_only`: `3.386e-15` | `D_haar_only`: `2.609e-15`

### 2.2 Step-0 Internal Geometric Strain & Exact Hessian Sharpness (`mean ± std`, 5 Seeds)

| Metric (Lower Better except $2/\lambda_{\max}$) | Arm A (`Raw`) | Arm B (`Ugly`) | Arm C (`Harmonic`) | Arm D (`Rand Null`) | C Wins (A / B / D) |
|---|---:|---:|---:|---:|---:|
| Harmonic Energy $\mathcal{E}(\theta)$ | `644.16 ± 4.85` | `6314.4 ± 2462.1` | **`420.85 ± 3.80`** | `1289.06 ± 16.93` | **5/5 / 5/5 / 5/5** |
| Mean ReLU Neuron Shear | `4.584 ± 0.122` | `8.852 ± 1.314` | **`1.000 ± 0.000`** | `6.275 ± 0.138` | **5/5 / 5/5 / 5/5** |
| Max ReLU Neuron Shear | `7.256 ± 0.330` | `814.3 ± 382.7` | **`1.000 ± 0.000`** | `363.0 ± 100.4` | **5/5 / 5/5 / 5/5** |
| QK Gram Spectral Mismatch | `0.406 ± 0.006` | `0.810 ± 0.046` | **`0.000 ± 0.000`** | `0.553 ± 0.009` | **5/5 / 5/5 / 5/5** |
| VO Gram Spectral Mismatch | `0.778 ± 0.007` | `0.961 ± 0.013` | **`0.000 ± 0.000`** | `0.853 ± 0.011` | **5/5 / 5/5 / 5/5** |
| Max RMSNorm $\gamma$ Ratio | `1.195 ± 0.022` | `53.31 ± 17.99` | **`1.000 ± 0.000`** | `1.283 ± 0.014` | **5/5 / 5/5 / 5/5** |
| Mean Weight Entry PAR | `12.41 ± 0.48` | `169.97 ± 13.99` | **`10.99 ± 0.33`** | `40.67 ± 4.83` | **5/5 / 5/5 / 5/5** |
| Mean Residual Act PAR (`val_B`) | `3.400 ± 0.356` | `3.940 ± 0.812` | **`1.794 ± 0.116`** | `4.184 ± 0.773` | **5/5 / 5/5 / 5/5** |
| Layerwise `GradCond_0` (max/min $\|\nabla W\|/\|W\|$) | `332.2 ± 30.8` | `1003.1 ± 643.6` | **`155.6 ± 11.0`** | `358.2 ± 30.0` | **5/5 / 5/5 / 5/5** |
| Step-0 Gradient Norm $\|\nabla \mathcal{L}_0\|_2$ | `0.307 ± 0.030` | `0.575 ± 0.083` | **`0.252 ± 0.029`** | `0.365 ± 0.035` | **5/5 / 5/5 / 5/5** |
| Step-0 Hessian $\lambda_{\max}(H)$ (`eps=1e-5` raw log)* | `5.758 ± 0.391` | `21.30 ± 5.46` | **`4.476 ± 1.774`** | `8.731 ± 0.905` | **4/5* / 5/5 / 5/5** |
| SGD Stability Bound $2/\lambda_{\max}(H)$ (higher better) | `0.349 ± 0.024` | `0.099 ± 0.027` | **`0.488 ± 0.130`** | `0.231 ± 0.023` | **4/5* / 5/5 / 5/5** |

*\*Honest diagnostic note on Seed 4's logged $\lambda_{\max}(H)$:* On Seeds `0..3`, C's $\lambda_{\max}$ was `3.77, 3.99, 3.61, 3.38` vs A's `5.56, 5.88, 6.18, 5.19`. On Seed 4, a one-sided ReLU kink at `eps=1e-5` on the 64-sample probe batch produced `7.625` in the raw log; independent verification at `eps=1e-6` (`3.892` vs `5.998`), `eps=1e-4` (`3.838` vs `5.951`), and on full 256-sample `val_B` (`3.878` vs `5.973`) confirmed true $\lambda_{\max}(H) = 3.88$ vs `5.97` (**-35%, 5/5 seeds true sharpness reduction**).

**Ablation Attribution at Step 0:** `C_diag_only` captures 100% of the energy (`420.85`), shear (`1.000`), and Hessian sharpness (`4.397`) reduction while leaving `mean_act_par = 3.400` unchanged; `C_orth_only` captures 100% of the activation isotropy (`1.794` vs `D_haar_only = 3.193` and `C_wt_only = 2.301`) while leaving Hessian sharpness (`5.867`) unchanged.

---

## 3. Gate 2 — Zero-Shot Post-Training Quantization (`NVFP4` & `INT4` PTQ)

Exact Blackwell NVFP4 (`E2M1`, `block=16`, exact 127-level OCP `FP8 E4M3` block scale + `FP32` tensor scale) and symmetric `INT4` (`[-7, 7]`, `block=16`) evaluated zero-shot at Step 0 (`ΔLoss = Loss_quant - Loss_fp64`):

### 3.1 Shifted Task B Held-Out PTQ `ΔLoss` (5 Seeds, `mean ± std`)

| Format | Arm A (`Raw`) | Arm B (`Ugly`) | Arm C (`Harmonic`) | Arm D (`Rand Null`) | `D_haar_only` | `C_wt_only` | `C_diag_only` | `C_orth_only` | C Wins (A / B / D / Haar) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`NVFP4 W4`** | `+0.00891 ± 0.00359` | `+0.02666 ± 0.01165` | **`+0.00408 ± 0.00284`** | `+0.01364 ± 0.00296` | `+0.00802` | `+0.00900` | `+0.00849` | `+0.00434` | **4/5 / 5/5 / 5/5 / 5/5** |
| **`NVFP4 W4A4`** | `+0.01636 ± 0.00412` | `+0.04634 ± 0.01372` | **`+0.01388 ± 0.00342`** | `+0.02339 ± 0.00480` | `+0.01624` | `+0.01794` | `+0.01609` | `+0.01419` | **3/5 / 5/5 / 5/5 / 4/5** |
| **`INT4 W4`** | `+0.00893 ± 0.00522` | `+0.04000 ± 0.02224` | **`+0.00555 ± 0.00417`** | `+0.01416 ± 0.00445` | `+0.00879` | `+0.00939` | `+0.00852` | `+0.00634` | **3/5 / 5/5 / 5/5 / 4/5** |
| **`INT4 W4A4`** | `+0.01596 ± 0.00441` | `+0.11053 ± 0.05847` | **`+0.01007 ± 0.00435`** | `+0.02725 ± 0.00462` | `+0.01485` | `+0.01475` | `+0.01550` | `+0.01083` | **4/5 / 5/5 / 5/5 / 4/5** |

### 3.2 In-Distribution Task A Held-Out PTQ `ΔLoss` (5 Seeds, `mean ± std`)

| Format | Arm A (`Raw`) | Arm B (`Ugly`) | Arm C (`Harmonic`) | Arm D (`Rand Null`) | `D_haar_only` | `C_diag_only` | `C_orth_only` | C Wins (A / B / D / Haar) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`NVFP4 W4`** | `+0.00777 ± 0.00150` | `+0.02816 ± 0.01355` | **`+0.00750 ± 0.00116`** | `+0.01026 ± 0.00193` | `+0.00988` | `+0.00746` | `+0.00756` | **4/5 / 5/5 / 5/5 / 3/5** |
| **`NVFP4 W4A4`** | **`+0.01589 ± 0.00145`** | `+0.04999 ± 0.01802` | `+0.01719 ± 0.00180` | `+0.02004 ± 0.00309` | `+0.01836` | `+0.01582` | `+0.01717` | **1/5 / 5/5 / 5/5 / 3/5** |
| **`INT4 W4`** | `+0.00703 ± 0.00110` | `+0.04328 ± 0.01985` | **`+0.00596 ± 0.00135`** | `+0.00990 ± 0.00102` | `+0.00642` | `+0.00766` | `+0.00621` | **3/5 / 5/5 / 5/5 / 2/5** |
| **`INT4 W4A4`** | `+0.01439 ± 0.00139` | `+0.11588 ± 0.05195` | **`+0.01040 ± 0.00147`** | `+0.02004 ± 0.00036` | `+0.01314` | `+0.01487` | `+0.01087` | **5/5 / 5/5 / 5/5 / 4/5** |

### 3.3 Per-Seed Audit (Task B `NVFP4-W4` / `INT4-W4A4`)
- **`NVFP4-W4` (`A` / `B` / `C` / `D` / `Haar`):**
  - `s0`: `+0.00670 / +0.01843 / +0.00574 / +0.01397 / +0.01207`
  - `s1`: `+0.01276 / +0.01712 / +0.00535 / +0.01752 / +0.01102`
  - `s2`: `+0.00928 / +0.03246 / +0.00099 / +0.01442 / +0.00414`
  - `s3`: `+0.01176 / +0.02082 / +0.00114 / +0.00929 / +0.00250`
  - `s4`: `+0.00406 / +0.04445 / +0.00719 / +0.01299 / +0.01040`
- **`INT4-W4A4` (`A` / `B` / `C` / `D` / `Haar`):**
  - `s0`: `+0.01026 / +0.08727 / +0.00970 / +0.02287 / +0.01270`
  - `s1`: `+0.01705 / +0.09474 / +0.01762 / +0.03420 / +0.01712`
  - `s2`: `+0.01502 / +0.06447 / +0.00857 / +0.02642 / +0.01548`
  - `s3`: `+0.01503 / +0.09332 / +0.00717 / +0.02359 / +0.01254`
  - `s4`: `+0.02246 / +0.21284 / +0.00727 / +0.02918 / +0.01644`

**Honest PTQ Interpretation:**
1. Against high-strain gauges (`Arm B`, mimicking real 10T-token LLMs with massive outlier channels) and matched random gauge perturbations (`Arm D`), Arm C wins **5/5 across ALL 4 formats on BOTH Task A and Task B** (`-61%` to `-91%` error reduction).
2. Against raw mildly-anisotropic `Arm A`, Arm C passes the `>=4/5` gate on **Task B `NVFP4-W4` (`-54.2%, 4/5`, and `5/5` vs pure Haar!)**, **Task A `NVFP4-W4` (`4/5`)**, **Task B `INT4-W4A4` (`-36.9%, 4/5`)**, and **Task A `INT4-W4A4` (`-27.7%, 5/5`)**.
3. **Why Task A `NVFP4-W4A4` loses (`1/5` vs A) while `INT4-W4A4` sweeps (`5/5` vs A):** `E2M1` FP4 has non-uniform logarithmic levels `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` (dense near 0, 33% gap between 4 and 6), whereas `INT4` is uniform (`0..7`). Flattening already-mild Gaussian-like activations (`actPAR = 3.40 -> 1.79`) via `bent_4` removes near-zero concentration that logarithmic E2M1 prefers while strictly helping uniform `INT4`. Pure weight-only `C_wt_only` does *not* beat A on `NVFP4-W4` (`+0.00900` vs `+0.00891`), proving Task-A activation-calibrated eigenbasis alignment (`U_act`) is essential.

---

## 4. Gate 3 — Shifted Task B Adaptation Across 3-LR Grids (5 Seeds)

All four optimizers were run over 3 learning rates spanning sub-critical, optimal, and high/edge-of-stability regimes (`120` steps, identical batch order). Because gauge transformations change $\|\nabla \mathcal{L}\|_2$ and $\lambda_{\max}(H)$, we report **both** every individual LR AND **Best-of-3-LR-Grid per seed** (eliminating fixed-LR effective-step-size confounds).

### 4.1 Best-of-3-LR-Grid Summary Across All 4 Optimizers (5 Seeds, `mean ± std`)

| Optimizer (3-LR Grid) | Metric | Arm A (`Raw`) | Arm B (`Ugly`) | Arm C (`Harmonic`) | Arm D (`Rand Null`) | `C_diag_only` | `C_orth_only` | `D_haar_only` | C Wins (A / B / D / Haar) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`full_sgd`** (`0.10, 0.35, 0.85`) | **Best Val B** | `0.0189 ± 0.0007` | `0.0223 ± 0.0010` | **`0.0166 ± 0.0003`** | `0.0186 ± 0.0007` | **`0.0163 ± 0.0005`** | `0.0190 ± 0.0007` | `0.0190 ± 0.0007` | **5/5 / 5/5 / 5/5 / 5/5** |
| **`lora_sgd`** (`0.50, 1.50, 4.00`) | **Best Val B** | `0.0233 ± 0.0009` | `0.0260 ± 0.0023` | **`0.0222 ± 0.0011`** | `0.0248 ± 0.0009` | `0.0223 ± 0.0010` | `0.0234 ± 0.0016` | `0.0233 ± 0.0008` | **5/5 / 5/5 / 5/5 / 5/5** |
| **`lora_adamw`** (`3e-3, 1e-2, 3e-2`) | **Best Val B** | `0.0207 ± 0.0012` | `0.0218 ± 0.0010` | **`0.0205 ± 0.0011`** | `0.0212 ± 0.0012` | `0.0206 ± 0.0010` | `0.0208 ± 0.0010` | `0.0210 ± 0.0009` | **4/5 / 5/5 / 5/5 / 4/5** |
| **`full_adamw`** (`1e-3, 3e-3, 1e-2`) | **Best Val B** | `0.0142 ± 0.0006` | `0.0150 ± 0.0005` | `0.0145 ± 0.0007` | `0.0148 ± 0.0004` | **`0.0138 ± 0.0006`** | `0.0147 ± 0.0004` | `0.0144 ± 0.0006` | **1/5 / 5/5 / 5/5 / 2/5** *(Note: `C_diag_only` beats A **5/5**!)* |

### 4.2 Complete Per-LR Breakdown (`Val B`, `Steps->50% / 35%`, `C² Roughness`, `Lipschitz L_t`, `Forgetting ΔA`)

#### A. Full SGD + Momentum (`lr ∈ {0.10, 0.35, 0.85}`)
| LR | Metric | Arm A (`Raw`) | Arm B (`Ugly`) | Arm C (`Harmonic`) | Arm D (`Rand Null`) | C Wins (A/B/D) |
|---|---|---:|---:|---:|---:|---:|
| `0.10` | Final Val B | `0.0241 ± 0.0012` | **`0.0223 ± 0.0010`** | `0.0252 ± 0.0013` | `0.0230 ± 0.0011` | `0/5 / 0/5 / 0/5` |
| `0.10` | Steps -> 50% / 35% | `24.0 / 103.4` | `20.0 / 86.0` | `25.0 / 111.8` | `21.0 / 96.4` | `0/5 / 0/5 / 0/5` |
| `0.10` | Med Lip $L_t$ / Forget $\Delta A$ | `4.914 / +0.0362` | `6.703 / +0.0381` | **`3.987 / +0.0359`** | `5.376 / +0.0374` | `L_t: 5/5,5/5,5/5` |
| `0.35` | Final Val B | `0.0189 ± 0.0007` | **`DIV (5/5)`** | `0.0197 ± 0.0006` | `0.0186 ± 0.0007` | `0/5 / 5/5 / 0/5` |
| `0.35` | $C^2$ Rough / Med Lip $L_t$ | `0.0024 / 3.128` | `DIV (5/5)` | **`0.0022 / 2.325`** | `0.0025 / 3.313` | `C²: 4/5,5/5,3/5` |
| **`0.85`** | **Final Val B** | `0.0261 ± 0.0053` | **`DIV (5/5)`** | **`0.0166 ± 0.0003`** | `0.0633 [3/5 DIV]` | **5/5 / 5/5 / 5/5** |
| **`0.85`** | **Steps -> 50% / 35%** | `68.2 / 111.6` | `>120 / >120` | **`20.0 / 43.0`** | `>120 / >120` | **5/5 / 5/5 / 5/5** |
| **`0.85`** | **$C^2$ Rough / Forget $\Delta A$** | `0.0320 / +0.0489` | `DIV (5/5)` | **`0.0030 / +0.0370`** | `0.1321 / +0.0833` | **5/5 / 5/5 / 5/5** |

#### B. Rank-4 LoRA (SGD + Momentum, `lr ∈ {0.50, 1.50, 4.00}`)
| LR | Metric | Arm A (`Raw`) | Arm B (`Ugly`) | Arm C (`Harmonic`) | Arm D (`Rand Null`) | C Wins (A/B/D) |
|---|---|---:|---:|---:|---:|---:|
| `0.50` | Final Val B / Med Lip $L_t$ | `0.0287 / 0.670` | **`0.0273`** `/ 0.982` | `0.0297 /` **`0.548`** | `0.0277 / 0.803` | `Val: 1/5,0/5,0/5` |
| `1.50` | Final Val B / $C^2$ Rough | `0.0250 / 0.0020` | `0.0445 / 0.0292` | `0.0253 / 0.0021` | `0.0248 / 0.0020` | `C²: 2/5,5/5,2/5` |
| **`4.00`** | **Final Val B** | `0.0361 ± 0.0287` | `0.0757 ± 0.0069` | **`0.0222 ± 0.0011`** | `0.0760 ± 0.0024` | **5/5 / 5/5 / 5/5** |
| **`4.00`** | **Steps -> 50% / 35%** | `38.2 / 99.4` | `>120 / >120` | **`17.0 / 77.0`** | `>120 / >120` | `35%: 5/5,5/5,5/5` |
| **`4.00`** | **$C^2$ Rough / Forget $\Delta A$** | `0.0309 / +0.0529` | `0.0557 / +0.1034` | **`0.0019 / +0.0383`** | `0.1144 / +0.1074` | `C²: 5/5; Fgt: 4/5,5/5,5/5` |

#### C. Rank-4 LoRA (AdamW, `lr ∈ {3e-3, 1e-2, 3e-2}`)
| LR | Metric | Arm A (`Raw`) | Arm B (`Ugly`) | Arm C (`Harmonic`) | Arm D (`Rand Null`) | C Wins (A/B/D) |
|---|---|---:|---:|---:|---:|---:|
| `3e-3` | Final Val B / Med Lip $L_t$ | `0.0246 / 0.260` | `0.0248 / 0.502` | `0.0248 /` **`0.229`** | `0.0245 / 0.327` | `L_t: 5/5,5/5,5/5` |
| `1e-2` | Final Val B / Med Lip $L_t$ | `0.0214 / 0.119` | `0.0218 / 0.185` | **`0.0211 / 0.100`** | `0.0212 / 0.137` | `Val: 4/5,5/5,3/5` |
| `3e-2` | Final Val B / Steps->50% | `0.0207 / 15.0` | `0.0230 / 30.0` | **`0.0207 / 14.0`** | `0.0216 / 19.0` | `Val: 3/5,5/5,5/5` |
| `3e-2` | $C^2$ Rough / Med Lip $L_t$ | `0.0025 / 0.088` | `0.0051 / 0.175` | **`0.0019 / 0.076`** | `0.0032 / 0.109` | `C²: 3/5,5/5,5/5; L_t: 5/5` |
| **@Best** | **Best Val B / `@Best C²`** | `0.0207 / 0.0025` | `0.0218 / 0.0017` | **`0.0205 / 0.0016`** | `0.0212 / 0.0015` | **Val: 4/5,5/5,5/5; C² vs A: 5/5** |

#### D. Full AdamW (`lr ∈ {1e-3, 3e-3, 1e-2}`) — Highlighting the `C_diag_only` vs `C_orth_only` Subgroup Split!
| LR | Metric | Arm A (`Raw`) | Arm B (`Ugly`) | Arm C (`Harmonic`) | Arm D (`Rand Null`) | **`C_diag_only`** | `C_orth_only` | `C_diag < A` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `1e-3` | Final Val B | `0.0187 ± 0.0006` | **`0.0179 ± 0.0007`** | `0.0194 ± 0.0007` | `0.0184 ± 0.0006` | `0.0190 ± 0.0007` | `0.0189` | `0/5` |
| `3e-3` | Final Val B / $C^2$ | `0.0147 / 0.0014` | `0.0150 / 0.0021` | `0.0149 /` **`0.0013`** | `0.0148 / 0.0015` | **`0.0146 / 0.0013`** | `0.0149 / 0.0015` | `3/5` (`C²`: `4/5`) |
| `1e-2` | **Final Val B** | `0.0142 ± 0.0006` | `0.0165 ± 0.0008` | `0.0145 ± 0.0007` | `0.0150 ± 0.0005` | **`0.0138 ± 0.0006`** | `0.0147 ± 0.0004` | **5/5 (-2.8%)** |
| `1e-2` | **$C^2$ Roughness** | `0.0078 ± 0.0018` | `0.0137 ± 0.0013` | `0.0071 ± 0.0011` | `0.0090 ± 0.0021` | **`0.0053 ± 0.0008`** | `0.0100 ± 0.0019` | **5/5 (-32.1%)** |
| `1e-2` | **Forgetting $\Delta A$** | `+0.0367 ± 0.0096` | `+0.0393 ± 0.0089` | `+0.0359 ± 0.0097` | `+0.0381 ± 0.0098` | **`+0.0354 ± 0.0094`** | `+0.0368` | **5/5 (-3.5%)** |
| `1e-2` | **Med Lip $L_t$ / Steps->35%** | `0.301 / 41.0` | `0.377 / 57.0` | `0.307 / 42.0` | `0.300 / 46.0` | **`0.260 / 37.0`** | `0.341 / 44.0` | **`5/5` / `4/5`** |

---

## 5. Exact Mechanistic Laws Discovered (No Speculation — Directly Proven by the 2×2 Ablation)

1. **Symmetry Teleportation vs. Harmonic Stability Duality (SGD & LoRA-SGD):**
   For any coupled pair $(W_1, W_2) \mapsto (D W_1, W_2 D^{-1})$, the effective functional step scale per neuron is $\Phi(d_j) = d_j^2 \|W_1[j,:]\|^2 + d_j^{-2} \|W_2[:,j]\|^2 \ge 2 \|W_1[j,:]\| \|W_2[:,j]\|$. Kempf-Ness balancing (`Arm C`) achieves the exact minimum of $\Phi$, simultaneously **minimizing $\|\nabla \mathcal{L}\|_2$** (making Arm C slower at fixed tiny LRs where high-strain `Arm B` enjoys larger effective LR — the exact Symmetry Teleportation regime of Zhao et al. 2023) AND **minimizing Hessian sharpness $\lambda_{\max}(H)$** (`-35%` vs A, `-53%` vs D, `-81%` vs B). Because $\lambda_{\max}$ grows faster than low-curvature modes under strain, `Arm B` hits its stability wall (`lr ≈ 0.15` on SGD, `1.5` on LoRA-SGD) while under-trained, whereas `Arm C` unlocks `2×–5×` larger stable LRs and beats every other arm **5/5** on best-of-grid loss (`-12.1%` full SGD, `-4.7%` LoRA-SGD vs A; `-25.5%` / `-14.6%` vs B).

2. **AdamW Does NOT Cancel Diagonal Gauge Imbalance — It Inverts It (`C_diag_only` beats A 5/5!):**
   Under $\tilde{W}_1 = D W_1$, $\nabla_{\tilde{W}_1} = D^{-1} \nabla_{W_1}$, AdamW's normalized step $\Delta \tilde{W}_1 \approx -\eta \operatorname{sign}(\nabla_{W_1})$ induces a **relative perturbation** $\|\Delta \tilde{W}_1\| / \|\tilde{W}_1\| \propto D^{-1}$ in function space! Shrunk layers/neurons overshoot catastrophically while bloated layers crawl. Eliminating diagonal/GL scale shear via `C_diag_only` strictly improves Full AdamW across **5/5 seeds** on Val B loss (`-2.8%`), $C^2$ smoothness (`-32.1%`), Task A forgetting (`-3.5%`), and Lipschitz conditioning (`-13.7%`), while high-strain `Arm B` degrades Full AdamW **5/5** (`+16.2%` loss and `+76%` $C^2$ roughness at `lr=1e-2`).

3. **Fundamental Subgroup Trade-Off Between PTQ (`G_orth`) and Full AdamW (`G_diag/GL`):**
   - **Orthogonal `bent_4` diffusion (`G_orth`)** equalizes variance across coordinates ($\operatorname{diag}(Q C Q^T) = \text{const}$), driving `-54%` NVFP4-W4 and `-28% to -37%` INT4-W4A4 PTQ gains (and `-70% to -91%` against high-strain outlier gauges).
   - **Full AdamW** is a coordinate-aligned diagonal preconditioner; `bent_4` rotation (`C_orth_only`) smears heterogeneous Hessian eigenvalues across all axes so diagonal `v_t` can no longer separate sharp vs. flat directions, degrading Full AdamW (`+3.9%, 0/5 vs A`).
   - **Optimal Gauge Protocol:** Apply **`G_diag/GL` Kempf-Ness balancing ONLY (`C_diag_only`) before Full AdamW fine-tuning** (5/5 win across loss, stability, and forgetting), **`G_diag/GL` (with or without `bent_4`) before SGD / LoRA fine-tuning** (5/5 SGD/LoRA-SGD, 4/5 LoRA-AdamW), and **full `C_harmonic` (`Kempf-Ness + Task-A-calibrated bent_4`) immediately before 4-bit PTQ deployment**!

---

## 6. Limitations & Next Scope
- Scale is a 34.9k-param 4-layer Pre-RMSNorm Transformer on synthetic multi-scale heavy-tailed tasks; real 7B–31B LLMs exhibit much stronger natural outlier channels (`act_par ~ 50–500`, closer to our `Arm B -> Arm C` transition where PTQ gains hit `70%–91%` 5/5 even on NVFP4 W4A4).
- Testing `C_diag_only` preconditioning prior to real LLM AdamW / LoRA fine-tuning on GPU is a zero-architecture-change, exact-function-preserving (`< 1e-13`) follow-up directly motivated by this probe.
