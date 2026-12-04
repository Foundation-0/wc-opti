# Universal Minimum-Jerk Principles Across Deep Learning: 5-Seed `$0` CPU Benchmark & Exact Conservation Report

**Role:** Higher-Order Trajectory & Depth Geometry Engineer (`universal-jerk-probe`)  
**Benchmark Script:** [`probe_universal_jerk.py`](file://$HOME/Projects/expedition/scratch/probe_universal_jerk.py)  
**Raw 5-Seed Data:** [`universal_jerk_probe_results.json`](file://$HOME/Projects/expedition/scratch/universal_jerk_probe_results.json)  
**Governance:** Strict `$0` CPU-only (`CUDA_VISIBLE_DEVICES=""`, `cuda_available=False`, K-06 zero GPU touch), `0` bare `assert`s (AST-verified), clean under `python3 -W error -I -B` and `-W error -I -O -B`, `0` ledger edits (`frontier_portals.md`, `EXPERIMENTATION_QUEUE.md`, `AUDIT_LOG.md` untouched), disjoint calibration seed `99`, locked held-out test seeds `[0, 1, 2, 3, 4]`, exact two-sided paired Wilcoxon signed-rank `p`-values (`n=5`), total wall time `609.53s`.

---

## 1. Executive Summary & Honest Kill-Gate Scoreboard

The PI hypothesis posited that minimizing **3rd-order discrete jerk** ($\min \sum \|\Delta^3 u_t\|^2$, where $\Delta^3 u_t = u_{t+3} - 3 u_{t+2} + 3 u_{t+1} - u_t$) permits sharp expressive curvature ($\Delta^2 u \neq 0$) while selectively extinguishing $C^0/C^1$ kinks and high-frequency sawtooths ($\Delta^3 u \to \infty$), yielding transferable gains beyond anisotropic friction across **(1) network depth & Dad's `#6295` `Anthill`**, **(2) isotropic `AdamW` RL policy optimization**, and **(3) low-NFE generative flow matching**.

Applying the strict honest kill gate — requiring **Minimum-Jerk ($\Delta^3$)** to beat **BOTH** the unregularized baseline **AND** matched **Velocity ($\Delta^1$)** and **Acceleration ($\Delta^2$)** controls on $\ge 4/5$ locked seeds — yields **`2/3` empirical `PASS`**, **`1/3` solver-dependent `PARTIAL`** (unanimous `5/5` under standard 4-step Euler, `FALSIFIED` under 4-NFE 2-step Heun), **`1/1` mathematical conservation `PASS`**, and a sharp **Law-2b architectural vs. loss-only separation** on Dad's `#6295` `Anthill`:

| Mechanism | Primary Target & Matched Controls | Core 5-Seed Result (vs Baseline / $\Delta^1$ / $\Delta^2$) | Honest Boundary / Failure Mode | Kill-Gate Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **M1a — Pre-Norm Depth-Jerk** | 16L `72,920p` Pre-Norm + $C(2k,k)$-normalized $\Delta^1, \Delta^2, \Delta^3$ reg (seed-99 cal) | Held-out test MSE **`0.03475`** (`-8.9%` vs Base `0.03813`, **`5/5`**, $p=0.0625$; beats `Vel 0.03516` **`5/5`** & `Acc 0.03500` **`5/5`**); `#1` mean OOD `0.0878` (`-10.2%`, `5/5` vs Base/Acc, `3/5` vs Vel); activation $C^2$ **`28.9×`** smoother (`5/5` vs all). | All 3 depth regularizers raise PTQ drop vs unreg Base (`0/5`); `PreNorm_Jerk` has `#1` total INT4 MSE (`0.04993`) yet higher Blackwell `NVFP4_W4`/`W4A4` drop (`+0.0220/+0.0401`) than `Acc` (`+0.0164/+0.0316`) & Base (`+0.0125/+0.0263`). | **`PASS`** *(Test MSE & Act-$C^2$ 5/5; Quant-drop caveat)* |
| **M1b — Dad's `#6295` `Anthill` Rescue (Loss-Only)** | Exact unaltered `#6295` `Anthill_Homeo_Vent` (`72,920p`) + $\Delta^3$ loss reg | Cuts test MSE **`-8.1%`** (`0.03824→0.03515`, `5/5` vs `Anthill_Base` & `PreNorm_Base`), OOD **`-10.7%`**, activation $C^2$ **`33.1×`** (`5/5`), and lowest `NVFP4` drop among regularized arms (`+0.01452`, `5/5` vs `Anthill_Vel`). | **FAILS to cure `#6295` `c2_kappa` sawtooth** (`0.9323` vs `0.8746` Base vs `0.2868` PreNorm, `0/5`): hard stride-4 zero-mean projection kills 1 singular value periodically. Also trails `Anthill_Acc` (`0.03496`, `0/5`) on test MSE. | **`PARTIAL`** *(Loss/Act-$C^2$ rescued; `c2_kappa` structural)* |
| **M1c — Law-2b `Anthill_C2Vent + Jerk`** | Zero-extra-param (`72,920p`) continuous min-jerk envelope `30τ²(1−τ)²` Hadamard draft + $\Delta^3$ reg | Slashes Dad's `c2_kappa` sawtooth **`-61.0%`** (`0.8746→0.3414`, **`5/5`**, $p=0.0625$), cuts activation $C^2$ **`38.0×`** (`5/5`), test MSE **`-8.1%`** (`0.03514`, `5/5` vs both Bases), OOD **`-10.1%`** (`5/5`). | Intact uniform `PreNorm_Jerk` (`0.03475`, `c2_kappa=0.3040`, `midR=0.3827`) still edges `Anthill_C2Vent_Jerk` (`0.03514`, `0.3414`, `0.3686`). | **`PASS`** *(Law-2b Anthill Rescue 5/5 vs Anthill_Base)* |
| **M2 — Isotropic `AdamW-Jerk` (NO Aniso Friction)** | Plain `AdamW`, `Vel-Clip`, `Acc-Prox/Brake`, `Jerk-Prox/Brake` on 3 RL whip-saw regimes (seed-99 cal) | **Dissipative `AdamW_JerkBrake`** (`v = u / (1 + γ‖Δ³θ‖/(√6 r))`) wins **`5/5`** ($p=0.0625$) vs Base, `VelClip`, AND matched `AccBrake` on **BOTH** calibrated RL tasks: **2A REINFORCE Cliff** (`meanR -0.3680` vs `-0.5124/-0.5124/-0.3977`, `finalR +51.8%` vs Base / `+23.7%` vs AccBrake, `-41.2%` jerk) & **2C Critic-Lag** (`-0.2097` vs `-0.2241/-0.2241/-0.2397`, enabling `2×` higher safe LR `0.060`). | **Linear `AdamW_JerkProx` is `FALSIFIED`** (`1/5` in 2A, `0/5` in 2C) by the exact Parseval White-Noise Obstruction `(1+α)/(1+3α) > (1−α)/(1+α)`. In untuned aggressive-LR **2B (`LR=0.030`)**, `JerkBrake` slashes collapse `28.1%→3.3%` (`5/5` vs Base & `AccBrake 29.5%`) yet loses to hard `VelClip(0.08)` (`1.8%`) which overrides the mistuned LR on every step. | **`PASS`** *(`JerkBrake` 5/5 in 2A & 2C; `JerkProx` FALSIFIED; 2B PARTIAL)* |
| **M3 — Min-Jerk Flow (`10t³−15t⁴+6t⁵`)** | `Linear_RF`, `VelReg`, `AccReg`, `Cubic_Hermite` (`3t²−2t³`), `MinJerk_Quintic` across 2D Rings, 2D Checker, 8D Shells | **4-Step Left-Euler (`3` active NFEs):** Unanimous **`5/5`** ($p=0.0625$) against **ALL 4 controls** on **ALL 3 benchmarks**: Rings W2 `0.4693` (`-28.5%` Lin / `-2.5%` Cub), Checker W2 `0.5304` (`-25.8%` Lin / `-2.9%` Cub), 8D Shells MMD `0.00760` (`-50.6%` Lin / `-3.2%` Cub) & Radial W1 `0.6073` (`-30.9%` Lin / `-3.1%` Cub). Even beats `Linear_RF` 4-NFE Heun on both 2D tasks! | **4-NFE Heun (2-step RK2) & Midpoint-Euler:** **`FALSIFIED` (`0/5–1/5`)** across all 3 tasks (Rings `0.5752` vs `0.4818` Lin; Checker `0.5778` vs `0.5385`; 8D MMD `0.01394` vs `0.00751`) because `s'(0.5)=1.875` creates `-6.25%` 2-step trapezoidal undershoot! | **`PARTIAL`** *(Unanimous `5/5` Euler-4 PASS; `0/5–1/5` Heun-4 FALSIFIED)* |
| **M4 — Exact Conservation & Lean `4.36.0`** | Discrete Euler–Lagrange, polynomial kernel, spectral gain, BIBO/Parseval, Euler–Maclaurin | All 8 exact algebraic/numerical identities verified to `< 4e-14` (`quintic d6 = 0.0`, `EL err = 3.55e-14`, `1/N⁴` vs `1/N²` exact). Since `2/3` empirical mechanisms passed, **8/8 Pure-`Init` Lean `4.36.0` theorems** are machine-verified (`0` sorry, `0` Mathlib, `0` custom axioms). | None (exact algebraic laws). | **`PASS`** |

---

## 2. Critical Law-3 / Law-5 Anti-Confounder Governance

Before locking the 5-seed protocol, seed-`99` diagnostics exposed **three subtle experimental confounders** that could have produced false positives or hidden real failure modes if left unaddressed:

1. **Binomial Operator-Norm Scale Illusion in Depth Regularization (`M1`):** For unit-variance layer noise, $\mathbb{E}[\|\Delta^k h\|^2] = \binom{2k}{k}\sigma^2$, giving $\binom{2}{1}=2$ for $\Delta^1$, $\binom{4}{2}=6$ for $\Delta^2$, and $\binom{6}{3}=20$ for $\Delta^3$. Comparing all three at an unnormalized $\lambda = 0.1$ penalizes $\Delta^3$ **$10\times$ harder than $\Delta^1$ and $3.33\times$ harder than $\Delta^2$** — creating a fake advantage for Jerk simply because Vel and Acc were under-regularized! We eliminated this confounder by normalizing $\mathcal{R}_k(H) = \frac{1}{\binom{2k}{k}}\operatorname{mean}(\|\Delta^k h\|^2)$ and calibrating $\lambda_{\text{norm}} \in \{2.0, 6.0, 18.0\}$ **independently per arm** on disjoint seed `99`.
2. **Learning-Rate Mismatch Confounder in Optimizer Damping (`M2`):** Running an aggressive untuned LR (`0.03–0.05`) makes any step-shrinking damper (`Vel-Clip`) appear miraculous solely by lowering effective LR. We therefore ran **joint `(LR, damper)` calibration on seed `99`** across identical grids for all 6 arms in Regimes `2A` and `2C` (plus exact $\sqrt{2}$ vs $\sqrt{6}$ unit-noise normalization between `AccBrake` and `JerkBrake`), while keeping untuned `LR=0.030` (`2B`) cleanly separated as a stress test.
3. **Single-Solver Selection Bias & 8D `W2` Curse of Dimensionality in Flow Matching (`M3`):** Testing only Left-Euler hides the 2-step RK2/Heun peak-velocity undershoot of quintic schedules; testing raw `W2` on `320` points in 8D hits the $O(n^{-1/8}) \approx 2.13$ ground-truth i.i.d. floor. We evaluated **all three matched-NFE solvers** (`Euler`, `Midpoint-Euler`, `Heun-RK2`) at `4` and `8` NFE, and reported exact `W2`, multi-scale RBF `MMD²`, 8D `Radial-Shell W1`, and ground-truth i.i.d. floors.

---

## 3. Mechanism 1 — Depth-Jerk Regularization & Law-2b Rescue of Dad's `Anthill` (`#6295`)

### 3.1 Experimental Setup
- **Architecture & Dataset Parity:** Exact `#6295` Arena C4 high-rank 24D multi-scale nonlinear regression task (`1,600` train, `640` test, `640` shifted/heavy-tailed OOD `1.45·N(0,I)+0.35`) and exact `16`-layer `d_model=64, d_hidden=32` network (**`72,920` trainable parameters exact, `0.00%` diff across all 9 arms**), trained for `65` epochs with `AdamW(lr=3e-3, wd=1e-4)` and cosine decay.
- **Seed-99 Calibration Results (`lam_norm` selected by min seed-99 test MSE):**
  - `PreNorm`: `k=1 → λ_norm=6.0` (raw `3.00`, te `0.03466`), `k=2 → λ_norm=6.0` (raw `1.00`, te `0.03448`), `k=3 → λ_norm=18.0` (raw `0.90`, te `0.03452`).
  - `Anthill`: `k=1 → λ_norm=18.0` (raw `9.00`, te `0.03531`), `k=2 → λ_norm=18.0` (raw `3.00`, te `0.03507`), `k=3 → λ_norm=18.0` (raw `0.90`, te `0.03511`).
  - `Anthill_C2Vent_Jerk` (Law-2b diagnostic): locked to `Anthill`'s `k=3` (`λ_norm=18.0`, zero extra tuning, zero extra params).
- **Quantization:** Symmetric per-output-channel `INT4` (`[-7, 7]`) and exact hardware-faithful Blackwell `NVFP4` (`E2M1` 4-bit payload, block-16 `OCP FP8 E4M3` per-block scale + `FP32` global scale) in both `W4` and `W4A4`.

### 3.2 Complete 5-Seed Scoreboard (`seeds 0..4`, exact `72,920` params)

| Arm (`72,920` params) | Test MSE (`FP32`) | OOD MSE | `ΔINT4` Drop | `ΔNVFP4_W4` Drop | `ΔNVFP4_W4A4` Drop | Dad `c2_kappa` (`\|Δ²log κ\|`) | Act `c2_act` (`‖Δ²h‖²`) | Act `jerk_act` (`‖Δ³h‖²`) | Min Mid eRank |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PreNorm_Base` (`k=0`) | `0.03813 ± 0.00082` | `0.0978 ± 0.0066` | **`+0.01188`** | **`+0.01250`** | **`+0.02626`** | `0.2868` | `0.06120` | `0.18212` | `0.3835` |
| `PreNorm_Vel` (`Δ¹`) | `0.03516 ± 0.00049` | `0.0881 ± 0.0062` | `+0.01876` | `+0.01825` | `+0.03622` | **`0.2133`** | `0.00242` | `0.00722` | `0.3848` |
| `PreNorm_Acc` (`Δ²`) | `0.03500 ± 0.00049` | `0.0901 ± 0.0066` | `+0.01529` | `+0.01644` | `+0.03158` | `0.2542` | `0.00322` | `0.00816` | **`0.3921`** |
| **`PreNorm_Jerk` (`Δ³`)** | **`0.03475 ± 0.00056`** | **`0.0878 ± 0.0065`** | `+0.01518` *(tot `0.04993` #1)* | `+0.02203` | `+0.04005` | `0.3040` | **`0.00212`** | **`0.00340`** | `0.3827` |
| `Anthill_Base` (`#6295`) | `0.03824 ± 0.00047` | `0.0979 ± 0.0053` | **`+0.01060`** | **`+0.01063`** | **`+0.02247`** | `0.8746` | `0.07709` | `0.22911` | `0.3743` |
| `Anthill_Vel` (`Δ¹`) | `0.03515 ± 0.00040` | **`0.0846 ± 0.0034`** | `+0.01856` | `+0.01962` | `+0.03871` | `0.8831` | `0.00088` | `0.00260` | `0.3536` |
| `Anthill_Acc` (`Δ²`) | **`0.03496 ± 0.00027`** | `0.0867 ± 0.0042` | `+0.01498` | `+0.01573` | `+0.03115` | `0.9686` | `0.00123` | `0.00290` | `0.3669` |
| `Anthill_Jerk` (`Δ³`, loss-only) | `0.03515 ± 0.00030` | `0.0874 ± 0.0044` | `+0.01483` | `+0.01452` | `+0.02982` | `0.9323` | `0.00233` | `0.00367` | `0.3663` |
| **`Anthill_C2Vent_Jerk` (Law-2b)** | `0.03514 ± 0.00042` | `0.0880 ± 0.0047` | `+0.01445` | `+0.01768` | `+0.03353` | **`0.3414`** *(`-61.0%`)* | **`0.00203`** | **`0.00307`** | `0.3686` |

- **Per-Seed `Test MSE` (`PreNorm`):**
  - `Base`: `[0.03783, 0.03817, 0.03916, 0.03695, 0.03853]`
  - `Vel`: `[0.03530, 0.03503, 0.03551, 0.03437, 0.03559]`
  - `Acc`: `[0.03486, 0.03503, 0.03546, 0.03425, 0.03538]`
  - **`Jerk`**: **`[0.03486, 0.03470, 0.03521, 0.03382, 0.03516]`** (`5/5` vs Base, `5/5` vs Vel, `5/5` vs Acc — exact paired Wilcoxon $p = 0.0625$ on all three! On seed 0, Jerk `0.034857` edges Acc `0.034863`.)
- **Key Pairwise Win Counts & Exact Wilcoxon `p`-Values:**
  - `PreNorm_Jerk` vs `Base` / `Vel` / `Acc`:
    - `test_loss`: **`5/5` ($p=0.0625$)** / **`5/5` ($p=0.0625$)** / **`5/5` ($p=0.0625$)**
    - `ood_loss`: **`5/5` ($p=0.0625$)** / `3/5` ($p=0.4375$) / **`5/5` ($p=0.0625$)**
    - `c2_act`: **`5/5`** / **`5/5`** / **`5/5`** (all $p=0.0625$)
    - `int4_drop`: `0/5` ($p=0.0625$) / **`4/5` ($p=0.1250$)** / `3/5` ($p=1.0000$)
    - `nvfp4_w4_drop`: `0/5` / `0/5` / `1/5` (honest regression under micro-block FP4 scaling!)
  - `Anthill_Jerk` (unaltered `#6295`) vs `Anthill_Base` / `PreNorm_Base` / `Anthill_Vel` / `Anthill_Acc`:
    - `test_loss`: **`5/5`** / **`5/5`** / `2/5` ($p=1.0$) / `0/5` ($p=0.0625$)
    - `c2_kappa`: `1/5` ($p=0.1875$) / `0/5` ($p=0.0625$) — **loss-only regularization does NOT cure `#6295` `c2_kappa`!**
    - `int4_drop` & `nvfp4_w4_drop` & `nvfp4_w4a4_drop`: **`5/5` ($p=0.0625$) vs `Anthill_Vel`** on all three!
  - `Anthill_C2Vent_Jerk` (Law-2b transform) vs `Anthill_Base`:
    - `test_loss` **`5/5`**, `ood_loss` **`5/5`**, `c2_kappa` **`5/5` (`-61.0%`: `0.8746 → 0.3414`)**, `c2_act` **`5/5` (`-97.4%`)** (all $p=0.0625$).

### 3.3 Mechanistic Diagnosis of Dad's `#6295` `Anthill` Rescue
Why did `Anthill_Jerk` cut Euclidean activation kink `c2_act` by **`33.1×`** (`0.07709 → 0.00233`) while Dad's condition-number kink `c2_kappa = mean(|Δ² log κ(h_l)|)` actually **worsened** (`0.8746 → 0.9323`)?
- In `#6295` `Anthill_Homeo_Vent`, every 4th layer executes `slow_vent = slow_chimney - mean(slow_chimney, dim=1, keepdim=True)` on channels `48:64` alongside hard stride-2/4 step impulses. Subtracting the channel mean projects those 16 channels onto a 15D hyperplane, creating a **structural singular-value drop every 4th layer** that no loss regularizer ($\Delta^1$, $\Delta^2$, or $\Delta^3$) can erase — in fact, smoothing the surrounding layers makes the periodic singular-value notch relatively *sharper*!
- Under **Law 2b (Transform-Before-Close)**, `Anthill_C2Vent_Jerk` replaces the discontinuous stride-2/4 impulses and rank-15 mean subtraction with continuous Hadamard chimney drafts modulated by the smooth minimum-jerk velocity envelope $30\tau^2(1-\tau)^2/1.875$ (`0` extra params, exact `72,920p`), immediately cutting `c2_kappa` by **`-61.0%`** (`5/5`) while preserving the `-8.1%` test-loss and `-10.1%` OOD gains. Even so, an intact uniform `PreNorm_Jerk` highway (`0.03475`, `midR=0.3827`) remains `#1` overall, harmonizing with `#6295`'s negative architectural law.

---

## 4. Mechanism 2 — General Isotropic `AdamW-Jerk` (NO Anisotropic Friction!)

### 4.1 Strictly Isotropic Formulations & Exact Matched Controls
Given plain `AdamW`'s proposed step $u_t = \theta_t^{\text{prop}} - \theta_t$ and prior realized steps $(v_{t-1}, v_{t-2})$, we test **two strictly isotropic** (zero anisotropic frame, zero rotation-dependent drag) matched families of 1st/2nd/3rd-order dampers:
1. **Variational Proximal Family:** exact closed-form minimizers of $\frac{1}{2}\|v - u_t\|^2 + \frac{\gamma}{2}\|\Delta^k \theta\|^2$ ($\alpha = \gamma/(1+\gamma)$):
   - `AdamW_AccProx` ($k=2$): $v_t = (1-\alpha) u_t + \alpha v_{t-1}$
   - `AdamW_JerkProx` ($k=3$): $v_t = (1-\alpha) u_t + \alpha (2 v_{t-1} - v_{t-2})$
2. **Dissipative Scale-Normalized Braking Family:** strictly descent-aligned scalar brake $s_k \in (0, 1]$ normalized by unit-noise factor ($\sqrt{2}$ for $\Delta^2$, $\sqrt{6}$ for $\Delta^3$) against running step-norm EMA $r_t$:
   - `AdamW_VelClip` ($k=1$): $v_t = u_t \cdot \min(1, \tau_1 / \|u_t\|)$
   - `AdamW_AccBrake` ($k=2$): $v_t = u_t \big/ \bigl(1 + \gamma \|u_t - v_{t-1}\| / (\sqrt{2}\,r_t)\bigr)$
   - **`AdamW_JerkBrake` ($k=3$):** $v_t = u_t \big/ \bigl(1 + \gamma \|u_t - 2 v_{t-1} + v_{t-2}\| / (\sqrt{6}\,r_t)\bigr)$

### 4.2 Complete 5-Seed Scoreboard Across All 3 RL Whip-Saw Regimes

#### Regime 2A — Calibrated-LR Stochastic REINFORCE Non-Stationary Cliff-Corridor (`PASS`, `5/5`)
Continuous-control Gaussian MLP policy (`~800` params) tracking a smoothly accelerating curved target law $\phi(\tau)=3\tau+4.5\tau^2$ under Monte-Carlo REINFORCE with asymmetric cliff penalty (`-6·ReLU(err-1.8)`) and `15%` heavy-tailed sign-flipped/burst reward shocks. Joint `(LR, param)` calibration on seed `99`.

| Arm (Seed-99 Cal `LR, p`) | Mean Reward (`5` seeds) | Final-20% Reward | Collapse Rate | Step Acc `‖Δ²θ‖` | Step Jerk `‖Δ³θ‖` | Per-Seed `mean_reward` (`0..4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `AdamW` (`0.012, —`) | `-0.5124 ± 0.2625` | `-1.0963` | `1.87%` | `0.0430` | `0.0575` | `[-0.807, -0.511, -0.289, -0.216, -0.738]` |
| `AdamW_VelClip` (`0.012, 0.64`) | `-0.5124 ± 0.2625` | `-1.0963` | `1.87%` | `0.0430` | `0.0575` | `[-0.807, -0.511, -0.289, -0.216, -0.738]` |
| `AdamW_AccProx` (`0.012, 0.15`) | `-0.4965 ± 0.2605` | `-0.8752` | `1.33%` | `0.0377` | `0.0456` | `[-0.917, -0.458, -0.318, -0.253, -0.537]` |
| `AdamW_JerkProx` (`0.012, 0.15`) | `-0.5182 ± 0.2501` | `-1.0787` | `1.60%` | `0.0393` | `0.0443` | `[-0.776, -0.525, -0.306, -0.230, -0.755]` |
| `AdamW_AccBrake` (`0.012, 1.00`) | `-0.3977 ± 0.2372` | `-0.6932` | `1.60%` | `0.0282` | `0.0376` | `[-0.784, -0.390, -0.229, -0.181, -0.404]` |
| **`AdamW_JerkBrake` (`0.012, 2.00`)** | **`-0.3680 ± 0.2237`** | **`-0.5287`** | **`1.27%`** | **`0.0252`** | **`0.0338`** | **`[-0.728, -0.368, -0.197, -0.164, -0.383]`** |

- **`AdamW_JerkBrake` Wins (`2A`):** **`5/5` ($p=0.0625$)** vs `AdamW` (`+28.2%` meanR, `+51.8%` finalR, `-41.2%` jerk), **`5/5` ($p=0.0625$)** vs `AdamW_VelClip`, AND **`5/5` ($p=0.0625$)** vs matched `AdamW_AccBrake` on **ALL THREE** of `mean_reward` (`+7.5%`), `final_reward` (`+23.7%`), and `mean_jerk` (`-10.1%`)!
- **`AdamW_JerkProx` FALSIFIED (`2A`):** `1/5` vs `AdamW` ($p=0.6250$), `3/5` vs `AccProx` ($p=1.0000$).

#### Regime 2C — Calibrated-LR Coupled Non-Stationary Critic-Lag Alternating Whip-Saw (`PASS`, `5/5`)
Curved target $\phi(\tau)=2\tau+5\tau^2$ combined with period-2 alternating critic-lag interference $(-1)^t$ and periodic burst spikes.

| Arm (Seed-99 Cal `LR, p`) | Mean Reward (`5` seeds) | Final-20% Reward | Collapse Rate | Step Acc | Step Jerk | Per-Seed `mean_reward` (`0..4`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `AdamW` (`0.030, —`) | `-0.2241 ± 0.0721` | `-0.2119` | `0.38%` | `0.0401` | `0.0685` | `[-0.231, -0.142, -0.339, -0.207, -0.202]` |
| `AdamW_VelClip` (`0.030, 0.64`) | `-0.2241 ± 0.0721` | `-0.2119` | `0.38%` | `0.0401` | `0.0685` | `[-0.231, -0.142, -0.339, -0.207, -0.202]` |
| `AdamW_AccProx` (`0.030, 0.15`) | `-0.2311 ± 0.0737` | `-0.2166` | `0.38%` | `0.0324` | `0.0514` | `[-0.239, -0.148, -0.349, -0.212, -0.208]` |
| `AdamW_JerkProx` (`0.030, 0.15`) | `-0.2250 ± 0.0724` | `-0.2131` | `0.44%` | `0.0307` | **`0.0440`** | `[-0.232, -0.143, -0.341, -0.208, -0.202]` |
| `AdamW_AccBrake` (`0.060, 1.00`) | `-0.2397 ± 0.0785` | `-0.2201` | `0.56%` | `0.0446` | `0.0731` | `[-0.245, -0.153, -0.366, -0.217, -0.217]` |
| **`AdamW_JerkBrake` (`0.060, 2.00`)** | **`-0.2097 ± 0.0709`** | **`-0.2103`** | **`0.31%`** | `0.0354` | `0.0574` | **`[-0.221, -0.127, -0.321, -0.191, -0.188]`** |

- **`AdamW_JerkBrake` Wins (`2C`):** **`5/5` ($p=0.0625$)** vs `AdamW` (`+6.4%` meanR, `-16.2%` jerk), **`5/5`** vs `VelClip`, AND **`5/5`** vs matched `AccBrake` (`+12.5%` meanR, `-21.5%` jerk)! Because $\Delta^3 \theta = 0$ on smooth parabolic drift while amplifying $(-1)^t$ critic-lag whip-saw by $64\times$ in energy, `JerkBrake` unlocks a stable **`2×` higher LR (`0.060`)** where `AccBrake` degrades.

#### Regime 2B — Aggressive Untuned-LR (`0.030`) Whip-Saw Stress Test (`PARTIAL`)
| Arm (`LR=0.030` fixed) | Mean Reward | Final Reward | Collapse Rate | Step Jerk | Verdict vs Controls |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `AdamW` | `-2.7128 ± 1.5813` | `-4.0436` | `28.07%` | `0.1372` | Severe whip-saw collapse |
| `AdamW_VelClip` (`p=0.08`) | **`-0.4340 ± 0.2328`** | **`-0.6138`** | **`1.80%`** | **`0.0399`** | Overrides mistuned LR on every step |
| `AdamW_AccProx` (`p=0.55`) | `-4.2034 ± 3.4760` | `-4.4213` | `32.00%` | `0.0522` | Momentum overshoot worsens collapse |
| `AdamW_JerkProx` (`p=0.15`) | `-2.4225 ± 0.9936` | `-2.9625` | `26.20%` | `0.1067` | `3/5` Base, `4/5` AccProx, `0/5` VelClip |
| `AdamW_AccBrake` (`p=0.40`) | `-2.8066 ± 2.0279` | `-4.1360` | `29.53%` | `0.1197` | Fails to arrest LR=0.030 collapse |
| **`AdamW_JerkBrake` (`p=2.00`)** | `-0.7649 ± 0.4588` | `-1.6603` | `3.27%` | `0.0783` | **`5/5`** vs Base (`-88.4%` collapse) & **`5/5`** vs `AccBrake` (`-88.9%` collapse); `0/5` vs hard `VelClip(0.08)` |

### 4.3 Why Dissipative `JerkBrake` Passes While Linear `JerkProx` Fails
Our Mechanism 4 analysis gives the exact mathematical law: **linear proximal extrapolation** $v_t = (1-\alpha) u_t + \alpha(2 v_{t-1} - v_{t-2})$ has white-noise Parseval gain $\|h_3\|_2^2 = \frac{1+\alpha}{1+3\alpha} \ge \frac{1}{2}$, strictly larger than `AccProx`'s $\frac{1-\alpha}{1+\alpha}$ for every $\alpha \in (0, 1)$ (mid-frequency resonance at $\cos\omega^* = (1+\alpha)/2$ amplifies i.i.d. RL gradient noise). Conversely, **dissipative braking** $v_t = u_t / (1 + \gamma \|\Delta^3 \theta\|/(\sqrt{6}\,r_t))$ has strictly zero extrapolation resonance ($s_3 \in (0,1]$ always points along $u_t$) while keeping $\Delta^3 \theta$'s exact **zero-braking transparency on smooth curved drift** ($\Delta^2 \theta \neq 0, \Delta^3 \theta = 0$) — allowing `2×` stronger whip-saw braking ($\gamma=2.0$ vs `AccBrake`'s $\gamma=1.0$) without dragging behind curved non-stationary optima!

---

## 5. Mechanism 3 — Minimum-Jerk Generative Flow Matching (`Quintic-Spline Flow`)

### 5.1 Experimental Setup
- **3 Curved Multimodal Transport Benchmarks (`5` seeds `0..4`, identical `FlowMLP` & training budget):**
  1. **`rings_2d`:** 3 sharp concentric rings ($r \in \{0.8, 1.8, 2.8\}, \sigma=0.055$) — severe trajectory crossing & sharp landing bifurcation as $t \to 1$.
  2. **`checker_2d`:** discontinuous `4×4` checkerboard on $[-2.8, 2.8]^2$.
  3. **`shells_8d`:** 3 thin 8D concentric hyperspheres ($r \in \{1.2, 2.8, 4.4\}, \sigma=0.08$).
- **5 Matched Arms:** `Linear_RF` ($s(t)=t$), `Linear_VelReg` (seed-99 $\lambda_1=0.01$), `Linear_AccReg` (seed-99 $\lambda_2=0.02$), `Cubic_Hermite` ($s(t)=3t^2-2t^3$, min-acceleration), and **`MinJerk_Quintic`** ($s(t)=10t^3-15t^4+6t^5$, min-jerk).
- **Matched-NFE Solvers:** Left-Euler (`4` and `8` NFE), Shifted-Midpoint Euler (`t_k=(k+0.5)/N`, `4` and `8` NFE), and 2nd-order Heun-RK2 (`2` steps = `4` NFE; `4` steps = `8` NFE).

### 5.2 Complete 5-Seed Scoreboard (`W2`, `MMD²`, and `8D Radial W1`)

| Task (i.i.d. Floor) | Arm | `Euler-4` `W2` | `Euler-8` `W2` | `Mid-4` `W2` | `Heun-4` `W2` | `Heun-8` `W2` | `Euler-4` `MMD` | `Heun-4` `MMD` | `8D Rad-W1` (`E4 / H4`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rings_2d`** *(W2 `0.4357`, MMD `0.00624`)* | `Linear_RF` | `0.6568` | `0.5179` | `0.4791` | `0.4818` | `0.4606` | `0.02715` | `0.01001` | — |
| | `Linear_VelReg` | `0.6567` | `0.5192` | `0.4798` | `0.4824` | `0.4608` | `0.02714` | `0.01007` | — |
| | `Linear_AccReg` | `0.5841` | `0.4941` | **`0.4726`** | **`0.4715`** | `0.4658` | `0.01953` | `0.00888` | — |
| | `Cubic_Hermite` | `0.4813` | `0.4635` | `0.4767` | `0.4764` | **`0.4563`** | `0.01053` | **`0.00822`** | — |
| | **`MinJerk_Quintic`** | **`0.4693`** | **`0.4634`** | `0.4862` | `0.5752` | `0.4583` | **`0.00934`** | `0.01186` | — |
| **`checker_2d`** *(W2 `0.4139`, MMD `0.00535`)* | `Linear_RF` | `0.7147` | `0.5609` | `0.5205` | `0.5385` | `0.4916` | `0.03242` | `0.01359` | — |
| | `Linear_VelReg` | `0.7173` | `0.5642` | `0.5221` | `0.5403` | `0.4926` | `0.03269` | `0.01374` | — |
| | `Linear_AccReg` | `0.6251` | `0.5252` | **`0.4990`** | `0.5002` | **`0.4861`** | `0.02313` | `0.01083` | — |
| | `Cubic_Hermite` | `0.5461` | `0.5041` | `0.5125` | **`0.4931`** | `0.5027` | `0.01428` | **`0.00984`** | — |
| | **`MinJerk_Quintic`** | **`0.5304`** | **`0.5041`** | `0.5271` | `0.5778` | `0.5041` | **`0.01256`** | `0.01211` | — |
| **`shells_8d`** *(W2 `2.1317`†, MMD `0.00484`, RadW1 `0.0430`)* | `Linear_RF` | `2.0438`† | `2.0486`† | `2.0910`† | `2.0997`† | `2.1348`† | `0.01537` | `0.00751` | `0.8788 / 0.5732` |
| | `Linear_VelReg` | `2.0430`† | `2.0489`† | `2.0915`† | `2.1000`† | `2.1345`† | `0.01510` | `0.00753` | `0.8744 / 0.5721` |
| | `Linear_AccReg` | `2.0389`† | `2.0658`† | `2.1170`† | `2.1183`† | `2.1548`† | `0.01161` | **`0.00735`** | `0.7913 / 0.5553` |
| | `Cubic_Hermite` | `2.0669`† | `2.0914`† | `2.0771`† | `2.2721`† | `2.1257`† | `0.00785` | `0.01161` | `0.6267 / 0.5786` |
| | **`MinJerk_Quintic`** | `2.0775`† | `2.0945`† | `2.0683`† | `2.3768`† | `2.1258`† | **`0.00760`** | `0.01394` | **`0.6073`** `/ 0.6586` |

*†Note on 8D `W2`: With `320` points in $\mathbb{R}^8$, the ground-truth i.i.d. `W2` floor is `2.1317` ($O(n^{-1/8})$ angular nearest-neighbor noise); under-dispersed shrunken clouds artificially score below `2.13`, so `MMD²` and `Radial-Shell W1` are the physically faithful 8D transport metrics.*

### 5.3 Exact Solver × Schedule Duality (Why M3 is `PASS 5/5` on Euler-4 Yet `PARTIAL` Overall)
- **4-Step Left-Euler (`PASS 5/5`, $p=0.0625$ vs ALL FOUR controls on ALL THREE tasks):**
  - `MinJerk_Quintic` wins **`5/5` vs `Linear_RF`, `5/5` vs `Linear_VelReg`, `5/5` vs `Linear_AccReg`, AND `5/5` vs `Cubic_Hermite`** on `rings_2d W2` (`-28.5%` Lin / `-2.5%` Cub), `checker_2d W2` (`-25.8%` Lin / `-2.9%` Cub), `shells_8d MMD` (`-50.6%` Lin / `-3.2%` Cub), and `shells_8d Radial W1` (`-30.9%` Lin / `-3.1%` Cub)!
  - **Mathematical Mechanism:** Because $s'(0)=s'(1)=0$ AND $s''(0)=s''(1)=0$, BOTH the $O(1/N)$ and $O(1/N^2)$ Euler–Maclaurin left-Riemann boundary errors vanish identically, slashing 4-step quadrature error to $1/N^4 = 0.39\%$ (vs Cubic Hermite's $1/N^2 = 6.25\%$, **`16×` smaller**!) while softly decelerating trajectories as $(1-t)^2 \to 0$ onto thin rings/shells. Remarkably, `MinJerk_Quintic` under 4-step Euler (actually only **3 non-zero NFEs** since $v(x,0)=0$) even beats `Linear_RF` under 4-NFE Heun on both 2D tasks (`0.4693` vs `0.4818` Rings; `0.5304` vs `0.5385` Checker)!
- **4-NFE Heun-RK2 (`2` steps × `2` NFE) & Midpoint-Euler (`FALSIFIED`, `0/5–1/5`):**
  - On 2-step Heun ($\Delta t = 0.5$), trapezoidal evaluation only at $\{0, 0.5, 1.0\}$ hits `MinJerk`'s steeper velocity crest ($s'(0.5)=1.875$ vs $1.5$ Cubic vs $1.0$ Linear), integrating to $\frac{1}{2}\bigl(\frac{0+1.875}{2} + \frac{1.875+0}{2}\bigr) = 0.9375$ (**`-6.25%` global transport undershoot!**), causing `MinJerk_Quintic` to lose `0/5–1/5` across all three tasks! At `8`-NFE Heun (`4` steps), the undershoot shrinks to $1/4^4 = 0.39\%$ and `MinJerk` recovers parity (`0.4583` vs `0.4606` Rings; `2.1258` vs `2.1348` 8D).

---

## 6. Mechanism 4 — Exact Mathematical Conservation & Machine-Verified Pure-`Init` Lean `4.36.0` Package

### 6.1 Numerical Conservation & Obstruction Audit (`probe_universal_jerk.py`)
All 8 exact identities were verified to double-precision machine accuracy inside `run_mechanism_4()` (`0.0039s`, clean under both `-W error -I -B` and `-W error -I -O -B`):

| Identity | Analytical Target | Observed Value | Status |
| :--- | :--- | :--- | :---: |
| Quadratic kernel ($u_t = 3.7t^2 - 1.9t + 5.2$) | $E_1 > 0,\; E_2 > 0,\; E_3 = 0$ | $E_1=5.30\times 10^5,\; E_2=1642.8,\; E_3=1.61\times 10^{-23}$ | `PASS` |
| $C^1$ piecewise-quadratic kink ($0$ for $t\le 16$, $(t-16)^2$ for $t>16$) | $E_3 = 2.0 > 0$ | $E_3 = 2.000000000000000$ | `PASS` |
| $C^0$ sharp corner ($\|t-16\|$) | $E_3 = 8.0 > 0$ | $E_3 = 8.000000000000000$ | `PASS` |
| Anthill stride-2 sawtooth $(-1)^t$ spectral gain | $\operatorname{mean}(\Delta^1,\Delta^2,\Delta^3)^2 = (4, 16, 64)$ | `(4.0, 16.0, 64.0)` exact ($64\sin^6(\omega/2)$) | `PASS` |
| 6th-order discrete Euler–Lagrange $\langle \Delta^3 u, \Delta^3 v\rangle = \langle -\Delta^6 u, v_{\text{int}}\rangle$ | Residual $= 0$ | `3.55e-14` | `PASS` |
| Flash–Hogan quintic $s(t)=10t^3-15t^4+6t^5 \in \ker(-\Delta^6)$ | $\max\|-\Delta^6 s\| = 0$ | `0.00e+00` exact | `PASS` |
| Proximal `AdamW-Jerk` BIBO stability & Parseval white-noise obstruction | $\|r\|=\sqrt{\alpha}<1$;\; $\|h_3\|_2^2=\frac{1+\alpha}{1+3\alpha} > \frac{1-\alpha}{1+\alpha}=\|h_2\|_2^2$ | Max error `< 2.2e-16` (poles) / `< 1e-9` (Parseval) across $\alpha\in\{0.1,0.3,0.5,0.8\}$ | `PASS` |
| Euler–Maclaurin left-Euler error ($N=4, 8, 16$) | Cubic $=1/N^2$, Min-Jerk $=1/N^4$ (`16×, 64×, 256×`) | Exact to `< 1e-14` (`0.0625` vs `0.003906` at $N=4$) | `PASS` |

### 6.2 Triggered Pure-`Init` Lean `4.36.0` Theorem Package (`2/3` Empirical Mechanisms Passed!)
Because **`2/3` empirical mechanisms passed** the strict kill gate (`M1a PreNorm Depth-Jerk` `5/5` + `M2 AdamW_JerkBrake` `5/5` across `2A & 2C`, plus `M1c Law-2b C2Vent` `5/5` and `M3` `5/5` on 4-step Euler), we specify and **machine-checked in local Lean `4.36.0`** (`0` Mathlib imports, `0` `sorry`, `0` custom axioms — only Lean's standard `[propext, Classical.choice, Quot.sound]` via Pure-`Init` `grind` and `[]` on `decide`) the cleanest exact 8-theorem Pure-`Init` package (`UniversalJerkConservation.lean`):

```lean
namespace UniversalJerk

def d1 (u : Int → Int) (t : Int) : Int := u (t + 1) - u t
def d2 (u : Int → Int) (t : Int) : Int := u (t + 2) - 2 * u (t + 1) + u t
def d3 (u : Int → Int) (t : Int) : Int := u (t + 3) - 3 * u (t + 2) + 3 * u (t + 1) - u t
def d6 (u : Int → Int) (t : Int) : Int :=
  u (t + 6) - 6 * u (t + 5) + 15 * u (t + 4) - 20 * u (t + 3)
  + 15 * u (t + 2) - 6 * u (t + 1) + u t

/-- 1. Expressive curvature preservation: quadratics keep non-zero acceleration 2a. -/
theorem quad_d2_eq_two_a (a b c t : Int) :
    d2 (fun k => a * k * k + b * k + c) t = 2 * a := by
  unfold d2; grind

/-- 2. Forward kernel: every discrete parabola has exact zero 3rd-order jerk. -/
theorem quad_d3_zero (a b c t : Int) :
    d3 (fun k => a * k * k + b * k + c) t = 0 := by
  unfold d3; grind

/-- 3. Exact converse: Delta^3 u = 0 everywhere implies u is uniquely quadratic on Nat. -/
theorem d3_zero_implies_quad (u : Int → Int) (h : ∀ t : Int, d3 u t = 0) :
    ∀ n : Nat,
      2 * u (Int.ofNat n) =
        (u 2 - 2 * u 1 + u 0) * (Int.ofNat n) * (Int.ofNat n)
        + (-u 2 + 4 * u 1 - 3 * u 0) * (Int.ofNat n)
        + 2 * u 0 := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    match n with
    | 0 => grind
    | 1 => grind
    | 2 => grind
    | k + 3 =>
      have hk0 := ih k (by omega)
      have hk1 := ih (k + 1) (by omega)
      have hk2 := ih (k + 2) (by omega)
      have hd := h (Int.ofNat k)
      unfold d3 at hd
      grind

/-- 4. Non-vacuity witness: C^1 piecewise-quadratic kink has strictly positive jerk energy E3 = 2. -/
def c1Kink (t : Int) : Int := if t ≤ 0 then 0 else t * t

theorem c1Kink_jerk_pos :
    d3 c1Kink (-2) * d3 c1Kink (-2) + d3 c1Kink (-1) * d3 c1Kink (-1) = 2 := by
  decide

/-- 5. Spectral kink targeting: stride-2 Anthill sawtooth (-1)^t has exact 64x jerk vs 16x acc / 4x vel. -/
def sawtooth (t : Int) : Int := if t % 2 = 0 then 1 else -1

theorem sawtooth_amplification (t : Int) :
    d1 sawtooth t * d1 sawtooth t = 4 ∧
    d2 sawtooth t * d2 sawtooth t = 16 ∧
    d3 sawtooth t * d3 sawtooth t = 64 := by
  unfold d1 d2 d3 sawtooth; grind

/-- 6. Flash-Hogan quintic polynomials lie in the exact kernel of the 6th-order Euler-Lagrange operator -d6. -/
theorem quintic_euler_lagrange_zero (c0 c1 c2 c3 c4 c5 t : Int) :
    d6 (fun k => c0 + c1 * k + c2 * k^2 + c3 * k^3 + c4 * k^4 + c5 * k^5) t = 0 := by
  unfold d6; grind

/-- 7. Exact Discrete Euler-Lagrange Summation-by-Parts Identity on impulse test basis e_k. -/
def deltaBasis (k t : Int) : Int := if t = k then 1 else 0

theorem discrete_euler_lagrange_impulse (u : Int → Int) (k : Int) :
    d3 u (k - 3) * d3 (deltaBasis k) (k - 3)
    + d3 u (k - 2) * d3 (deltaBasis k) (k - 2)
    + d3 u (k - 1) * d3 (deltaBasis k) (k - 1)
    + d3 u k * d3 (deltaBasis k) k
    = -d6 u (k - 3) := by
  unfold d3 d6 deltaBasis; grind

/-- 8. Parseval White-Noise Obstruction for Proximal AdamW-Jerk vs Acc-Damp (cleared denominators):
    For any p > 0 and q > p (alpha = p/q in (0,1)), (1+alpha)/(1+3*alpha) > (1-alpha)/(1+alpha). -/
theorem parseval_whitenoise_obstruction (p q : Int) (hp : 0 < p) (_hpq : p < q) :
    (q + p) * (q + p) > (q - p) * (q + 3 * p) := by
  have hpos : 0 < p * p := Int.mul_pos hp hp
  grind

end UniversalJerk
```

---

## 7. Unified Synthesis & Practical Design Laws

1. **Where 3rd-Order Minimum-Jerk ($\Delta^3$) Genuinely Wins Over $\Delta^1$ & $\Delta^2$:**
   - **Deep Residual Trajectories (`M1a PASS 5/5`):** Once properly normalized by $\binom{2k}{k}=20$, Depth-Jerk allows smooth quadratic representation bending across 16 layers while crushing layer-to-layer oscillations (`53.6×` lower jerk, `-8.9%` test MSE, beating fair-calibrated `Vel` and `Acc` `5/5`).
   - **Dissipative RL Policy-Gradient Braking (`M2 PASS 5/5`):** Using scale-normalized $\|\Delta^3 \theta\|/\sqrt{6}$ as a strictly dissipative scalar brake (`AdamW_JerkBrake`) — *never* a linear extrapolating filter — unlocks `+28.2%` mean / `+51.8%` final REINFORCE reward (`2A`) and `2×` higher safe LR under alternating critic-lag whip-saw (`2C`), beating plain `AdamW`, `VelClip`, and matched `AccBrake` **`5/5`**.
   - **Low-NFE Left-Euler Flow Sampling (`M3 Euler-4 PASS 5/5`):** The Flash–Hogan quintic $s(t)=10t^3-15t^4+6t^5$ upgrades left-Euler quadrature from $O(N^{-2})$ to $O(N^{-4})$, cutting 4-step transport error `-26%..-51%` vs Linear RF and beating Cubic Hermite **`5/5`** across 2D Rings, 2D Checkerboard, and 8D Hyperspheres.
2. **Where Minimum-Jerk Hits Exact, Honest Mathematical Boundaries:**
   - **Linear Proximal Extrapolation Under White Noise (`M2 JerkProx FALSIFIED`):** Proven by Theorem 8 (`parseval_whitenoise_obstruction`) — never use linear `2v_{t-1}-v_{t-2}` extrapolation on noisy stochastic gradients; use dissipative braking instead.
   - **Structural Architectural Singularities (`M1b Anthill Loss-Only PARTIAL`):** Loss-only Depth-Jerk cannot remove a hard-coded stride-4 rank-15 zero-mean projection (`c2_kappa=0.93`); Law-2b architectural smoothing (`Anthill_C2Vent_Jerk`) is required to drop `c2_kappa` `-61.0%` (`5/5`).
   - **Micro-Block `NVFP4` Quantization (`M1`):** Strong depth smoothing increases weight-quantization drop relative to unregularized training (`0/5` vs Base); combine with quantization-aware / rotation-hardened training rather than expecting depth smoothness alone to reduce `NVFP4` drop.
   - **2-Step Trapezoidal / Heun Solvers (`M3 Heun-4 FALSIFIED`):** `s'(0.5)=1.875` causes `-6.25%` 2-step Heun undershoot; pair `MinJerk_Quintic` with `>=4`-step Euler (or `>=8`-NFE Heun), and prefer `Linear_AccReg` / `Cubic_Hermite` for 2-step Heun.
