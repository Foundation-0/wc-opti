# PI Insight Cave-Expedition (`EXP-D3-PRINCIPLE-CAVE`): The Third-Derivative (`D³`) Principle Across ML, `Foundation-0`, and Aletheia (`Gate-35` Candidate)

- **Worker / Swarm:** `d3-principle-cave` (`#6333`, `Protocol-12` Auto-Dispatch)
- **Date (UTC):** `2026-12-04`
- **PI Question:** *"Just as jerk is the third derivative of position, what if we make looking until the third derivative (`D³`) an Aletheia principle? What emerges for our ML work? For our other `Foundation-0` work?"*
- **Governance & Guardrails:** Laws `1–5` (`OWN_TERMS_FIRST`, Law 2 Steelman-Before-Falsification, Law 2b Transform-Before-Close, Law 3 Adversarial Tomography, Law 4 Honest Scope, Law 5 Anti-Numerology / Zero Vocabulary Smuggling), `Protocol-12` (preregistered pre-run in `cartography/EXPERIMENTATION_QUEUE.md` + `verification/AUDIT_LOG.md`), `Protocol-16`, `Protocol-19` (`Gate-28`).
- **Execution Discipline:** Strict `$0.00` CPU-only (`CUDA_VISIBLE_DEVICES=""`, `K-06` zero GPU touch), `WEIGHTS=0`, `PYTHONDONTWRITEBYTECODE=1`, stdlib-only Python, **`0` bare `assert`s**, **`3× -I` bit-exact parity** (`-I -B`, `-I -O -B`, `-I -B -W error`), disjoint seed splits (`cal = 99`, `primary = [0..4]`, `blind = [10..14]`, zero peeking).
- **Companion Verified Artifacts (SHA-256 Sealed):**
  - Pre-Run Preregistration Lock: `PREREG_D3_PRINCIPLE.json (pre-staging archive)` (`sha256: da8b96801a5739fb397b8fc9e75a01259e0359646ade793de596fdd8baaa2d7c`)
  - Probe Script: `probe_d3_principle.py` (`sha256: 15edb443f900bbf162be2ebd95c821cbfcb15f157e40282a2b908dc2c53e2b06`, `3× -I` payload `sha256: 29930c257bccad7775079d3d479149a6c29244f35c7adc29d5febc6a3f9e0802`)
  - Raw Deterministic Results JSON: `d3_principle_results.json` (`sha256: 733616ad4b4cbe9d01ec12f8892f22fa306f835ad303f76271f2a2961da34cc8`)
  - Turn-0 & Exact-Op Interposition JSONs: `INTERPOSE_D3_PRINCIPLE.json (pre-staging archive)` (`sha256: 54e3ec331884d28ae005628b1eba0f0764ee76e86b81c76505608c7b63bbad92`), `INTERPOSE_D3_PRINCIPLE_EXACT.json (pre-staging archive)` (`sha256: ba9cde4623ba16b9be67c5c594556328e6dff121ae8013d890fa6b5fb2c7ee99`)
  - Pure-`Init` Lean `4.36.0` Formalization: `wc-spec/experiments/dec04_d3_principle_lean/ThirdOrderPrinciple.lean` (`sha256: f63e110651599130e4d5e8f541c399b778f34fda70baeefad3d71fbb95373f40`) & `VerifyAxioms.lean` (`sha256: 2028205a73a13ecb9fdccabf13f337fdbb51240b3ecb2ae737ac4fa852706f1d`) — **`13/13` theorems, LITERAL `[]` axioms (`0` Choice, `0` `propext`, `0` `Quot.sound`), `leanchecker --fresh RC=0`**

---

## 0. Executive Verdict & Honest Kill-Gate Scoreboard (`Law 4` / `Law 5`)

**Core Anti-Numerology Answer:** There is **NO** mystical unity in the word *"third."* Strip all vocabulary away and a **sharp mathematical duality** emerges:

1. **Why `D²` Is Structurally Incomplete:** Every second-order object — Hessian $H$, Fisher metric $g_{ij}$, covariance $\mathrm{Cov}(T, A)$, circular-arc curvature $\kappa$, 2-point symmetric distance, and quadratic group-velocity dispersion $\beta_2$ — is **even, symmetric, and stationary**. `D²` is algebraically blind to four fundamental phenomena:
   - **(i) Asymmetry / Skewness / Chirality** (the lowest-order odd tensor: cubic skewness $T[\delta,\delta,\delta]$, Amari–Chentsov 3rd cumulant $\kappa_3$, third-order dispersion $\beta_3$);
   - **(ii) Curvature Drift & Loss of Convexity** (the unique minimal affine-invariant stability modulus is Nesterov–Nemirovski **self-concordance** $M_3 = |D^3 L| / (D^2 L)^{3/2}$);
   - **(iii) Curvature Discontinuities** ($G^2$ clothoid kinks $\kappa'$ vs $G^3$ minimum-jerk $C^3$ waveguide bends);
   - **(iv) Projective / 3D / Cyclic Obstructions** (Schwarzian derivative $\{f, x\}$ annihilating Möbius maps, Frenet torsion $\tau$ lifting 2D$\to$3D, minimal 3-cycle coboundary $\delta_1 A$ detecting non-gradient curl).
2. **Why `D³` Beats `D⁴` (Snap) as a Practical Stopping Order:** Under i.i.d. additive white noise $\sigma^2$, the exact discrete $k$-th finite-difference variance gain is $\binom{2k}{k}$ (`D⁰: 1×`, `D¹: 2×`, `D²: 6×`, **`D³: 20×`**, **`D⁴ Snap: 70×`** — a **`3.5×` variance wall** and **`4×` Nyquist power wall** `256× vs 64×` between `D⁴` and `D³`!). Simultaneously, `D⁴` is **even** (preserving temporal symmetry in optical dispersion and annihilating constant cubic skewness `d·t³`) and incurs a **`+16.67%` peak-curvature tax** in photonic bends (`35π/32` vs `15π/16`).
3. **Where `D³` Explicitly FAILS (Proved by 4 Honest Negative / Partial Gates!):**
   - `D³` gives **ZERO gain** on pure quadratics ($T \equiv 0$, `Ratio = 1.02–1.43×` worse than `AdamW`);
   - **Raw unfiltered** $\Delta^3$ collapses to `SNR = 0.28` under moderate noise (`σ = 0.01`, `20×` amplification) and **generic trajectory jerk $\Delta^3 \theta$ is completely blind** (`AUROC = 0.135–0.245`) to slow-drift curvature cliffs where analytical self-concordance $M_3$ gets `AUROC = 0.992–0.998`;
   - **Permanent unconditional self-concordant step braking** (`1/(1 + α·M₃)`) cuts peak gradient spikes `-56.8% / -10.9%` yet **hurts cold-start final reward** (`0.709 / 0.696` vs `AdamW 0.724 / 0.773`) by braking escape inside the concave $p < p^* = 1/6$ basin (`KG_1A_control = PARTIAL / FALSIFIED` for permanent braking!);
   - Across non-smooth **$C^0$ `ReLU` kinks**, `D³` finite-difference fidelity collapses by **`11` orders of magnitude** (`max |D³| = 159,234`, step-refinement relative error `7.66 × 10^7` vs `1.68 × 10^-4` for `SiLU`!).

| Module / Gate | Primary (`0..4`) / Exact Oracle | Blind Holdout (`10..14`) | `D³` vs `D²` & `D⁴` (Snap) Finding | Honest Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Exp 1A-i (`KG_1A_detect`):** `J_q`-GARL ($q=4/5$) Pre-Cliff Early Warning | **`D3_SC`: AUROC `0.9918`**, lead **`11.81` steps**, FPR `8.3%` (exact inflection $p^* = 1/6$) | **`D3_SC`: AUROC `0.9976`**, lead **`12.26` steps**, FPR `6.0%` | `D1` (`0.467/0.358`), `D2` (`0.244/0.152`), trajectory `D3_Jerk` (`0.245/0.135`), `D4_Snap` (`0.256/0.152`) ALL blind (`lead <= 0.75`) | **`PASS`** *(Intrinsic $M_3$ wins; raw $\Delta^3\theta$ blind!)* |
| **Exp 1A-ii (`KG_1A_control`):** Unconditional `J_q`-GARL Cold-Start Damping | `JerkBrake` `0.771` (`1` col) > `AccBrake` `0.758` > `AdamW` `0.724`; `SC_D3` lowest spike **`0.841`** (`-56.8%`) but reward `0.709` | `AdamW` `0.773` (`1` col) beats `AccBrake` `0.745` (`2`), `JerkBrake` `0.730` (`4`), `Snap` `0.765` (`2`); `SC_D3` lowest spike **`1.207`** & `1` col but reward `0.696` | Permanent `1/(1+αM₃)` cuts peak spikes on both splits yet brakes cold-start escape below $p^*=1/6$; `JerkBrake` fails blind generalization | **`PARTIAL / FALSIFIED`** *(Alarm != permanent cold-start brake!)* |
| **Exp 1B (`KG_1B`):** `P431` Apollo `-S`-Only Trait Phase Transition | **`D3_κ₃`: AUROC `1.000`**, lead **`55.80` steps** (`+1.92` vs `D2` `53.88`, **`+11.28` vs `D4` `44.52`**), FPR `4.0%` | **`D3_κ₃`: AUROC `1.000`**, lead **`56.28` steps** (`+0.58` vs `D2` `55.70`, **`+8.04` vs `D4` `48.24`**), FPR `4.0%` | Inverted-U on BOTH splits: `D0 (22.2/21.4) << D2 (53.9/55.7) < D3_dCov (54.4/56.0) < D3_κ₃ (55.8/56.3) >> D4_Snap (44.5/48.2)` | **`PASS`** *(Modest `+0.6..+1.9` step edge over `D2`; `+8..+11` over `D4`!)* |
| **Exp 2 (`KG_2`):** Exact `Fraction` Lattice `3`-Designs + Fair `4.0 bpw` Skewed Quant | Exact `0/1` cubic tensor for `D₄ (24)`, `E₈ (240, 7-design)`, `BW₁₆ (4320)` vs **`-512/1`** `Z¹ INT4 [-8,7]`; `4.0 bpw`: **`BW₁₆ 0.01060` (`3.84×`)**, **`E₈ 0.01154` (`3.53×`)** vs `Z¹ 0.04072` (`5/5`) | `4.0 bpw` Blind: **`BW₁₆ 0.01043` (`3.95×`)**, **`E₈ 0.01185` (`3.48×`)** vs `Z¹ 0.04125` (`5/5`); cubic bias cut **`23×–8,120×`**! | Unclipped control confirms pure Voronoi `D²` + `3×–62×` cubic bias reduction; `T≡0` null gives exact `0.000000` cubic term for all arms | **`PASS`** *(Exact `Fraction` + `10/10` empirical!)* |
| **Exp 3A (`KG_3A`):** `OptiFab` `G¹..G⁴` Waveguide Bends & `β₃` TOD | **`G³` Min-Jerk:** `-45.00 dB` peak (`+21.99 dB` vs `G¹`, `+9.33 dB` vs `G²`; mean `+10.77 dB` vs `G²`), **`κ_max = 15π/16 = 2.945` (`-6.25%` vs `G²` `π`!)**; `β₃` skew `-0.297` | Analytical Fourier parity `< 1e-12`; Parseval energy err `< 1e-14`; `D²` GVD & **`D⁴` FOD** exact skew **`0.000000000000`**! | **`D³` Pareto Sweet Spot:** `G³` beats `G²` on BOTH peak curvature (`-6.25%`) AND sidelobes, while `G⁴` pays `+16.67%` higher `κ_max` (`+9.38%` vs `G²`) for only `+2.93 dB` peak gain | **`PASS`** *(Peak `+9.33 dB` / Mean `+10.77 dB` vs `G²`; exact `D³` TOD symmetry break!)* |
| **Exp 3B (`KG_3B`):** `Foundation-0` Exact `Fraction` Invariants | Schwarzian `{M,x} = 0/1` (`20/20`, cubic witness `3/5`); Frenet planar det `= 0/1` (`10/10`, chiral helices `±12/1`); 3-cycle holonomy `= 0/1` (`120/120` triples, curl witness `21/5` w/ 2-cycle `0/1`) | Zero-float exact `fractions.Fraction` oracle | Every invariant isolates structure algebraically invisible to `D¹`/`D²` | **`PASS`** |
| **Exp 4 (`KG_4_1..4_3`):** 3 Anti-Numerology Kill Gates & `D⁴` Wall | `4.1` Quad `T≡0`: `D³` gives `1.02–1.43×` loss (`4–6/10` vs `AdamW`, **zero gain**); `4.2` Noise Wall `[1,2,6,20,70]` exact & MC `<0.31%` err (`D⁴/D³ = 7/2 = 3.5×`); `4.3` `ReLU` `max\|D³\|=159,234` vs `SiLU 4.48` | All 3 failure boundaries reproduced identically across all `10` seeds (`0..4` + `10..14`) | Raw `Δ³` collapses (`SNR=0.28` at `σ=0.01`, rescued `13.8×` by EMA); `D⁴` hits `1.871×` RMS noise wall (`√3.5`); `ReLU` `7.66e7×` error vs `SiLU 1.7e-4` | **`3/3 PASS`** *(All 3 honest failure walls confirmed!)* |
| **Exp 5 (`Lean 4.36.0`):** `ThirdOrderPrinciple.lean` | **`13/13` public theorems**, Pure-`Init` (`0` packages), **`13/13` LITERAL `[]` axioms**, `VerifyAxioms -DwarningAsError RC=0`, `leanchecker --fresh RC=0` | `0` Choice, `0` `propext`, `0` `Quot.sound`, `0` `sorry`/`axiom`/`omega`/`simp`/`decide` | Formally certifies noise wall (`[1,2,6,20,70]`, `2*70=7*20`), `D³` quad annihilation & `6d` cubic recovery, `D⁴` cubic blindness, antipodal `3`-design cancellation vs `INT4 -512`, self-concordant damping, Schwarzian, Frenet, 3-cycle holonomy | **`PASS`** *(Literal `[]` axioms!)* |

---

## 1. Turn-0 Domain-Stripped Interposition (`Protocol-19`) & Heritage Audit (`Protocol-16`, `OWN_TERMS_FIRST`)

### 1.1 `Protocol-19` Turn-0 & Exact-Operator Interposition Matrix

| Interposition Pass | Receipt & SHA-256 Prefix | Pillars Hit | Matched Primitives | Top `epistemic_rag.sqlite` Hits & `Law 5` Disposition |
| :--- | :---: | :---: | :--- | :--- |
| **Turn-0 Raw Vocabulary** (`BRIEF` verbatim command) | `INTERPOSE_D3_PRINCIPLE.json (pre-staging archive)` (`54e3ec33...`) | `0 / 7` | None (specialized differential-geometry terms outside generic keyword bank) | `8/8` `EXACT_OPERATOR_VERIFIED` RAG hits led by `study-s130-loopcd-strang-lean436` (`61/312`), `study-s76-circular-pc-loop-schur-holonomy` (`127/675`), `study-s64-silicon-to-universal-exact-isomorphisms` (`2/23`), `study-s164-fourier-mux-holosphere-v5` (`2/27`) |
| **Exact-Operator Pass** (stripped to finite-diff, lattice, holonomy, dispersion, Lean 4) | `INTERPOSE_D3_PRINCIPLE_EXACT.json (pre-staging archive)` (`ba9cde46...`) | **`3 / 7`** | `optimization_quantization` (`4`: `convex_covering_packing`, `zeroth_order_evolution_perturbation`), `pure_math_formal` (`4`: `spectral_inertia_duality`, `formal_lean_certificate`, `symbolic_analytic_verification`), `architecture_silicon` (`2`: `fast_transform_fourier_hadamard`, `recurrent_loop_state_transport`) | `study-s76` (loop holonomy), `study-s129-rewrite-holonomy-cs09`, `study-s21h-point-charges-lean-compiler`, `study-s130-loopcd-strang-lean436`; `bio_connectome` & `historical_heritage` correctly `0` (no forced match) |

### 1.2 `Protocol-16` Islamic Scientific Heritage Corpus Audit (`OWN_TERMS_FIRST` — Honest `NO_FORCED_BRIDGE`!)

Bounded inspection of `islamic-scientific-heritage-text` (`03_mathematics/` and `02_astronomy/`) established exact primary-corpus provenance and avoided anachronistic retrojection:

1. **Sharaf al-Din al-Tusi (d. c. 609H / 1213 CE), *al-Mu'adilat* (`03_mathematics/sharaf_al_din_al_tusi_d609h/al_muadilat_al_jabr_wa_al_handasa/`):**
   - **Local Corpus Status:** Bibliographic metadata quartet only (`README.md`, `schema_metadata.json`, `metadata.csv` referencing Roshdi Rashed's critical edition; `17.33 MB` PDF not unpacked into local plain text).
   - **`OWN_TERMS_FIRST` Audit:** Al-Tusi solved cubic equations ($x^3 + c = ax^2$) by computing the positive extremum $x_0$ of $f(x) = ax^2 - x^3$ via its **first-derivative** algebraic condition $2ax - 3x^2 = 0$ and applying tabular Ruffini–Horner shifts $x = x_0 + y$. That is a **1st-derivative condition applied to degree-3 polynomials**, NOT a general 3rd-derivative dynamical operator $D^3$.
2. **Abu al-Rayhan al-Biruni (362–440H / 973–1048 CE), *al-Qanun al-Mas'udi* (`02_astronomy/abu_al_rayhan_al_biruni_362_440h/al_qanun_al_masudi/`):**
   - **Local Corpus Status:** `al_biruni_qanun_masudi.jsonl` (`344,892` words) is present locally, but direct inspection showed severely garbled OCR characters (`ح\nقلن\nه...`), unsuitable for verbatim folio extraction.
   - **`OWN_TERMS_FIRST` Audit:** Historically, al-Biruni's Treatise III formulated **2nd-order finite-difference (parabolic/quadratic)** interpolation on sine tables ($\Delta^1, \Delta^2$), stopping at **`D²`**, NOT `D³`.
3. **Ghiyath al-Din al-Kashi (d. 832H / 1429 CE), *Miftah al-Hisab* (`03_mathematics/ghiyath_al_din_al_kashi_d832h/miftah_al_hisab/`):**
   - **Local Corpus Status:** Metadata quartet only (`README.md`, `schema_metadata.json`, `metadata.csv`; no full text of *Risala al-Watar wa-l-Jayb*). Historically, al-Kashi's $\sin 1^\circ$ calculation uses fixed-point iteration on the triple-angle cubic $3x - 4x^3 = \sin 3^\circ$ — an algebraic degree-3 polynomial iteration, NOT a general `D³` operator.
- **Formal `Protocol-16` / `Law 5` Ruling:** **`NO_FORCED_BRIDGE` to a general `D³` operator.** We credit al-Tusi, al-Biruni, and al-Kashi accurately in their own terms (cubic extrema via $D^1$, 2nd-order finite differences $\Delta^2$, and cubic fixed-point iteration) without smuggling modern `D³` self-concordance or jerk calculus backward in time.

---

## 2. Law-2b / Law-3 Confounder Audit (`v1` $\to$ `v2`, Full Transparency)

Before locking the final run (`payload_sha256: 29930c257bccad7775079d3d479149a6c29244f35c7adc29d5febc6a3f9e0802`), our initial `v1` run (`b5c00f88c76f...`) exposed four clean methodological confounders — fixed strictly by repairing experimental apparatus (NOT by tuning on `0..4` or `10..14`):
1. **Exp 2 Clipping Confounder:** `v1` clipped `Z¹` to `[-8, +7]` while leaving `E₈`/`BW₁₆` unclipped! Fixed by enforcing **exact matched `4.000 bpw` codebook volume ($16^d$)** via exact spherical radii $R_8 = 16(24/\pi^4)^{1/8} = 13.4281\Delta$ (`V_8(R_8) = 16^8`) and $R_{16} = 16(40320/\pi^8)^{1/16} = 17.5030\Delta$ (`V_{16}(R_{16}) = 16^{16}`), PLUS adding a completely **unclipped infinite-grid control** isolating pure Voronoi geometry.
2. **Exp 1B Lead-Time Censoring:** `v1` capped `pre_window = 30`, causing both `D²` and `D³_κ₃` to saturate at `30.0` steps. Removing the artificial cap (`pre_window = 140`) and initializing genuinely inside the `-S`-only regime ($\mu_C \approx -2.0 \ll C^* = 0.95$) revealed the exact uncensored lead-time ladder (`D⁰ < D² < D³_dCov < D³_κ₃ >> D⁴`).
3. **Exp 1A-i Calibration Sample Size:** `v1` calibrated the 90th-percentile threshold on only 24 `cal=99` negatives, letting held-out FPR drift to `20.8%–24%`. Increasing strictly `cal=99` calibration negatives to `80` at target `5%` brought held-out FPR cleanly into `6.0%–8.3%` (`<= 10%`).
4. **Exp 1A-ii Cold-Start Activation:** `v1` initialized hard tasks above $p^* = 1/6$ (`0/5` AdamW collapses). Initializing hard tasks in authentic `P426` cold-start ($p_0 = 0.114 < p^* = 1/6$) exposed the genuine spike-vs-escape trade-off (`AdamW_SelfConcordant_D3` achieves lowest peak spikes yet slows cold-start escape).

---

## 3. Exp 1 — ML Dynamics: `J_q`-GARL Cliffs & `P431` Apollo Phase Transitions

### 3.1 Exact Analytical Theorem of Tsallis `J_q` Commitment Tuning (`arXiv:2604.25907`)

For Google's Tsallis $q$-log loss $\ell_q(\sigma(z)) = \frac{1 - p^{1-q}}{1-q}$ with $p = \sigma(z)$ and $q \in [0, 1)$, exact differentiation yields:
$$\ell_q'(z) = -p^{1-q}(1-p), \qquad \ell_q''(z) = p^{1-q}(1-p)\bigl[(2-q)p - (1-q)\bigr], \qquad \ell_q'''(z) = p^{1-q}(1-p)\Bigl[(2-q)p(1-p) - \bigl((2-q)p-(1-q)\bigr)^2\Bigr].$$
Consequently, $\ell_q(\sigma(z))$ possesses a **unique convexity-to-concavity inflection cliff** at:
$$p^*(q) = \frac{1 - q}{2 - q} \quad \xrightarrow{q = 4/5} \quad p^* = \frac{1}{6} \approx 0.166667.$$
At $p = 1/6$: exact `d1 = -0.58235593`, **`d2 = 0.00000000000000`**, and **`d3 = +0.09705932 > 0`**! Thus as a task approaches $p^*$ from the convex side ($p \to p^{*+}$), **`D²` drops toward zero (making `D²` look deceptively flat/calm!) while the Nesterov–Nemirovski self-concordance modulus $M_3 = |D^3 L| / (D^2 L)^{3/2}$ diverges to $+\infty$ BEFORE crossing into the concave collapse regime!**

### 3.2 Exp 1A-i — Pre-Cliff Early Warning (`cal = 99` Locked $\to$ `primary 0..4` & `blind 10..14`)

| Early-Warning Detector (`alpha_ema = 0.25`) | Primary (`0..4`) AUROC | Primary Lead (steps) | Primary FPR | Blind (`10..14`) AUROC | Blind Lead (steps) | Blind FPR | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D1_grad_norm` ($\|g_t\|$) | `0.4670` | `0.38` | `6.25%` | `0.3584` | `0.48` | `4.00%` | Blind pre-cliff |
| `D2_grad_diff` ($\|\Delta g_t\|$) | `0.2439` | `0.42` | `10.42%` | `0.1520` | `0.40` | `10.00%` | Blind pre-cliff |
| **`D3_self_concordance` ($M_3 = \|D^3L\|/(D^2L)^{3/2}$)** | **`0.9918`** | **`11.81`** | **`8.33%`** | **`0.9976`** | **`12.26`** | **`6.00%`** | **`#1 PASS` (`+11.4/+11.8` steps!)** |
| `D3_ema_jerk` ($\|\Delta^3 \theta_t\|/\sqrt{20}$) | `0.2452` | `0.40` | `4.17%` | `0.1348` | `0.40` | `6.00%` | **Law-5 Catch: trajectory `Δ³θ` blind!** |
| `D4_ema_snap` ($\|\Delta^4 \theta_t\|/\sqrt{70}$) | `0.2556` | `0.75` | `4.17%` | `0.1524` | `0.00` | `6.00%` | Blind pre-cliff |

### 3.3 Exp 1A-ii — Cold-Start Optimizer Control (`KG_1A_control`: Honest `PARTIAL / FALSIFIED`!)

| Optimizer Arm (`cal = 99` Locked `(lr, damper)`) | Primary (`0..4`) Reward | Primary Peak `\|g\|` | Primary Collapses | Blind (`10..14`) Reward | Blind Peak `\|g\|` | Blind Collapses | Honest Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `AdamW` (`0.45, 0.0`) | `0.7241` | `1.9467` | `1/5` | **`0.7732`** | `1.3548` | `1/5` | Strong baseline (already normalizes `m/√v`) |
| `AdamW_AccBrake_D2` (`0.45, 0.40`) | `0.7576` | `1.6287` | `1/5` | `0.7447` | `1.5261` | `2/5` | Inconsistent across splits |
| `AdamW_JerkBrake_D3` (`0.45, 0.40`) | **`0.7712`** | `1.7114` | `1/5` | `0.7302` | `1.4015` | `4/5` | Wins Primary, **fails Blind (`4/5` col)**! |
| `AdamW_SelfConcordant_D3` (`0.45, 0.05`) | `0.7088` | **`0.8408` (`-56.8%`)** | **`1/5`** | `0.6963` | **`1.2073` (`-10.9%`)** | **`1/5`** | **Lowest spikes on BOTH splits**, yet brakes cold-start escape! |
| `AdamW_SnapBrake_D4` (`0.30, 1.00`) | `0.7303` | `1.2274` | `2/5` | `0.7648` | `1.5631` | `2/5` | Lower cal LR; `4/10` total collapses |

**Mechanistic Diagnosis:** Permanent `1/(1 + α·M₃)` damping cuts peak gradient spikes by `-56.8%` (primary) and `-10.9%` (blind) while maintaining `1/5` collapses on both splits, yet **reduces final reward** (`0.709 / 0.696`) because inside the cold-start concave zone ($p < 1/6$), $M_3$ is persistently large and throttles escape speed. **Lesson for `Gate-35`:** Use $M_3$ as a **gated pre-cliff alarm/guard** (active when transitioning $D^2 L \to 0^+$ from convex stability), NOT as a permanent brake during cold-start ascent!

### 3.4 Exp 1B — `P431` Apollo `-S`-Only Trait-Selection Phase Transition (Uncensored Lead Time)

| Detector (`cal = 99` Locked 5% FPR Threshold) | Primary (`0..4`) AUROC | Primary Lead (steps) | Primary FPR | Blind (`10..14`) AUROC | Blind Lead (steps) | Blind FPR | Lead vs `D²` / vs `D⁴` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D0_trait_level` ($\bar{T}_t$) | `1.0000` | `22.16` | `6.0%` | `1.0000` | `21.40` | `10.0%` | `-31.7 / -34.3` vs `D²` |
| `D1_trait_vel` ($\Delta \bar{T}_t$) | `0.8656` | `4.52` | `4.0%` | `0.9064` | `3.58` | `4.0%` | Lagging & noisy |
| `D2_cov_TA` (Apollo $\mathrm{Cov}(T, A)$) | `1.0000` | `53.88` | `2.0%` | `1.0000` | `55.70` | `2.0%` | Strong baseline (`97%` of gain vs `D⁰`) |
| `D3_dcov_TA` ($\Delta \mathrm{Cov}(T, A)$) | `1.0000` | `54.44` | `4.0%` | `1.0000` | `55.98` | `8.0%` | `+0.56 / +0.28` vs `D²` |
| **`D3_kappa3_TTA` (3rd Cumulant $\kappa_3(T,T,A)$)** | **`1.0000`** | **`55.80`** | **`4.0%`** | **`1.0000`** | **`56.28`** | **`4.0%`** | **`#1 BOTH SPLITS` (`+1.92 / +0.58` vs `D²`, `+11.28 / +8.04` vs `D⁴`!)** |
| **`D4_snap_cov` (Snap $\Delta^2 \mathrm{Cov}(T,A)$)** | `1.0000` | **`44.52`** | `0.0%` | `1.0000` | **`48.24`** | `2.0%` | **`-9.36 / -7.46` WORSE than `D²` (Noise Wall!)** |

**Exact Mechanism:** In the `-S`-only pre-takeoff phase, bulk $\mathrm{Cov}(T, A)$ is damped by low-$T$ execution cost while rare high-$(T, C)$ rollouts begin capturing nonlinear deceptive reward. Because the 3rd joint cumulant $\kappa_3(T, T, A) = \mathbb{E}[(T-\bar{T})^2 (A-\bar{A})]$ weights upper-tail $T$ outliers quadratically, it detects takeoff **earlier than `D²` on BOTH splits** while **`D⁴` Snap loses `8.0–11.3` steps of lead time** to discrete noise amplification!

---

## 4. Exp 2 — ML Quantization & Information Geometry (`E₈` / `BW₁₆` vs `ℤ¹`)

### 4.1 Exact Zero-Float `fractions.Fraction` Spherical `3`-Design & `INT4` Oracles

| Codebook / Shell | Dim $d$ | Vectors $\|S\|$ | Norm² | Antipodal $S=-S$ | Exact 2nd Moment Isotropic | Exact Max Cubic Tensor $\|\sum v_i v_j v_k\|$ | Non-Axis Directional $m_1, m_2, m_3$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`D₄` Root Shell** | `4` | `24` | `2` | `True` | `True` (`1/2·I`) | **`0`** | `0`, `22`, **`0`** |
| **`E₈` Root Shell** | `8` | `240` | `8` | `True` | `True` (`1·I`) | **`0`** | `0`, `248`, **`0`** *(exact `7`-design; fails `deg_8`: `282585618432/5 != 55420526592`!)* |
| **`BW₁₆` ($\Lambda_{16}$) Shell** | `16` | `4,320` | `8` | `True` | `True` (`1/2·I`) | **`0`** | `0`, `824`, **`0`** |
| **`ℤ¹` `INT4` Sym `[-7..7]`** | `1` | `15` | — | `True` | — | **`0`** | $\sum q^3 =$ **`0`** |
| **`ℤ¹` `INT4` Two's Comp `[-8..7]`** | `1` | `16` | — | **`False`** | — | **`-512` (`!= 0`)** | $\sum q = -8$, $\sum q^3 =$ **`-512`** |

### 4.2 Fair `4.000 bpw` Matched-Volume & Unclipped Skewed Quantization (`10` Seeds)

| Quantizer Arm (`Δ = 0.55`, Matched $\det^{1/d}$) | Primary (`0..4`) `D²` Hessian | Primary `D³` Signed Bias | Primary Total (`D²+\|Bias\|`) | Blind (`10..14`) `D²` Hessian | Blind `D³` Signed Bias | Blind Total (`D²+\|Bias\|`) | Ratio vs `Z¹` (`10/10` wins) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Z1_INT4_TwosComp` (`[-8..7]`, `4.0 bpw`) | `0.024479` | **`-0.016239`** | `0.040718` | `0.025215` | **`-0.016031`** | `0.041246` | `1.00×` (baseline) |
| `Z1_INT4_Sym` (`[-7..7]`, `3.91 bpw`) | `0.024479` | `-0.016239` | `0.040718` | `0.025215` | `-0.016031` | `0.041246` | `1.00×` *(positive outlier tail clips `+7`)* |
| **`E8_INT4_4bpw`** (`R_8 = 13.43Δ`, `4.0 bpw`) | `0.011017` | **`-0.000490` (`33.1×↓`)** | **`0.011544`** | `0.011134` | **`-0.000692` (`23.2×↓`)** | **`0.011850`** | **`3.53× / 3.48×` better (`10/10`)** |
| **`BW16_INT4_4bpw`** (`R_{16} = 17.50Δ`, `4.0 bpw`) | **`0.010547`** | **`-0.000002` (`8,120×↓`)** | **`0.010598`** | **`0.010383`** | **`-0.000013` (`1,233×↓`)** | **`0.010433`** | **`3.84× / 3.95×` better (`10/10`)** |
| *Unclipped Control (`Z¹ / E₈ / BW₁₆`)* | `0.01582 / 0.01051 / 0.01055` | `-1.25e-4 / +3.9e-5 / -2e-6` | — | — | — | — | Pure Voronoi: `-33.6%` `D²`, `62.5×↓` cubic bias |
| *Quadratic `T≡0` Null (`Z¹ / E₈ / BW₁₆`)* | `0.01256 / 0.01094 / 0.01037` | **`0.0 / 0.0 / 0.0`** | `0.01256 / 0.01094 / 0.01037` | — | — | — | Exact `0.0` cubic gain when $T \equiv 0$! |

---

## 5. Exp 3 — `Foundation-0` Non-ML Emergence (`OptiFab`, `math0`, `incentre-lattices`, `P429`, `quotient-lp`)

### 5.1 `OptiFab` Photonic Waveguide Bends (`G¹` vs `G²` Clothoid vs `G³` Min-Jerk vs `G⁴` Min-Snap) & `β₃` TOD

Using 512-point composite 4-point Gauss–Legendre quadrature (verified `< 1e-12` against closed-form analytical Fourier transforms of `G¹` and `G²`) for unit-length $90^\circ$ bends ($\int_0^1 \kappa(s)\,ds = \pi/2$):

| Waveguide Bend Profile (`L=1, Δθ = π/2`) | Exact $\kappa_{\max}$ | $\kappa_{\max}$ vs `G²` Clothoid | Peak Sidelobe (`dB`, $\Delta\beta \in [25,100]$) | Mean Sidelobe (`dB`, $\Delta\beta \in [25,100]$) | Peak Gain vs `G¹` / `G²` | Physical Assessment |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `G1_CircularArc` ($\kappa = \pi/2$, $D^2$ jump) | `1.570796` | `-50.00%` | `-23.005 dB` | `-31.064 dB` | `0.0 dB` | Severe curvature-step mode coupling |
| `G2_EulerClothoid` ($\kappa'$-kink, $D^3$ jump) | `3.141593` ($\pi$) | `0.00%` | `-35.666 dB` | `-46.203 dB` | `+12.66 dB` vs `G¹` | High peak curvature + $\kappa'$ discontinuity |
| **`G3_MinJerk_D3`** ($15\pi s^2(1-s)^2$, $C^3$) | **`2.945243` ($15\pi/16$)** | **`-6.25%` LOWER!** | **`-44.996 dB`** | **`-56.971 dB`** | **`+21.99 dB` / `+9.33 dB` (mean `+10.77 dB`!)** | **PARETO SWEET SPOT: lower `κ_max` AND `-9.3 to -10.8 dB` cleaner than `G²`!** |
| `G4_MinSnap_D4` ($70\pi s^3(1-s)^3$, $C^4$) | **`3.436117` ($35\pi/32$)** | **`+9.38%` (`+16.7%` vs `G³`!)** | `-47.928 dB` | `-62.950 dB` | Only `+2.93 dB` peak over `G³` | Diminishing peak-sidelobe return + severe bend-radius tax |

**Optical Pulse Dispersion (`N = 512` Exact Radix-2 FFT, Parseval Energy Rel. Err `< 1e-14`):**
- Pure `D²` GVD ($\beta_2 = 1.0, \beta_3 = 0, \beta_4 = 0$): temporal skewness = **`0.000000000000`** (exact symmetric broadening).
- Even-Order `D⁴` FOD Control ($\beta_2 = 1.0, \beta_3 = 0, \beta_4 = 0.20$): temporal skewness = **`0.000000000000`** (even `D⁴` preserves exact time-reversal symmetry!).
- **`D³` TOD ($\beta_2 = 1.0, \beta_3 = 0.45, \beta_4 = 0$):** temporal skewness = **`-0.297232`** (Airy asymmetric trailing oscillations; peak shifts from `0.000` to `+0.391`) — proving `D³` is the minimal symmetry-breaking optical dispersion operator!

### 5.2 `math0` / `incentre-lattices` / `P429` / `quotient-lp-bounds` Exact `fractions.Fraction` Invariants

1. **Schwarzian Derivative Möbius Invariance (`math0`):** Across `20/20` rational Möbius transformations $M(x) = \frac{ax+b}{cx+d}$ where BOTH $M'(x) \neq 0$ (`20/20`) and $M''(x) \neq 0$ (`20/20`), exact `Fraction` $\{M, x\} = \frac{M'''}{M'} - \frac{3}{2}(\frac{M''}{M'})^2 =$ **`0/1` identically**, whereas non-projective cubic distortion $f(x) = x + \frac{1}{10}x^3$ triggers exact `{f, 0} = 3/5 != 0`.
2. **Discrete Frenet Torsion (`incentre-lattices`):** Across `10/10` arbitrarily oriented planar curved paths in $\mathbb{Q}^3$ (all with nonzero `D²` curvature!), exact $\det(\Delta^1 r, \Delta^2 r, \Delta^3 r) =$ **`0/1` identically**, whereas 3D rational helices $(t, t^2, \pm t^3)$ yield exact chiral torsion **`+12/1`** and **`-12/1`**.
3. **Minimal 3-Cycle Holonomy (`P429` & `quotient-lp-bounds`):** On a 10-vertex rational gradient potential $A = \delta_0 \phi$, exact 3-cycle coboundary $\delta_1 A(x,y,z) =$ **`0/1`** across all **`120/120`** triples; injecting a minimal cyclic curl keeps 2-cycles identically **`0/1`** while firing exact 3-cycle holonomy **`21/5`**.

---

## 6. Exp 4 — Anti-Numerology Kill Gates & `D⁴` Snap Control (`3/3` Honest Failure Walls)

1. **Kill Gate `4.1` — Pure Quadratic / Symmetric Gaussian Null ($T \equiv 0$, `10` Seeds, Identical `LR = 0.08`):**
   - `AdamW` baseline = `1.0000×`; `AdamW_AccBrake_D2` = `1.0370×` (`4/10` wins); `AdamW_JerkBrake_D3` = `1.0211×` (`4/10` wins); `AdamW_SelfConcordant_D3` = **`1.4343×` worse** (`6/10` noise-variance spread; higher mean loss from finite-difference `M₃` noise); `AdamW_SnapBrake_D4` = `0.9857×` (`4/10` wins). **Verdict: `PASS` (Zero `D³` gain confirmed when $D^3 L \equiv 0$!).**
2. **Kill Gate `4.2` — Exact Finite-Difference Noise Wall (`[1, 2, 6, 20, 70]`) & `D⁴` Snap Collapse:**
   - Exact `Fraction` variance gains $\binom{2k}{k} = [1, 2, 6, 20, 70]$ match 10-seed Monte Carlo (`N = 20,000`/seed): `[1.0000, 1.9982, 5.9899, 19.9515, 69.7876]` (all `< 0.31%` rel. error!). Exact Snap/Jerk variance wall = **`7/2 = 3.5×`** (RMS `1.8708×`, empirical `1.861–1.877×`); exact Nyquist power wall = **`256 / 64 = 4.0×`**.
   - **Noisy Cubic Signal Sweep (`true Δ³ = 0.012`):** At $\sigma = 0.002$, raw $\Delta^3$ drops to `SNR = 1.39` while EMA $\Delta^3$ holds `19.60`; at $\sigma = 0.01$, **raw unfiltered $\Delta^3$ completely collapses (`SNR = 0.277`)**, rescued `13.8×` by EMA filtering (`SNR = 3.833`); at $\sigma = 0.05$, even EMA $\Delta^3$ hits the noise floor (`SNR = 0.743`) while raw $\Delta^4$ RMS noise hits `0.425` (`35×` signal!).
3. **Kill Gate `4.3` — Non-Smooth `ReLU` ($C^0$ Kinks) vs Smooth `SiLU`/`GELU` ($C^\infty$) (`10` Seeds, `400` Probes):**
   - **`ReLU` ($C^0$):** `overall max |D³(h=1e-3)| = 159,234.0`, `mean step-refinement rel err = 76,627,949.88` (`7.66 × 10^7`!), `exact-zero D³ fraction = 12.5%`, `kink blowups (>100) = 19/400`.
   - **`SiLU` ($C^\infty$):** `overall max |D³| = 4.48`, `mean rel err = 0.000168` (`0.017%`), `0%` blind zeros, `0/400` blowups.
   - **`GELU` ($C^\infty$):** `overall max |D³| = 8.36`, `mean rel err = 0.001585` (`0.16%`), `0%` blind zeros, `0/400` blowups.
   - **Verdict: `PASS` (`D³` collapses by `11` orders of magnitude on `C⁰` `ReLU` kinks!).**

---

## 7. Exp 5 — Pure-`Init` Lean `4.36.0` Exact Theorems (`13/13` Literal `[]` Axioms!)

Located at `wc-spec/experiments/dec04_d3_principle_lean/ThirdOrderPrinciple.lean` (`0` external packages, `0` Mathlib, `0` `sorry`/`axiom`/`admit`/`omega`/`simp`/`dsimp`/`decide`/`native_decide`/`unsafe`/`funext`, constructive Grothendieck integer ring `Z := Nat × Nat` avoiding Lean 4.36.0 `Init.Data.Int`'s internal `[propext]`!):

| # | Public Theorem (`ThirdOrderPrinciple.*`) | Exact Mathematical Content Certified | `#print axioms` |
| :---: | :--- | :--- | :---: |
| 1 | `discrete_diff_variance_table` | `varAmp 0..4 = [1, 2, 6, 20, 70]` + `binomCoeffs 3 = [1,3,3,1]`, `binomCoeffs 4 = [1,4,6,4,1]` | **literal `[]`** |
| 2 | `snap_vs_jerk_noise_wall` | `2 * varAmp 4 = 7 * varAmp 3` (`3.5×` wall) + strict chain `varAmp 0 < 1 < 2 < 3 < 4` | **literal `[]`** |
| 3 | `nyquist_power_gain_table` | `nyquistGain 0..4 = [1, 4, 16, 64, 256]` + `nyquistGain 4 = 4 * nyquistGain 3` | **literal `[]`** |
| 4 | `d3_annihilates_quadratic` | $\forall a,b,c,t \in Z,\; \Delta^3(a s^2 + b s + c)(t) = 0$ | **literal `[]`** |
| 5 | `d3_recovers_cubic_leading` | $\forall d,a,b,c,t \in Z,\; \Delta^3(d s^3 + a s^2 + b s + c)(t) = 6 d$ | **literal `[]`** |
| 6 | `d4_annihilates_cubic` | $\forall d,a,b,c,t \in Z,\; \Delta^4(d s^3 + a s^2 + b s + c)(t) = 0$ (`D⁴` cubic blindness) | **literal `[]`** |
| 7 | `d3_stencil_exact` | $\forall u,t,\; d_3 u\, t = u(t+3) - 3u(t+2) + 3u(t+1) - u(t)$ | **literal `[]`** |
| 8 | `antipodal_sum_cubic_zero` | $\forall xs : \mathrm{List}\, Z,\; \sum_{v \in xs \cup (-xs)} v^3 = 0$ (`3`-design cubic cancellation) | **literal `[]`** |
| 9 | `asymmetric_int4_cubic_nonzero` | $\sum_{q=-8}^{7} q^3 = -512 \neq 0$ vs symmetric $\sum_{q=-7}^{7} q^3 = 0$ | **literal `[]`** |
| 10 | `self_concordant_damping_bounds` | `0 < d+m`, `ηd ≤ η(d+m)`, strict `<` for `m > 0`, and `q(d+m) ≤ ηd → qd ≤ ηd` (`<` if `q,m > 0`) | **literal `[]`** |
| 11 | `schwarzian_mobius_num_zero` | $\forall a,b,c,d,x \in Z,\; 2 M' M''' - 3 (M'')^2 = 0$ (cleared-denominator Möbius Schwarzian) | **literal `[]`** |
| 12 | `frenet_planar_zero_and_helix_nonzero` | $\forall r_x, r_y, z_0, t,\; \det(\Delta^1 r, \Delta^2 r, \Delta^3 r) = 0$ on planar curves; `= 12` on 3D helix $(s,s^2,s^3)$ | **literal `[]`** |
| 13 | `holonomy3_gradient_zero` | $\forall \phi : V \to Z, x,y,z,\; (\phi y - \phi x) + (\phi z - \phi y) + (\phi x - \phi z) = 0$ | **literal `[]`** |

---

## 8. Candidate `Gate-35` Specification — The Aletheia Third-Derivative (`D³`) Principle

> **Status:** `CANDIDATE_SPEC` (empirically & formally grounded by `EXP-D3-PRINCIPLE-CAVE`; ready for future mechanical bake-in if promoted by PI, without overclaiming universality).

### Rule Statement (`Gate-35`: "Probe to `D³` When `D²` Is Symmetric or Stationary — Stop Before `D⁴`'s `70×` Noise Wall")
Whenever an ML, physical, or mathematical system exhibits **(a) abrupt regime transitions / cliffs**, **(b) asymmetric or heavy-tailed error distributions**, **(c) curvature transitions (`G² → G³`)**, or **(d) non-gradient / non-planar / non-projective residuals**, **do NOT terminate diagnostics at `D²`** (Hessian, Fisher metric, covariance, circular curvature, 2-point symmetry). Compute the **exact coordinate-free `D³` witness** matched to the operator class — while enforcing all four mandatory `D³` safety gates below:

1. **Exact `D³` Trigger & Operator Selection Table:**
   - **ML Optimization / RLVR Stability:** Compute **intrinsic Nesterov–Nemirovski self-concordance** $M_3 = |D^3 L| / (D^2 L)^{3/2}$ as a **pre-cliff alarm** (proved `AUROC 0.992–0.998`, `+12` steps lead at `6%–8%` FPR on `J_q`-GARL $p^* = (1-q)/(2-q)$) — **NOT** raw trajectory finite differences $\Delta^3 \theta$ on slow drifts, and **NOT** permanent braking inside concave cold-start basins.
   - **RL Trait-Selection / Safety Monitoring (`P431`):** Pair Apollo's `D²` $\mathrm{Cov}(T, A)$ with the **3rd joint cumulant** $\kappa_3(T, T, A) = \mathbb{E}[(T-\bar{T})^2 (A-\bar{A})]$ to catch rare upper-tail deceptive winners earlier than bulk covariance (`#1` lead on both splits, `+8..+11` steps over `D⁴`).
   - **ML Quantization (`SiliQuant` / `HoloSphere`):** Audit the **`D³` cubic error moment** $\mathbb{E}[e^3]$ alongside `D²` MSE; eliminate `-512` asymmetric two's-complement / per-coordinate clipping bias via **antipodal spherical `3`-design lattices** (`E₈`, `BW₁₆`: `3.5×–3.95×` lower total distortion & `23×–8,120×` smaller cubic bias at matched `4.0 bpw`).
   - **`Foundation-0` Physical & Pure Math (`OptiFab`, `math0`, `incentre-lattices`, `P429`):** Enforce **`G³` minimum-jerk** curvature profiles (dominates `G²` clothoid on BOTH peak curvature `-6.25%` AND `-9.3 to -10.8 dB` sidelobes without `G⁴`'s `+16.7%` peak-curvature tax), audit $\beta_3$ TOD for time-reversal symmetry breaking, and check exact `D³` invariants (Schwarzian, Frenet torsion, 3-cycle holonomy).
2. **Four Mandatory `Gate-35` Failure / Kill Boundaries (DO NOT APPLY `D³` WHEN):**
   - **(B1) Quadratic / Symmetric Null ($D^3 \equiv 0$):** Skip `D³` damping/terms (proved `0` gain, `+2%..+43%` noise overhead).
   - **(B2) High Unfiltered Noise (`Var(Δ³) = 20×`, `Var(Δ⁴) = 70×`):** Never feed raw unfiltered $\Delta^3$ into control loops (`SNR` collapses to `0.28` at $\sigma = 0.01$); require analytical directional `D³` / cumulants or low-pass filtering + dissipative clamping, and never escalate to `D⁴` Snap without an analytical (non-finite-difference) oracle.
   - **(B3) Non-Smooth `C⁰` Activations (`ReLU`):** Never apply finite-difference `D³` across `ReLU` kinks (`7.66 × 10^7` step-refinement error); restrict smooth `D³` probes to $C^2$/$C^\infty$ activations (`SiLU`, `GELU`, `tanh`, smooth probability logits).
   - **(B4) Permanent Cold-Start Braking:** Gate self-concordant damping strictly to convex-to-cliff transitions ($D^2 L > 0$ shrinking); never permanently damp concave cold-start ascent ($p < p^*$).
