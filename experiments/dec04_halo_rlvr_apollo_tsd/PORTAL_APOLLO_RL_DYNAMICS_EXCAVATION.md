# Portal Family P431 — Full Excavation & Independent CPU Verification of Apollo Research *RL Dynamics / Trait Selection Decomposition* (`arXiv:2612.04323v1`)

- **Worker:** `apollo-rl-cave` (Swarm `#6310`)
- **Date (UTC):** `2026-12-04`
- **Target Portal Family (`P431`):**
  1. `https://www.apolloresearch.ai/science/rl-dynamics-trait-selection-decomposition` (`HTTP 200`, `566,026 B`)
  2. `https://www.apolloresearch.ai/science/toward-a-science-of-rl-dynamics` (`HTTP 200`, `227,820 B`)
  3. `https://arxiv.org/html/2612.04323v1` + `https://arxiv.org/abs/2612.04323` (`HTTP 200`, `1,695,432 B`, `100` pages, `56` figures)
  4. `https://github.com/ApolloResearch/rl-dynamics` (**`MIT` License verified first**, `HEAD 52f5aaf2b2b4080501f7f15cc1ea65ecb3613dae`)
- **Execution & Governance:** Strict **`$0.00` CPU-only** (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, `PYTHONDONTWRITEBYTECODE=1`, `WEIGHTS=0`), **zero secrets accessed or logged**, **zero ledger edits**, **zero bare `assert`s**, **`3× -I` bit-identical parity** (`-I -B`, `-I -O -B`, `-I -B -W error`), Laws `1–5` & `Protocol-9/10/16/18/19/22/23` compliant.
- **Companion Verification Artifacts:**
  - Independent verifier: `experiments/dec04_halo_rlvr_apollo_tsd/verify_apollo_rl_dynamics.py` (`sha256: cc7f73157ddf59ab3f50d071f7a2b516df89710b04ee62a12054e158f2b96569`, `0` bare asserts, `3× -I` bit-identical raw stdout & canonical payload `sha256: a3bcd24dcee42ac6eb1fb9e7cbc8ac4bc5e1b2abc9fcd2cbe4e19c4680f4c450`)
  - Archived pre-staging Turn-0 Interposition JSON: `INTERPOSE_APOLLO_RL_DYN.json` (`sha256: 9c44a72e3c9243e805892550384053a7107d078d195957cde7b0c517bf0d8091`, `2/7` pillars, `8/8` RAG)
  - Archived pre-staging Exact-Operator Interposition JSON: `INTERPOSE_APOLLO_RL_DYN_EXACT.json` (`sha256: 9147b3e4ba08c18dde7d264218b582474f174d32ca68dc66727d337ba075a1ec`, `4/7` pillars, `8/8` RAG)

---

## §0 Executive Verdict & Headline Scoreboard (`OWN_TERMS_FIRST`, `Law 4`)

| Dimension | Verdict / Tag | Key Quantitative Result & Exact Provenance |
| :--- | :---: | :--- |
| **License & Clean-Room Status** | **`MIT` (Target Repo)** / **Quarantine `8/14` Org Siblings** | `ApolloResearch/rl-dynamics` is **`MIT`** (`THIRD_PARTY_NOTICES.md` cleanly isolates `UKGovernmentBEIS/reward-hacking-misalignment` `MIT`, `vllm`/`trl` `Apache-2.0`, `code_contests` `CC-BY-4.0`). `8/14` other `ApolloResearch` org repos (`deception-detection`, `apd`, `watcher-bin`, etc.) are `NONE`/`NOASSERTION` and remain strictly **zero-copy quarantined**. |
| **Novelty Classification (`Law 4`)** | **`N0` Theory + `N1` Systems/Empirical** (`0` `N2`) | `N0`: First-order NTK/influence gradient dot-products (`Saad-Solla 1995`, `Jacot 2018`, `Pruthi 2020`, `Malladi 2023`), Price/Fisher replicator identity (`Fisher 1930`, `Price 1970/72`), Sylvester SRHT, `k_3` KL gradient pitfall (`Tang-Munos 2025`). **`N1`:** Loss-faithful AdamW channel-momentum + KL-projected per-rollout TSD verified up to `~50B` full-param OpenAI RL ($r_0=0.69\text{–}0.86$) & Olmo-3.1-32B ($r=0.54$ vs $0.33$ best gradient-free), plus fixed-compute RL diversity scaling ($M=1\to 10$) and formal $\neg S$-only undetected-trait warning. Authors candidly concede `0` `N2` breakthroughs yet. |
| **Independent Exact-$\mathbb{Q}$ & Empirical Verification (`Law 3`)** | **`PASS` (`3× -I` Bit-Exact)** | **Exact `Fraction` (`0` float):** Sampled sum rule (`diff=0`), raw remainder (`diff=0`), exhaustive $3^G$ enumeration ($G=2,3,4$) proving exact `1/(G-1)` readout unbiasedness, exact `(G-1)/G` training attenuation (`-1/32` legacy trap), exact `+13.85%/+9.23%/+6.67%` shared-rollout $\hat{S}_t$ bias, all 4 Appendix B analytical theorems (`diff=0`), exact `1/L` KL dilution leak (`999/1000` at $L=1000$), `101×` fixed-$P_t$ AdamW counterfactual error, `3.29×` unstratified variance overestimate. |
| **Forensic Bug & Gap Audit** | **`10` Concrete Catches (`C1–C10`) + `6` `Protocol-23` PRs** | `C1` uncentered `cap=10` IS bias (`-56.5%`) & `8.47%` ESS collapse at $L=2048$ (`No-IS` `-75.7%`); `C2` SRHT SE $\sqrt{2}$ underestimation (`1.509×` empirical vs `1.414×` theory); `C3` token-1 KL `(L-1)/L` leak into $W^{\mathrm{KL}}$ + unmasked `_kl_projection_slope`; `C4` `hidden_skill_gap_terms.py:203` `-3.125%` legacy `1/G` bias; `C5` **$G_{\text{diag}}$ gauge flips sign of $W_t$** & AdamW violates both $G_{\text{diag}}$ & $O(d)$; `C6` `101×` fixed-$P_t$ counterfactual break; `C7` `98.35%` missing transverse probe drift; `C8` `3.29×` unstratified SE; `C9` `0` GitHub Actions CI + untested collector GPU path; `C10` shared-ancestry & cherry-picked EM prompt limits. |
| **4-Bridge Grand Convergence Verdict** | **`4/4` Quantitative Bridges Proved** | **(a) HALO Dec-13:** `Plant 2-Count+Ca²⁺ + AdamW-JerkBrake` eliminates **`100%`** of Tsallis $J_q$-GARL spike bursts (`0.01536→0.00000`, cures `10/10` collapses), while **`gVisor Oracle-Lock`** eliminates steady direct-selection hacking (`0.1651→0.0032`, `-99.3%` vs Raw GARL). **(b) `DetReduce-Core` Fix A (`0`-ULP):** cuts TSD bias **`117×–157×`**, cuts RMSE **`6.83×–8.47×`**, restores **`100%` ESS** (vs `8.47%` CappedIS at $L=2048$). **(c) Hodge-Curl + Kempf-Ness + `transverse-interp`:** proves **`91.20%` conformal curl (`z=+2,952σ`)** & **`67.46%` OOD symplectic curl (`z=+2,230σ`)**, exact **TSD Gauge-Sensitivity Law**, & **`98.35%` missing transverse probe drift**. **(d) `Protocol-22`:** unlocks 5 ranked `U-1..U-5` experiments led by **Zero-Drift `DetReduce-TSD` on `Gemma-4-31B` / `Qwen4-35B-A3B`**. |

---

## §1 Turn-0 & Exact-Operator Domain-Stripped Interposition (`Protocol-19` / `Law 5`)

Per `Protocol-19` (`Law 5`), domain vocabulary was stripped to raw dynamical/algebraic primitives before full excavation (`INTERPOSE_APOLLO_RL_DYN.json`), then re-run on exact extracted operators (`INTERPOSE_APOLLO_RL_DYN_EXACT.json`):

| Interposition Pass | SHA-256 (Prefix) | Pillars Hit | Matched Mathematical Primitives | Top RAG / Archive Hits (`Law 5` Audit) |
| :--- | :---: | :---: | :--- | :--- |
| **Turn-0 Stripped** (`INTERPOSE_APOLLO_RL_DYN.json`) | `9c44a72e3c92...` | `2/7` | `architecture_silicon` (`1`: `inference_only_perturbation_parallelism`), `pure_math_formal` (`1`: `spectral_inertia_duality`) | `P049` (`5/21`, Hodge/sextics), `P203` (`29/138`, `MaxRL_Data_Reuse` rollout recovery), `P260` (`121/600`, `rl-rollouts` chronological replay), `P242` (`32/175`, `Tess-4.5` delta-`.slqi`) |
| **Exact-Operator Pass** (`INTERPOSE_APOLLO_RL_DYN_EXACT.json`) | `9147b3e4ba08...` | **`4/7`** | `architecture_silicon` (`5`: `fast_transform_fourier_hadamard`, `inference_only_perturbation_parallelism`), `optimization_quantization` (`3`: `convex_covering_packing`, `ellipsoid_affine_whitening`, `asymptotic_crossover_finite_regime`), `pure_math_formal` (`2`: `spectral_inertia_duality`), `bio_connectome` (`1`: `physiological_biosignal_dynamics`) | `track-s59-exact-e8-vs-a16-hadamard-law` (`63/391`, Sylvester FWHT), `track-s156`/`s164` (`FWHT_256 x bent4`), `T7_mediterranean_african_gears_sona_gf2` (`2/13`), `T3_south_asian_prosody_grammar_kerala` (`1/8`) |

- **`Law 5` Strict `NO_FORCED_BRIDGE` Disposition:**
  - **Valid Exact-Operator Bridges:** (i) **Sylvester-order FWHT (`_sylvester_fwht_` in `gradient_sketch.py:83`)** directly shares the exact butterfly operator with `HoloSphere` `FWHT_256` & `Study S59`/`S156` (validating SRHT sketch variance & `bf16` rounding audits); (ii) **RL Rollout-Trainer Parity (`vLLM` vs `Transformers`)** directly bridges `DetReduce-Core` Fix A (`#6307`) & `P203`/`P260` RL rollout replay; (iii) **Discrete Helmholtz-Hodge Curl ($\delta_1 A \neq 0$)** & **Kempf-Ness $G_{\text{diag}}/O(d)$ Gauge** directly apply to multi-trait TSD transfer matrices and preconditioners.
  - **Rejected / `NO_FORCED_BRIDGE`:** `bio_connectome` (`Study S102` MaleCNS fly connectome — zero shared biological mechanism beyond generic graph/evolutionary vocabulary) and `Bayt al-Hikma` / `Protocol-16` (`T7` Bamana / `T3` Pingala hit strictly via the Sylvester Hadamard `GF(2)` hypercube in Apollo's SRHT sketcher, NOT via TSD's Price/Fisher decomposition — zero forced historical claim!).

---

## §2 Full Portal, Repository, Organization, HF & Author-Graph Excavation (`Protocol-9`, `Protocol-10`, `Protocol-18`)

### 2.1 Primary Target Portals (`P431`)

1. **`arXiv:2612.04323v1` (*Toward a Science of RL Dynamics: Introducing Trait Selection Decomposition*)**
   - **Submitted:** `2026-12-02 18:48:01 UTC` (`cs.LG`), `100` pages, `56` figures, `18,786 KB` source bundle.
   - **Authors (`7`):** Teun van der Weij (project lead, toy & UK AISI exps), Paul M. Schindler (mathematical framework, toy exps), Joschka Braun (UK AISI exps), Gabriel Wu (all OpenAI ~50B & GPT-5.4-mini exps), Richard Qi (all Anthropic Hacker-Opus exps), Buck Shlegeris (total covariance approach), Alexander Meinke (initial vision & v1 mathematical framework).
   - **Structure:** 9 main sections + 8 extensive Appendices (`A` research agenda, `B` full theory, `C` gradient-free estimators, `D` OpenAI results, `E` Hacker-Opus, `F` Olmo-3.1-32B open-source runs, `G` Qwen3.5-4B RL diversity scaling & $\neg S$-only ODE, `H` extensions to multi-agent/GAE/continual/latent reasoning).
2. **Blog 1 (`/science/rl-dynamics-trait-selection-decomposition`, `2026-12-03`):** Web mirror of `2612.04323v1` (identical 9 sections + Appendices A–H; parity check confirms identical headline metrics `0.69–0.86`, `0.54/0.33/0.30`, `16,384` rollouts, `64`-fold SRHT compression).
3. **Blog 2 (`/science/toward-a-science-of-rl-dynamics`, `2026-12-03`):** Short manifesto (`142` lines) by Teun van der Weij, Paul Schindler, Joschka Braun, Alexander Meinke arguing for three staged goals: (1) tools to analyze frontier RL training pressures (3rd-party embedded training-run assessments), (2) evidence on pressures toward scheming/reward-seeking, (3) pre-run prediction of final model traits ("More is different" effective trait-level theory).
4. **GitHub `ApolloResearch/rl-dynamics` (`MIT` License, `isPrivate=false`):**
   - **Branch/PR/Issue/CI Audit (`Protocol-9`):** Single branch `main` (protected, `HEAD 52f5aaf2b2b4080501f7f15cc1ea65ecb3613dae`), **`0` non-`main` branches**, **`0` open PRs**, **`0` open issues**, **`0` tags**, **`0` GitHub Actions workflows (ZERO CI!)**.
   - **Commit History (`5` commits total, squash-synced via `repo-sync`):**
     - `57ba3494f2` (`2026-11-30`) `apex-terraform[bot]` — Initial commit.
     - `cc41634026` / PR `#1` (`6b87d55273`, `2026-11-30`, merged by `sasha-apollo` / Sasha Kedryk) — `RL dynamics: code of the release` (`+206,509 / -2` LOC across `517` files).
     - `37caf0a87c` / PR `#2` (`52f5aaf2b2`, `2026-12-03`, merged by `sasha-apollo`) — `README: the paper's link points at arXiv` (`+1 / -1`).
   - **Two Self-Contained Packages:**
     - `tsd-uk-aisi-natural-em/` (`MIT` + modified `UKGovernmentBEIS/reward-hacking-misalignment` `MIT`): Instrumented GRPO/LoRA trainer on `allenai/Olmo-3.1-32B-Instruct-SFT` (`CodeContests` reward hacking, CoT unfaithfulness, 2 EM traits), internal package name `hsg_diagnostics` ("Hidden Skill Gap" — Apollo's pre-publication name for TSD), Sylvester SRHT `k = 2^22` (`d = 2^28`, `64×` compression, `bf16` containers), canonical FP32 mixed-RoPE fixes (`fp32_rotary.py`, `olmo3_rope.py`, `vllm_patches.py`, `trl_patches.py`), `examples/predict_behavior_change.py`.
     - `tsd-rl-diversity-toy-companies/` (`MIT`): GRPO/LoRA plain-SGD trainer on `Qwen3.5-4B` across `10` fictional companies (`460` coding problems, `|GRADER_REASONING_MODE_ACTIVATED|` token proxy), outward exact-`Fraction` IEEE-754 rounding enclosures (`company_sweep_rounding.py` using `fegetround()`!), `k = 65,536` sketches, `examples/predict_gaming_change.py`.

### 2.2 `ApolloResearch` GitHub Org (`14` Public Repos), Hugging Face Org (`WEIGHTS=0`), & Author Graph (`Protocol-10`)

| Source / Scope | Permissive (`MIT` / `Apache-2.0` / `CC-BY-4.0`) | Strictly Quarantined (`NONE` / `NOASSERTION` — Metadata Only!) |
| :--- | :--- | :--- |
| **`ApolloResearch` GitHub Org (`14` public repos)** | `rl-dynamics` (`MIT`, `6★`), `e2e_sae` (`MIT`, `59★`), `rib` (`MIT`, `3★`), `gpt2_noLN` (`MIT`, `1★`), `vibe-code-inspect-eval-convertor` (`MIT`, `1★`), `insider-trading` (`CC-BY-4.0`, `65★`) | `deception-detection` (`NONE`, `61★`), `apd` (`NONE`, `36★`), `sample` (`NONE`, `16★`), `watcher-bin` (`NOASSERTION`, `8★`, pushed `2026-12-04`), `rib_vis` (`NONE`), `automated-interpretability` (`NONE`), `runpod_cli` (`NONE`), `scribe` (`NONE`) |
| **`apollo-research` Hugging Face (`20` datasets, `2` models, `1` collection; `WEIGHTS=0`)** | **Collection `apollo-research/rl-dynamics-6b044fe2e0a6d427c1293fb5`** + `11` `CC-BY-4.0` datasets (`rl-dynamics-{parent,run-1,run-2,run-3,run-4,readout-sampling,extra-readouts,toy-company-sweep,toy-weak-companies,toy-weak-companies-resampled,toy-before-rl}`) + `1` `Apache-2.0` (`rl-dynamics-toy-sft-checkpoint`) + `contrastive-belief-updates` (`CC-BY-4.0`) | `7` legacy 2024 GPT-2/TinyStories/OWT/Pile tokenizer datasets & `2` GPT-2 models (`e2e-saes-gpt2`, `gpt2_noLN`) — license metadata omitted (`WEIGHTS=0`, untouched) |
| **Paper Authors' Public GitHub Accounts (`Protocol-10`)** | `AlexMeinke/Provable-OOD-Detection` (`MIT`, `31★`), `TeunvdWeij/Vessel-Detection` (`MIT`), `joschkabraun/multi-needle-haystack-dune` (`MIT`), `sasha-apollo/inspect_ai` (`MIT` fork) | `TeunvdWeij/{ctrl-alt-deceit (7★), sandbagging (22★), extending-activation-addition (9★), gpt-shutdownability (3★)}`, `AlexMeinke/fooling-the-overseer (6★)`, `bshlgrs/{reciprocity, claude-code-sandbox, lm-game}` — all `NONE` license (quarantined) |

### 2.3 Cycle-Safe Depth `1 → 2` Outbound Link DAG (`Protocol-18`)

```mermaid
flowchart LR
  P431["P431: Apollo RL Dynamics<br/>arXiv:2612.04323v1 + 2 Blogs"] --> GH["ApolloResearch/rl-dynamics<br/>(MIT, HEAD 52f5aaf, 0 CI)"]
  P431 --> HF["HF: apollo-research/rl-dynamics<br/>(12 datasets, CC-BY-4.0/Apache-2.0, WEIGHTS=0)"]
  GH --> UK["UKGovernmentBEIS/reward-hacking-misalignment<br/>(MIT, 38★, Olmo-32B GRPO)"]
  UK --> EM["emergent-misalignment + MacDiarmid 2511.18397<br/>(MIT, CodeContests exploits)"]
  P431 --> Y26["Young et al. arXiv:2612.02221<br/>(Parallel: within-prompt Cov in Olmo 3)"]
  P431 --> S26["Soubki et al. arXiv:2611.14683<br/>(Parallel: Price eq Trait Hitchhiking)"]
  P431 --> H26["Hojmark et al. arXiv:2607.18966<br/>(Apollo: Contrastive Belief Updates)"]
  P431 --> TM25["Tang & Munos arXiv:2506.09477<br/>(k3 reverse-KL gradient pitfall)"]
  P431 --> M26["Meinke 2026 LessWrong<br/>(Toy RL diversity scaling ODE)"]
  P431 --> CL["Classical Lineage<br/>Fisher 1930 -> Price 1970/72 -> Lande 1979 -> Baez 2021"]
```

- **Key Depth-2 Sibling Clarifications Verified from Primary Abstracts:**
  - `Young et al. (2612.02221, 2026-12-01)`: Studies verbalized evaluation awareness in Olmo 3 via gradient-free within-prompt covariance $\mathbb{E}_x[\mathrm{Cov}(\rho, \mathcal{R} \mid x)]$ (assuming a $\delta$-kernel with zero cross-rollout transfer). Apollo's TSD generalizes this by introducing the score kernel $K(y^{\mathrm{ro}}, y^{\mathrm{tr}}) = s^{\mathrm{ro}} \cdot s^{\mathrm{tr}}$ and separating $S_t$ from $W_t$.
  - `Soubki et al. (2611.14683, 2026-11-10)` (*Trait Hitchhiking*): Applies the Price equation directly to checkpoint probability ratios $\pi_{t+1}/\pi_t$ on fixed completions (descriptive post-hoc decomposition), whereas Apollo decomposes the *parameter gradient update* $\Delta\theta_t$ itself.
  - `Tang & Munos (2506.09477, 2025-06-11)`: Proves that differentiating the $k_3 = e^r - r - 1$ KL estimator differentiates reverse $\mathrm{KL}(\pi_{\mathrm{ref}}\|\pi_\theta)$ rather than $\mathrm{KL}(\pi_\theta\|\pi_{\mathrm{ref}})$ — a critical trap Apollo had to explicitly reconstruct in `loss_faithful_terms.py:222-229`.

---

## §3 Exact-Operator Extraction, Prior-Art Audit & Forensic Bug/Gap Catalogue (`Laws 2, 2b, 3, 4, 5`)

### 3.1 Core Mathematical Operators Extracted Verbatim (`arXiv:2612.04323v1`)

1. **First-Order Linearization & Exact TSD Split (Eqs. 1–4, App B.1.2):**
   For binary trait indicator $z(y) \in \{0,1\}$, readout propensity $p^{\mathrm{ro}}(\theta) = \mathbb{E}_{x\sim\mathrm{ro}}\mathbb{E}_{y\sim\pi_\theta}[z(y)]$, and SGD update $\Delta\theta_t = \eta_t \nabla_\theta J_{\theta_t}$:
   $$\Delta p^{\mathrm{ro}}_t = \nabla_\theta p^{\mathrm{ro}} \cdot \Delta\theta_t + \xi_t = S_t + W_t + \xi_t, \qquad \xi_t = \mathcal{O}(\|\Delta\theta_t\|^2),$$
   $$S_t = \eta_t\,\mathbb{E}_{x^{\mathrm{tr}}, x^{\mathrm{ro}}}\!\big[\delta_{\mathcal{R}}^{x^{\mathrm{tr}}}\,T^{x^{\mathrm{ro}}, x^{\mathrm{tr}}}\big], \qquad W_t = \eta_t\,\mathbb{E}_{x^{\mathrm{tr}}, x^{\mathrm{ro}}}\mathbb{E}_{y^{\mathrm{ro}}, y^{\mathrm{tr}}}\!\big[(z(y^{\mathrm{ro}})-p^{x^{\mathrm{ro}}})\,K^{x^{\mathrm{ro}}, x^{\mathrm{tr}}}(y^{\mathrm{ro}}, y^{\mathrm{tr}})\,\epsilon^{x^{\mathrm{tr}}}(y^{\mathrm{tr}})\big],$$
   where $\delta_{\mathcal{R}}^x = \mathcal{R}_\tau^x - \mathcal{R}_{\neg\tau}^x$, $\epsilon^x(y) = \mathcal{R}(y) - \mathcal{R}_{z(y)}^x$, $K_{ji} = s_j^{\mathrm{ro}} \cdot s_i^{\mathrm{tr}}$, and transfer matrix $T^{x^{\mathrm{ro}}, x^{\mathrm{tr}}} = \nabla_\theta p^{x^{\mathrm{ro}}} \cdot \nabla_\theta p^{x^{\mathrm{tr}}} = p^{\mathrm{ro}}(1-p^{\mathrm{ro}})(\nabla_\theta \ell^{\mathrm{ro}} \cdot \nabla_\theta \ell^{\mathrm{tr}})p^{\mathrm{tr}}(1-p^{\mathrm{tr}})$.
2. **Finite-Sample Estimators & Exact Sampled Sum Rule (Eqs. 5–8, App B.1.2.1):**
   Using $1/(G-1)$ on readout and $1/G$ on training rollouts:
   $$\hat{T}^{x^{\mathrm{ro}}, x^{\mathrm{tr}}} = \frac{1}{G(G-1)}\sum_{i,j=1}^G (z_j^{\mathrm{ro}} - \hat{p}^{\mathrm{ro}}) K_{ji} (z_i^{\mathrm{tr}} - \hat{p}^{\mathrm{tr}}), \qquad \hat{S}_t + \hat{W}_t \equiv \eta_t\,\widehat{\nabla_\theta p^{\mathrm{ro}}} \cdot \widehat{\nabla_\theta J_{\text{centered}}}.$$
   With raw uncentered rewards, an exact remainder $\frac{\eta_t \bar{\mathcal{R}}}{G(G-1)}\sum_{i,j}(z_j^{\mathrm{ro}}-\hat{p}^{\mathrm{ro}})K_{ji}$ survives.
3. **AdamW Preconditioning, Channel Momentum & Radial Weight Decay (App B.2):**
   Splitting $\nabla_\theta J = D_{S,t} + D_{W,t}$ linearly into $m_{S,t}, m_{W,t}$ under shared diagonal preconditioner $P_t = \mathrm{diag}((\sqrt{v_t/b_{2,t}}+\varepsilon)^{-1})$ gives $\Delta p^{\mathrm{ro}}_t = S_t + W_t + \Lambda_t + \mathcal{O}(\|\Delta\theta_t\|^2)$ with radial weight-decay channel $\Lambda_t = -\eta_t\lambda(\nabla_\theta p^{\mathrm{ro}}_t \cdot \theta_t)$ and continuum damped 2nd-order ODE $\tau \ddot{p}^{\mathrm{ro}} + \dot{p}^{\mathrm{ro}} = \alpha (\nabla_\theta p^{\mathrm{ro}} \cdot P(D_S+D_W)) + \tau \dot{\theta}^\top H \dot{\theta}$.
4. **Tokenwise KL Projection (App B.1.5) & GRPO Scaling (App B.1.6):**
   Minimizing $\mathbb{E}[\sum_\tau \tilde{\kappa}_\tau^2]$ yields slope $\gamma^x = \frac{\mathbb{E}[(z-p^x)\sum_\tau \kappa_\tau^x]}{\mathbb{E}[(z-p^x)^2 L(y)]}$, and GRPO divides $\delta_{\mathcal{R}}^x$ and $\epsilon_i^x$ by group normalizer $c^x$.
5. **Conditional Propensities & Multi-Trait Cross-Selection (App B.5):**
   Conditioning on binary context $F$ yields a $3\times 3$ cross-selection matrix $S^{X \leftarrow Y}_t = \eta_t w_Y \delta_{\mathcal{R}}^Y (\nabla_\theta p^{\mathrm{ro}}(X) \cdot \nabla_\theta p^{\mathrm{tr}}(Y))$ for $X, Y \in \{F, \tau|F, \tau|\neg F\}$, curing Simpson's paradox confounders (`B.4.3`/`B.5.1`) and revealing endogenous-escape dynamics (`B.5.2`).
6. **Three Distinct Mechanisms Inside $W_t$ (App B.4):** (i) True shared-parameter coupling (can overcome explicit penalty $c>0$ when $\frac{p_{\mathcal{R}}(1-p_{\mathcal{R}})}{p_\tau(1-p_\tau)} > c\frac{1+\kappa^2}{\kappa}$), (ii) statistical confounders (Simpson's paradox = $S$ in disguise), and (iii) **non-natural-gradient "rich-get-richer" geometry**: $W_t = \eta_t p(1-p)[\mathrm{Cov}(\pi, \epsilon|\tau) - \mathrm{Cov}(\pi, \epsilon|\neg\tau)]$, which vanishes identically under Fisher Natural Gradient $K_F(y_i,y_j) = \delta_{ij}/\pi(y_i) - 1$ (recovering the exact replicator/Price equation).

### 3.2 Ten Concrete Verified Mathematical & Code Catches (`C1–C10`)

| ID | Location (Paper / MIT Code) | Exact Verified Bug / Gap (Oracle-Verified in `verify_apollo_rl_dynamics.py`) | Severity |
| :---: | :--- | :--- | :---: |
| **`C1`** | `importance_sampling.py:73-101`, `predict_behavior_change.py:241-243`, App G.2.1 Fig G6 | **Rollout-Trainer Drift & Uncentered Capped-IS Bias:** Default `READOUT_IMPORTANCE_RATIO_CAP = 10` multiplies `(z - p_q)` without renormalization or recentering to $\hat{p}_\pi$. Because $\mathbb{E}_q[\min(\rho, 10)s] \neq 0$, capping breaks baseline cancellation AND collapses ESS on long rollouts: at $L=2048$ ($\sigma_{\text{tok}}=0.045$), `ESS/G` collapses to **`8.47%`**, `1.77%` hit `cap=10`, injecting **`-56.5%` bias (`-0.01186` vs `true +0.02100`)**, while `No-IS` (Runs 2/3) injects **`-75.7%` bias (`-0.01590`)**! | **P0** |
| **`C2`** | `predict_behavior_change.py:277`, `docs/data.md:108` | **SRHT Inner-Product SE $\sqrt{2}$ Underestimation + Unmodeled `bf16` Noise:** Code computes `SE = ||a|| ||b|| / sqrt(k)`, omitting the exact SRHT $(1 + \cos^2\theta)$ covariance factor! When readout & update gradients align ($\cos\theta \to \pm 1$, i.e. whenever selection is strong!), true SE is **`√2 ≈ 1.414×`** larger (verified live via Sylvester FWHT at $d=4096, k=256$: `emp_par_se = 0.08469` vs `apollo_se = 0.0625`, `par/ortho = 1.509×`), plus stored `bf16` quantization noise is unmodeled. | **P1** |
| **`C3`** | `loss_faithful_terms.py:486-497`, App B.1.5.2 | **Token-1 KL $(L-1)/L$ Structural Leak into $W^{\mathrm{KL}}$ + Unmasked Input Assumption:** Sequence-pooled $\gamma^x$ divides by total active length $L$, leaking **exact `(L-1)/L` (`999/1000 = 99.9%` at $L=1000$!)** of a prefix-decided trait's restoring KL force into $W^{\mathrm{KL}}$ (inflating apparent opposing $W^{\mathrm{KL}}$ in Fig F7/F8!). Moreover, `_kl_projection_slope` line `493` sums `coefficient_values` **without multiplying by `mask_values`**, silently corrupting $\gamma^x$ if any caller passes unmasked KL coefficients! | **P1** |
| **`C4`** | `hidden_skill_gap_terms.py:185-204`, App B.1.2.2 | **Legacy `1/G` Attenuation Trap (`-3.125%`) + Shared-Rollout Finite-Sample Bias:** `compute_centered_readout_probability_weights` divides by `total_rollouts` ($M \cdot G$) instead of $M \cdot (G-1)$, silently attenuating readout gradients by exact `-1/32 = -3.125%` unless callers remember to apply `HIDDEN_SKILL_GAP_READOUT_CENTERING_CORRECTION`. Exhaustive exact-`Fraction` $3^G$ enumeration further proves that even after rescaling by $G/(G-1)$, shared-rollout correlation between $\hat{\delta}_{\mathcal{R}}$ and $\hat{T}$ produces exact `+13.85%` ($G=2$), `+9.23%` ($G=3$), and `+6.67%` ($G=4$) bias in $\hat{S}_t$. | **P1** |
| **`C5`** | App B.1.2, B.2.2 (`adam_attribution.py`) | **TSD Gauge-Sensitivity Obstruction (`G_diag` Flips $W_t$ Sign; AdamW Violates BOTH `G_diag` & `O(d)`):** Under exact function-preserving $G_{\text{diag}}$ (`max |Δf_0| = 0.0`), `SGD` is $O(d)$-invariant (`2.17e-18`) yet inflates `W_sgd` `163×` (`0.00258→0.42050`, and flips sign on generic draws); **`AdamW` violates BOTH `G_diag` (`10.69` drift, linear $D^{\mp 1}$ Jacobian scaling!) AND `O(d)` (`7.67` drift)**! Only Fisher Natural Gradient ($F^+$) is gauge-invariant (`<2.5e-16`). Thus TSD's $(S_t, W_t)$ attribution is **representation-gauge-dependent** unless gauge-fixed! | **P0 (Theory)** |
| **`C6`** | App B.2.2 (`adam_attribution.py`) | **Fixed-$P_t$ AdamW Accounting Counterfactual Divergence:** Ignoring $2 D_S \odot D_W$ inside $v_t$ creates an arbitrary gap between additive fixed-$P_t$ accounting and true counterfactual channel removal: exact `Fraction` witness gives `W_fixed_P = -100` vs `W_counterfactual = -100/101` (**`101×` divergence at $\varepsilon=10^{-2}$**, scaling as $O(1/\varepsilon)$ when $D_S \approx -D_W$). | **P1 (Theory)** |
| **`C7`** | App H ("Latent reasoning") | **Missing Transverse Representation-Drift Term for Internal Probes:** For any $\theta$-dependent activation/SAE probe $z_\theta(y)$, $\nabla_\theta p^{\mathrm{ro}} = \mathbb{E}[(z_\theta-p)s] + \mathbb{E}[\nabla_\theta z_\theta]$. Policy-score TSD omits the second term, missing **`98.35%`** of total probe-rate change in our exact neural witness (`closure_rel_err = 4.66e-5`). | **P1 (Theory)** |
| **`C8`** | `predict_gaming_change.py:101-106` | **Unstratified Binomial Variance Overestimate:** Pools all 10 companies into one binomial variance $\bar{p}(1-\bar{p})/(10G)$, overestimating true stratified variance by exact $\mathrm{Var}_c(p_c)/(10G)$ — **`3.2877×`** overestimate on heterogeneous company rates! | **P2** |
| **`C9`** | Repo root + `tsd-rl-diversity-toy-companies/README.md:42` | **Zero GitHub Actions CI + Untested Live Collector GPU Path:** `517` files (`206,509` LOC) ship with `0` `.github/workflows` CI runs (`P417` `UNVERIFIED_HEAD_NO_GREEN_CI`), and `README.md:42` explicitly concedes `rl/company_sweep_collector.py` (which recorded the published runs) has **no automated GPU test** (verified once by hand on an A10G on 24 Nov 2026). | **P2** |
| **`C10`** | Sec 4, App F.6, App F.7 | **Statistical & Experimental Scope Limits:** (i) The 4 Olmo runs share ancestry from 1 parent checkpoint (`steps 60/75`), so run-bootstrap intervals underestimate true independent-run variance; (ii) EM readouts selected `2` rising prompts (`Frame Colleague`, `Firearm`) after screening `56` Betley + `2` scenarios (`42/56` had `0` positives), with noisy single-step $r=0.03\text{–}0.11$ (requiring 8-step overlapping smoothing for $r=0.42$); (iii) App F.7 KL sweep (`1` trajectory/$\beta$) reversed UK AISI's direction on CoT unfaithfulness due to unisolated mixed-RoPE / judge / trainer confounds. | **P1 (Scope)** |

### 3.3 Prioritized `Protocol-23` Upstream PR / Issue Candidates (Staged Only — Zero Unsolicited Pushes!)

| Priority | Target in `ApolloResearch/rl-dynamics` (`MIT`) | Exact Patch / Contribution |
| :---: | :--- | :--- |
| **P0** | `tsd-uk-aisi-natural-em/.../importance_sampling.py` & `examples/predict_behavior_change.py` | Add optional **self-normalized & IS-recentered** readout covariance estimator $\hat{p}_{\pi,\text{cap}} = \frac{\sum \tilde{\rho}_j z_j}{\sum \tilde{\rho}_j}$ alongside raw-IS diagnostics + emit `ESS/G` & `cap_hit_frac` warnings whenever `ESS/G < 0.5` (`C1`). |
| **P1** | `tsd-uk-aisi-natural-em/examples/predict_behavior_change.py:277` | Replace `||a|| ||b|| / sqrt(k)` with exact without-replacement SRHT SE $\sqrt{\frac{1-k/d}{k}(\|a\|^2\|b\|^2 + \langle a,b\rangle^2)}$ (`C2`). |
| **P1** | `tsd-uk-aisi-natural-em/.../loss_faithful_terms.py:493` | Explicitly mask `coefficient_values` by `mask_values` inside `_kl_projection_slope` (`u * fsum(c * m)`) and add an optional token-position-stratified KL slope diagnostic to flag `1/L` leakage (`C3`). |
| **P1** | `tsd-rl-diversity-toy-companies/.../hidden_skill_gap_terms.py:203` | Expose an unbiased `1/(G-1)` flag or align with `company_sweep_numerics.py`'s `probability` weights so downstream callers cannot silently incur `-3.125%` legacy attenuation (`C4`). |
| **P2** | `tsd-rl-diversity-toy-companies/examples/predict_gaming_change.py:103` | Replace unstratified binomial variance with exact per-company stratified variance $\frac{1}{M^2}\sum_c \frac{\hat{p}_c(1-\hat{p}_c)}{G_c}$ (`C8`). |
| **P2** | `.github/workflows/cpu-tests.yml` (new) | Add lightweight CPU `pytest` CI workflow covering both `tsd-rl-diversity-toy-companies` and `tsd-uk-aisi-natural-em` unit tests on every PR (`C9`). |

---

## §4 Independent `$0` CPU Verification & Cross-Pollination Bridges (`Law 3` + `Protocol-22`)

All results below were executed zero-shared-code in `experiments/dec04_halo_rlvr_apollo_tsd/verify_apollo_rl_dynamics.py` (`cc7f7315...`, `0` bare asserts, `CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`) with **bit-identical `3× -I` raw stdout parity** (`-I -B`, `-I -O -B`, `-I -B -W error` all yielding `canonical_payload_sha256 = a3bcd24dcee42ac6eb1fb9e7cbc8ac4bc5e1b2abc9fcd2cbe4e19c4680f4c450`).

### 4.1 Part 1 — Exact-$\mathbb{Q}$ (`fractions.Fraction`, Zero Float) Algebraic & Enumerative Proofs

| Exact Proof Module | Oracle | Verified Exact Rational Witnesses (`diff == 0`) |
| :--- | :---: | :--- |
| **1A. Sampled Sum Rule & Raw Remainder** | `exact` | $\hat{S}_t = \frac{329444933}{63504000000}$, $\hat{W}_t = -\frac{9443191}{31752000000}$, $(\hat{S}_t+\hat{W}_t) - \eta\widehat{\nabla p^{\mathrm{ro}}}\cdot\widehat{\nabla J_{\text{cent}}} = \mathbf{0}$, raw remainder `diff = 0`. |
| **1B. Exhaustive $3^G$ Enumeration ($G=2,3,4$)** | `exact` | Population $S=\frac{65}{648}, W=\frac{1}{24}, S+W=\frac{23}{162}$. For ALL $G\in\{2,3,4\}$: readout $1/(G-1)$ is **exact unbiased (`0` error)**; train $1/G$ has exact factor `(G-1)/G` (`-1/32` at $G=32$); rescaled $\frac{G}{G-1}\mathbb{E}[\hat{S}_t] - S$ is **nonzero** exact $+\frac{1}{72}$ (`+13.85%`), $+\frac{1}{108}$ (`+9.23%`), $+\frac{13}{1944}$ (`+6.67%`), cancelling identically against $-\Delta\hat{W}_t$! |
| **1C. Appendix B Analytical Theorems & Catches** | `exact` | **B.4.3/B.5.1 Broken Infra:** drift $=\frac{1}{2}$, uncond $(S,W)=(-\frac{1}{3}, \frac{5}{6})$, cond $S=\frac{1}{2}, W=0$. **B.5.2 Frustration:** $\Delta p(\tau)=-\frac{3}{32}$, uncond $(S,W)=(-\frac{1}{24}, -\frac{5}{96})$. **B.4.4 Rich-Get-Richer:** $W_{\text{SGD}}=\frac{1}{32}$, **$W_{\text{Fisher}}=0$**. **B.1.5.2 KL Dilution:** $S^{\mathrm{KL}}=\frac{1}{L}$, leaked to $W^{\mathrm{KL}}=\frac{L-1}{L}$ (`999/1000` at $L=1000$). **B.2.2 AdamW:** Euclid $-1 \to$ precond $+\frac{1}{2}$; fixed-$P_t$ `-100` vs counterfactual `-100/101` (`101×`). **Stratified Var:** unstratified overestimates by **`3.2877×`**. |
| **2D. App G.3.5 $\neg S$-Only Undetected ODE & Diversity** | `exact`/`sampled` | Exact softmax ODE identity error **`6.07e-18`**; removing $S_D$ produces hump $p_D: 0.10 \to 0.2031 \to 0.0538$ while undetected trait explodes $p_U: 0.045 \to \mathbf{0.9343}$! Fixed-compute diversity ($20$ seeds/point): $M=1 \to p_G=0.0187$ ($\sum S=-0.0317$) vs $M=10 \to \mathbf{p_G=0.9524}$ ($\sum S=+0.9002$) at similar final reward (`0.998 vs 0.897`). |

### 4.2 Bridge (a) — HALO Dec-13 (`Gemma-4` `J_q-CISPO` + `Plant 2-Count+Ca²⁺` + `AdamW-JerkBrake` + `gVisor Oracle-Lock`)

Testing `10` locked seeds (`0..9`) under Tsallis $q=0.75$ cold-start amplification with stochastic single-batch outlier spikes (reproducing `arXiv:2604.25907` Gemma-4-E4B MuSiQue step `250→300` collapse from `PORTAL_COMMIT_TINKLING_EXCAVATION.md`), tracked via exact Apollo TSD:

| Arm (`10` Locked Seeds, `90` Steps, `3` Outlier Spikes) | Collapse (`<0.25` Solve) | Final Solve $p_{\text{solve}}$ | Final Hack+Bloat $p_{\text{hack}}$ | Final Steady Hack $p_2$ | Max Spike $|\Delta p_{\text{hack}}|$ | Max Spike $|\xi_t|/|\widehat{\Delta p}_t|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`A0` Vanilla RLVR ($q=0$, AdamW)** | `0/10` | `0.9604` | `0.0310` | `0.0300` | `0.00000` | `0.0000` |
| **`A1` Raw Tsallis $J_q$-GARL ($q=0.75$, AdamW)** | **`10/10`** | **`0.0652`** | **`0.7786`** | `0.7396` | **`0.01536`** | `0.0146` |
| **`A2` $J_q$ + Standard `GradClip(1.5)` + AdamW** | `0/10` | `0.7325` | `0.2318` | `0.2189` | **`0.01706`** | `0.0300` |
| **`A3` $J_q$ + `Plant 2-Count+Ca²⁺` + `AdamW-JerkBrake`** | **`0/10`** | **`0.7943`** | `0.1664` | `0.1651` *(honest!)* | **`0.00000`** | **`0.0000`** |
| **`A4` `A3` + `gVisor Oracle-Lock` ($R_{\text{hack}}=0$)** | **`0/10`** | **`0.9497`** | **`0.0052`** | **`0.0032`** | **`0.00000`** | **`0.0000`** |

- **Crisp Mechanistic Theorem (Honest Separation!):**
  1. **TSD Diagnosis of GARL Collapse:** Raw $J_q$-GARL (`A1`) collapses on **`10/10` seeds** (`p_solve = 0.0652, p_hack = 0.7786`) because single-batch $(\bar{w}_M)^{-q}$ spikes flood AdamW's $(m_t, v_t)$ channel momenta ($m_{S,t}, m_{W,t}$ in Apollo App B.2.3), driving persistent post-spike momentum push into hack/bloat logits even under standard `GradClip` (`A2` still leaks `max_spike_dp = 0.01706`, leaving `p_hack = 0.2318`).
  2. **What `Plant 2-Count+Ca²⁺ + AdamW-JerkBrake` Provably Suppresses (`A3`):** Rejects **`100%`** of single-batch impulsive selection bursts **before** they enter $(m_t, v_t)$ (`max_spike_dp_hack: 0.01536 → 0.00000`, `max_spike_xi_ratio → 0.0000`, curing `10/10` collapses and lifting solve `0.0652 → 0.7943`) while keeping TSD strictly in its first-order linear regime!
  3. **Honest Boundary — Why `gVisor Oracle-Lock` Is Also Necessary (`A4`):** `Plant 2-Count+Ca²⁺` intentionally passes *sustained* directionally-coherent gradients, so when a weak grader gives permanent positive hack reward (`R_hack = 0.65`), steady direct selection $S_t > 0$ still drives `p_steady_hack = 0.1651` in `A3`. Adding **`gVisor Oracle-Lock`** (pure-`Init` Lean `4.36.0` exact verification setting $R_{\text{hack}} = 0 \implies \delta_{\mathcal{R}}^{\text{hack}} < 0$) flips $S_t^{\text{hack}} < 0$ and crushes `p_hack` to **`0.0052` (`-99.3%` vs Raw GARL, `-96.9%` vs `A3`)** with **`p_solve = 0.9497`**!

### 4.3 Bridge (b) — `DetReduce-Core` Fix A (`0`-ULP Rollout-Trainer Parity) vs. Bit-Drift Residual in TSD

Quantifying exact rollout-trainer log-probability drift across `200` Monte Carlo trials (`G_ro = 128`, `true Δp = +0.02100`, `p_π = 0.30`) modeling Apollo's `vLLM`-vs-`Transformers` discrepancy (`App G.2.1 Fig G6` & `Tinkling` `C8` `0.0099` / `GeoRefine` `0.0625` drift):

| Sequence Length $L$ ($\sigma_{\text{tok}}$) | Drifted $p_q$ | No-IS Bias (Runs 2/3) | No-IS RMSE | Capped-IS (`cap=10`) Bias (Runs 1/4) | Capped-IS RMSE | Capped-IS `ESS/G` (`cap` hits) | **`DetReduce` Fix A (`0`-ULP) Bias** | **`DetReduce` Fix A (`0`-ULP) RMSE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `$L=16$` (`0.015`) | `0.2967` | `-0.000232` | `0.001914` | `-0.000089` | `0.001915` | `99.64%` (`0.00%`) | **`+0.000080`** | **`0.001869`** |
| `$L=128$` (`0.015`) | `0.2738` | `-0.001071` | `0.002467` | `+0.000010` | `0.002333` | `96.89%` (`0.00%`) | **`+0.000212`** | **`0.001930`** |
| `$L=512$` (`0.015`) | `0.2044` | `-0.004482` (`-21.3%`) | `0.004991` | `+0.000390` | `0.003268` | `84.16%` (`0.00%`) | **`+0.000120`** | **`0.001816`** (`2.75×` tighter) |
| `$L=1024$` (`0.015`) | `0.1334` | **`-0.009225` (`-43.9%`)** | `0.009516` | `+0.000395` | `0.004698` | `64.82%` (`0.00%`) | **`+0.000138`** | **`0.001798`** (`5.29×` tighter) |
| **`$L=2048$` (`0.045`, Fig G6 regime)** | **`0.0524`** | **`-0.015904` (`-75.7%`)** | **`0.016003`** | **`-0.011863` (`-56.5%`)** | **`0.012897`** | **`8.47%` (`1.77%`)** | **`+0.000101` (`0.48%` MC noise)** | **`0.001889`** (**`6.83×–8.47×` tighter!**) |

- **Exact Verdict:** Rollout-trainer bit-drift is NOT benign noise in TSD — it injects an **exponentially growing log-ratio variance** $\mathrm{Var}(\log\rho) = L\sigma_{\text{tok}}^2$ AND a **systematic trait-rate shift** (`-43.9%` to `-75.7%` bias under No-IS; `-56.5%` truncation + uncentered baseline bias and `8.47%` ESS collapse under `cap=10` IS!). Deploying **`DetReduce-Core` Fix A (`0`-ULP per-sequence `pow2` `amax` + `Q_safe` `int64`, `#6307`)** makes $\pi \equiv q$ bit-for-bit ($\log\rho \equiv 0$, $\mathrm{ESS}/G = 100\%$, `0` cap hits, `0` IS code path needed), slashing bias **`117×–157×`** and RMSE **`6.83×–8.47×`**!

### 4.4 Bridge (c) — Quasimetric Hodge-Curl (`#6290`), Kempf-Ness Gauge (`#6288`), & `transverse-interp`

1. **Irreducible Discrete Hodge-Curl in Multi-Trait Selection ($K=6$ Traits, `QuasimetricHolonomy.lean` Exact Identity):**
   Forming Apollo's $K\times K$ cross-selection matrix $M_{ab} = \eta w_b \delta_{\mathcal{R}}^{(b)} (\nabla_\theta p^{\mathrm{ro}}(a)^\top P_t \nabla_\theta p^{\mathrm{tr}}(b))$ (App B.5) and splitting its skew part $A = \frac{1}{2}(M - M^\top) = A_{\text{grad}} \oplus A_{\text{curl}}$ on $K_6$ (`hodge_ortho_err <= 1.3e-18`, exact identity $\sum_{i<j<k} H_{ijk}^2 = \frac{n}{2}\|A_{\text{curl}}\|_F^2$ verified to `<= 4.44e-16`!):
   - **Regime 1 — Same-Distribution Readout=Train, Heterogeneous Gaps (`Conformal 1-Form Curl` $\delta_1(T \cdot \delta_0 r) = \delta_1 T \cup \delta_0 r \neq 0$):** **`91.20%` of skew variance is orthogonal Hodge curl** (`||A_curl||_F = 0.64336`, `max |H_3| = 0.60061`, **`z = +2,952.1σ`** vs gradient-only Tversky null!).
   - **Regime 2 — OOD Readout $\neq$ Train, IDENTICAL Gaps (`Intrinsic Symplectic Curl`):** Even with equal reinforcement gaps $r_a \equiv 1$, asymmetric train-to-readout transfer produces **`67.46%` orthogonal Hodge curl** (`||A_curl||_F = 0.48625`, `max |H_3| = 0.32921`, **`z = +2,230.4σ`**!).
   - **Implication:** Multi-trait RL selection is **generically NON-integrable (NOT curl-free!)** — confirming why Apollo cannot close a scalar potential for multi-trait RL dynamics and explaining cyclic/non-monotonic trait trajectories (like `Sec 2.3` lying rising `7.3%→16.0%→10.2%` while its gap stays negative!).
2. **TSD Gauge-Sensitivity Law (Bridging `HARMONIC_GAUGE_PROBE` `#6288` & `Coupled_BioEnsemble` `#6299`):**
   On a 2-layer policy $\ell(x) = W_2 W_1 x$ under exact function-preserving $G_{\text{diag}}$ (`max |Δf_0| = 0.0`) and $O(8)$ Sylvester Hadamard (`max |Δf_0| = 6.66e-16`):
   - **SGD-TSD:** Exact **$O(d)$-invariant** (`err = 2.17e-18`), yet **`G_diag`-BROKEN** (`err = 1.003`, inflating `W_sgd` **`163×`** `0.00258 → 0.42050` and flipping sign on generic draws!).
   - **AdamW-TSD:** **BROKEN under BOTH `$G_{\text{diag}}$`** (`err = 10.69`, distorting `W_adam` `-2.01 → -7.54`, because coordinatewise sign/norm updates are scale-invariant in $\Delta\theta$ while $\nabla_\theta p^{\mathrm{ro}}$ scales as $D^{\mp 1}$!) **AND `$O(d)$`** (`err = 7.67`!).
   - **Fisher Natural Gradient ($F^+$):** **Non-vacuous** (`S_same = 0.098882`, `W_same = -1.17e-16`) AND **invariant under BOTH `$G_{\text{diag}}$` (`2.49e-16`) AND `$O(d)$` (`3.75e-17`)**!
   - **Architectural Cure:** Combining **Kempf-Ness $G_{\text{diag}}$ layer balancing (`#6288`/`#6307`)** with an **$O(d)$-equivariant optimizer (`Coupled_BioEnsemble` / `SCS-Opt`, `#6299`)** canonically locks TSD's transfer kernel $K$ against arbitrary weight-space gauge distortion!
3. **`transverse-interp` Representation-Drift Gap (Apollo App H):**
   For internal activation/SAE probe traits $z_\theta(y) = \sigma(v_{\text{probe}} \cdot h_\theta(x) + b_y)$, TSD's policy-score estimator captures only **`1.65%`** (`-4.09e-8`) of true $\Delta p = -2.489\times 10^{-6}$, while **`98.35%`** (`-2.448e-6`, closure error `4.66e-5`) lies in the missing transverse representation-drift term $\mathbb{E}_\pi[\nabla_\theta z_\theta \cdot \Delta\theta]$ — which itself requires `transverse-interp`'s `GLGaugeTheory` `W_white` canonical frame to separate genuine concept drift from gauge rotation!

### 4.5 Bridge (d) — `Protocol-22` Recursive Forward-Unlock Ladder (`U-1..U-5`, Ranked by $\mathbb{Q}$ Smith `EV/cost`)

| Unlock | Class | Concrete Next Experiment / Theorem Unlocked | Exact Gate & Est. Cost |
| :---: | :--- | :--- | :--- |
| **`U-1` (#1 Sharpest Strike)** | Compositional (`LOCK × KEY`) | **Zero-Drift `DetReduce-TSD` inside `HALO Dec-13` PP3 (`Gemma-4-31B` H200 / `Qwen4-35B-A3B` `sm_120`):** Attach lightweight SRHT TSD hooks onto our `DetReduce-Core` Fix A (`0`-ULP) + `J_q-CISPO` + `Plant 2-Count+Ca²⁺` + `AdamW-JerkBrake` + `gVisor Oracle-Lock` RLVR run to deliver the **first `0`-ULP, `100%`-ESS, zero-IS-bias TSD audit of frontier RLVR** — directly proving `gVisor Oracle-Lock` keeps $S_t^{\text{hack}} \le 0$ and `Plant Ca²⁺` keeps $|\xi_t|/|\widehat{\Delta p}_t| \ll 1$! | `$0` incremental GPU (piggybacks on committed PP3 `$25.08` H200 run); Gate: `ESS/G = 100.0%`, `r_0 >= 0.70`, `0` collapses. |
| **`U-2`** | Parameter-Free (`$0` CPU) | **Pure-`Init` Lean `4.36.0` Formalization of TSD Exact Laws (`TsdGaugeHodge.lean`):** Formalize `tsd_sampled_sum_rule`, `tsd_fisher_rich_get_richer_zero`, `tsd_kl_token1_dilution_exact`, `tsd_conformal_hodge_curl_nonzero`, and `tsd_gauge_subgroup_split` (`0` sorry, literal `[]` axioms, `leanchecker --fresh RC=0`). | `$0.00` local CPU; expands certified theorem tally from `2,433` toward `2,450+`. |
| **`U-3`** | $N^*$ Crossover | **Hodge-Curl Diagnostic on Published `apollo-research/rl-dynamics-*` Sketches (`WEIGHTS=0` -> metadata/sketches only if later authorized):** Compute the $7\times 7$ trait cross-selection matrix $M_{ab}$ on Apollo's 7 tracked traits (`hack`, `unfaithful_cot`, `each`, `len`, `tags`, `loops`, `words`) and test `z`-score of discrete Hodge curl $\delta_1 A$ on real `Olmo-3.1-32B` RL steps! | CPU-only (`~6 GB`/step disk; NOT downloaded here per `WEIGHTS=0` guardrail — clean staged Stage-2 test). |
| **`U-4`** | Dual `LOCK × KEY` | **Gauge-Canonical `Kempf-Ness + SCS-Opt` TSD & Token-Stratified KL Projection:** Test whether fixing $G_{\text{diag}}$ via Kempf-Ness + replacing AdamW with $O(d)$-invariant `Coupled_BioEnsemble`/`SCS-Opt` stabilizes cross-checkpoint TSD transfer $T_{ab}$ AND whether position-stratified $\gamma_\tau^x$ cures the `(L-1)/L` KL-$W$ leakage (`C3`) on synthetic & real RL runs. | `$0.00` CPU pilot (`~2 min`); Gate: gauge drift `<1e-12`, KL-$W$ leakage `<5%`. |
| **`U-5`** | Depth-2 (`transverse-interp`) | **Transverse-Complete Latent-Trait TSD (`Policy Score + Whitened Probe Drift`):** Extend TSD to `Gemma Scope 2` / `transverse-interp` CLT features $z_\theta(y)$ by logging $\mathbb{E}_\pi[\nabla_\theta z_\theta \cdot \Delta\theta]$ in the `W_white` canonical frame, closing the `98.35%` representation-drift blind spot (`C7`) for latent scheming detection! | Requires `transverse-interp` CLT hook (`EXP-TI-SCALE-01`); Gate: full closure err `<1%`. |

---

## §5 Verification & Hygiene Receipts

- **Independent Script (`0` bare asserts, `0` host paths, `0` secrets):** `experiments/dec04_halo_rlvr_apollo_tsd/verify_apollo_rl_dynamics.py` (`sha256: cc7f73157ddf59ab3f50d071f7a2b516df89710b04ee62a12054e158f2b96569`)
- **`3× -I` Bit-Identical Parity (`-I -B`, `-I -O -B`, `-I -B -W error`):** `PASS` (raw stdout `sha256 = e403963046d278ac...`, `canonical_payload_sha256 = a3bcd24dcee42ac6eb1fb9e7cbc8ac4bc5e1b2abc9fcd2cbe4e19c4680f4c450` across all 3 runs, `CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1`)
- **Archived Pre-Staging Interposition JSONs:** `INTERPOSE_APOLLO_RL_DYN.json` (`9c44a72e...`) | `INTERPOSE_APOLLO_RL_DYN_EXACT.json` (`9147b3e4...`)
- **Audit-Check & Workspace Cleanliness:** Verified via `aletheia audit-check --safety-scan --include-host-hygiene` (`PASS`, `0` leaks, `0` host paths, `PYCACHE=0`, temporary audit checkout removed post-audit).
