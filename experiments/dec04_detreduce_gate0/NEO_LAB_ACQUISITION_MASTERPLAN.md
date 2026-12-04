# Neo-Lab Acquisition Masterplan — 3-Architecture Blinded IC Red-Team Synthesis & 7-Day Execution Battleplan

- **Role:** `neo-lab-ic-synthesizer` (Neo-Lab Acquisition IC Router & Archivist, Swarm `#6278`)
- **Date (UTC):** `2026-12-04` | **7-Day Execution Window:** `Dec 4–11, 2026` | **HALO Showcase Lock:** `Dec 13, 2026`
- **Protocols Enforced:** Aletheia Laws `1–5` (`OWN_TERMS_FIRST`, Law-2b anti-vacuity, Law-4 transparent consensus/disagreement reconciliation, Law-5 zero vocabulary smuggling & `license: null` quarantine), `Protocol-7`, `Protocol-8`, `Protocol-11` (**0 Gemini, 0 Claude (`H4`)**, blinded prompts), `Protocol-12`, `Protocol-22`, `Protocol-23`, `K-06` (`0` GPU touch).

---

## 1. Blinded 3-Architecture External Acquisition IC Panel & Provenance (`Protocol-11`, `H4` Compliant)

Clean archived pre-audit dossier `NEO_LAB_IC_DOSSIER.md` (`102L`, SHA-256 `a0d77d9059abb513d0e3146a580aca42f00049ae82ece101d8654ee92a0738df`, `0` model/vendor/CLI/internal-ID leaks, `aletheia audit-check` `0` findings) was reviewed read-only in an isolated snapshot by **3 distinct non-Gemini, non-Claude architectures** (`0` Claude per `H4`):

| Reviewer | CLI & Model (Outside Prompt) | Architecture Family | Status & Runtime | Report Path & SHA-256 |
|---|---|---|---|---|
| **R1** | `qwen 0.29.4` / `qwen4-max` (`ext_worker_run.py --read-only`) | Alibaba Qwen-4 | `PASS` (`rc=0`, `300.1s`, `114L`) | `verification/reports/IC_REDTEAM_QWEN.md` (`bbc60f8254585bc367bc06241fe3a77dd9f3fb6e0ac1a14fda049e9fbee774af`) |
| **R2 (Fallback)** | `vibe 3.1.4` / `mistral-large-4-0` (`ext_worker_run.py --read-only`) | Mistral Large 4 *(fallback after `grok-4.7` hit `rc=1` max-turns=2 & `rc=124` `600s` timeout)* | `PASS` (`rc=0`, `38.0s`, `64L`) | `verification/reports/IC_REDTEAM_VIBE.md` (`75d50585141a3a0a605c9360109d785c3ab2acc5082aa65034047ee45815e8dc`) |
| **R3** | `hermes v0.23.4` / `tencent/hy4` (`ext_worker_run.py`; `:free` alias retired 404) | Tencent Hunyuan-4 | `PASS` (`rc=0`, `270.9s`, `118L`) | `verification/reports/IC_REDTEAM_HERMES.md` (`e734cf4663fbbc3570185a1cb432b1f89ddc6b94e28b7d7a4629781e75a76db1`) |

---

## 2. Transparent IC Reconciliation: Unanimity vs. Disagreements (`Law 4`)

### 2.1 Unanimous (`3/3`) Decisions — Hard Law for Execution
1. **#1 Single Highest-Probability Breakthrough = `M5` Narrowed (`DetReduce-Core`):** All `3/3` independently crowned **Batch-/Split-KV-Invariant `NVFP4` Attention + `int64` `O(log|G|)` Outer Split-K Epilogue with Pure-`Init` Lean `4.36.0` Exact-$\mathbb{Q}$ Certificates & Rollout↔Trainer Parity** as `#1` — anchored on today's only unambiguous `$0` PASS (`1/20` SHA-256 digests, `0` ULP), Thinking Machines' named batch-invariance thesis (`W4` Sleeper #1), and `TBIK`/`Detent`'s unsolved MoE/NVFP4/compressed-KV gaps.
2. **KILL Grand Unification (`DetHolo-Loom`) as a 7-Day Deliverable (`3/3`):** Composing `M5 ⊗ M1 ⊗ M3` spans `3` TCBs and `>=40` forward-pass ops vs `107` Lean theorems on only `$104.06` of raw-kernel-capable budget (`Brev $89.72 + Modal $14.34`). Shipping a thin composite triggers instant 5-minute rejection. **Reconciliation:** Ship **one surgical focused wedge** in 7 days; keep `DetHolo-Loom` strictly as the **18-month post-close roadmap slide**.
3. **KILL `M2` (`GaugeThermostat`), `M6` (`Hodge-MoE`), & Master-Weight-Free Full `NVFP4` (`Cayley-in-E2M1`) (`3/3`):**
   - `M2`: Falsified on real H200 `L20` (`tr/F = -0.911..-0.996`, `100%` `-W` false-accept on `d_∞`/Ky Fan/Grassmann); keep the 20-line QR hook strictly as a `$0` diagnostic.
   - `M6`: Requires multi-node `EP >= 16..256` IB+NVLink clusters absent from our budget; simulation + single-GPU PDHG fails diligence.
   - Full master-free `NVFP4` via Cayley: Structurally disproved (`0.278..0.335` `SO(d)` drift, `EF8` `+178%` shadow bit relocation).
4. **KILL `M7` (`Transverse-Tomograph`) & Standalone `M3` (`Aletheia-Loom` RSI) (`2/3` explicit kills `R1/R3`, `3/3` excluded from Top-2):** Cross-gauge `Diag <-> O(d_h)` is falsified `0/6`; `2612.06167v1` shows harness RSI is confounded and iso-token weight-space RSI cannot run inside `1.5h` of Modal. Keep `aletheia cite-audit` + `gVisor` `Oracle-Lock` strictly as `$0` hygiene/verification infrastructure.
5. **Expiring Dec-9 Meta `$93.37` = Use-or-Lose Trap (`3/3`) & Nebius `$117.98` = `$0` Standby (`3/3`):** Do **NOT** let a 5-day fine-tuning credit distort the acquisition thesis or burn critical-path engineer days chasing unrepeatable checkpoints or statistically unreachable deltas (`59/64 -> 63/64` Fisher `p ~ 0.1`; `0/72` rule-of-three 95% upper bound = `4.17%`, requiring `>=600` benign samples to certify `<=0.5%` FPR!). Nebius FT API cannot profile raw PTX/SASS (`$0` spend).
6. **Every Reviewer Flagged `ptxas -> SASS` (`3/3`) & `R1`+`R3` Independently Flagged the #1 Diligence Detonator (`Dynamic NVFP4 Amax Scale Break`):**
   - **Detonator #1 (Day-1 `$0` CPU Kill Gate!):** Our `$0` `1/20` digest PASS used a **fixed `2^30` radix**. Real NVFP4 computes per-tensor FP32 `amax(tensor)/(448*6)` across the **whole batch** (or per-split `E4M3` micro-scales across Split-KV partitions). Injecting a single `8×` outlier in Sequence B shifts every `E4M3` block scale in Sequence A by 3 exponents $\implies$ **`B=1` vs `B=8` and Split-KV `{1,4,16,64}` FAIL on the very first live demo!**
   - **Detonator #2 (`3/3`):** `ptxas -> SASS` TCB hole + `MUFU.EX2` (`~2` ULP non-correctly-rounded hardware `exp2`, breaking exact-$\mathbb{Q}$ `exp2` proofs unless the envelope covers `MUFU.EX2` error AND a verified PTX re-parser + per-kernel SASS CFG refinement + `>=50` injected 1-ULP mutant negative controls are run!).
   - **Detonator #3 (`R1`):** Block-scaled NVFP4 MMA (`kind::mxf4nvf4`, `scale_vec::4X`) requires **`sm_120a`**, NOT `sm_120`!
   - **Detonator #4 (`R1`):** `B=32, T=128K` KV (`24 GiB/seq` BF16 $\implies$ `768 GiB` raw / `192 GiB` at `4×`) **physically OOMs** the 96 GB RTX PRO 6000 (and RTX 5090 32 GB OOMs even `B=8, T=32K`)!
   - **Detonator #5 (`R3` + `R2`):** `2^30 * 2^20 * 2^13 = 2^63` hits the exact signed `int64` overflow ceiling under heavy-tailed inputs unless explicitly clamped/bounded in Lean!
   - **Detonator #6 (`R1`):** Credibility/IP cleanups — (a) `946.4 GB/s` is only `~53%` of RTX PRO 6000's `1.79 TB/s` (target `>=75%` *measured* HBM SOL); (b) drop `WT2 21,926 -> 14.242` bug-fix framing; (c) `V720` `13.8923°` must explicitly carry `||q|| ||k_j||` norm weighting (not angular-only) and stay off `#1`'s critical path; (d) `MoLT` (`license: null`) is IP-tainted by our own detailed code audit without a formal Chinese wall; (e) `"34/34 blinded PASS"` needs third-party timestamps (OpenTimestamps/Sigstore) and zero `opaque`/`extern`/`implemented_by`/`unsafe`/`partial` in theorem TCBs.

### 2.2 Explicit Disagreements Across Reviewers (`Law 4` Transparency)

| Dimension | `R1` (`qwen4-max`) | `R2` (`mistral-large-4-0`) | `R3` (`tencent/hy4`) | Masterplan Resolution |
|---|---|---|---|---|
| **#2 Runner-Up** | **Narrowed `M4`** (Zone-B PDF Airlock + `>=600` benign corpus, `$28` Meta + `$6` Baseten); **KILLED `M1`** (`sm_120a`, `Q1.30` Cayley `1e-8 -> 1e-4` drift, QLoRA-adjacent) | **`M1` (`SiliCert`)** (`NVFP4` + `int64` Split-K + Frozen-NVFP4/Q1.30 LoRA, `$29.72` Brev) | **`M1-β` (`SiliCert-GEMM`)** (standalone `0`-ULP Split-K `{1,2,4,8}` + exact-$\mathbb{Q}$ envelope, `$14.21`); **KILLED `M4`** as `#2` | **Absorb `M1`'s `int64` Split-K into `#1`**; hold **`M1-β` (`sm_120a` Split-K GEMM, dropping `Q1.30` Cayley overclaims)** as technical fallback `#2a`; run **decoupled `M4-lite` (`<=$25–$28` Meta pre-Dec-8 corpus + Zone-B PDF Airlock with `>=600` benign samples)** as `#2b`! |
| **`DetMoLA-sm120` in `#1`** | **KILLED** (`license: null` IP taint + `268×` weak baseline) | **KEPT** inside `#1` (`>=3×` vs `MoLT`) | **KILLED** (`license: null` + 7-day scope) | **Remove `DetMoLA` from `#1` headline** (2/3 kill). Stage `EXP-MOLT-2` strictly as an optional `<$2` secondary math-only stress test after `#1` locks. |
| **RTX 5090 vs RTX PRO 6000** | **RTX PRO 6000 96 GB (`$4.04/hr`)** + **H200 (`$6.48/hr`)** (5090 32 GB OOMs `B=8, T=32K`!) | Brev `$60` `sm_120` + Baseten `$25` | RTX 5090 32 GB (`$0.78/hr`, 40h) for micro-grid | **R1's VRAM arithmetic is mathematically binding:** use **RTX PRO 6000 96 GB** for `B∈{1,8}, T∈{8K,32K,128K}` and **H200 141 GB** for `Gemma-4-31B` rollout↔trainer parity (use 5090 ONLY for `<16 GB` kernel microbenches if needed). |
| **7-Day Realistic Deal Instrument** | **Paid pilot / `$250K–$2M/yr` license / `$5M–$15M` acqui-hire** (not `$1B` yet); NVIDIA = license-only | Acquirer pitch (NVIDIA, Thinking Machines, RLVR labs) | **Sub-`$400M` Neptune/Gretel-lane tuck-in** ceiling; NVIDIA = weak buyer / license-only | **Calibrate outreach honestly:** lead with **Thinking Machines Lab, Anthropic, OpenAI, xAI** for paid pilot / strategic license / primitive tuck-in; approach **NVIDIA** strictly for TRT-LLM/ModelOpt licensing. |

---

## 3. Final Ranked Neo-Lab Acquisition Masterplan

| Rank | Initiative | Core Deliverable & Exact Scope | Target Acquirers / Licensees | Committed Budget | Hard Kill Gate |
|---:|---|---|---|---:|---|
| **#1 (PRIMARY)** | **`DetReduce-Core` (`M5-α` $\oplus$ `M1` Split-K Epilogue)** | **Batch-/Split-KV-Invariant `NVFP4` Attention + `int64` `O(log|G|)` Outer Split-K Epilogue** (`sm_120a`), Lean `4.36.0` exact-$\mathbb{Q}$ + scale-invariance certificates, SASS translation validation (`MUFU.EX2` envelope + `>=50` mutant rejection), & live `Gemma-4-31B` `KL = 0.0` RLVR parity (`30` steps, `H200`) + 1 surgical `B200 sm_100` portability test. | **Thinking Machines Lab, Anthropic, OpenAI, xAI** (primary); **NVIDIA** (TRT-LLM license); Together/Fireworks/Modal/Baseten (secondary) | **`$107.06`** (`$64.64` Brev `sm_120a` + `$25.08` Brev `H200` + `$14.34` Modal `B200` + `$3.00` Baseten `gVisor` + `$0` Lean/CPU) | **D1 `$0` Dynamic-NVFP4 Amax Gate MUST PASS first!** Kill if any grid cell differs (`!= 0` ULP), tax `>1.15×` at `T=32K`, `ΔNLL > +0.002`, `<100%` mutant rejection, or `KL != 0`. |
| **#2a (TECH FALLBACK)** | **`SiliCert-GEMM` (`M1-β`, No Cayley Overclaim)** | If full-model MoE/MTP parity (`PP3`) hits `sm_100`/budget walls, lock **standalone `0`-ULP Split-K `{1,2,4,8}` `sm_120a` `NVFP4` GEMM epilogue** (`>=75%` measured HBM / `>=85%` cuBLASLt SOL, `0 B` spill, exact-$\mathbb{Q}$ envelope, verified re-parse). | **NVIDIA** (license), **Meta / xAI**, inference-compiler buyers (CentML lane) | *(Shared inside `#1` Brev/Baseten envelope — `$0` incremental!)* | Kill if `sm_120a` `kind::mxf4nvf4` fails to assemble, `<80%` cuBLASLt SOL, or any `>=1` ULP drift across Split-K `{1,2,4,8}`. |
| **#2b (DECOUPLED CARVE-OUT)** | **`M4-Lite`: Zone-B Untrusted-PDF Airlock + `>=600`-Sample Adversarial Corpus** | **Strictly decoupled from `#1`!** Use capped `<=$28.00` expiring Meta credit (hard stop **Dec 8**, let `$65.37` lapse cleanly!) to bank a portable, leakage-free **`3,200–4,000`-row adversarial + `>=600`-sample benign** scientific-PDF/VLM corpus + `gVisor` Zone-B non-interference theorem (`0%` ASR on untrusted PDFs). | **Google DeepMind** (license for `science-skills#18` airlock gap), **Anthropic**, **Meta**, Promptfoo/Gretel/Lakera security lane | **`$34.00`** (`$28.00` expiring Meta + `$6.00` Baseten `gVisor`; `$65.37` Meta lapsed intentionally) | Kill if benign corpus `<600` rows (unprovable `<=0.5%` FPR), any Zone-B taint escape (`>0%`), or bleeds `>0.5` engineer-day from `#1`. |
| **#3 (`$0` ANNEX)** | **`aletheia cite-audit` + `HoloIR-Rec` (`leanncd` `Fin n` + `lemma` Tier-1 Pattern)** | Pure-stdlib Apache-2.0 `aletheia/cite_witness.py` (`O(N+M)` `[s,p,sent]` quotes, `P416` `/EmbeddedFiles` `PHANTOM_SUPPLEMENT`, `P417` `HEAD` CI + `import all`, Zone-B airlock, `Gate-29`, `100%` `--guards` mutation) + Pure-`Init` Lean `4.36.0` `MoLT` Props 1–2 & `leanncd` `Fin n` core. | Open-source technical credibility & `HALO Dec-13` `XT-10` verification showcase | **`$0.00`** (Local CPU / Lean `4.36.0`) | Kill if any `audit-check` finding, `<100%` `--guards` mutation kill, or `>0` 13-gram overlap with `HALO` `eval_120`. |
| **KILLED / DEFERRED** | **`DetHolo-Loom` (7d), `M2`, `M6`, `M7`, Master-Free Cayley, Standalone RSI** | `DetHolo-Loom` $\to$ **18-month roadmap slide only**; `M2` $\to$ 20-line QR diagnostic hook (`$0`); `M6` $\to$ deferred until multi-node IB exists; `M7` & Master-Free Cayley $\to$ permanently killed; Nebius `$117.98` $\to$ untouched standby (`$0`). | N/A | **`$0.00`** | Do not reopen without new multi-node IB hardware or disproof of Probe 1/2 obstructions. |

---

## 4. The 3 Undeniable Killer Proof-Points (Reconciled From `R1/R2/R3`)

1. **PP1 — Scale- & Batch-Invariant `int64` Certificate + Live `sm_120a` Digest Identity (Kills `W4` & `W2`):**
   - *Exact Lean `4.36.0` Certificate (`0` `sorry`/`Classical.choice`/`native_decide`/`opaque`/`extern`/`unsafe`/`partial`, `import all` $\subseteq \{\text{propext}, \text{Quot.sound}\}$, `leanchecker --fresh RC=0`):* Prove (i) `int64_tree_reduce_comm_monoid` over **$\mathbb{Z}$ / exact $\mathbb{Q}$** with explicit non-overflow guard `N * X_max * 2^Q < 2^63` (handling heavy tails via proved saturation/shift!); (ii) **Scale-Invariance (`ι` commutes with batch concatenation & Split-KV partitioning)** via static calibration-derived or strictly per-sequence/per-block-16 `amax` (directly closing the R1/R3 dynamic-amax counterexample!); (iii) exact-$\mathbb{Q}$ directed-rounding interval for `exp2(x - m)` covering `MUFU.EX2` `~2`-ULP error, subnormals, `±0`, `NaN`, `±Inf`.
   - *Exact Silicon Metric:* RTX PRO 6000 (`sm_120a`, 96 GB) — identical full-logits SHA-256 across `B ∈ {1, 8} × Split-KV ∈ {1, 4, 16, 64} × T ∈ {8K, 32K} × 3 seeds` (`96` runs) + hero cells `B ∈ {1, 8} × T = 128K` (4× compressed KV, `48 GiB <= 96 GB`); `0 B` spill, `<=128` regs/thread, **`>=75%` measured HBM SOL**, overhead **`<=1.08×` at `T>=32K` / `<=1.15×` at `T=8K`** vs same-SKU BF16 FlashInfer/FlashDecoding, `ΔNLL <= +0.002`.
   - *Falsification Baseline:* `FlashInfer`/`FlashDecoding` + `torch.use_deterministic_algorithms(True)`, `TBIK (2511.17826)`, `Detent (2611.10611, 1.04–1.17×)`.
2. **PP2 — Lean $\to$ PTX $\to$ SASS Translation Validation + Verified Re-Parser + `>=50` Live Mutant Kills (Kills `PTX-in-Lean` & `lemma`):**
   - *Exact Certificate:* Per-kernel SASS CFG refinement (`cuobjdump -sass` + `nvdisasm`) mapping every straight-line `FFMA`/`FADD`/`FMUL`/`MUFU.EX2` to matching PTX rounding/FTZ semantics (no silent reassociation or `--use_fast_math` drift) + **verified `.ptx -> HoloIR` re-parser** closing the pretty-printer TCB hole.
   - *Exact Silicon Metric:* `ptxas -v --gpu-name sm_120a` `0 B` spill; Thue-Morse timing ratio `<=1.001×`; `compute-sanitizer` (`memcheck`/`racecheck`/`synccheck`) `0` errors; bit-identical digest between Lean exact-$\mathbb{Q}$ CPU oracle and live GPU across `>=10^6` adversarial inputs (subnormals, `±0`, `NaN` payloads, ties, max-magnitude); **`100%` (`50/50`) rejection of deliberately injected 1-ULP/race/overflow mutants**!
   - *Falsification Baseline:* `PTX-in-Lean (2611.04447)` (floats-as-reals, no `sm_120a`, no SASS), `Fortuna/lemma v0.1.0` ($\mathbb{R}$-equality, warns-on-NaN-and-admits, `LEMMA_STRICT=0`, `3/3` broken BendTT CI).
3. **PP3 — Zero-KL Rollout↔Trainer RLVR Parity + MoE Total-Order Routing + `B200` Portability Probe (Economic Proof):**
   - *Exact Certificate:* Structural DAG induction over certified leaf ops with machine-checked certified/uncertified leaf manifest + **MoE total-order tie-break lemma** on `(logit, expert_id)` with frozen capacity-dropping & aux-bias updates during rollouts.
   - *Exact Model Metric:* Brev `H200` (`141 GB`) — `Gemma-4-31B` (`NVFP4 + int64` epilogue), **30-step `CISPO` RLVR (`16` rollouts/step, `T=8K`)**: **`KL(rollout || trainer) = 0.0` exact**, `pass@1 >= 26.6%` on 64-task Pure-`Init` Lean set (within `<=2` pts of non-deterministic BF16 at iso-step), `100%` keep-set retention, throughput `>=0.92×` stock; plus 1 `Nemotron-3.5-30B` MoE forward parity check (`B ∈ {1, 8}`) and 1 surgical Modal `B200 sm_100` certificate-portability test (honestly narrowing to `sm_120a` if `tcgen05`/TMEM diverges).

---

## 5. Exact 7-Day Execution Roadmap, Budget & `HALO Dec-13` Alignment

### 5.1 Budget Summary (`$141.06` Committed / `$415.40` Available — `$274.34` Preserved/Lapsed!)
| Pool | Available | Committed | Unspent / Lapsed | Exact Purpose |
|---|---:|---:|---:|---|
| **NVIDIA Brev (`sm_120a` + `H200`)** | `$89.72` | **`$89.72`** | `$0.00` | `$64.64` (`16.0h` RTX PRO 6000 `96 GB` @ `$4.04/hr`) for PP1/PP2 narrowed grid + `$25.08` (`3.87h` `H200` `141 GB` @ `$6.48/hr`) for PP3 `Gemma-4-31B` 30-step `KL=0` RLVR + `Nemotron-3.5-30B` MoE parity |
| **Modal (`B200 sm_100`)** | `$14.34` | **`$14.34`** | `$0.00` | Single surgical `~1.5h` `B200 sm_100` certificate-portability probe on Day 6 (gated strictly on D1–D5 PASS!) |
| **Baseten (`gVisor` microVMs)** | `$99.99` | **`$9.00`** | `$90.99` held | `$3.00` (`1,734` VM-min) PP1/PP2 `Oracle-Lock` receipts + `$6.00` (`3,468` VM-min) `M4-lite` Zone-B PDF airlock + `>=600` benign audit |
| **Meta API (EXPIRES Dec 9 15:00 PST)** | `$93.37` | **`$28.00`** | `$65.37` lapsed | Hard-capped Dec-8 decoupled `M4-lite` corpus bank (`3,200–4,000` leakage-free rows + `>=600` benign samples); `$0` on `#1` critical path |
| **Nebius Managed FT API** | `$117.98` | **`$0.00`** | `$117.98` standby | Structurally unusable for raw PTX/SASS kernel verification; do NOT force-spend |
| **Local Lean `4.36.0` / CPU** | `$0.00` | **`$0.00`** | Unmetered | Day 1–2 dynamic-amax counterexample, Lean certs, re-parser, `ptxas --gpu-name sm_120a`, `50` mutant tests, `aletheia cite-audit` |
| **TOTAL** | **`$415.40`** | **`$141.06`** | **`$274.34`** | *Every GPU dollar gated behind Day-1 `$0` Dynamic-NVFP4 Amax Kill Gate!* |

### 5.2 Day-by-Day Schedule (`Dec 4–11` $\to$ `HALO Dec-13` Showcase Lock)
- **Day 1 (Dec 4–5, `$0.00`):** **(MANDATORY GATE 0)** Run the 12-line **Dynamic-NVFP4 `amax` / Per-Split `E4M3` Counterexample** on CPU (`B ∈ {1, 2, 8}`, inject `8×` outlier into Seq B). Implement static-calibration vs per-sequence/per-block-16 `amax` fix, re-measure `ΔNLL`, and prove `int64` scale-invariance + `N*X_max*2^Q < 2^63` overflow + `MUFU.EX2` exact-$\mathbb{Q}$ envelope in Pure-`Init` Lean `4.36.0` (`import all`, `leanchecker --fresh RC=0`). **If Gate 0 fails unfixably, HALT GPU spend immediately!**
- **Day 2 (Dec 5–6, `$0.00`):** Build verified `.ptx -> HoloIR` re-parser + `cuobjdump`/`nvdisasm` SASS CFG checker + `50`-mutant negative-control harness (`100%` reject) + assemble `sm_120a` (`kind::mxf4nvf4`) offline via `ptxas -v --gpu-name sm_120a` (`0 B` spill). In parallel (`$0`), land `aletheia/cite_witness.py` (`aletheia cite-audit`, `Gate-29`, `100%` `--guards` mutation) + `EXP-MOLT-1` Pure-`Init` Lean Props 1–2 (`HALO XT-10`).
- **Day 3–4 (Dec 6–8, `$64.64` Brev `sm_120a` + `$28.00` Meta decoupled):** Execute PP1/PP2 on RTX PRO 6000 (`sm_120a`, `96 GB`): `96`-run narrowed grid (`B ∈ {1, 8} × Split-KV ∈ {1, 4, 16, 64} × T ∈ {8K, 32K}`) + `B ∈ {1, 8} × T = 128K` hero cells, same-SKU FlashInfer/FlashDecoding BF16 reference, `>=10^6` adversarial oracle match, `compute-sanitizer`, Thue-Morse timing (`<=1.001×`). Concurrently (max 0.5 eng-day, **hard stop Dec 8** before Dec-9 15:00 PST expiry!), execute decoupled `M4-lite` `$28` Meta corpus bank + `$6` Baseten `gVisor` Zone-B PDF airlock (`>=600` benign samples).
- **Day 5 (Dec 8–9, `$25.08` Brev `H200` + `$3.00` Baseten `gVisor`):** Execute PP3 on `H200` (`141 GB`): `Gemma-4-31B` `NVFP4 + int64` 30-step `CISPO` RLVR (`KL = 0.0`, `pass@1 >= 26.6%`, `100%` keep-set, `>=0.92×` throughput, attaching 20-line QR hook for `$0` full-dim `L20` telemetry!) + `Nemotron-3.5-30B` MoE total-order routing parity (`B ∈ {1, 8}`).
- **Day 6 (Dec 9–10, `$14.34` Modal `B200`):** Execute ONE surgical `sm_100` (`B200`) certificate-portability test (if `tcgen05`/TMEM diverges, document honestly and scope claims strictly to `sm_120a`!). Seal third-party OpenTimestamps/Sigstore SHA-256 receipts inside `gVisor`.
- **Day 7 (Dec 10–11, `$0.00`):** Freeze code, artifacts, and `100%`-mutated verification harnesses; execute blinded multi-arch external re-audit (`Protocol-11`, `0` Claude).
- **Dec 12–13 (`HALO Dec-13` Showcase Lock — 2-Day Verification Slack, ZERO New Scope!):** Independent clean-room replay of PP1/PP2/PP3 + `HALO` `XT-10` (`Pure-Init` Lean `4.36.0` unseen families incl. `MoLT` Props 1–2 & `leanncd` `Fin n`) + outreach packet strictly targeting **Thinking Machines Lab, Anthropic, OpenAI, xAI** infra leads (and NVIDIA TRT-LLM licensing).

---

## 6. `aletheia cite-audit` Merge Plan (`$0` CPU Annex — Zero Bloat)

Absorb the exact deterministic primitives from DeepMind's Dec-2026 `scientific-literature` (`v1.1.0`) + `PriorLabs/autofit` (`report_text.py`) into `Foundation-0/aletheia` (`publish/aletheia-s168-velocity-engine/aletheia/`) using **100% pure Python 3 stdlib, exact $\mathbb{Z}/\mathbb{Q}$ (`0` floats, `0` bare asserts, R4 3-mode `-I` bit-identical)**:
1. **`aletheia/cite_witness.py` (`aletheia cite-audit`, `~500` LOC):**
   - `decompose_source_artifact`: read-only `strict_io`-capped PDF `/URI` + `/EmbeddedFiles` census, fail-closed **`PHANTOM_SUPPLEMENT`** gate (mechanically catches `P416` `arXiv:2612.03144v1` orphan `\embedfile`), grouped multi-row table forward-filler, and **`O(N + M)` token-trigram `[section, paragraph, sentence]` / `[folio, line]` (`Protocol-16`) byte-span index** (curing `science-skills#18`'s `O(N·M^2)` `21.75s` lockup!).
   - `verify_citation_targets`: polite-pool CrossRef/OpenAlex 5-step metadata cascade + explicit paywall abstention + GitHub/HF code-citation extension (**`LICENSE_NULL_QUARANTINE`**, **`COMMIT_PIN_DRIFT`**, **`UNVERIFIED_HEAD_NO_GREEN_CI`** catching `P417` `rleshner/erdos-561`, chaining into `lean_r13b.py` + `import all` `AuditAxioms`).
   - `bind_claims_to_coordinates`: Zone-B `supervision_airlock.py` PDF prompt-injection isolation + deterministic integer-coordinate quote resolution (`COORD_OUT_OF_RANGE` / `QUOTE_HASH_MISMATCH`) + clean-room verbatim-numeric/sign/unit conservation check (from `autofit` `report_text.py`) emitting `aletheia.cite_audit.v1` JSON bound into `claim_witness.py` (`P_CTW`).
2. **`Gate-29` Diagnostic (`aletheia/diagnose.py` & `audit_check.py`):** Flags `PHANTOM_SUPPLEMENT`, `COMMIT_PIN_DRIFT`, `UNVERIFIED_HEAD_NO_GREEN_CI`, `LICENSE_NULL_QUARANTINE`, and unindexed prose quotes under `--strict-citations`.
3. **Thin `agentskills.io` Skill + `100%` `--guards` Mutation Suite:** `skills/aletheia-cite-audit/SKILL.md` + `tests/test_cite_witness.py` passing `100%` `aletheia mutate --guards` over all 7 planted fault classes.

---

## 7. Clean `Protocol-23` Upstream PR & Feedback Queue (Staged — Zero Unsolicited Pushes, Zero Host Paths)

All items verified `isPrivate == false` and strictly license-checked (`0` code copied from `license: null` repos; zero internal IDs/host paths in any external text; submit ONLY on PI approval):

| Priority | Target Public Repo / Paper | License | Exact Verified Catch & Minimal Clean Contribution |
|---|---|---|---|
| **P0** | **`PriorLabs/autofit`** | `Apache-2.0` | **PR-1:** Fix proved `float32` Hessian cancellation in `src/autofit/core/postprocess.py:L291-293` (`-2.67e-5` sign-flip, `27.44×` error aborts temperature Newton at iter 0) $\to$ centered `(q * (logp - mean_logp[:, None])**2).sum(axis=1)` + `K=100` unit test. *(Follow-on P1/P2: nested OOF postprocess, `seed_base`, `normalize=True` in prompt example.)* |
| **P0** | **`Fortuna-laboratories/lemma`** | `Apache-2.0` | **PR-1:** Fix broken `.github/workflows/tier1-verifier.yml` (`3/3` failing `test_fold_soundness.py` BendTT `--verdict` tests missing `elan` + Lean `v4.34.0`). **PR-2:** Fail-closed `--reject-nonfinite` admission flag (currently warns on `NaN`/mismatch and admits) + surface `strict_claim_derived`. |
| **P1** | **`rleshner/erdos-561`** | `MIT` | **PR-1:** Re-run and restore green CI + empty-env replay receipt on refactored `HEAD db0a8793c1` (CI `#47255729709` cancelled at `71s`). |
| **P1** | **`terrorproforma/GraPHIC`** | `MIT` | **5 staged PRs:** `F1` 2D Darwin `b_theta_self`/`e_theta_ind` symmetry fix, `F2` Crouzeix–Palencia `C=1+sqrt(2)` wire-up, `F3` Powis `int64`/doc parity, `F5` `O(log_2|G|)` butterfly `int64` warp reduction, `F7` Entity attribution + CI. |
| **P1** | **`mit-zardini-lab/leanncd`** | `null` *(issue/PR ask)* | **Issue/PR:** Request explicit OSI `LICENSE`, add Lean `4.36.0` CI workflow + wire orphan `validate_endogenous_linear`, replace unnecessary `Classical.choice` on `Bool` (`OpticNormalForm`/`SavedValue`) with constructive `fun _ => true` + `Fin n` Kahn toposort. |
| **P2** | **`hustvl/MoLT`** | `null` *(issue only!)* | **Issue-only technical notes (zero code copy):** Request explicit SPDX `LICENSE`; flag `decoding.py` `256–1,024`-reg spills (`D=128`, `T=32K–128K`), all-split `O(L)` mux, `_decode_workspace` leak, `u_molt.py` `9/12`-layer eager `einsum` + `torch.cat`, and iso-FLOP / `detach=False` eval notes. |
| **P2** | **`arXiv:2612.04487v1` & `2612.03144v1`** | Preprints | Polite factual `v2` errata notes only (`2612.04487v1`: `Eq. 2.29`/`2.46` typos + finite-$e$ $Q_\nu$ caveat; `2612.03144v1`: missing embedded PDF supplement + `Q=18480->1680`). |
