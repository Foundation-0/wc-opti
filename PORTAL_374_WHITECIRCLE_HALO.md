# Portal 374 — White Circle HALO Competition, Research Portfolio, Notion Guides & `whitecircle/halo` Technical Excavation + 1-Week Aletheia & SiliStack Attack Blueprint

- **Portal ID:** `Portal 374` (`Wave-43`, `2026-12-03 UTC`)
- **Primary Sources (100% Public Read-Only / Zero-Bypass / Addendum `#5795`):**
  1. Competition Portal: `https://whitecircle.com/halo/competition` (`competition.md` alternate, HTTP `200`)
  2. Research Overview: `https://whitecircle.com/research/halo` (`halo.md` alternate, HTTP `200`)
  3. Notion Participant Guide (`#5795`): `https://whitecircle.notion.site/Halo-Competition-Participant-Guide-426c3dbe979081339184c8e3efef870d` (`110` blocks + `11` subpages, public `reader`, `requireLogin=false`)
  4. Notion Credits Guide (`#5795`): `https://whitecircle.notion.site/Credits-426c3dbe9790812b8c90e68c7f968853` (`89` blocks + `12` subpages, public `reader`, `requireLogin=false`, **all promo/redemption codes & claim URLs strictly redacted**)
  5. Official GitHub Repository (`SOP-9` / `SOP-10`): `https://github.com/whitecircle/halo` (`main` + `competition` branch [`46` ahead, `7` behind `main`], `v1.3.0` released `2026-12-01T02:16:49Z`, PyPI `whitehalo==1.3.0`)
- **Companion Machine-Readable Artifacts:**
  - Depth 1 $\to$ 2 Link DAG: `$HOME/Projects/expedition/scratch/PORTAL_374_HALO_DAG.json` (`389` nodes [`1` D0, `155` D1, `233` D2], `428` edges, `12` GH repos, `17` HF artifacts, `2` sensitive claim URLs suppressed)
  - Turn-0 `SOP-19` Interposition: `$HOME/Projects/expedition/scratch/portal_374_interpose.json` (`5/7` automatic pillar matches, `8` `epistemic_rag` exact-operator hits)
- **Novelty & Audit Classification (`Law 4`):** **`N0`** (strict portal excavation, code/architecture audit, and pre-execution strategic blueprint; zero invented empirical GPU numbers).
- **Execution Mode (`K-06`):** Strictly **CPU-only** in this session (`0` local GPU allocations, `0` PyTorch/CUDA imports, `0` `.pyc` / `git push` / `gh issue create`).

> [!IMPORTANT]
> **Critical Disclosures (Hardware, Eligibility Clock, & Strict Redaction)**
> 1. **Hardware Execution Gate:** White Circle Halo explicitly supports **NVIDIA Hopper (`H100`, `H200`) and Blackwell (`B200`, `B300`, `RTX 6000 PRO`)** on **x86_64 Linux** with **NVIDIA driver `R580+`** (`PyTorch 2.11.0+cu130`, `whitehalo==1.3.0`), and explicitly **refuses** Ampere (`A100`, `RTX 3080/3090`), Ada (`RTX 4090`), Macs, and laptops. **Local workstations cannot run valid HALO competition evaluations or trainings**; all GPU execution must run on partner cloud GPUs (`Modal`, `HuggingFace Jobs`, `Nebius AI Cloud`, `NVIDIA Brev`, `Baseten`).
> 2. **Deadline & Registration Clock:** Applications on Luma (`https://luma.com/ykoj0t48`, `2,921` guests, approval-gated) closed **Nov 30, 2026**. The active competition window runs **Dec 1–10, 2026**, with hard cutoff **Dec 10, 2026 at 11:59 PM CET (`22:59 UTC` / `5:59 PM EST` / `2:59 PM PST`)** — leaving **~7 days 21 hours** as of `2026-12-03T02:06Z`. Judging runs **Dec 11–17**, and winners are announced **Dec 18**. Because Addendum `#5795` supplies the accepted Participant Guide and Credits pages, confirm immediately on Day 1 that the PI's accepted Luma email + GitHub handle match `<user>/halo-private` and `competition/submission.yaml`.
> 3. **Strict Credits Redaction:** All participant promo codes, API keys, redemption codes, claim form links, and private Discord invite URLs observed in the public Notion pages are replaced everywhere with `[REDACTED_CODE]`, `[REDACTED_CLAIM_URL]`, or `[REDACTED_INVITE]`. Only provider names, dollar/credit amounts, hardware rates, expiration rules, and workflow constraints are documented.

---

## 1. Competition Rules, Scoring Rubrics, 22 Tracks, Prizes & Legal Terms

### 1.1 Timeline, Eligibility & Participation Rules
- **Team Size:** Solo (`1`) or teams of up to **`4`** participants (`Team lead: @handle` listed in writeup; teams can pool Modal workspace credits and share one `<user>/halo-private` repo).
- **Submissions per Team:** Teams may submit across multiple tracks, **provided every track claim has its own verifiable implementation/artifact** (`Partner Best-Use` tracks are **not** separate projects — they evaluate partner-platform usage across your Optimization or Post-Training project via `Platforms used` disclosure!).
- **Hard Bans & Auto-DQ (`AGENTS.md`, `competition/SUBMISSION.md`, `terms.md` §5):**
  - **Zero prompt injection / judge manipulation** anywhere in code, datasets, model outputs, or writeups $\implies$ immediate disqualification.
  - **Zero edits to reference benchmark files** under `scripts/benchmarks/reference/` (`compare.py report` rejects modifications to reference configs/checks).
  - **Zero dependency installs at evaluation rerun (`--run.command`):** Rerun cap is **`30 minutes`** (must complete at least **2 baseline runs + 2 modified runs** inside 30 min without modifying `pyproject.toml`/environment packages or downloading unpinned weights unless specified in `run.command`).
  - **Repository & History Hygiene:** No single file `> 10 MB`, total repo git-history change `< 100 MB`, zero symlinks, zero git submodules, zero API keys/secrets (if claiming coding-agent optimization workflows, scrub agent trajectories with `trufflehog`).
  - **Terms & Legal IP Split (`whitecircle.com/halo/competition/terms`, dated Nov 26, 2026, §§1–14):**
    - White Circle PBC (Delaware) is sponsor/administrator; **§6.2 IP Split:** contributions/modifications to Halo itself are governed by the **Halo License** (`Apache-2.0` + Supplemental Terms: commercial agreement required if Training-as-a-Service [TaaS] revenue `> $20M/yr`, plus model-card attribution if Annual Revenue `> $20M`), whereas **separable scripts, training recipes, configs, datasets, and eval harnesses** remain **Apache-2.0** (matching `competition/LICENSE` vs `APACHE-2.0.txt`!).
    - **§8 Winner Verification:** Winners have **14 days** post-notice to complete KYC/AML, tax forms, and publish final public writeup/code; cash payouts follow within **~30 days**.

### 1.2 Prize Pool (`$400k` Total: `$250k` Cash + `~$150k` Partner Credits / Hardware)
*(Note: Early Luma registration page `luma.com/ykoj0t48` still displays stale pre-launch copy reading "16 tracks" and "$1.5M credits"; live `whitecircle.com/halo/competition`, Notion `Prizes`, and `competition/submission.yaml` supersede it with **22 tracks** and a **$5M credit pool**.)*

| Award Tier | Cash / Hardware / Credits Breakdown | Scope & Notes |
|---|---|---|
| **Overall Top 3** | **`$30,000` / `$15,000` / `$10,000` cash** | Best submissions across the entire competition (`AWS Best Overall` is a surprise award + AWS eval infra) |
| **Per-Track Winners (`22` tracks)** | **`$5,000` / `$3,000` / `$1,000` cash per track** | `7` Optimization + `7` Post-Training + `7` Partner Best-Use + AWS Best Overall |
| **OpenAI Special Prize** | `$10,000` / `$5,000` / `$2,500` | OpenAI / Codex & GPT-OSS integration |
| **Meta Special Prize** | `$10,000` / `$5,000` / `$2,500` Model API | Best use of Meta models (`opt-meta` / `ft-meta`, Muse family) |
| **Thinking Machines Special Prize** | `$7,000` / `$5,000` / `$3,000` Tinker credits | Inkling-2 / Inkling-2-Mini tracks (`opt-inkling` / `ft-inkling`) |
| **Modal / Baseten / Nebius Specials** | Each `$5,000` / `$3,000` / `$2,000` credits | Best platform utilization (`partner_tracks`) |
| **HuggingFace Special Prize** | `5,000` / `3,000` / `2,000` HF credits | Datasets, models, Spaces, HF Jobs (`opt-hf` / `ft-hf`) |
| **OpenRouter / Google DeepMind** | Each `$2,000` / `$1,000` / `$500` | OpenRouter evals/routing & Google Gemma 4 (`opt-gemma` / `ft-gemma`) |
| **Mistral / Lovable / NVIDIA / Firecrawl** | Mistral `$1k/$500/$250`; Lovable `3k/1.5k/500` credits; NVIDIA **`RTX 5080`**; Firecrawl `1 mo Standard` | Multi-partner synergy rewards |

### 1.3 Complete Track Roster (`22` IDs in `competition/submission.yaml`)

| Family / Partner | Optimization Track ID (`opt-*`, per-GPU ranked) | Post-Training Track ID (`ft-*`, AWS top-5 retrain) | Notes & Primary Frontier Models |
|---|---|---|---|
| **OpenAI (`gpt-oss`)** | `opt-gpt-oss` | `ft-gpt-oss` | `gpt-oss-20b` / `120b` (interleaved biased experts, MXFP4/BF16, `Issue #267`) |
| **Google (`gemma`)** | `opt-gemma` | `ft-gemma` | `Gemma 4` (`E2B/E4B/26B-A4B/31B`), `head_dim=512` global attn, `BOS=2` trap |
| **Mistral (`mistral`)** | `opt-mistral` | `ft-mistral` | `Mistral Small 4 119B` (`MLA` + MoE `128` experts, FP8 checkpoint dequant) |
| **Thinking Machines (`inkling`)** | `opt-inkling` | `ft-inkling` | `Inkling-2-Small` (`32B-A3B`) + `Inkling-2-Mini` (`looped` + attn residuals + frozen bank) |
| **Meta (`meta`)** | `opt-meta` | `ft-meta` | `Muse Spark Open` (OOM at 8k, `9s/19s` `dequant_triton`), `Muse Glimmer 30B` (added Dec 2) |
| **NVIDIA (`nemotron`)** | `opt-nemotron` | `ft-nemotron` | `Nemotron 3.5 Super VL 120B-A12B` & `Lightning 30B-A3B` (Mamba-2 + gateless MoE + MTP, added Dec 2) |
| **HuggingFace Open (`hf`)** | `opt-hf` | `ft-hf` | Open HF families (`Qwen3.5-35B-A3B`, `GLM-4.7-Flash`, `LFM2.5-8B-A1B`, shared `halo` kernels/data) |
| **Partner Best-Use (`7`)** | `modal`, `baseten`, `nebius`, `openrouter`, `firecrawl`, `lovable`, `white-circle` | Same (`partner_tracks` array in `submission.yaml`) | Not separate apps — awarded from `Platforms used` across `opt-*`/`ft-*` projects |
| **Overall Sponsor (`1`)** | — | — | `AWS Best Overall` surprise award (`AWS` supplies evaluation compute) |

### 1.4 Scoring Rubrics & Submission Pipeline (`setup.sh` + GitHub App Priority Log)
1. **Optimization Rubric (`100 pts`, ranked per GPU type `H100`/`H200`/`B200`/`B300`/`RTX 6000 PRO`):**
   - **`35 pts` End-to-End Geomean Speedup:** Geometric mean across **all** required benchmark grid points (`1k, 2k, 4k, 8k, 16k, 32k` at `b=1` & `b=max`, plus `64k, 128k` long-context where defined). Speedups within measurement noise score **`0`**; slowdowns actively pull the geomean down! Verified via `scripts/benchmarks/reference/compare.py` enforcing: `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`, `signals`, `cold_launches`, `whole_launch`, and **CPU time guard**.
   - **`20 pts` Uniqueness / Priority:** **`halo-competition` GitHub App** scans up to **50 branches** in `<user>/halo-private` every **~30 minutes**, timestamping commits & code hashes to break ties in favor of whoever landed a working idea first! **Push incremental modular commits early.**
   - **`15 pts` Single-Step Time** (pure warm step speed).
   - **`15 pts` LoC & Modularity** (clean upstream-quality abstractions, low diff footprint).
   - **`15 pts` Technical Writeup** (rigorous bottlenecks, roofline/trace proof, failure modes).
2. **Post-Training Rubric (`100 pts`, top 5 per track retrained from scratch on AWS by judges!):**
   - **`35 pts` Objective Eval + Fresh Unseen Items:** Evaluated across **3 seeds**, strict **contamination audit**, **general-capability retention check**, and previously unseen judge test items.
   - **`20 pts` Practical Usefulness:** Explicit reward for models that solve tasks cleanly with **fewer, lighter tool calls** and bounded overhead (e.g., `GLM-4.7-Flash-Coder` parallel tool calls!).
   - **`20 pts` Data & Eval Rigor:** Dataset provenance, license attribution, ablations, clean baseline parity.
   - **`25 pts` Writeup:** Reproducible from-scratch recipe (`<=30m`/bounded), clear negative controls, ablation storytelling.
3. **Mandatory Submission Workflow (`competition/SUBMISSION.md` + `setup.sh`):**
   - Run `competition/setup.sh` from `competition` branch $\to$ forks `whitecircle/halo` (`<user>/halo`) and creates `<user>/halo-private` (`work` branch + recorded `base_commit`) with `halo-competition` App access (<=50 branches synced every ~30m).
   - Fill `competition/submission.yaml` (`schema: 1`, `final_review: true` when locked, `optimization.*` / `finetune.*`, `partner_tracks`, `run.command`, HF URLs, Space/Lovable writeup link, X post URL for `finetune.post`, optional for `optimization.post`).
   - Publish model weights/adapters + datasets to HuggingFace, plus a public HuggingFace Space or Lovable writeup naming `Platforms used` and `Team lead: @handle`.

---

## 2. Full Compute & Partner Credits Breakdown (`$5M` Pool; Strictly Redacted)

Every credit/API grant documented in `Credits` (`426c3dbe9790812b8c90e68c7f968853`) and all `12` subpages (`notion_redacted.txt`) is consolidated below with **zero leaked codes or URLs**:

| Provider | Participant Amount | Hardware / API Scope & Rate Details | Expiration / Critical Gotchas | Primary HALO Target | Codes / Claim Links |
|---|---|---|---|---|---|
| **White Circle** | **`$500`** | White Circle Policy Guard API / `WhiteCircleScorer` GRPO policy rewards (`view: full`, text + tool calls + images) | Promo tier defaults to **~5 Events/sec** per-project rate limit (`POST /api/events` returns HTTP `200` with per-event `status: failed` -> `Issue #327` silent GRPO batch drops if unpaced!) | `white-circle`, all `ft-*` RL safety/anti-Goodhart tracks | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **Modal** | **`$200`** (team-poolable!) | Serverless H100 (`~$3.95/hr`, ~50h), B200 (`~$6.25/hr`, ~32h), H200, B300, RTX 6000 PRO; up to **8 GPUs/container**; R580+ supported | **Team pooling:** all members (`<=4`) can pool credits into one Modal Workspace (`$400–$800` shared!). Use Modal Volumes for HF cache & `TRITON_CACHE_DIR`; `modal run --detach` for >client disconnect runs; kill idle containers | `modal`, `opt-*` sweeps & `30m` rerun validation, `ft-*` multi-GPU EP8 runs | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **Baseten** | **`$200`** | Serverless GPU sandboxes (RL rollouts / eval servers) + Model APIs + Training compute | Ideal for isolated multi-turn RL environments & fast OpenAI-compatible teacher/eval hosting | `baseten`, `ft-*` agentic RL sandboxes | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **HuggingFace** | **`150 credits`** | HuggingFace Jobs (`RTX 6000 PRO` **`$2.75/hr`** [~54h], `H200` **`$5.00/hr`** [~30h], L40S) + PRO Spaces | Watch `RTX 6000 PRO` HALO constraint: requires `--attn_implementation=sdpa` and **no EP / DeepEP** (`NVLink` missing on PCIe card; single-GPU optimizations & data prep OK!) | `opt-hf`, `ft-hf`, `opt-gemma` / `ft-inkling` single-GPU + writeup Spaces | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **Nebius Token Factory (+ AI Cloud)** | **`$150`** (`$100` + `+$25` TF + `$25` AI Cloud) | `$100` Token Factory inference (open frontier models, OpenAI-compatible) + `+$25` TF + `$25` Nebius AI Cloud via Builders Program | Best engine for cheap high-throughput synthetic SFT/preference/RL prompt generation (`SWE-rebench-V2` style!) + quick cloud GPU burst | `nebius`, synthetic corpus generation for `ft-*` | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **Meta** | **`$100`** | Meta Model API (Muse / Llama family endpoints) | **HARD CLAIM DEADLINE: Dec 9, 2026 at 3:00 PM PST** (`1 day` before competition cutoff!) | `meta` (`ft-meta` eval/synthetic data alongside `Muse` tracks) | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **OpenAI** | **`$100`** | OpenAI API + Codex CLI | Can synthesize/audit code or generate Frontier synthetic curricula; zero Claude training policy (`H4`) unaffected | Coding-agent workflows / `opt-gpt-oss` / `ft-gpt-oss` | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **Mistral** | **`$100`** + **`2 mo Mistral Pro`** | Mistral API + Vibe coding/chat Pro plan | Supports `ft-mistral` / `Mistral Small 4` evaluation & Vibe coding assistance | `opt-mistral`, `ft-mistral` | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **NVIDIA Brev** | **`$100`** | Cloud GPU instances via NVIDIA Brev (`H100`/`H200`/`B200`) | **Subpage noted "under construction until Thursday" (`Dec 3`–`4`)**; verify activation immediately when live to add extra Hopper/Blackwell hours | Extra `opt-*` / `ft-*` Hopper/Blackwell hours | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **OpenRouter** | **`$15`** | Unified LLM inference routing (`source: judge` default for HALO evals!) | Low per-participant amount, so reserve strictly for `source: judge` LLM-as-a-judge / `Agent-Peer-Trust` / verification harnesses | `openrouter`, contamination-free eval judge | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **Lovable** | **`100 credits`** | AI web app / interactive telemetry builder | Ideal for building the interactive competition showcase/writeup front-end cleanly linked to HF assets | `lovable`, interactive competition writeup | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **Firecrawl** | **`10,000 credits`** + **Free Research/Gov** | Web scrape (`1 cr/pg`), search (`2 cr/10`), JSON (`+4 cr/pg`), **Research Index & Gov Index FREE**, Alexandria tools | **Redeem by Dec 30, 2026**; Free-plan rate cap stays **10 req/min** scrape/search, **2 req/min** crawl/agent, 2 concurrent browsers (cache heavily for RL rollouts!) | `firecrawl`, fresh zero-contamination web/research/gov corpora (`ft-*`) | `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` |
| **Tavily** | **`50,000 credits`** | Web search / grounded RAG API | **Subpage currently under construction**; monitor announcement before depending on it | Grounded RL tool-use environments (`ft-*`) | `[REDACTED_CLAIM_URL]` |
| **AWS** | `$0` participant | Judges' evaluation / Top-5 from-scratch retrain cluster only | No participant GPU access; enforces `<=30 min` optimization rerun & reproducible from-scratch `ft-*` retrain scripts | `AWS Best Overall` | `[NO_PARTICIPANT_GRANT]` |

*(Also recorded for safety: Discord support channels exist per partner, invite link strictly `[REDACTED_INVITE]`.)*

---

## 3. `whitecircle/halo` Technical Architecture, Open Gaps & `SOP-9`/`SOP-10`/`SOP-18` Inventory

### 3.1 `whitecircle/halo` Deep Architecture (`competition` Branch, `v1.3.0`)
Halo (`PyPI: whitehalo==1.3.0`) is a HuggingFace-native distributed post-training framework built atop **PyTorch `2.11.0+cu130`**, **Transformers `v5.24.1`** (`TRL`-compatible trainer mixins), **DeepEP V2**, **FlashAttention 2/3/4**, **Liger Kernels**, and **Triton**:
1. **Memory-Bounded Mixed-Precision Optimizers (`halo/optimizers/`):**
   - `AdamWBF16` (`adamw_bf16.py` + `stochastic_rounding.py`, **6 B/param**): keeps BF16 weights + BF16 `m` (nearest rounding) + BF16 `v` (**Philox 4-element shared-RNG stochastic rounding** for `v` & weights), folded `grad_clip`, device-side non-finite step skip, and multi-tensor launch batching (`_tensors_per_launch`: up to **256 tensors/launch** on SM100/103 Blackwell).
   - `FlashAdamW` (`flash_adamw.py`, `flashoptim==0.1.4`, **~5 B/param**): INT8 quantized moments + 24-bit bf16+int8 master weight, but takes a **host grad-norm sync** per step, misses long-context speed (`~50 s` vs `~34 s` on GLM-4.7-Flash `ep8` 32k), and fails checkpoint saves on uneven FSDP2 shards (`save_only_model: true` workaround).
   - `Muon` (`muon.py`, **4–6 B/param**): orthogonalized matrix updates.
2. **MoE Expert Parallelism (`halo/distributed/expert_parallel/`):**
   - `FSDP2` (2-layer shard groups) + `DeepEP V2` token dispatch/combine + `MoEGatherPermute` / `MoEWeightedUnpermute` (`halo/kernels/moe_permute.py`, atomic-free inverse-map gather-reduce) + `grouped_mm` (`halo/kernels/grouped_mm.py`).
   - `GluCombine` (`halo/kernels/fused_glu.py`): single parameterized `@triton.jit` kernel (`_glu_fwd_kernel`, `_glu_bwd_kernel`) supporting `silu`, `gelu_tanh`, `clamped_silu`, `silu_then_clamp`, and `gptoss` (`alpha`, `limit`, `up_plus_one=True`), reused across layers via `tl.constexpr` flags.
   - `FrozenExpertBank` (`halo/kernels/lowp/frozen_bank.py`, `dequant_triton.py`, `deepgemm.py`): stores frozen NVFP4 (`uint8` packed e2m1) or MXFP8 routed experts and supports `EPFrozenBankMixin` for **Inkling-2**, **Muse Spark**, etc.
3. **Model-Family Specifics & Data/RL Stack:**
   - **Inkling-2 (`halo/models/families/inkling2.py`, `halo/distributed/expert_parallel/families/inkling2.py`):** LoRA over frozen quantized experts + **Inkling-2-Mini** looped architecture (`BlockAttentionResidual` & `MessageAttentionResidual`) + `relative_flex` attention + `crossing_taps` short-convolution boundaries.
   - **Gemma 4 (`gemma4.py`):** Hybrid sliding (`512`) / global attention (`head_dim=512`), KV-sharing across layers (`L15+`), explicit varlen/dense packing isolation.
   - **Mistral Small 4 (`mistral4.py`):** 119B MoE + MLA compressed latent attention + YaRN Llama-4 position scaling (`128` experts, FP8 pre-dequant).
   - **Nemotron-H (`nemotron_h.py`, `nemotron-h.md`):** Hybrid Mamba-2 (`40`/`23` layers) + gateless MoE (`512`/`128` experts) + `MTP` multi-token head (`2.9B`/`1.3B`).
   - **Preprocessed Data & RL Stack (`halo/data/preprocessed/{preparation,tokenization}.py`, `halo/trainers/grpo/`):** Arrow/HF dataset tokenization, `packing.py`, `WhiteCircleScorer` async moderation rewards (`view: full`), `SGLang`/`vLLM` isolated rollout weight/LoRA sync, prefix-diff completion masking, and `routing_replay`.

### 3.2 Six Verified High-Value Open Bottlenecks & Bugs in `whitecircle/halo`
Inspection of `competition` branch source code, `agent-docs/`, and open GitHub issues uncovered **6 directly exploitable engineering & research targets**:

1. **`_FrozenBankGroupedMM` Repeated Full-Bank Dequantization (`frozen_bank.py:163–176`, `muse-spark.md`, `inkling2.md`):**
   - `frozen_bank.py:163` calls `bank.dequantize_linear().to(dtype).transpose(1, 2)` inside `forward()` **and again inside `backward()`** (plus gradient-checkpoint recompute = **2–3 full Triton dequants per layer per step**, allocating a full BF16 `[E, N, K]` scratch matrix every time!).
   - Documented consequence: `dequant_triton` consumes **`9 s` of a `19 s` training step (`6.50 ms`/layer)** on **Muse Spark** (which OOMs at `8k` tokens and hits `264.8 / 268.6 GiB` at `4k`) and **`0.69 ms`/bank** on **Inkling-2**!
2. **`EPGptOssMoELayer` Dual Grouped-GEMM Launch (`Issue #267`, `gpt_oss.py:30–48`):**
   - Keeps `gate` and `up` weights separate to avoid stride-2 gradient NaNs from interleaved `gate_up_proj`, running **two `grouped_mm` kernels** on identical routed tokens instead of de-interleaving once at load into contiguous `[all_gate | all_up]` and feeding **`GluCombine.gptoss.packed(...)`** with one `grouped_mm`!
3. **`Inkling-2` Unfused Hot Kernels & Missing Loop Features (`inkling2.md:61`, `Issues #340, #332`):**
   - `GluCombine` has **no fused Triton mode for Inkling-2's softcapped SwiGLU** (`mlp_gate_softcap=4, mlp_up_softcap=25` in fp32) nor fused final-head softcap; they fall back to multi-launch eager PyTorch!
   - Attention Residuals (`_block_attention_residual_forward`, `_message_attention_residual_forward`) run unfused backward matmuls costing **`14.6 ms` at 8k tokens**.
   - **Open RL/SFT Gaps:** `Issue #340` requests **weighted loop-depth sampling** (`1:2:6:2:1` midtraining vs 3-pass SFT) for `Inkling-2-Mini`; `Issue #332` notes `INKLING2_LOOP.adapter_sync_backends` is empty (blocking environmental GRPO `vLLM` LoRA sync!).
4. **`Nemotron-H` & `Gemma-4` Friction (`nemotron-h.md`, `gemma4.md`):**
   - On Hopper `H200`, `Nemotron-H` preference/RL scripts (`SMPO`, `DPO`, `offline GRPO`) disable cuDNN SDPA and drop to **`1,004–2,104 tok/s/GPU`** vs LoRA SFT FA3's **`6,870 tok/s/GPU`**; Super VL refuses RL weight sync; offline GRPO GSM8K sees **`1,201 / 1,400` zero-advantage ties**.
   - On **Gemma 4**, `global_head_dim=512` past the `2 GiB` workspace budget falls back to mem-efficient SDPA, and `padding_free` is refused.
5. **CPU Tokenization & Sequence Packing (`halo/data/preprocessed/{preparation,tokenization}.py`, `*-data-processing-cpu16` / `*-tokenization-cpu16`):**
   - Reference benchmarks explicitly score **CPU16 tokenization and data-processing wall time across ALL 7 model families** (`gpt-oss`, `gemma`, `mistral`, `inkling`, `meta`, `nemotron`, `hf`). Stock code uses row-wise HF `Dataset.map` / Python closure overhead rather than vectorized C/Arrow/SIMD chunking + deterministic `O(N log N)` bin-packing!
6. **`WhiteCircleScorer` Async Burst & Tool-Call Blind Spots (`Issues #327, #322, #320`, `PR #311`, `agent-peer-trust`):**
   - Under `5 Events/sec` promo limits, unpaced `check_many()` bursts silently drop GRPO events via HTTP `200 status: failed` (`#327`).
   - `_verdict()` previously pooled verdicts across text events while missing unchecked assistant tool calls (`role="assistant"` omitted on tool events, `#322`).

### 3.3 `SOP-9` (`whitecircle/halo` Branches, PRs, Issues, Release) & `SOP-10` (Public Org Ecosystem)
- **`SOP-9` (`whitecircle/halo`, `2,266★`, `648` forks, pushed `2026-12-03T00:16:48Z`):**
  - **`v1.3.0` Release (`2026-12-01T02:16:49Z`):** Inkling 2 (`EPFrozenBankMixin`), Inkling-2-Mini looped trainer, rollout w/o reasoning, MaxRL advantages, score centering, FP8 rollouts, `WhiteCircle` policy rewards, chunked distillation, DeepGEMM lowp backend, Nemotron 3.5.
  - **`25` Branches:** `main`, `competition` (`+46 / -7` vs `main`), `submission-optimization-post`, `allowlist`, `docs-draft`, `rc2-followups`, `rc2-followups-verified`, `feature/whitecircle-sdk`, `fix/whitecircle-scorer-pacing`, `fix/whitecircle-tool-calls`, `fix/inkling2-reasoning-end-token`, `fix/numeric-match-exponent-plus`, `fix/react-first-action`, `fix/whitehalo-review-defects`, `lowp/deepgemm-fp8-backward`, `lowp/deepgemm-fp8xfp4-backward`, `moe/mok-bf16{,-v2}`, `moe/mok-mxfp8{,-v2}`, `moe/padded-expert-groups`, `nemotron-3.5-moe`, `refactor/sandbox-workspace`, `review/whitecircle-policy-sync`, `review/whitecircle-scorer-coverage`, `dependabot/uv/filelock-4.2.1`.
  - **`9` Open PRs:** `#338` (`numeric_match` `+` exponent), `#326` (Inkling 2 reasoning close token), `#311` (`WhiteCircle` tool calls/rate pacing/verdicts), `#307` (ReAct action fix), `#242` (memory-bounded DPO), `#170`/`#169`/`#168` (`Mixture-of-Kittens` MoK BF16/MXFP8/128-row padding by `MekkCyber`), `#94` (TP LoRA dense SFT). *(Avoid duplicating in-flight PR `#311` or `#168–#170` MoK unless extending cleanly!)*
  - **`29` Open Pure Issues (`#340`..`#38`):** Key actionable issues include `#340` (weighted loop-depth SFT), `#339` (Offline GRPO prompt list-char bug), `#337` (ReAct label parser bug), `#332` (Inkling-2-Mini vLLM adapter sync), `#327`/`#322`/`#320` (White Circle pacing/verdict/sync), and `#267` (gpt-oss single grouped GEMM).
- **`SOP-10` Public `whitecircle` GitHub Org (`6` unique public repos verified `isPrivate == false`):**
  1. `whitecircle/halo` (`2,266★`, Halo License / Apache-2.0 split) — core framework.
  2. `whitecircle/rise` (`147★`, `Apache-2.0`, NeurIPS 2026) — *RISE: Red-teaming via Iterative Strategy Evolution*.
  3. `whitecircle/circle-guard-bench` (`82★`, `Apache-2.0`, alias `whitecircle-ai/circle-guard-bench`) — LLM guardrails benchmark.
  4. `whitecircle/killbench` (`30★`, `Apache-2.0`, alias `whitecircle-ai/killbench`) — decision bias & structured-output safety refusal degradation benchmark.
  5. `whitecircle/whitecircle-python` (`15★`, `Apache-2.0`, pushed `2026-12-02`) — official Python SDK for message/tool/step/image policy checks.
  6. `whitecircle/agent-peer-trust` (`2★`, `Apache-2.0`, pushed `2026-11-27`) — *Code for Help Peer: Good Teammates Can Be Fooled* (N=4 agents on a shared message board with `cant`/`not_allowed` asymmetric access + `OpenRouter` judge!).
- **`SOP-10` Public `whitecircle` HuggingFace Ecosystem (`7` unique artifacts):**
  - Model: `whitecircle/GLM-4.7-Flash-Coder` (`22,848` downloads; parallel tool calls via RL).
  - Datasets: `whitecircle/swe-rebench-v2-glm-5.1-pi-agent-successful-traces` (`729` dl), `whitecircle/swe-rebench-v2-clean-python-tasks` (`677` dl), `whitecircle/killbench` (`116` dl), `whitecircle/circleguardbench_public` (`113` dl, `gated: auto`), `whitecircle/math-reasoning-sft` (`79` dl).
  - Space: `whitecircle/circle-guard-bench` (`32` likes).
- **`SOP-18` Link DAG (`PORTAL_374_HALO_DAG.json`):** `389` total nodes (`1` D0 root, `155` D1 links across pages/docs/Notion, `233` D2 external papers/repos/HF items), `428` edges, `12` GH repos audited (`isPrivate=false`), `17` HF items audited, `2` sensitive claim URLs suppressed cleanly.

---

## 4. Turn-0 Domain-Stripped Interposition (`SOP-19`) & Full `Law-5` Bridge Matrix (`7` Pillars + `S261..S265` + `ground0`)

### 4.1 Stage-B Domain-Stripped Execution (`portal_374_interpose.json`)
Running `portal_ingest_interpose.py` on HALO's domain-stripped structural primitives (stochastic rounding bf16 optimization, Triton elementwise-GEMM fusion, on-the-fly 4b/8b block dequantization recompute vs cache, recurrent residual depth-loops, asymmetric hybrid sliding/global attention KV-sharing, fast CPU tokenization/packing, hybrid Mamba-2 + MoE, async GRPO tie collapse + step-wise trajectory policy verifier, and formal equivalence checks) triggered **`5/7` automatic pillar hits** (`architecture_silicon=10`, `verification_swarm=6`, `optimization_quantization=5`, `pure_math_formal=3`, `historical_heritage=1`) plus **`8` `epistemic_rag` hits** (`track-s79-2dsd-multipole-dense-sparse-laws`, `track-s156b-bias-monarch2-fwht-head`, `track-s72b-two-level-saddle-point-lean4`, `Moissanite-Labs/silisense`, `track-s74-siliquant-hf-publisher`, `hf:ahrazzle/SiliGemma-1.0`, `hf:ahrazzle/Silqing`, `track-s137-bigmoe-tier-secded-roofline`). Below is the strict **`Law 5`** exact-operator vs `NO_FORCED_BRIDGE` audit across all `7` pillars and all frontier tracks (`S261..S265` + `ground0`).

### 4.2 Exact-Operator Bridges vs `NO_FORCED_BRIDGE` Obstructions (`Law 5`)

| Pillar / Frontier Track | Local Proven Scope (`Verified In Session / Ground0`) | Classification (`Law 5`) | Exact Mathematical / Systems Operator Bridge OR Honest Obstruction |
|---|---|---|---|
| **Pillar 1: Optimization & Quantization (`SiliQuant` / `Weft`)** | Ternary/int4 block-Hadamard quantization (`FWHT_256 x bent4`, `SphereMap`), `S137` 3-tier Zipf MoE residency, `Weft` Cayley `SO(d)` parameterization | **CONDITIONAL BRIDGE + `NO_FORCED_BRIDGE`** | **Bridge:** `S137` memory/bandwidth roofline analysis & cache-key invalidation directly motivate removing `_FrozenBankGroupedMM`'s triple `dequant_triton` materializations (`frozen_bank.py`); `Weft`/`EXP-P370` Cayley orthogonal LoRA parameterization applies cleanly to `ft-*` adapters. **`NO_FORCED_BRIDGE`:** HALO `FrozenExpertBank` uses hardware `NVFP4`/`MXFP8` microscales and BF16 stochastic rounding (`AdamWBF16`), NOT binary/ternary `FWHT_256 x bent4` weight replacement (changing quantization scheme alters reference loss parity and violates `compare.py`!). |
| **Pillar 2: Architecture & Silicon (`HoloSphere` / `SiliKernels` / `HoloEmit` / `SiliSense` / `silitok` / `silitrain`)** | `SiliKernels` Triton/CUDA fused kernels; `HoloEmit` Pure-Init Lean `sm_86` PTX (`S126`); `SiliSense` kernel profiler & Triton hygiene; **`silitok`** fast C/SIMD byte tokenizer + `Gemma4Tokenizer` `BOS=2` fix | **HIGH-LEVERAGE BRIDGE + `NO_FORCED_BRIDGE`** | **Direct Bridges:** (1) `silitok` fast batch tokenization + explicit `Gemma4Tokenizer` `BOS=2` boundary check transfers **directly** to HALO's `*-tokenization-cpu16` / `*-data-processing-cpu16` reference benchmarks and prevents silent PPL collapse on `ft-gemma`; (2) `SiliKernels` Triton elementwise-GEMM fusion engineering + `SiliSense` warm-cache / zero-host-sync profiling apply directly to `GluCombine.softcapped_silu` (`Inkling-2`), `EPGptOssMoELayer` 1-GEMM `[gate\|up]` (`#267`), and `FrozenBank` register reuse. **`NO_FORCED_BRIDGE`:** `HoloEmit` generates **`sm_86` Ampere PTX**, which HALO explicitly refuses (`Hopper sm_90` + `Blackwell sm_100/103` only!). |
| **Pillar 3: Pure Math & Formal (`math0`, `quotient-lp`, `incentre`, `point-charges`, `S264` [`435` decls], `S265` [`542` decls], `ground0` [`6,043` thms / `92` entries])** | Pure-`Init` Lean `4.36.0` (`packages=[]`, `<=[propext, Quot.sound]`), `NimbusSheaf` (`S264`: directed shear transient norm growth vs symmetric sheaf $\eta_{\mathrm{NN}}=0$), `ISPPureInit` (`S265`: non-normal Krylov / shift algebra) | **ANALYTICAL BRIDGE + `NO_FORCED_BRIDGE`** | **Bridge:** `S264 CellularSheafNormality` formalizes why directed/non-normal attention-residual flows across layers/loops amplify transient norms differently from symmetric smoothing — guiding normalization/LoRA placement on `Inkling-2-Mini` (`BlockAttentionResidual`). Verified Pure-`Init` Lean theorem banks supply clean-room formal math tasks for contamination-free `ft-*` verification evals! **`NO_FORCED_BRIDGE`:** `quotient-lp-bounds` Turán/Ramsey LPs, `point-charges` Fekete bounds, and `incentre-lattices` polytopes have **zero** mechanistic overlap with HALO's MoE router or CUDA/Triton kernels. |
| **Pillar 4: Verification & Swarm (`Aletheia`, `R1–R7`, `CS-01..CS-28`, `S261` [`906` decls], `S262` [`152` decls], `S263` [`506` decls])** | `aletheia` `v2.1.0` CLI (`audit-check`, `mutate`, `diagnose`, `safety-scan`), `R1–R7` tamper/anti-Goodhart contracts; `S261` (`TransverseDAG` `191`, `GLGaugeTheory` `315`, `PolymerLean` `400`, `Gemma-4-E2B` `20.4x` Henrici drop at KV-sharing boundary `L15`, `Inkling` loop-pass emergence, `W_white` 90.2–92.7% NMSE gap closure); `S262` SASS/PTX barrier/reg verifier; `S263` trajectory & Lean proof audit (`W4-OBS-2`) | **FLAGSHIP DIRECT BRIDGE** | **Direct Bridges:** (1) **`Aletheia R1–R7` + `WhiteCircle` Policy + `Agent-Peer-Trust`:** Directly eliminates RL reward hacking, unverified tool-call leaks (`#322`), prompt injection, and contamination — powering Post-Training (`35%` eval + `20%` usefulness + `20%` rigor); (2) **`S261` Empirical Model Diagnostics:** `Gemma-4-E2B`'s `20.4x` Henrici boundary (`L0..14 -> L15..34` KV-sharing) & `Inkling-2-Mini` loop-depth dynamics guide surgical LoRA adapter targeting (`ft-gemma`, `ft-inkling`), while honoring `S261`'s honest negative (`tr_eap` curl confound + pass-4 Riccati non-specificity); (3) **`S263` `W4-OBS-2` Rigor:** Applies formal-spec anti-vacuity checks when scoring/training coding & proof agents; (4) **`S262` Static Verifier Pattern:** Template for deterministic Triton/PTX regression checks (`0` NaNs, `0` spill/register regression) gated cleanly before Modal runs (though `sm_86` SASS rules themselves do not port 1:1 to `sm_90`/`sm_100`). |
| **Pillar 5: Heritage Corpora (`Bayt al-Ḥikma` / `SOP-16`)** | 4 pure-$\mathbb{Q}$ Arabic corpus & polymath lineage certifiers (`N0`, Apache-2.0, `9` primary SHA-256 texts) | **`NO_FORCED_BRIDGE`** (`OWN_TERMS_FIRST`) | **Obstruction:** Zero mechanistic link between classical Arabic morphology/polymath proofs and HALO Triton kernels or GRPO (`interpose` `"recurrence"` lexical match rejected under `Law 5`). Only optional non-mechanistic use is clean classical/polymath synthetic eval items if properly attributed. |
| **Pillar 6: Biological & Connectome (`Track S102` MaleCNS / `S20c`)** | `166.7k`-neuron *Drosophila* MaleCNS v1.0 connectome / clean EEG `S169b` | **`NO_FORCED_BRIDGE`** (`REJECTED_LEXICAL_SMUGGLE`) | `"neural routing"` / `"attention"` bio analogies are rejected cleanly; zero transfer to HALO LLM training. |
| **Pillar 7: Physical & Manufacturing (`OptiFab` / `aska-physical`)** | Ideal datacenter campus truss, thermal plant & Venturi fluid mechanics (`OPTIFAB`) | **`NO_FORCED_BRIDGE`** (`REJECTED_LEXICAL_SMUGGLE`) | HALO's `throughput-benchmarks.md` note on B300's `1,100 W` TDP clock droop (`1,800 -> 1,400` TFLOP/s) is GPU board power telemetry, not datacenter structural/HVAC PDE modeling. |

---

## 5. 1-Week Aletheia + SiliStack Strategic Attack Blueprint (`Dec 3 – Dec 10, 22:59 UTC`)

### Play Ranking Overview
Because HALO allows multiple independent track submissions **and** evaluates **Partner Best-Use** tracks from real usage inside Optimization/Post-Training submissions, our top 3 ranked plays are ordered from highest single-axis EV (**Play A**), highest research asymmetry (**Play B**), to the recommended **Unified 1-Week Dual-Track Flagship (Play C)** that executes Play A in Days 1–3 (locking `20%` Uniqueness timestamps early!) and feeds those accelerated kernels/data loaders directly into Play B in Days 3–6!

---

### Play A (Rank #1 Single-Track EV): `SiliKernels` + `SiliTok` Modular Optimization Sweep (`opt-inkling` + `opt-gpt-oss` + `opt-meta` + `opt-hf` + `modal`)
- **Hypothesis & Target Gap:** Existing Halo `v1.3.0` (`competition` branch) leaves four self-contained, high-impact bottlenecks explicitly open in `halo/` source and reference benchmarks (`*-tokenization-cpu16` / `*-data-processing-cpu16` + training step E2E):
  1. **Unfused Softcapped SwiGLU & Head Softcap on Inkling-2 (`halo/kernels/fused_glu.py` + `halo/models/families/inkling2.py` + `agent-docs/models/inkling2.md:61`):** Add `GluCombine.softcapped_silu(gate_cap, up_cap)` directly into the existing `_glu_fwd_kernel` / `_glu_bwd_kernel` Triton dispatch (using `tl.extra.cuda.libdevice.tanh` / fast exact `tanh(x/cap)*cap` in fp32 and analytic `(1 - tanh^2)` chain rule in backward), eliminating 6+ HBM round-trips per layer.
  2. **Single Grouped-GEMM `[gate | up]` De-interleave on `gpt-oss` (`Issue #267`, `halo/distributed/expert_parallel/families/gpt_oss.py`):** De-interleave `gate_up_proj` once inside `_adopt_expert_params` into contiguous `[gate | up]`, replace two separate `F.grouped_mm` launches with one `F.grouped_mm` routed straight into `GluCombine.gptoss.packed(...)`, halving routed-expert GEMM launches cleanly.
  3. **Eliminate Double/Triple `FrozenExpertBank` Materializations (`halo/kernels/lowp/frozen_bank.py` & `dequant_triton.py`, attacking `Muse Spark` `9s/19s` `6.50 ms/layer` & `Inkling-2` `0.69 ms/bank`):** Implement fused BF16-cast inside `dequantize_bank_triton(..., out_dtype=...)` (avoiding extra `.to(mat_a.dtype)` copy) plus a microbatch/layer-scoped dequantized-weight reuse or recompute hook (with strict VRAM budget guard for `Muse Spark` `264.8 / 268.6 GiB` ceiling!) OR direct block-tiled dequant-matmul for `NVFP4`/`MXFP8`.
  4. **Fast Vectorized CPU Tokenization & Deterministic Sequence Packing (`halo/data/preprocessed/{tokenization,preparation}.py`, `halo/data/collators/packing.py`):** Inspired by `silitok`, replace slow Python per-row closure loops and repeated HuggingFace dataset conversions with batch PyArrow/NumPy chunking, zero-copy `BOS=2` boundary checks, and `O(N log N)` longest-processing-time-first deterministic packing — improving `*-tokenization-cpu16` & `*-data-processing-cpu16` across **all 7 model families (`opt-hf`, `opt-inkling`, `opt-gemma`, `opt-gpt-oss`, `opt-meta`, `opt-mistral`, `opt-nemotron`)** with zero external dependencies (`pyproject.toml` untouched!).
- **Resource & Cost Plan:** Team-pooled **`Modal` (`$200`/member)** for `B200`/`H100` (`~32h B200` or `~50h H100` per `$200`) + **`HF Jobs` (`150 credits`)** `RTX 6000 PRO` (`$2.75/hr`) for CPU tokenization/single-GPU unit parity (`--attn_implementation=sdpa`).
- **Verification & Kill Gates (Aletheia-Gated):**
  - Gate A1 (CPU/Parity): Triton/PyTorch finite-difference + `bf16` parity (`cosine >= 0.9999`, `0` NaNs across `1k..32k`) before spending Modal B200 hours.
  - Gate A2 (Official Reference Gate): `scripts/benchmarks/reference/compare.py report` must pass **100%** of `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`, `signals`, `cold_launches`, `whole_launch`, CPU guard, and complete **`>=2` base + `>=2` head runs inside `<30 min`**.
  - **Kill Gate:** Any component showing E2E geomean within noise (`~0 pts` risk) or regression on even one `b=1/max, 1k..32k` shape is pruned before final freeze.

---

### Play B (Rank #2 High-Asymmetry Frontier): `Aletheia R1–R7` + `WhiteCircle` Policy-Verified & Tool-Efficient Post-Training (`ft-inkling` / `ft-gemma` + `white-circle` + `nebius` + `baseten` + `firecrawl` + `openrouter` + `lovable`)
- **Hypothesis & Target Gap:** Judges score Post-Training **`35%` unseen/3-seed/anti-contamination eval + `20%` usefulness (fewer/lighter tool calls!) + `20%` data/eval rigor + `25%` writeup**, AND explicitly look for real `White Circle` policy enforcement & multi-partner orchestration:
  1. **Surgical `halo` Training Enablers (`Issue #340` + `Issues #327, #322`):** Land clean weighted loop-depth sampling (`1:2:6:2:1` over passes `1..5` for `Inkling-2-Mini`), fix `Gemma4Tokenizer` `BOS=2` silent truncation trap (`silitok`), and add token-bucket pacing (`<=5 Events/s`) + complete assistant tool-call tagging on `WhiteCircleScorer` so concurrent GRPO rollouts do not silently fail (`HTTP 200 status: failed`).
  2. **Contamination-Free, Tool-Efficient Adversarial Dataset (`Firecrawl 10,000 cr` + Free Research/Gov + `Nebius $150` + `Agent-Peer-Trust` + `Pure-Init` Oracles):**
     - Source fresh Dec-2026 research/API/legal tasks via `Firecrawl` Research & Gov indexes (`0` benchmark leakage, strict n-gram/embedding deduplication against standard evals).
     - Synthesize multi-turn tool-use & formal verification tasks using `Nebius Token Factory` (`$150`), graded by deterministic exact-`Q` / Python-AST `R1–R7` verifiers **plus** a parsimony bonus rewarding fewer redundant tool calls (mirroring `GLM-4.7-Flash-Coder` efficiency) **and** adversarial policy/anti-sycophancy/anti-collusion traps informed by `WhiteCircle/agent-peer-trust` and `KillBench` (`view: full` `WhiteCircle` policy reward).
  3. **Post-Training Target Choice (`Inkling-2-Mini` `ft-inkling` OR `Gemma-4-26B-A4B` `ft-gemma`):**
     - Apply `S261`-informed surgical LoRA placement (e.g., variable-loop adapters on `Inkling-2-Mini`, or attention/MLP adapters respecting `Gemma-4`'s `L15` KV-sharing boundary + `BOS=2` guard).
     - Train SFT + Environmental/Offline GRPO (`MaxRL`/score-centering + `WhiteCircleScorer`) in **3 reproducible seeds**, deploy & test multi-turn sandbox trajectories on **`Baseten` (`$200`)**, score blind/contamination-checked unseen held-out tasks via **`OpenRouter` (`$15` `source: judge`)** + deterministic verifiers (`KillBench` / `CircleGuardBench` regression checks), and ship a **`Lovable` (`100 cr`)** + HF Space interactive audit dashboard.
- **Verification & Kill Gates:**
  - Gate B1: Zero contamination (`0` exact/near-duplicate hits vs unseen eval + held-out general capability delta `> -2.0%`).
  - Gate B2: From-scratch AWS retrain recipe runs cleanly end-to-end inside Halo's pinned environment with fixed seeds, TruffleHog-clean logs, and `audit-check --safety-scan --include-host-hygiene` `PASS`.
  - **Kill Gate:** If 3-seed unseen eval uplift fails statistical significance or tool-call efficiency degrades, drop `GRPO` complexity and lock clean deterministic SFT+DPO/SMPO recipe by Day 5.

---

### Play C (Rank #3 Recommended Unified 1-Week Flagship): Dual-Track Compounding Execution (`Play A` Acceleration $\longrightarrow$ `Play B` Post-Training + Multi-Partner Synergy + `AWS Best Overall`)
Instead of choosing narrowly between systems optimization and post-training, **Play C** sequences Play A and Play B on separate branches of `<user>/halo-private` so **every hour of Day 1–3 kernel/data work pays twice** (once in `opt-inkling` / `opt-gpt-oss` / `opt-hf` + `modal`, and again by accelerating Day 3–6 `ft-inkling` / `ft-gemma` data prep & training throughput!) while maximizing `partner_tracks` coverage (`modal`, `white-circle`, `nebius`, `baseten`, `openrouter`, `firecrawl`, `lovable`) and competing for **`AWS Best Overall`**:

| Day | Dates (`UTC`) | Concrete Execution Milestones & Deliverables | Primary Compute / Credits Used | Falsifiable Kill / Go Gate |
|---|---|---|---|---|
| **Day 1** | `Dec 3` | Verify Luma-registered GitHub/email; run `competition/setup.sh`; claim ALL credits (**esp. Meta `$100` before Dec 9**, Modal workspace pool, WC `$500`, HF `150`, Nebius `$150`, Baseten `$200`, OpenAI `$100`, Mistral `$100`, Firecrawl `10k`, Lovable `100`, OR `$15`, check Brev/Tavily). Push initial `work` branch baseline + `silitok` CPU tokenization speedup (`preparation.py`/`tokenization.py`) so `halo-competition` App logs Day-1 priority timestamp! | Local CPU (`0` GPU) + Modal setup check (`~$5`) | `setup.sh` clean; App sees repo; tokenization matches bit-exact IDs + `BOS=2` intact (`compare.py` parity) |
| **Day 2** | `Dec 4` | Implement & unit-verify **Play A kernels**: (1) `GluCombine.softcapped_silu` Triton fwd/bwd (`inkling2.py`), (2) `EPGptOssMoELayer` 1-GEMM `[gate\|up]` (`#267`), (3) `FrozenBank` fused-dtype / microbatch cache (`frozen_bank.py`). Run Modal B200/H100 parity & first `reference/compare.py` sweep; push clean modular commits to lock **Uniqueness** timestamp! | Modal (`~$40`, H100/B200) + HF Jobs `RTX 6000 PRO` (`~$10`) | Zero NaNs; `compare.py report` passes ALL digests/loss bands; at least `>=1.10x` E2E geomean on target shapes |
| **Day 3** | `Dec 5` | Benchmark & tune Play A across **all** `1k..32k` (`b=1, b=max`) + `64k/128k` + `cpu16` points (`opt-inkling`, `opt-gpt-oss`, `opt-meta`, `opt-hf`). Prune any shape regression. Meanwhile start **Play B** fresh dataset harvest via `Firecrawl` (`Research/Gov` + tech docs) + `Nebius` (`$150`) synthetic multi-turn/formal generator + contamination audit. | Modal (`~$50`) + Firecrawl (`~3k cr`) + Nebius (`$75`) | Play A `<30 min` rerun passes cleanly; Play B raw dataset `0` benchmark overlap verified |
| **Day 4** | `Dec 6` | Land `Inkling-2-Mini` weighted loop sampling (`#340`) & `WhiteCircleScorer` paced tool-call policy term (`#327/#322`), launch **`ft-inkling` (or `ft-gemma`) SFT + GRPO** powered by Play A's accelerated kernels/loader (`WhiteCircle` `view: full` anti-reward-hacking + exact programmatic verifier + tool-parsimony penalty). Stand up `Baseten` RL/eval sandbox. | Modal/HF (`~$60` + `60 cr`) + WhiteCircle (`~$150`) + Nebius (`$50`) + Baseten (`$50`) | Finite grad norms; WC event error rate `<1%`; visible reward & tool-efficiency climb without safety collapse |
| **Day 5** | `Dec 7` | **Kill-Gate Decision & 3-Seed Stabilization:** Freeze architecture/dataset choices (`aletheia` R5 + contamination + capability-retention audit on general benchmarks + `KillBench` / `Agent-Peer-Trust` checks). Run 3 independent seeds (`ft-*`) and verify B200/H200 `opt-*` geomean repeatability (`>=2` runs interleaved). | Modal (`~$40`) + HF (`50 cr`) + Baseten (`$100`) + OpenRouter (`$10`) | 3-seed unseen eval uplift positive with tight variance; general benchmark drop `<2%`; `<30m` rerun verified |
| **Day 6** | `Dec 8` | Build reproducible from-scratch AWS training config (`ft-*`), run end-to-end clean re-test from fresh container, upload HF models + datasets + interactive **`Lovable` (`100 cr`)** / **HF Space** writeups (`Platforms used` + `Team lead: @handle`). Verify **Meta `$100` claimed <= Dec 9 3 PM PST**! | HF (`20 cr`) + Lovable (`80 cr`) + OpenRouter (`$5`) | All HF repos public/non-gated; TruffleHog & `audit-check` `0` secrets/`0` prompt injections/`<100 MB` diff |
| **Day 7** | `Dec 9–10` | Final parity verification on `competition/submission.yaml` (`final_review: true`), `competition/SUBMISSION.md`, X announcements (`finetune.post` + `optimization.post`), final push well ahead of **`Dec 10, 22:59 UTC`**. | Spare Modal/Brev contingency (`<= $25`) | All links HTTP 200; App log synced; zero diff violations |

---

## 6. Execution Guardrails & Local Ledger Status
- **Strict Non-Overlap & Verification Discipline (`Aletheia` + `K-06`):**
  1. Never cite any local RTX 3080 measurement as a HALO competition result (`sm_86` explicitly unsupported).
  2. Never leak any `[REDACTED_CODE]` / `[REDACTED_CLAIM_URL]` / `[REDACTED_INVITE]` in public repos, Space UIs, or X posts.
  3. Never modify `scripts/benchmarks/reference/` files; never bloat repo history past `100 MB` or add `>10 MB` binaries.
  4. Verify this document and all companion ledgers with `aletheia audit-check --safety-scan --include-host-hygiene` before reporting completion.
