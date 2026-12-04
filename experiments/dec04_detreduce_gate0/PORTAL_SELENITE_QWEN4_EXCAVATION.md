# Deep Portal Excavation: `Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear`, `Qwen/Qwen4-35B-A3B` & Tsotchke Portfolio

- **Role:** Frontier Model & MoE Architecture Excavator (`portal-selenite-qwen4`, Swarm `#6304`)
- **Date (UTC):** `2026-12-04`
- **Target Portal:** `https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear` (`sha = f46d26616280541d04580fafaa974192179705f5`, `Apache-2.0`, `createdAt = 2026-12-04T15:58:45Z`, `lastModified = 2026-12-04T17:35:00Z`)
- **Upstream Parent:** `https://huggingface.co/Qwen/Qwen4-35B-A3B` (pinned parent revision `c06f0c19d9411aba77f8d5948f69ae825c7161cb`; live Hub `HEAD = 849378c8db0d4537b7c6731738147378729d8920`, `createdAt = 2026-12-03T02:45:46Z`, `3,739` likes, `Apache-2.0`)
- **Companion Codec Repo:** `https://github.com/Tsotchke-Corporation/GeoRefine` (`default_branch = release/v1.1.1`, `HEAD = 30738e973d`, `pushed_at = 2026-12-04T17:36:18Z`, `Apache-2.0`)
- **Compliance & Artifacts:** `WEIGHTS=0` (strictly metadata/JSON/README/source inspection; zero `.safetensors`/`.bctx`/`.raw`/`.gguf` downloads), `0` local GPU (`K-06`), `0` secrets printed, `0` ledger edits (`frontier_portals.md`, `EXPERIMENTATION_QUEUE.md`, `AUDIT_LOG.md` untouched for atomic archivist Pass `#114`), full Laws `1–5` & `Protocol-9/10/16/18/19/22/23`.
  - Turn-0 Interposition JSON (`Protocol-19` / `Gate-28`): `$HOME/Projects/expedition/scratch/INTERPOSE_SELENITE_QWEN4.json` (`5/7` pillars hit, `8/8` RAG hits Law-5 audited)

---

## 0. Executive Synthesis & Law-4 Primary-Receipt Verdict

**Critical First-Principles Correction (`OWN_TERMS_FIRST`):** Contrary to the generic hypothesis that `"Clear"` denotes refusal abliteration or alignment steering, **`Selenite-Qwen4-35B-A3B-Clear` performs ZERO training, fine-tuning, steering, or quantization**. It is a **100% bit-exact lossless BF16 weight archive** of `Qwen/Qwen4-35B-A3B` (`1,466 / 1,466` tensors verified exact, `KL = 0.0`, `0` weight bit flips) compressed **`1.524513×`** (`10.4952 bpw`, `113.652 GB → 74.550 GB` / `105.847 GiB → 69.430 GiB`) using Tsotchke Corporation's **GeoRefine `BCTX` v1/v2 static integer rANS codec**.

Simultaneously, primary-source excavation of `package/manifest.json`, `config.json`, `qualification/*.json`, `huggingface/transformers` (`modeling_qwen4_moe.py`), and `Tsotchke-Corporation/GeoRefine` (`release/v1.1.1`, including PR `#13` merged `2026-12-04T17:36:14Z`) uncovers **two major architectural discoveries** and **six concrete Law-4 forensic catches**:

| Axis | Verified Primary Ground Truth (`2026-12-04`) | Forensic Catch / Strategic Impact |
| :--- | :--- | :--- |
| **`Qwen4-35B-A3B` True Scale** | **`56,823,261,843` total params** (`56.8233B`: `56,823,261,808` BF16 + `35` int64 = `105.842 GiB`): `35.017B` core LM (`32.212B` routed MoE) + **`20.501B` Layer-2 N-gram PLE (`38.19 GiB`)** + `0.859B` MTP + `0.447B` Vision. Active/tok: **`2.815B`** (core), **`3.323B`** (+`lm_head`). | **Refutes both naive assumptions:** (1) Full BF16 is `105.84 GiB` (NOT `~70 GB`), so naive full-GPU BF16 OOMs a `96 GB` card; (2) **HOWEVER**, Qwen4 explicitly offloads the `38.15 GiB` Layer-2 N-gram lookup table to host RAM (`modeling_qwen4_moe.py:905-908`), bringing dense BF16 GPU VRAM to **`67.69 GiB`** (`65.26 GiB` text-only) — which **DOES fit natively in raw BF16 on ONE Brev `96 GB` `RTX PRO 6000 sm_120` GPU** (`+27.3–29.7 GiB` free), and **`19.71 GiB`** in `NVFP4`! |
| **`Selenite-Clear` vs `GeoRefine` Runtime** | HF stores `2,463` `.bctx` + `447` `.raw` frames under `schema: "selenite.clear.bctx.v1"` (`1.5245×`, `69.43 GiB`). Blackwell `sm_120` CUDA kernels (`bi_tbe2_opt.cuh`) execute **`TBE2`** (`1.417×–1.429×`, est. `74.38 GiB` all-GPU), NOT `BCTX`. | **No end-to-end Qwen4 serving engine exists yet in `GeoRefine`:** `bctx_v21_transcode.py` rejects `selenite.clear.bctx.v1`, runtime pins `transformers==5.5.0` (Qwen4 needs `5.26.0.dev0`), README conflates `BCTX` disk size (`69.43 GiB`) with `TBE2` GPU VRAM (`~74.38 GiB`), and README omits `M=64` v2 JSON results where `BI-GEMM` **loses `7/7` (`0.645×–0.988×`)** vs cuBLAS. |
| **Exact `G_free` Symmetry Group of `Qwen4-35B-A3B`** | Verified line-by-line on `modeling_qwen4_moe.py`: **`5,518,080` exact continuous diagonal `G_diag` DOFs** (MoE `5.243M` + GDN `249.6k` + Shared `20.5k` + QSA `VO` `5.1k`) **PLUS `262,144` non-abelian $\mathrm{GL}(128)^{16}$ DOFs on the `20.48B` (`40.96 GB`) PLE table**! | **Two major obstructions caught:** (a) 4-stream elementwise-gated `Qwen4MoeTextGatedResidual` (`L1513`) **breaks offline global $O(2048)$ residual rotation**; (b) elementwise `sigmoid(gate)` (`L1486`) collapses QSA `(V,O)` $\mathrm{GL}(256)$ to GQA-coupled diagonal gauge. **Goldmine:** Offline $\mathrm{GL}(128)^{16}$ allows **zero-runtime-overhead Kempf–Ness + `H128` preconditioning** on `36%` of the entire model (`40.96 GB` PLE)! |
| **Direct `P387` Lean 4 Collision on Sibling `Selenite-Facet`** | `glc-uni-runtime/glc_uni_core.c` implements `BW16` via `coord = 2*zb[j] + ((GLC_RM14_MASKS[c] >> j) & 1)`. | **Directly verified by our `57`-theorem Lean 4 `P387` proof (`geoRefineMasks_eq_RM14`, `BW16_strict_index2_sublattice`):** omitting $\sum z_j \equiv 0 \pmod 2$ yields **$\Lambda_A(\mathrm{RM}(1,4))$ (`d_min²=4`, $\tau=32$)** rather than true index-2 $\mathrm{BW}_{16}$ (`d_min²=8`); and HF tag `lossless` on `Facet` (`5.47 bpw`, SAE `63/63`) conflates lossless Huffman coding of lossy lattice points with bit-exact BF16. |
| **IC #1 `DetReduce-Core` (`#6289`) & `sm_120` Bridge** | PR `#13` (`bi_tbe2_opt.cuh`) adds register-only `M=1` `bi_gemv_m1_tbe2_kernel` + `bi_gemm_nr1_kernel` with deterministic single-launch last-arriver split-K reduce (`1.033×–1.315×` vs cuBLAS cold-HBM `M=1`). | **Exact `DetReduce-Core` separation:** Weight decode is `0` bit flips, **but GEMM outputs differ up to `0.0625` vs cuBLAS**, and `bi_tbe2_opt.cuh` switches reduction trees across `M=1` (scalar FMA + warp butterfly) vs `M>1` (`mma.m16n8k16`) and depends on split factor `S ∈ {1,2,4}` — violating batch-/split-K invariance! `Qwen4-35B-A3B` is an ideal live `sm_120` `DetReduce-Core` MoE testbed. |

---

## 1. Full Hugging Face Model, Config & Tensor Excavation (`WEIGHTS=0`, `K-06`)

### 1.1 Target Repository Provenance & Inventory (`Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear`)

| Field | Verified Primary Value (`2026-12-04`) |
| :--- | :--- |
| **Repo ID & Revision** | `Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear` @ `f46d26616280541d04580fafaa974192179705f5` |
| **Timestamps & Traction** | Created `2026-12-04T15:58:45.000Z`; last modified `2026-12-04T17:35:00.000Z`; `0` downloads, `2` likes, `private=false`, `gated=false` |
| **License & Pipeline Tag** | `apache-2.0` (inherited from `Qwen/Qwen4-35B-A3B`); `pipeline_tag: image-text-to-text`; `library_name: transformers` |
| **Tags (`19`)** | `transformers`, `qwen4_moe`, `image-text-to-text`, `selenite`, `georefine`, `clear`, `lossless-compression`, `bit-exact`, `bf16`, `bctx`, `moe`, `multimodal`, `custom-format`, `qwen4`, `base_model:Qwen/Qwen4-35B-A3B`, `base_model:finetune:Qwen/Qwen4-35B-A3B` *(auto-generated by HF card `base_model`, misleading because zero finetuning occurred)*, `license:apache-2.0`, `endpoints_compatible`, `region:us` |
| **File Tree (`2,919` files)** | **9 non-frame files:** `.gitattributes` (`192,684 B`), `README.md` (`8,305 B`), `config.json` (`3,831 B`), `package/clear_pack_receipt.json` (`610 B`), `package/manifest.json` (`1,595,458 B`, SHA-256 `77f2b305d30382ee3bb76ad331d9581e2d2ad08991128d1694f4da8f8e50cc7d`), `package/model-assets.tar.xz` (`1,422,816 B`, SHA-256 `3ff2ed2af5378dfa4b430a2e8eaab9053d4d944f2c181528e98ac9c64519680f`), `package/decoder/pack_qwen4_clear_bctx.py` (`9,369 B`), `qualification/qwen4_35b_a3b_clear_blackwell_bench.json` (`13,418 B`, SHA-256 `fd1ac5d7...`), `qualification/qwen4_35b_a3b_clear_v2_blackwell_bench.json` (`2,619 B`). **Frames (`2,910` files):** `2,463` `.bctx` chunks (`1,996` encoded with `(row_classes=1, col_classes=1)`, `467` with `(16, 4)`) + `447` `.raw` uncompressed small/1D/int64 tensors. |
| **Pack Metrics (`clear_pack_receipt.json`)** | `1,466 / 1,466` tensors bit-exact verified; parent total `113,651,836,779 B` → package `74,549,622,251 B` (**`1.524513×`**, **`10.4952 bpw`**); tensor payload `113,646,523,896 B` → `74,546,603,977 B` (**`1.524503×`**); pack + verify time `400.5 s` (`32` threads on `g4-standard-96`, `~264 MiB/s`). |

### 1.2 Exact `Qwen/Qwen4-35B-A3B` Architecture Specs (Verified from `config.json` + `manifest.json` + `modeling_qwen4_moe.py`)

Upstream `Qwen/Qwen4-35B-A3B` (`Apache-2.0`, `33` safetensors shards, `transformers_version: 5.26.0.dev0`, custom `tiktoken`-backed `Qwen4Tokenizer` requiring `trust_remote_code=True`, native `reasoning_effort ∈ {xhigh, high, low, off}` + `preserve_thinking`, `1,048,576`-token native context) combines **five distinct 2026 architectural primitives** in one `Qwen4MoeForConditionalGeneration` checkpoint:

1. **Hybrid 3:1 Gated DeltaNet (`linear_attention`) + Qwen Sparse Attention (`full_attention`):**
   - `40` layers (`10 × [3 × GDN → 1 × QSA]`): `30` `linear_attention` layers (`0,1,2, 4,5,6, ..., 36,37,38`) and `10` `full_attention` layers (`3,7,11,15,19,23,27,31,35,39`).
   - **GDN (`Qwen4MoeTextGatedDeltaNet`):** `d=2048`, `16` QK heads × `128` (`key_dim=2048`), `32` V heads × `128` (`value_dim=4096`), depthwise `conv1d` (`kernel=4`, `groups=8192`) + `SiLU`, L2-normalized Q/K (`use_qk_l2norm_in_kernel=True`), `A_log` + `dt_bias` in `float32` (`mamba_ssm_dtype="float32"`), `beta = sigmoid(in_proj_b(x))`, `g = -exp(A_log) * softplus(in_proj_a(x) + dt_bias)`, output gated via `Qwen4MoeTextRMSNormGated(head_v_dim=128, activation="sigmoid")` (`output_gate_type="sigmoid"`!) driven by `in_proj_z [4096, 2048]`, then `out_proj [2048, 4096]`.
   - **QSA (`Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer`):** GQA `16` Q heads / `2` KV heads (`num_key_value_groups=8`), `head_dim=256`, `q_proj [8192, 2048]` split 50/50 into `(Q, gate)` (`4096` each), per-head `Qwen4MoeTextRMSNorm(256)` (`(1+w)` parameterization!) on Q and K (`QK-Norm`), **partial interleaved M-RoPE** (`partial_rotary_factor=0.25` → `64` rotary dims with `mrope_section=[11, 11, 10]`, `rope_theta=10,000,000`; `192` non-rotary dims!), **block-4 sparse indexer** (`4` Q heads / `1` shared K head, `head_dim=128`, `compress_ratio=4`, `indexer_budget=2048` tokens = `512` blocks, ReLU-summed head scores), followed by **elementwise sigmoid output gate** `attn_output * sigmoid(gate)` before `o_proj [2048, 4096]`.
2. **4-Stream Gated Residual / Hyper-Connections (`Qwen4MoeTextGatedResidual`):**
   - `hc_count = 4`, `hc_lowrank = 256`. Input embedding (`d=2048`) is repeated `4×` (`L1662`) to `8192`-wide hidden state $H \in \mathbb{R}^{L \times 8192}$.
   - Before every Attention/GDN and every MoE sublayer (`80` modules across 40 layers, plus `1` final `hyper_connection_mixer` with `use_combine=False`, plus `3` in MTP):
     - $\hat{H} = \mathrm{GroupRMSNorm}_{4\times 2048}(H) \odot (1 + \gamma_{\text{hc}})$ (`hc_norm [8192]`)
     - $m(H) = \sigma(W_{\text{up}}\,\mathrm{SiLU}(\frac{1}{4} W_{\text{down}} \hat{H})) \in (0,1)^{4\times 2048}$ (`[256,8192]` → `[8192,256]`)
     - `mixed_input` $= \frac{1}{4}\sum_{c=0}^3 m_c(H) \odot \hat{H}_c \in \mathbb{R}^{2048}$
     - `injection_weights` $= 2\sigma(\frac{1}{4} W_{\text{inj}} \hat{H}) \in (0,2)^4$ (`block_inject_weight [4, 8192]`)
     - Residual update: $H' = H + \mathrm{concat}_{c=0}^3(\text{injection\_weights}_c \cdot \mathrm{Sublayer}(\text{mixed\_input}))$.
3. **Hashed N-Gram Per-Layer Embeddings (`Qwen4MoeTextPLELayer`, `20.5015B` params!):**
   - Inserted exclusively at **`layer_idx = 1`** (0-indexed = 2nd decoder layer; `ple_layer_ids = [2]` is 1-indexed via `layer_idx + 1 in config.ple_layer_ids` at `L1531`).
   - `ngram_size = 3` (bigrams + trigrams), `heads_per_ngram = 8` → `16` hash heads, prime modulus table sizes starting at `10,000,000` (`_find_nth_prime_after`), SplitMix64 odd `layer_multipliers [3]` (int64), padded to `160,003,584` rows × `128` dim stored across **`128` shards** (`[1,250,028, 128]` BF16 each = `20,480,458,752` params = `40.961 GB`!).
   - Projects `2048`-dim concatenated n-gram vector via `key_proj [8192, 2048]` (per-stream `norm_key`), `value_proj [2048, 2048]`, computes signed-sqrt scaled dot-product gate with `norm_query(H)`, applies `sigmoid(gate) * value`, then adds dilated (`dilation=3`) depthwise causal `conv1d [8192, 1, 4]` (`activation="silu"`) over `norm_conv(gated_value)` directly into the `4`-stream residual $H$.
   - **Host-RAM Offload Hook (`L905-908`):** `modeling_qwen4_moe.py` explicitly routes `ngram_ids.to(execution_device)` so `ngram_embedding` can stay on CPU RAM without GPU VRAM residency!
4. **Ultra-Sparse Fine-Grained MoE (`Qwen4MoeTextSparseMoeBlock`):**
   - `256` routed SwiGLU experts per layer (`gate_up_proj [256, 1024, 2048]`, `down_proj [256, 2048, 512]`, `moe_intermediate_size = 512`, `hidden_act = "silu"`), `top_k = 8` (`norm_topk_prob`), router `mlp.gate.weight [256, 2048]` (`router_aux_loss_coef = 0.001`), plus `1` always-active shared expert (`inter=512`, `gate_proj/up_proj/down_proj`) gated by scalar `sigmoid(shared_expert_gate(x))` (`[1, 2048]`).
5. **Multimodal Vision Tower (`qwen4_moe_vision`) + 1-Layer Hybrid MTP Head (`mtp.*`):**
   - Vision: `27`-layer ViT (`d=1152`, `inter=4304`, `16` heads, `patch=16`, `spatial_merge=2`, `temporal_patch=2`, `gelu_pytorch_tanh`, `out_hidden_size=2048`), `446.6M` params (`333` tensors).
   - MTP: `1` `full_attention` (QSA) + `256`-expert MoE + Gated Residual layer + `fc_embedding/fc_hidden [2048,2048]`, **`858,624,768` params (`0.8586B`, `1.717 GB` BF16, `31` tensors)**. *(Law-4 Catch: `Qwen/Qwen4-35B-A3B` README states `"2B MTP"`, apparently rounding the `1.72 GB` BF16 byte footprint to `2B` rather than parameter count `0.86B`!)*

### 1.3 Complete Exact Parameter & `BCTX` Compression Breakdown (All `1,466` Tensors, `0` Unclassified)

| Tensor Family | Tensors | Exact Params | Share | Raw BF16 (`GB`) | `BCTX` (`GB`) | Ratio (`×`) | `bpw` | Dtypes / Encodings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`moe_routed_experts`** (40L × 256) | `80` | `32,212,254,720` | `56.69%` | `64.4245` | `42.2830` | `1.5237×` | `10.501` | `bf16` / `bctx_v1` |
| **`ple_or_ngram`** (L1: 128 shards + projs) | `137` | `20,501,487,651` | `36.08%` | `41.0030` | `26.8331` | `1.5281×` | `10.471` | `bf16, int64` / `bctx_v1, raw` |
| **`linear_attn_gdn`** (30L GDN) | `270` | `1,011,553,920` | `1.78%` | `2.0231` | `1.3421` | `1.5074×` | `10.614` | `bf16` / `bctx_v1, raw` |
| **`mtp_head`** (1L QSA+MoE+HC) | `31` | `858,624,768` | `1.51%` | `1.7172` | `1.1323` | `1.5166×` | `10.550` | `bf16` / `bctx_v1, raw` |
| **`lm_head`** (`[248320, 2048]`) | `1` | `508,559,360` | `0.89%` | `1.0171` | `0.6683` | `1.5218×` | `10.514` | `bf16` / `bctx_v1` |
| **`embed_tokens`** (`[248320, 2048]`) | `1` | `508,559,360` | `0.89%` | `1.0171` | `0.6691` | `1.5201×` | `10.526` | `bf16` / `bctx_v1` |
| **`vision_tower`** (27L ViT) | `333` | `446,571,248` | `0.79%` | `0.8931` | `0.5883` | `1.5182×` | `10.539` | `bf16` / `bctx_v1, raw` |
| **`hyper_connections`** (81 HC modules) | `323` | `343,023,616` | `0.60%` | `0.6860` | `0.4565` | `1.5030×` | `10.646` | `bf16` / `bctx_v1, raw` |
| **`full_self_attn`** (10L QSA) | `60` | `272,634,880` | `0.48%` | `0.5453` | `0.3620` | `1.5061×` | `10.623` | `bf16` / `bctx_v1, raw` |
| **`moe_shared_expert`** (40L + gate) | `160` | `125,911,040` | `0.22%` | `0.2518` | `0.1670` | `1.5076×` | `10.613` | `bf16` / `bctx_v1` |
| **`moe_router`** (40L `[256, 2048]`) | `40` | `20,971,520` | `0.04%` | `0.0419` | `0.0275` | `1.5261×` | `10.485` | `bf16` / `bctx_v1` |
| **`sparse_indexer`** (10L QSA indexer) | `30` | `13,109,760` | `0.02%` | `0.0262` | `0.0174` | `1.5076×` | `10.613` | `bf16` / `bctx_v1, raw` |
| **GRAND TOTAL** | **`1,466`** | **`56,823,261,843`** | **`100.00%`** | **`113.6465`** (`105.842 GiB`) | **`74.5466`** (`69.427 GiB`) | **`1.524503×`** | **`10.495`** | `56.823B` BF16 + `35` int64 |

- **Exact Active Language Parameters / Token:**
  - Core LM total (excl. PLE, Vision, MTP): **`35,016,578,176`** (`35.017B` = `65.223 GiB` BF16).
  - Routed experts active (`8/256`): **`1,006,632,960`** (`1.007B`).
  - Active excl. `embed_tokens` & `lm_head` (incl. `21.03M` PLE dense projs): **`2,814,866,595`** (**`2.815B`**).
  - Active incl. `lm_head`, excl. embedding lookups: **`3,323,425,955`** (**`3.323B`** — matches the `"A3B"` label).
  - Active incl. both `embed_tokens` + `lm_head`: **`3,831,985,315`** (**`3.832B`**).

---

## 2. Own-Terms-First Analysis of "Selenite", "Clear", and GeoRefine Codecs (Stage A)

### 2.1 Selenite Release Taxonomy & Codec Mechanics (Verified from `GeoRefine` Source)

Tsotchke Corporation structures model releases as `Selenite-{Parent}-{Tier}` across four tiers:

1. **`Clear` Tier (`BCTX` / `PPCX` Archive + `TBE2` GPU Kernel — Truly Bit-Exact Lossless BF16):**
   - **On-disk `BCTX` codec (`bitexact_context_codec.py`, `bitexact_context_ans.cpp`):** Splits every 16-bit BF16 word $w$ into:
     - **10-bit main symbol:** $s = (((w \gg 7) \mathbin{\&} 255) \ll 2) \mid ((w \mathbin{\&} 127) \gg 5) \in \{0,\dots,1023\}$ (8-bit exponent + top 2 mantissa bits);
     - **6-bit residual:** $r = ((w \gg 15) \ll 5) \mid (w \mathbin{\&} 31) \in \{0,\dots,63\}$ (sign bit + bottom 5 mantissa bits).
     - Stratifies rows and columns into quantile magnitude classes `(nr, nc) ∈ {(1,1), (16,4)}` (using `|w| = w & 0x7FFF` sums), encodes `s` with 16-bit-precision (`TOT = 65536`, `RANS_L = 2^{23}`) static integer rANS per `(row_class, col_class)` context, and picks the smaller of raw 6-bit packed residuals (`mode=0`), `s`-conditioned rANS residuals (`mode=128`), or uncompressed fallback (`mode=1`), with SHA-256 over payload and frame. Because BF16 exponent entropy in trained transformers is ~`2.5` bits while sign+7 mantissa bits are ~`8.0` bits (near uniform), Shannon IID ceiling is `~10.48 bpw` (`1.528×`); `BCTX` achieves **`10.495 bpw` (`1.5245×`, `99.8%` of IID ceiling)**!
     - `PPCX` (`bitexact_predictive_codec.py`, used in `Selenite-Qwen3.8-27B-Clear` to reach `1.5307×`, NOT used in `Selenite-Qwen4-35B-A3B-Clear`) adds cross-tensor reference conditioning.
   - **GPU-executable `TBE2` codec (`codec_v2.py`, `tbe2_desc.py`, `bi_tbe2_opt.cuh`):** Because serial rANS cannot random-access inside tensor-core tiles, GPU execution uses **`TBE2`** (128-column random-access chunks): stores `smb = sign<<7 | mantissa7` raw (`8` bits/weight) and encodes the 8-bit exponent via a **per-tensor 13-entry top-frequency codebook** (`cb[0..12]`) using a 3-level escape code (level-1 fixed 2-bit bit-planes `s ∈ 0..2`, level-2 rank-addressed 2-bit overflow `s ∈ 3..5`, level-3 escape for `6..12` + raw) decoded purely with 16-lane `popcount` / funnel-shift / warp shuffle. Achieves **`1.417×–1.429×`** (`11.20–11.29 bpw`, `~0.75 bpw` above `BCTX`).
   - **PR `#13` `sm_120` Kernels (`bi_tbe2_opt.cuh`, `2026-12-04T17:36:14Z`):**
     - `bi_gemv_m1_tbe2_kernel`: register-only `M=1` GEMV (zero weight/activation shared memory, zero inner-loop barriers); each 16-lane half-warp decodes 8 BF16 weights/iter into registers, accumulates via `__fmaf_rn`, reduces across 16 lanes via butterfly `__fadd_rn(__shfl_xor_sync)`, and performs a **single-launch last-arriver split-K reduction** (`__threadfence()` + `atomicAdd(&cnt[blockIdx.x], 1)` → last arriving CTA sums `ws[0..S-1]` sequentially in `ss = 0..S-1` order).
     - `bi_gemm_nr1_kernel`: `M > 1` (`NR=1` parallel decode, `mma.m16n8k16`, same last-arriver split-K reduce).
2. **`Facet` Tier (`.glcu` / `GLC-UNI1`, e.g., `Selenite-Qwen3.8-27B-Facet` `5.4726 bpw`, `2.6124×`):**
   - `glc-uni-runtime/glc_uni_core.c` decodes 16-element blocks via `coord = 2.0f * (float)zb[j] + ((GLC_RM14_MASKS[cr[blk] & 31u] >> j) & 1u)` scaled by per-64-group `scales[g] * delta` (`bw16_gsr64`), entropy-coded with canonical Huffman (`LMAX=12`).
   - Paired with `glc_kv_cache` group-32 `K4/V4` (and RoPE/NoPE split `GlcuKvPageDesc`, `3.56×` KV reduction) and FP32 SAE rare-feature survival qualification (`63/63 >= 0.975` on `L1..L63`; `L64 = 0.9458` recorded as non-deciding telemetry).
3. **`Focal` & `Prism` Tiers:** `Focal` (compact repaired/aligned edge checkpoints) and `Prism` (native mixed-curvature quaternion `qLLM`, backed by `glc_uni_fused_gemv_quaternion_bf16_palette4` Hamilton-product GEMV in `glc_uni_core.c`) have **no public checkpoints yet** on HF.

### 2.2 Six Forensic Law-4 / Law-2b Catches & Missing Controls

1. **Catch #1 — Archive (`BCTX`) vs. GPU Runtime (`TBE2`) Residency Conflation + `0.62 GiB` Receipt Arithmetic Drift:**
   - `README.md` claims `Selenite-Qwen4-35B-A3B-Clear` fits on 1x 96 GB GPU at **`69.43 GiB`** with **`26.16 GiB` free** (`95.59 - 69.43`).
   - **Primary Evidence Contradiction:** (a) `qualification/qwen4_35b_a3b_clear_blackwell_bench.json` reports `gpu_vram_gib: 94.97` (not `95.59`), yet still writes `free_vram_headroom_gib: 26.16` (`94.97 - 69.43 = 25.54 GiB`); (b) More fundamentally, `69.43 GiB` is the **on-disk `BCTX` rANS archive size (`1.5245×`)**, whereas the measured GPU kernel uses **`TBE2` (`1.4167×–1.4287×`)**! Transcoding all compressible tensors to `TBE2` at `~1.423×` requires **`~74.38 GiB`** VRAM (leaving **`~20.59 GiB`** headroom — still fits, but `5.57 GiB` tighter than advertised!).
2. **Catch #2 — No End-to-End `Qwen4-35B-A3B` Serving Runtime Ships Today:**
   - `package/manifest.json` declares `schema: "selenite.clear.bctx.v1"` without `"complete": true`. In `GeoRefine`, `bctx_v21_transcode.py:72-86` explicitly raises `ContextTranscodeError` for any schema outside `("bitexact-context-package-v1", "bitexact-predictive-context-package-v1")` and hardcodes only the two frozen `Qwen3.8-27B` SHA-256 digests.
   - `docs/context-v2-linux-release.md` pins `transformers==5.5.0`, whereas `Qwen4-35B-A3B` requires `transformers >= 5.26.0.dev0`. The HF repo contains only the CPU packer (`pack_qwen4_clear_bctx.py`), NOT a `qwen4_moe` inference/restore script.
3. **Catch #3 — Synthetic GEMM-Only Throughput Table & Omitted `M=64` Regressions (`7/7` Slower!):**
   - The `94.37 tok/s` (`M=1`) to `8,026.3 tok/s` (`M=128`) table in `README.md` comes from `v1` (`qwen4_35b_a3b_clear_blackwell_bench.json`) and is an **analytical sum of 7 isolated single-matrix GEMM timings**, excluding GDN recurrence, QSA sparse indexer + attention, 4-stream `GatedResidual` mixing, Layer-2 PLE lookup + `conv1d`, MoE routing/scatter-gather, RMSNorm, KV-cache reads, and kernel-launch overhead.
   - Worse, in that very `v1` JSON, `tbe_ms` vs `bf16_ms` is **`0.6189×–0.7597×` SLOWER** than dense cuBLAS across EVERY batch size (`10.60 vs 7.27 ms` at `M=1`; `15.95 vs 9.87 ms` at `M=128`)!
   - And in `v2` (`qwen4_35b_a3b_clear_v2_blackwell_bench.json`, cold-HBM 192 MB L2 flush), while `M=1` legitimately beats cuBLAS on all `7/7` shapes (`1.033×–1.315×`, bandwidth-bound regime), **`M=64` — recorded right inside the same JSON but omitted from `README.md` — LOSES `7/7` (`0.645×–0.988×`)** as compute/decode overhead overtakes the `1.42×` HBM savings:
     - `lm_head`: `0.988×`, `gdn_qkv`: `0.895×`, `attn_q`: `0.906×`, `experts.gate_up`: `0.894×`, `experts.down`: `0.764×`, `shared.gate_up`: `0.730×`, `shared.down`: `0.645×`.
4. **Catch #4 — Bit-Exact Weight Decode $\neq$ Bit-Exact GEMM Output (`DetReduce-Core` Gap):**
   - `v1` JSON records `max_abs_diff_vs_cublas` up to **`0.0625`** (BF16 on `attn_q` `M=128`) and `0.03125` (`routed_gate_up` `M=32,64`, `shared_gate` `M=32,64`, `gdn_qkv` `M=128`).
   - Even internally, `bi_tbe2_opt.cuh` dispatches `M=1` to `bi_gemv_m1_tbe2_kernel` (scalar `__fmaf_rn` + 16-lane butterfly) and `M>1` to `bi_gemm_nr1_kernel` (`mma.m16n8k16`), and varies split-K `S ∈ {1, 2, 4}` by shape (`v2` JSON) — producing **batch-size and split-K dependent rounding** (unlike `DetReduce-Core`'s fixed-radix `0`-ULP invariance).
5. **Catch #5 — CPU-Offloadable `41 GB` PLE Undermines the "BF16 Requires 2× 96 GB GPUs" Premise:**
   - Because `20.48B` (`38.15 GiB`) of `Qwen4-35B-A3B`'s `105.84 GiB` is the single Layer-2 hashed n-gram table explicitly engineered by Qwen for host-RAM gather (`modeling_qwen4_moe.py:905-908`), the entire active+MoE+Vision+MTP BF16 checkpoint is only **`67.69 GiB`** (`65.26 GiB` text-only) — fitting comfortably on **ONE `96 GB` GPU in raw dense BF16** without any compression! Moreover, `BCTX` stores each `320 MB` n-gram shard in `64 MiB` sequential rANS chunks, which **cannot serve random-row GPU gathers** without full-chunk decompression.
6. **Catch #6 — Sibling `Selenite-Qwen3.8-27B-Facet` (`BW16`) Lattice-Index & "Lossless" Slippage (Directly Proved by `P387`):**
   - `Selenite-Qwen3.8-27B-Facet` tags itself `lossless` and names its blob `TrackB_Lossless_63of63_BW16_5p5bpw_multimodal.glcu` (`5.4726 bpw`), yet it is **lossy lattice quantization** (nearest-point projection into scaled lattice coordinates, followed by lossless Huffman encoding of those quantized codes — hence needing FP32 SAE `>=0.975` gating rather than `KL=0.0`).
   - Crucially, inspecting `glc_uni_core.c` (`coord = 2*zb + GLC_RM14_MASKS[c]`) confirms **the exact code audited by our `57`-theorem Lean 4 `P387` proof** (`geoRefineMasks_eq_RM14` #25, `LambdaA_RM14_min_norm_sq` #47, `BW16_strict_index2_sublattice` #49, `H16_breaks_LambdaA_RM14` #54): without enforcing even parity $\sum z_j \equiv 0 \pmod 2$, `glc_uni_core.c` decodes **$\Lambda_A(\mathrm{RM}(1,4))$ (`d_min²=4`, $\tau=32$, axes $\pm 2e_k$)** — NOT true index-2 Barnes-Wall $\mathrm{BW}_{16}$ (`d_min²=8`)!

---

## 3. Author-Graph & Multi-Platform Portfolio Expansion (`Protocol-10`, `Protocol-18`)

### 3.1 Hugging Face Portfolio (`Tsotchke-Corporation`: `9` Models, `0` Datasets, `0` Spaces, `0` Collections)

- **Org Overview:** `Tsotchke Corporation` (`details`: *"high performance non-euclidean geometric learning systems for quantum-classical scientific computing"*, `14` followers, `isVerified=false`).
- **Org Members (`2`):**
  1. **`tsotchke`** (`createdAt: 2024-11-12`, `0` personal repos, `4` followers; also GitHub `@tsotchke`, X `@tsotchke` / `@tsotchkecorp`, `tsotchke.org` / `tsotchke.net` / `tsotchke.ai`).
  2. **`gnarb`** (Colin Schroeder, `createdAt: 2023-05-09`, `0` personal repos, lists 1× RTX 3090 24GB). *(Disambiguation: GitHub user `Gnarb` is Jens Hansen with 2 unrelated repos — NOT Colin Schroeder.)*

| HF Model Repo | Created / Modified (UTC) | Downloads / Likes | Format / Codec | Base Model & Verification Scope |
| :--- | :--- | ---: | :--- | :--- |
| `Selenite-Qwen4-35B-A3B-Clear` | `2026-12-04` / `2026-12-04` | `0` / `2` | `BCTX` v1 (`1.5245×`, `74.55 GB`) | `Qwen/Qwen4-35B-A3B` (bit-exact BF16 archive; isolated `sm_120` `TBE2` bench only) |
| `Selenite-Qwen3.8-27B-Facet` | `2026-12-02` / `2026-12-04` | `22` / `4` | `.glcu` (`GLC-UNI1`, `BW16` = $\Lambda_A(\mathrm{RM}(1,4))$, `5.47 bpw`, `20.94 GB`) | `Qwen/Qwen3.8-27B` (SAE `63/63 >= 0.975` FP32; `glc_kv_cache` K4/V4) |
| `Selenite-Qwen3.8-27B-Clear` | `2026-10-06` / `2026-12-04` | `23` / `2` | `BCTX`+`PPCX` (`1.5307×`, `36.31 GB`) | `Qwen/Qwen3.8-27B` (bit-exact BF16; Linux CUDA `sm_120` qualified) |
| `Selenite-Qwen3.8-27B-Abliterated-Clear` | `2026-11-01` / `2026-12-04` | `22` / `1` | `BCTX`+`PPCX` (`1.5304×`, `36.32 GB`) | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` (bit-exact BF16) |
| `Qwen3.8-27B-GeoRefine-TBE` | `2026-09-28` / `2026-12-02` | `53` / `5` | `TBE1.x` (`glc-loader` v1.1.1) | `Qwen/Qwen3.8-27B` (`37.84 vs 28.29 tok/s` B=1; `108.6` MTP k=5; `711/711` exact logits) |
| `Qwen3.8-27B-GeoRefine-D14-abl-GGUF` | `2026-10-01` / `2026-10-01` | `963` / `2` | Mixed `GGUF` (`imatrix`) | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` |
| `Qwen3.6-35B-A3B-GeoRefine-C20-GGUF` | `2026-09-30` / `2026-12-02` | `767` / `0` | Mixed `GGUF` (`IQ4_XS/Q5_K/Q8_0`, `18.63 GiB`) | `ericpandev/Qwen3.6-35B-A3B-Uncensored...` (**honestly discloses coding gate FAIL!**) |
| `Qwen3-Coder-30B-A3B-GeoRefine-C30-abl-GGUF` | `2026-10-01` / `2026-10-01` | `555` / `1` | Mixed `GGUF` (`imatrix`) | `huihui-ai/Huihui-Qwen3-Coder-30B-A3B-Instruct-abliterated` |
| `Qwen3.8-27B-GeoRefine-L162-abl-GGUF` | `2026-09-30` / `2026-10-01` | `63` / `0` | Mixed `GGUF` (`imatrix`) | `huihui-ai/Huihui-Qwen3.8-27B-abliterated` |

### 3.2 GitHub Portfolio (`Tsotchke-Corporation` `10` Repos + Individual `tsotchke` `17` Repos) & Gems Audit

- **Organization `github.com/Tsotchke-Corporation` (`28` followers, `blog: https://tsotchke.org`, created `2024-12-26`):**
  1. **`GeoRefine`** (`6★`, `2` forks, **`Apache-2.0`**, `448` files on `release/v1.1.1`, pushed `2026-12-04T17:36Z`, `13` PRs — PR `#9` open for AMD ROCm/HIP + Vulkan 1.1 + Apple Metal): **#1 Engineering Gem.** Complete C17/CUDA/HIP/Eshkol codec suite (`BCTX`, `PPCX`, `TBE1/2/2.1`, `BW16/GLC-UNI1`, `mixed128`, `GLC-KV` group-32 K4/V4 + RoPE/NoPE heterogeneous page descriptor `GlcuKvPageDesc`, `georefine-verify`, `bi_tbe2_opt.cuh` Blackwell `sm_120` kernels).
  2. **`bonsai-fidelity-study`** (`2★`, **`Apache-2.0`**, pushed `2026-09-28`): **#2 Methodological Gem.** Independent paired-bootstrap + internal SAE fidelity audit of Prism ML's `Bonsai-2` `PQ2_0` 27B (`7.21 GB`) vs `Qwen3.8-27B`, showing paired reasoning-off vs thinking-on divergences (`-2.0 pp` strict GSM8K) and low-bit repair experiments.
  3. **`pq-consensus-bandwidth`** (`1★`, **`Apache-2.0`**, Go): Measured CometBFT post-quantum vote/commit/handshake wire overhead.
  4. **`Quantum-RNG-API`** (`19★`, `MIT`, JS) & **`SolanaQuantumFlux`** (`7★`, `NOASSERTION` — quarantine). *(Provenance hygiene note: web search surfaces historical 2025 crypto/Solana-quantum publicity via `dlnews.com`/`vibraniumaudits.com`; we judge the `2026` `GeoRefine`/`libirrep`/`tensorcore` repositories strictly on verifiable source code and receipts.)*
  5. **`ulg`** (`2★`, **`license: null` — strict read-only quarantine**, JS, pushed `2026-12-04`): Browser-native WebGPU physics/chemistry/biophysics simulator ("Universal Law Graph") tied to `PeerCompute` / `Eshkol` / `Moonlab`.
  6. **`OBLITERATUS`** (`0★`, **`AGPL-3.0` fork — strict quarantine**), `quantum-quake` (`1★`, `license: null` fork), `logo-lab` (`1★`, `license: null`), `.github` (`0★`).
- **Individual `github.com/tsotchke` (`320` followers, `17` repos, created `2017-06-04`):**
  - **High-signal MIT scientific/systems repos:**
    - **`tsotchke/quantum_geometric_tensor`** (`452★`, `44` forks, `MIT`, C): Fubini-Study metric + Berry curvature natural gradient / QEC framework.
    - **`tsotchke/eshkol`** (`177★`, `23` forks, `MIT`, C++, `eshkol.ai`, pushed `2026-12-04`): Scheme/Lisp-like compiled language for scientific computing & exact AD (`v1.4.0` FFI target of `glc-uni-runtime`).
    - **`tsotchke/spin_based_neural_network`** (`85★`, `MIT`, C), **`tsotchke/simple_mnist`** (`111★`, `MIT`, C), **`tsotchke/quantum_rng`** (`74★`, `MIT`, C), **`tsotchke/moonlab`** (`40★`, `MIT`, C, pushed `2026-12-04`: 32-qubit simulator + Sparse-Blossom MWPM + FIPS 203 ML-KEM + `df64` double-double WebGPU kernels!).
    - **`tsotchke/libirrep`** (`11★`, `MIT`, C): Pure-C $\mathrm{SO}(3)/\mathrm{SU}(2)/\mathrm{O}(3)/\mathrm{SE}(3)$ representation-theory & cubic point-group ($T_d, O_h, O$) library for equivariant NNs & spin physics.
    - **`tsotchke/tensorcore`** (`6★`, `MIT`, pushed `2026-12-04`): C-ABI Apple Silicon M1–M5 Metal tensor-core kernels (`simdgroup_matrix` + M5 `mpp::tensor_ops`: GEMM, FlashAttention, Q4_0/Q8_0, full transformer training).
    - **`tsotchke/gpt2-basic`** (`34★`, `MIT`), `llm-arbitrator` (`25★`, `MIT`), `classical_rng` (`29★`, `MIT`), `asteroids` (`47★`, `MIT`), `rosette-wire` (`1★`, `Apache-2.0` fork), plus unlicensed `PINN` (`41★`), `PIMC` (`10★`), `homebrew-{eshkol,moonlab}` (quarantine).

### 3.3 Outbound Link DAG (Depth 1 → Depth 2 Verified)

```text
[Root] hf.co/Tsotchke-Corporation/Selenite-Qwen4-35B-A3B-Clear (Apache-2.0, rev f46d2661, 2026-12-04)
  ├─► (D1) hf.co/Qwen/Qwen4-35B-A3B (Apache-2.0, pinned rev c06f0c19 / live HEAD 849378c8, 3,739 likes)
  │     ├─► (D2) github.com/huggingface/transformers/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
  │     ├─► (D2) qwen.ai/blog?id=qwen4-max & qwencloud.com/models/qwen4-35b-a3b
  │     ├─► (D2) Serving recipes: docs.sglang.io, recipes.vllm.ai, lightseek.org/tokenspeed
  │     └─► (D2) Local engines: hf.co/blog/qwen4 (#llama.cpp, #mlx), ollama.com/library/qwen4, unsloth.ai/docs/models/qwen4, LiteRT-LM
  ├─► (D1) github.com/Tsotchke-Corporation/GeoRefine (Apache-2.0, release/v1.1.1 @ 30738e973d, PR #13)
  │     ├─► (D2) context-runtime/ (BCTX, PPCX, TBE2, bi_tbe2_opt.cuh sm_120 kernels, georefine-context-fast-runtime 0.1.1+cu129)
  │     ├─► (D2) glc-uni-runtime/ (C17/CUDA/HIP/Eshkol GLC-UNI1, BW16=Lambda_A(RM(1,4)), mixed128, GLC-KV, quaternion GEMV, PR #9)
  │     ├─► (D2) release/ (glc-loader 1.1.1 + georefine-verify 1.1.2 independent CPU verifier)
  │     └─► (D2) proofs/{qwen38-27b, context-linux-v2, selenite-qwen38-27b-facet} & docs/qwen4_35b_a3b_clear_v2_blackwell_bench.json
  ├─► (D1) Sibling HF models under hf.co/Tsotchke-Corporation (8 others: Selenite-Qwen3.8-27B-{Facet,Clear,Abliterated-Clear},
  │         Qwen3.8-27B-GeoRefine-TBE, 4× GeoRefine GGUFs incl. C20/C30/D14/L162)
  └─► (D1) Tsotchke Ecosystem (tsotchke.org / tsotchke.net / tsotchke.ai; github.com/{Tsotchke-Corporation,tsotchke})
        ├─► (D2) Tsotchke-Corporation/bonsai-fidelity-study (Apache-2.0 — paired SAE/bootstrap audit of Prism Bonsai-2 PQ2_0)
        ├─► (D2) tsotchke/{eshkol (MIT), moonlab (MIT), tensorcore (MIT), libirrep (MIT), quantum_geometric_tensor (MIT)}
        └─► (D2) Read-only quarantine (no license / AGPL / NOASSERTION): ulg, OBLITERATUS, SolanaQuantumFlux, PINN, PIMC
```

---

## 4. Exact-Operator `G_free` Derivation & Grand Convergence Audit (`Law 2b`, `Law 5`)

### 4.1 Exact Function-Preserving Symmetry Group $G_{\text{free}}$ of `Qwen/Qwen4-35B-A3B`

Derived directly from the exact forward equations of `modeling_qwen4_moe.py` (zero assumptions):

$$G_{\text{free}}(\text{Qwen4-35B-A3B}) = G_{\text{cont}}^{\text{exact}} \times G_{\text{cont}}^{\epsilon\text{-exact}} \rtimes G_{\text{disc}}$$

1. **Exact Continuous Symmetry $G_{\text{cont}}^{\text{exact}}$ (`max |df_0| = 0` in exact arithmetic, `5,780,224` continuous DOFs!):**
   - **MoE Routed Experts (`32.212B` params):** $G_{\text{diag}}^{\text{MoE}} = (\mathbb{R}^\times)^{40 \times 256 \times 512}$ (**`5,242,880` DOFs**). For every layer $\ell$, expert $e$, and intermediate neuron $j$, $(W_{u,\ell,e})_{j,:} \mapsto \alpha_j (W_{u,\ell,e})_{j,:}$ and $(W_{d,\ell,e})_{:,j} \mapsto \alpha_j^{-1}(W_{d,\ell,e})_{:,j}$ leaves $W_d(\mathrm{SiLU}(W_g x) \odot W_u x)$ strictly invariant. *(Note: $W_g$ has NO diagonal gauge because $\mathrm{SiLU}$ is non-homogeneous.)*
   - **MoE Shared Experts (`0.126B` params):** $(\mathbb{R}^\times)^{40 \times 512}$ (**`20,480` DOFs**) on `(shared_expert.up_proj, shared_expert.down_proj)`.
   - **Gated DeltaNet (`30` layers, `1.012B` params):**
     - `(in_proj_qkv, conv1d)`: $(\mathbb{R}^\times)^{30 \times 8192}$ (**`245,760` DOFs**), scaling output channel $c$ of `in_proj_qkv` by $\alpha_c$ and depthwise kernel channel $c$ of `conv1d.weight` by $\alpha_c^{-1}$ prior to `SiLU`.
     - `(RMSNormGated.weight, out_proj)`: $(\mathbb{R}^\times)^{30 \times 128}$ (**`3,840` DOFs**), scaling `norm.weight[j]` by $\alpha_j$ and all `32` V-head column slices `out_proj[:, h*128 + j]` by $\alpha_j^{-1}$ (commutes with elementwise `* sigmoid(z)`!).
   - **Qwen Sparse Attention (`10` layers, `0.273B` params):**
     - `(v_proj, o_proj)` GQA-coupled diagonal gauge: $(\mathbb{R}^\times)^{10 \times 2 \times 256}$ (**`5,120` DOFs**), scaling channel $j$ of KV head $h_{\text{kv}} \in \{0,1\}$ by $\alpha_{h_{\text{kv}},j}$ and all `8` repeated Q-head columns `o_proj[:, (8 h_kv + g)*256 + j]` by $\alpha_{h_{\text{kv}},j}^{-1}$ (commutes with `repeat_kv`, attention weights, AND elementwise `* sigmoid(gate)`!).
   - **Total Exact Diagonal `G_diag` DOFs:** **`5,518,080`** (plus `+131,072` in MTP MoE + `+512` in MTP QSA = `5,649,664` with MTP).
   - **HIDDEN GOLDMINE — Layer-2 PLE N-Gram Embedding Non-Abelian Block-GL Gauge (`20.480B` params = `40.96 GB`, `36.1%` of total checkpoint!):**
     - $G_{\text{PLE}} = \mathrm{GL}(128)^{16}$ (**`16 × 128² = 262,144` continuous non-abelian DOFs**, preserving the exact 16-head `128`-dim sharded lookup structure!): right-multiplying each head's embedding table $E_h \in \mathbb{R}^{V_h \times 128}$ by ANY invertible $M_h \in \mathrm{GL}(128)$ and right-multiplying the matching 128-column block of `ple.key_proj` (`[8192, 2048]`) and `ple.value_proj` (`[2048, 2048]`) by $M_h^{-1}$ preserves `PLELayer.forward` **identically (`0` error, `0` runtime overhead!)**.
2. **Asymptotically Exact ($\epsilon = 10^{-6}$ RMSNorm) Positive Scaling $G_{\text{cont}}^{\epsilon\text{-exact}}$:**
   - QSA per-head Q/K scaling before `q_norm`/`k_norm`: $(\mathbb{R}_{>0})^{10 \times (16+2)} = (\mathbb{R}_{>0})^{180}$ (Q half of `q_proj` only, NOT the `gate` half!).
   - QSA Indexer per-head Q/K scaling before `q_layernorm`/`k_layernorm`: $(\mathbb{R}_{>0})^{10 \times (4+1)} = (\mathbb{R}_{>0})^{50}$.
   - PLE `key_proj` per-stream scaling before `norm_key` (`group_size=2048`): $(\mathbb{R}_{>0})^4$.
3. **Exact Discrete Symmetries $G_{\text{disc}}$:**
   - Global 4-stream hyper-connection permutation $S_4$ (across all 40 layers + `ple` + `hyper_connection_mixer`); MoE expert permutations $(S_{256})^{40}$; SwiGLU neuron permutations $(S_{512})^{10,280}$; HC bottleneck permutations $(S_{256})^{81}$.
4. **EXACT ARCHITECTURAL OBSTRUCTIONS (Preventing Naive Symmetry Transfers!):**
   - **Obstruction #1 — Global Offline $O(2048)$ Residual Rotation (QuaRot/SpinQuant) is BROKEN:** `Qwen4MoeTextGatedResidual.forward` (`L1513`) computes `mixed_input = mean_c(m_c(H) * H_hat_c)` where $m_c(H) \in (0,1)^{2048}$ is a data-dependent **coordinate-wise Hadamard gate** (plus `PLELayer` applies depthwise `conv1d + SiLU` directly on stream coordinates). An orthogonal $Q \in O(2048)$ does NOT commute with elementwise gating! Therefore, `bent_4` / `H64` rotations on core linear projections (`in_proj_qkv`, `q_proj`, `gate_up_proj`, `down_proj`) **MUST be applied online** ($O(d \log d)$ FWHT on activations), whereas **`H128` / `bent_4` on the `40.96 GB` PLE table CAN be folded 100% OFFLINE via $\mathrm{GL}(128)^{16}$ at ZERO runtime cost!**
   - **Obstruction #2 — QSA `(V, O)` Non-Abelian $\mathrm{GL}(256)$ is BROKEN:** `attn_output = attn_output * torch.sigmoid(gate)` (`L1486`) breaks full per-head $GL(256)$ down to GQA-coupled diagonal $(\mathbb{R}^\times)^{256}$!

### 4.2 Single-Card Brev `96 GB` `RTX PRO 6000 Blackwell (sm_120)` Memory & Compute Feasibility

Using `94.97 GiB` usable VRAM (verified from `qwen4_35b_a3b_clear_blackwell_bench.json`):

| Deployment Regime on 1× Brev `96 GB` `sm_120` | Weight VRAM (`GiB`) | Free Headroom (`GiB`) | Verdict & Notes |
| :--- | ---: | ---: | :--- |
| Full BF16 (all `56.82B` on GPU) | `105.84` | `-10.87` | **OOM** (why naive BF16 fails) |
| GeoRefine `TBE2` GPU (`~1.423×` all `56.82B`) | `~74.38` | `+20.59` | **FITS** (estimated; no `qwen4_moe` engine yet; PLE gather unresolved) |
| Selenite `BCTX` disk archive (`1.5245×`) | `69.43` *(disk)* | `+25.54` *(disk)* | Storage format only — not directly GPU-executable |
| **Raw BF16 Core+Vis+MTP + CPU-offload PLE** | **`67.69`** | **`+27.28`** | **FITS NATIVELY IN BF16!** (Standard Qwen4 host-RAM PLE lookup!) |
| **Raw BF16 Text-Only Core + CPU-offload PLE** | **`65.26`** | **`+29.71`** | **FITS NATIVELY IN BF16!** Best lossless baseline for `DetReduce-Core` / router probes |
| `BW16` / `Facet` (`~5.47 bpw`) all `56.82B` on GPU | `36.19` | `+58.78` | **FITS** (lossy $\Lambda_A(\mathrm{RM}(1,4))$; true $\mathrm{BW}_{16}$ sublattice would improve $d_{\min}^2$ `2×`) |
| **`NVFP4` (`4.5 bpw`) ALL `56.82B` on GPU (incl. offline-`H128` PLE!)** | **`31.72`** | **`+63.25`** | **FITS WITH MASSIVE KV ROOM!** Zero-overhead $\mathrm{GL}(128)^{16}$ `H128` preconditioning on PLE |
| **`NVFP4` (`4.5 bpw`) Core + CPU-offload PLE** | **`19.71`** | **`+75.26`** | **FITS WITH `75+ GiB` FREE!** Ideal for 1M-context / batched RLVR / `Commitment Tuning` / `DetReduce-Core` |

### 4.3 Direct Grand Convergence Bridges (Verified Exact Operators Only)

1. **Kempf–Ness `G_diag` Harmonic Gauge Fixing (`#6288`) + Beehive `E_8 + H64` / `NVFP4` (`#6295`) + `P387` (`BW16`):**
   - **Exact Bridge A (`5.52M` `G_diag` DOFs):** Apply Kempf–Ness `G_diag` equilibration directly on all `10,240` routed SwiGLU experts `(W_u, W_d)` + `40` shared experts + `30` GDN `(in_proj_qkv, conv1d)` + `10` QSA `(V, O)` before LoRA/AdamW finetuning (matching `#6288`'s `5/5` wins for `C_diag_only` without blinding diagonal AdamW!) or before 4-bit PTQ.
   - **Exact Bridge B (Zero-Overhead Offline PLE Preconditioning):** Exploit our newly derived $G_{\text{PLE}} = \mathrm{GL}(128)^{16}$ to fold Kempf–Ness diagonal equilibration + $H_{128}$ / `bent_4` **completely offline** into the `40.96 GB` Layer-2 n-gram table (absorbing $M_h^{-1}$ into `ple.key_proj` & `ple.value_proj`), enabling `NVFP4` / `E_8 + H_{128}` quantization of the PLE table with **zero online FWHT cost** (`40.96 GB → ~11.5 GB`).
   - **Exact Bridge C (`P387` vs `GeoRefine` `BW16`):** Upgrading `GeoRefine`'s `glc_uni_core.c` (`\Lambda_A(\mathrm{RM}(1,4))`, $d_{\min}^2 = 4$) to true index-2 $\mathrm{BW}_{16}$ ($d_{\min}^2 = 8$, where $H_{16}$ is an exact automorphism per `P387` Theorem `#52`) is a high-signal **`Protocol-23` upstream PR opportunity** for `Tsotchke-Corporation/GeoRefine` (`Apache-2.0`) AND directly benchmarks Beehive `E_8 + H64` (`#6295`) against true $\mathrm{BW}_{16}$ on `Qwen4-35B-A3B`!
2. **IC #1 `DetReduce-Core` (`#6289`, `0`-ULP MoE + `NVFP4` Rollout-Trainer Parity):**
   - `bi_tbe2_opt.cuh` (Apache-2.0, `sm_120`) provides an immediately auditable Blackwell register-only GEMV + single-launch last-arriver split-K reference (`1,845.9 GB/s` effective on `lm_head`).
   - Crucially, `Qwen4-35B-A3B` exposes **three distinct `DetReduce-Core` failure surfaces** runnable on a **single Brev `96 GB` `sm_120` card** (`65.3 GiB` BF16 or `19.7 GiB` NVFP4 w/ CPU-PLE):
     1. `bi_tbe2_opt.cuh`'s `M=1` vs `M>1` kernel switch + `S`-dependent split-K sequential sum (`max_abs_diff = 0.0625` vs cuBLAS);
     2. `Qwen4MoeTextExperts.forward` (`L702`): `final_hidden_states.index_add_(0, token_idx, ...)` across `top_k=8` of `256` experts — non-deterministic atomic accumulation in fused MoE kernels;
     3. `Dynamic NVFP4` block-16 `E4M3` amax scaling parity (IC #1 R1+R3 blind spot) + `GatedDeltaNet` chunked-vs-recurrent state boundary (`L563-615`, where prefill uses `torch_chunk_gated_delta_rule` and decode uses `torch_recurrent_gated_delta_rule`!).
3. **Flora `#6301` Mycorrhizal Dual-Currency MoE & `M6 Hodge-MoE`:**
   - `Qwen4-35B-A3B` has `40` layers × `256` experts (`top_k=8`, `router_aux_loss_coef=0.001`, `output_router_logits=True`) — an unprecedented live `35B` Zipf-tail router laboratory on 1× Brev `sm_120` (`65.3 GiB` BF16 / `19.7 GiB` NVFP4) to measure real expert utilization entropy $H_{\text{bal}}$, rare-token starvation, and test Law-2b Mycorrhizal dual-currency post-hoc router bias calibration against `Std` / `Aux` / `Sinkhorn`.
4. **HALO Dec-13 / Commitment Tuning (`arXiv:2604.25907`) / `Tinkling` (`ojus1/Tinkling`):**
   - **Verdict: STRONG YES as Frontier Model #2 alongside `Gemma-4-31B-it`!**
   - **Why:** `Qwen/Qwen4-35B-A3B` is `Apache-2.0`, fits in `19.7 GiB` NVFP4 (+ CPU-PLE) or `65.3 GiB` BF16 (+ CPU-PLE) on ONE Brev `96 GB` `sm_120`, has only `3.3B` active params/tok + built-in `MTP` speculative drafter + native `reasoning_effort ∈ {xhigh, high, low, off}` + `1M` native context. Combining frozen `Kempf–Ness`/`NVFP4` `Qwen4-35B-A3B` with `Tinkling`-style **composable token-space soft prompts** + `Commitment Tuning` $J_q$-GARL stabilized by `Plant 2-Count+Ca²⁺` (`#6301`) + `AdamW-JerkBrake` (`#6300`) directly cross-validates HALO Dec-13 across two totally distinct 2026 architectures (dense `Gemma-4-31B` vs ultra-sparse GDN+QSA+HC+PLE+MoE `Qwen4-35B-A3B`).
   - **Operational Constraint:** Use upstream **`Qwen/Qwen4-35B-A3B`** (via vLLM/SGLang or `transformers >= 5.26.0.dev0` with CPU-offloaded PLE), **NOT** `Selenite-Qwen4-35B-A3B-Clear`, for live Brev experiments until `GeoRefine` ships a `qwen4_moe` runtime!

---

## 5. Turn-0 Interposition Audit (`INTERPOSE_SELENITE_QWEN4.json`) & Law-5 Rejects

Running `portal_ingest_interpose.py` on domain-stripped primitives hit **`5/7` pillars** and **`8/8` RAG nodes**. Per Law 5 (`TURN0_CANDIDATES_ONLY_REQUIRE_EXACT_OPERATOR_OR_OBSTRUCTION`), every candidate is explicitly adjudicated below:

| Pillar / RAG Hit | Status | Exact-Operator Justification or Law-5 Rejection |
| :--- | :--- | :--- |
| **`optimization_quantization`** (`SiliQuant`/`Weft`, `Track S15c` `E_8_Had`, `Study S73`, `Study S79`, `Study S32`) | **EXACT TRANSFER** | Direct lattice/codebook/FWHT isomorphism: `BCTX` rANS + `TBE2` exponent planes vs `SiliQuant`; `GeoRefine` `BW16` = $\Lambda_A(\mathrm{RM}(1,4))$ vs `E_8+H64` (`#6295`) and `P387`; `5.52M` `G_diag` + `GL(128)^{16}` PLE offline preconditioning (`#6288`); `Study S32` exact pre-cast BF16 overflow/rounding bounds directly audit `bi_tbe2_opt.cuh`. |
| **`architecture_silicon`** (`HoloSphere`/`SiliKernels`/`HoloEmit`) | **EXACT TRANSFER** | `bi_tbe2_opt.cuh` `sm_120` register-only GEMV + single-launch split-K directly informs `DetReduce-Core` (`#6289`) & `HoloEmit` `sm_120` PTX emission; GDN recurrent-vs-chunked state transport + `GlcuKvPageDesc` RoPE/NoPE KV split map directly to `SiliKernels`. |
| **`verification_swarm`** (`Aletheia`, `Gate-28`) | **EXACT TRANSFER** | `georefine-verify` independent CPU verifier + pinned SHA-256 manifest receipts + `bonsai-fidelity-study` paired bootstrap + FP32 SAE survival gates align with `aletheia` audit-receipt hygiene (while our Law-4 audit catches `README`-vs-JSON discrepancies). |
| **`pure_math_formal`** *(missed by keyword scan -> manually audited)* | **EXACT TRANSFER** | Direct `P387` Lean 4 (`57` theorems) formal obstruction on `GeoRefine`'s `GLC_RM14_MASKS` ($\Lambda_A(\mathrm{RM}(1,4))$ vs index-2 $\mathrm{BW}_{16}$). |
| **`bio_connectome`** *(missed by keyword scan -> manually audited)* | **EXACT TRANSFER (via Flora `#6301`)** | `Qwen4`'s `256`-expert `top_k=8` MoE router directly instantiates `Flora #6301` Mycorrhizal dual-currency Zipf-tail routing (`H_bal` / rare-token rescue); NO biological/connectome claim beyond exact router-allocation math. |
| **`physical_engineering`** (`OptiFab`, matched `"degrees of freedom"`) | **LAW-5 REJECT** | Pure lexical collision on `"degrees of freedom"` (gauge DOFs vs kinematic linkage DOFs). Zero operator bridge. |
| **`historical_heritage`** (`Bayt al-Hikma`, `T3 South Asian`, `Foundation-0/ramanujan`) | **LAW-5 REJECT** | Lexical collision on `"fixed-radix"`; no non-trivial historical operator required for `BCTX`/`Qwen4` (`DetReduce-Core` fixed-radix Kulisch/superaccumulator lineage is standard IEEE-754/Kulisch arithmetic, not a heritage transfer). |
| **`Study S113`** (Multi-sensor silicon physics) & **`Foundation-0/cave-expedition`** | **LAW-5 REJECT** | Generic RAG proximity (`cave-expedition` is meta-repo; `S113` has zero shared operator with BF16 entropy coding or Qwen4 MoE). |
| **Tsotchke `Prism` / `qLLM` / `ULG` / `Quantum-RNG` / `QGTL` hype claims** | **LAW-5 REJECT** | Zero vocabulary smuggling: `Prism` has no published checkpoint; `ULG` ("40 orders of magnitude" browser physics) is unlicensed & unverified; `QGTL` quantum-manifold marketing is strictly separated from verified `BCTX`/`TBE2`/`GLC_RM14` C++/CUDA code. |
