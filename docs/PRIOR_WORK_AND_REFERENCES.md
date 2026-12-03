# Prior Work & Verified Public References

Every link below points to a **live public repository (`isPrivate == false`)** or **public Hugging Face artifact** directly relevant to HALO `opt-*` kernel engineering, tokenization/packing, numerical verification, and Pure-`Init` Lean 4 proof certificates.

---

## 1. Official White Circle HALO Anchors

| Resource | Verified URL | Relevance to `opt-*` |
|---|---|---|
| **HALO Repository (`competition` branch)** | https://github.com/whitecircle/halo/tree/competition | Competition harness, `halo/` source, `agent-docs/`, `competition/setup.sh`, `SUBMISSION.md`, `submission.yaml` |
| **HALO `v1.3.0` Release** | https://github.com/whitecircle/halo/releases/tag/v1.3.0 | Baseline (`whitehalo==1.3.0`), PyTorch `2.11.0+cu130`, `Inkling 2`, `DeepGEMM`, `FrozenExpertBank`, `GluCombine` |
| **HALO Issue `#267` (`gpt-oss` 1-GEMM)** | https://github.com/whitecircle/halo/issues/267 | Open feature request to fuse `gate` and `up` into one grouped GEMM (`EPGptOssMoELayer`) |
| **HALO Competition Portal** | https://whitecircle.com/halo/competition | Official rules, 22 tracks, prize tiers, GPU requirements, Dec 10 22:59 UTC cutoff |
| **HALO Research Overview** | https://whitecircle.com/research/halo | Training throughput, memory-bounded optimizer (`AdamWBF16`), and MoE architecture notes |

*(Additional reference issues in `whitecircle/halo`: [`#340`](https://github.com/whitecircle/halo/issues/340) loop-depth sampling, [`#332`](https://github.com/whitecircle/halo/issues/332) Inkling-2-Mini vLLM adapter sync.)*

---

## 2. Moissanite Labs SiliStack (`Moissanite-Labs/*`)

All repositories below are open-source (`isPrivate == false`) components of the Moissanite Labs stack ([`Moissanite-Labs/silistack`](https://github.com/Moissanite-Labs/silistack)):

| Repository | Verified URL | Concrete Transfer to HALO Play A (`opt-*`) |
|---|---|---|
| **`silistack`** | https://github.com/Moissanite-Labs/silistack | Top-level dependency DAG, reproducibility manifests, and cross-layer architecture map |
| **`silitok`** | https://github.com/Moissanite-Labs/silitok | Fail-closed tokenizer contract verifier, `Gemma4Tokenizer` `BOS=2` prefix guard (preventing silent NLL collapse), token-weighted NLL accumulator, and `262K` CPU-PLE async double-buffered DMA layout — direct design blueprint for unblocking `*-cpu16` tokenization/packing cleanly |
| **`silikernels`** | https://github.com/Moissanite-Labs/silikernels | Zero-spill CUDA/PTX and Intel `AVX-512` kernel engineering, `dp4a`/`IMMA` epilogue fusion, `64 B` cacheline proximity fusion, and automated zero-spill receipt verification (`ptxas`/SASS checks) |
| **`holosphere`** | https://github.com/Moissanite-Labs/holosphere | Kernel-isomorphic transformer design + Pure-`Init` `Lean 4.36.0` invariants (`51` core + `38` `LoopCDStrang` + `18` `FourierMux` theorems) + `torch.compile(fullgraph=True)` parity harnesses |
| **`holoemit`** | https://github.com/Moissanite-Labs/holoemit | Pure-`Init` `Lean 4.36.0` verified zero-spill micro-compiler (reference architecture for constructive register/codegen soundness proofs; targets `sm_86` PTX & `AVX-512`, so we reuse the proof pattern rather than `sm_86` PTX binaries) |
| **`silisense`** | https://github.com/Moissanite-Labs/silisense | Fail-closed `100 Hz` NVML power/energy/clock-regime profiler (`silisense/nvml_profiler.py`, `clock_regime_telemetry.py`) and anti-Goodhart EDP composite autotuner (`silisense/autotuner.py`) |
| **`siliquant`** | https://github.com/Moissanite-Labs/siliquant | Low-bit block quantization bounds, exact integer packing (`hampack`), and memory-bandwidth roofline tools (note: HALO `opt-*` must preserve reference loss bands, so we use roofline/cache insights rather than changing reference checkpoint quantization) |
| **`weft`** | https://github.com/Moissanite-Labs/weft | Checked weight-space adaptation bounds and `CI`-enforced drift contracts |
| **`sililoop`** | https://github.com/Moissanite-Labs/sililoop | Reusable transformer loop-dynamics and ultrametric MoE-cache analysis relevant to `Inkling-2-Mini` and expert bank reuse |
| **`silitrain`** | https://github.com/Moissanite-Labs/silitrain | Prefix hoisting, deterministic eval contracts, and LoopCD/Riccati calibration |
| **`silqing`** | https://github.com/Moissanite-Labs/silqing | Bare-metal `Inkling-2-Mini` inference engine insights (`inkling2_loop` structure) |
| **`siligemma`** | https://github.com/Moissanite-Labs/siligemma | `Gemma 4` Form B inference engine and `L15` KV-sharing/PLE architecture insights |
| **`siliqwen`** | https://github.com/Moissanite-Labs/siliqwen | `MXFP8` cliff protection & prefix-hoisting gauges |
| **`transverse-interp`** | https://github.com/Moissanite-Labs/transverse-interp | **8/8 core interpretability & geometric tomography arms** (`906` Pure-`Init` Lean 4.36.0 declarations + `5` empirical arms), including `Gemma-4-E2B` `20.4x` Henrici non-normality drop at the `L0..14 -> L15..34` KV-sharing boundary and `Inkling-2-Mini` loop-pass dynamics |

---

## 3. Formal Proofs & Verification Infrastructure (`Foundation-0/*`)

| Repository | Verified URL | Relevance to Cross-Harness Lean & Verification |
|---|---|---|
| **`Foundation-0/ground0`** | https://github.com/Foundation-0/ground0 | Cryptographically anchored ledger indexing **`92` entries and `6,043` Pure-`Init` Lean `4.36.0` declarations** (`packages = []`, `<=[propext, Quot.sound]`, zero `Classical.choice`, zero `sorryAx`) across [`PR #4`](https://github.com/Foundation-0/ground0/pull/4)..[`PR #11`](https://github.com/Foundation-0/ground0/pull/11) |
| **`Foundation-0/continuum`** | https://github.com/Foundation-0/continuum | Hosts verified Pure-`Init` theorem packages including [`sm86-workqueue-verifier`](https://github.com/Foundation-0/ground0/blob/main/08-inference-kernels-and-silicon-architectures/README.md) (`152` Lean 4.36.0 decls in [`PR #36`](https://github.com/Foundation-0/continuum/pull/36)) for persistent GPU work-queue safety & static SASS/PTX auditing |
| **`Foundation-0/math0`** | https://github.com/Foundation-0/math0 | Machine-checkable mathematics hub (`StrassenSpectrumDSI` `292` Pure-`Init` decls, exact-rational RL/optimization invariants) |
| **`Foundation-0/aletheia`** | https://github.com/Foundation-0/aletheia | Open-source anti-Goodhart discovery & verification CLI (`audit-check`, `mutate`, safety/hygiene scans, [Laws and Gates](https://github.com/Foundation-0/aletheia/blob/main/spec/LAWS_AND_GATES.md)) |
| **`Foundation-0/proven-commons`** | https://github.com/Foundation-0/proven-commons | Anthology of machine-checked Lean builds |
| **`Foundation-0/formal-claims-audit`** | https://github.com/Foundation-0/formal-claims-audit | Audits whether formal Lean statements actually formalize what prose claims assert (anti-vacuity bar) |

---

## 4. Public Hugging Face Reference Models (`ahrazzle/*`)

All models below are **public (`private == false`)** prior releases demonstrating `Inkling-2-Mini`, `Gemma 4`, `Qwen2.5`, `HoloSphere`, and `Aletheia` micro-model tooling:

| Artifact | Verified Hugging Face URL | Family / Focus |
|---|---|---|
| **`SiliInkling-2-Mini-FormA`** | https://huggingface.co/ahrazzle/SiliInkling-2-Mini-FormA | `thinkingmachines/Inkling-2-Mini` (`inkling2_loop`, MoE) |
| **`Silqing`** / **`Silqing-2.0`** | https://huggingface.co/ahrazzle/Silqing · https://huggingface.co/ahrazzle/Silqing-2.0 | `Inkling-2-Mini` engine & Hadamard KV compression |
| **`SiliGemma-4-E2B-FormA`** | https://huggingface.co/ahrazzle/SiliGemma-4-E2B-FormA | `google/gemma-4-E2B-it` |
| **`SiliGemma-1.0` / `2.0` / `3.0`** | https://huggingface.co/ahrazzle/SiliGemma-1.0 · https://huggingface.co/ahrazzle/SiliGemma-2.0 · https://huggingface.co/ahrazzle/SiliGemma-3.0 | `Gemma 4` (`E2B` / `E4B`) engine progression |
| **`SiliQwen-1.0` / `2.0`** | https://huggingface.co/ahrazzle/SiliQwen-1.0 · https://huggingface.co/ahrazzle/SiliQwen-2.0 | `Qwen2.5` + `MXFP8` cliff protection |
| **`SiliSphere` / `SiliSphere-2.0`** | https://huggingface.co/ahrazzle/SiliSphere · https://huggingface.co/ahrazzle/SiliSphere-2.0 | `HoloSphere-V5` / `V6` (`15M` kernel-isomorphic transformer) |
| **`aletheia-prover-0.5b` / `vacuity-radar`** | https://huggingface.co/ahrazzle/aletheia-prover-0.5b · https://huggingface.co/ahrazzle/aletheia-vacuity-radar | Lean 4 proving & static code/Lean vacuity triage |
