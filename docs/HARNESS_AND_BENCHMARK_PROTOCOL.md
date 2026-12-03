# Harness, Benchmark & Cross-Verification Protocol

This protocol keeps every team experiment **submission-eligible** under `whitecircle/halo@competition` (`v1.3.0`), protects our **`20%` Uniqueness** score under the `50`-branch GitHub App monitor, and defines a clean interface between Aletheia's Pure-`Init` Lean `4.36.0` proofs and collaborators' external Lean harnesses.

---

## 1. Official HALO `opt-*` Execution & Compliance Rules

### 1.1 Supported Hardware & Environment
- **Permitted GPUs ONLY:** `H100`, `H200`, `B200`, `B300`, `RTX 6000 PRO` on `x86_64` Linux, driver `R580+`, `PyTorch 2.11.0+cu130`, `whitehalo==1.3.0`.
- **Unsupported Hardware:** `A100`, `RTX 3080/3090`, `RTX 4090`, Macs, laptops. Never report unsupported GPU measurements as HALO benchmark numbers.
- **`RTX 6000 PRO` Note:** Because it is a PCIe card without NVLink, HALO runs on `RTX 6000 PRO` require `--attn_implementation=sdpa` and cannot use DeepEP multi-GPU dispatch. Keep single-GPU kernels and CPU preprocessing paths compatible with this SKU.

### 1.2 Immutable Rules (`Auto-DQ` Prevention)
1. **Zero edits to `scripts/benchmarks/reference/`:** `compare.py report` rejects modifications to reference configs or verification checks.
2. **Zero dependency installs at eval time:** `--run.command` must execute inside the pinned HALO environment without modifying `pyproject.toml` or `pip install`ing external packages.
3. **`<30 Minute` Rerun Cap:** A judge rerun executes **at least 2 baseline runs and 2 modified runs** end-to-end inside `30 minutes`. Keep benchmark runs lean and warm-up overhead minimal.
4. **Repository Size & History Discipline:** No single file `> 10 MB`, total repo git-history growth `< 100 MB`, zero symlinks, zero git submodules, zero API keys or secrets.
5. **License Respect (`IP Split`):** Core edits inside `whitecircle/halo` files follow the **Halo License** (`Apache-2.0` + Supplemental Terms); standalone scripts, auxiliary modules, benchmarks, and Lean proofs authored by our team stay **Apache-2.0**.

---

## 2. GitHub App `50`-Branch Budget & Uniqueness (`20%`) Strategy

The **`halo-competition` GitHub App** scans up to **`50` branches** in `<user>/halo-private` roughly every **30 minutes**, recording commit timestamps and code hashes to break priority ties.

### Branch Hygiene Rules
- **Naming Convention in `<user>/halo-private`:**
  - `work` — main integrated candidate branch (always green on `compare.py report`).
  - `opt/<area>-<short-slug>` — focused single-optimization branches (e.g., `opt/glu-softcap`, `opt/gptoss-1gemm`, `opt/frozen-bank-cache`, `opt/arrow-tok-cpu16`).
- **Commit Early, Prune Often:**
  1. As soon as an optimization passes local parity + small-scale GPU smoke check, commit and push its modular branch so the App logs the 30-min priority timestamp.
  2. Never accumulate speculative dead-end branches! Once a branch is either **merged into `work`** or **killed by a parity/speedup gate**, tag or record its commit SHA in this repo's ablation log and **delete the stale branch** from `<user>/halo-private` so active branches stay **`<= 12` (well under the `50`-branch cap)**.
  3. Avoid force-pushing or rewriting history on branches already timestamped by the App.

---

## 3. Parity, Performance & Energy Kill Gates

Every optimization branch MUST clear three sequential gates before merging into `work`:

### Gate 1 — CPU & Mathematical Parity (Zero GPU Burn)
- All CPU tokenization/packing/shape changes pass deterministic parity against upstream `halo`:
  - Identical token IDs, `BOS`/`EOS`/`PAD` positions (`silitok` boundary contract), and packing length conservation (`sum(packed_tokens) == sum(raw_tokens)`).
  - Run Python scripts with `PYTHONDONTWRITEBYTECODE=1 python3 -I -B` so zero `__pycache__` pollutes the tree.
- Custom kernel math passes FP64/FP32 finite-difference & analytical reference checks (`max|Δfwd|`, `max|Δbwd|`, `cosine >= 0.9999`, `0` `NaN`/`Inf`).

### Gate 2 — Official Reference Parity (`scripts/benchmarks/reference/compare.py`)
- Must pass **100%** of official `compare.py report` invariants:
  - `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`, `signals`, `cold_launches`, `whole_launch`, and **CPU time guard**.
- Interleaved execution (`>= 2` baseline + `>= 2` optimized runs) completes inside `< 30 min`.
- **Anti-Regression Rule:** Any change that improves one `(batch, seqlen)` cell while regressing another (pulling down geomean) or failing to clear measurement noise is **split, scoped by shape guard, or killed**.

### Gate 3 — Energy & Static Kernel Hygiene ("Whoa Factor" Telemetry)
- Record **`20 Hz` NVML power/energy telemetry** (`W`, `J/step`, `tok/J`) during steady-state interleaved runs, alongside the explicit disclaimer:
  > *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*
- Capture Triton/PTX/CUDA register & spill metrics on target GPU architecture (`sm_90` / `sm_100` / `sm_103`), verifying `0` unexpected local-memory spills on fused hot loops.

---

## 4. Cross-Harness Lean `4.36.0` Equivalence Interface

Team members bring **their own Lean harnesses** (including Mathlib-backed pipelines) alongside **Aletheia's Pure-`Init` Lean `4.36.0` standard** (`packages = []`, axioms `<= [propext, Quot.sound]`, zero `Classical.choice`, zero `sorryAx`). To let both approaches compose without dependency conflicts:

```text
proofs/
├── core-pure-init/          # leanprover/lean4:v4.36.0, packages = [] (Core Spec & Proofs)
│   ├── lakefile.toml        # Zero external dependencies; axioms <= [propext, Quot.sound]
│   ├── VerifyAxioms.lean    # Automated axiom & Lean.collectAxioms checker
│   └── OptSpec/*.lean       # Exact rational / BitVec / list-packing / algebraic specs
└── bridge-mathlib/          # Collaborator harness adapters (optional Mathlib / external tactics)
    └── CrossCheck.lean      # Imports core-pure-init specs, checks FP/real bridges or tactics
```

### Interface Rules
1. **Shared Mathematical Definitions in `core-pure-init/`:** Express kernel rewrites (`[gate | up]` block-GEMM equivalence, softcap derivative identity, packing multiset conservation, `BOS` prefix invariant, cache-reuse algebraic equivalence) over exact types (`Nat`, `Int`, `BitVec`, constructive rational `Q`, `List`/`Array`) with zero external packages.
2. **One-Way Dependency (`bridge-mathlib -> core-pure-init`):** External Lean harnesses can import `core-pure-init` to cross-check theorems, add real-analysis/floating-point error bounds using Mathlib, or supply independent proof witnesses — while `core-pure-init` always stays standalone, fast to replay (`lake env leanchecker --fresh`), and free of `sorryAx` or `Classical.choice`.
3. **Anti-Vacuity Check:** Every formal theorem must reject intentionally broken mutations (e.g., swapped `[up | gate]`, dropped `BOS`, truncated packing length, or missing chain-rule factor).

---

## 5. Pre-Push Safety & Hygiene Checklist

Run on every commit before pushing to `Foundation-0/wc-opti` or `<user>/halo-private`:
- Zero API keys, credit redemption codes, promo codes, claim URLs, or private invite links.
- Zero absolute local workstation or user home directory paths.
- Zero `__pycache__`, `.pyc`, `.lake` build directories, symlinks, CRLF files, or binaries `> 10 MB`.
- Run `aletheia audit-check <repo_path> --safety-scan --include-host-hygiene` (must report `0` findings).
