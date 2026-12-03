# Contributing to `Foundation-0/wc-opti`

Welcome! This workspace coordinates our **White Circle HALO Optimization (`opt-*`)** research across systems/CUDA/Triton engineers, ML performance hackers, and Lean formal-verification collaborators.

---

## 1. Collaboration Workflow

1. **Start in the 3 Starter Issues:**
   - Vote on track/GPU priorities and branch ownership in [Issue #1](https://github.com/Foundation-0/wc-opti/issues/1).
   - Propose kernel, CPU, or `torch.compile` ideas in [Issue #2](https://github.com/Foundation-0/wc-opti/issues/2) (or open a new issue via `.github/ISSUE_TEMPLATE/opt_proposal.md`).
   - Coordinate Pure-`Init` Lean `4.36.0` specs and collaborator harness cross-checks in [Issue #3](https://github.com/Foundation-0/wc-opti/issues/3).
2. **Keep Implementations Modular (`<150 LoC` Rule):**
   - Every optimization must live behind an explicit toggle flag so we can ablate it independently in our waterfall table and disable it cleanly for any `(batch, seqlen)` shape that does not benefit.
3. **Log Every Benchmark Run Honestly:**
   - Submit both wins and regressions using `.github/ISSUE_TEMPLATE/ablation_report.md`. Never cherry-pick cold runs or mix unsupported GPU timings (e.g., local Ampere/Ada) with Hopper/Blackwell (`H100`/`H200`/`B200`/`B300`/`RTX 6000 PRO`) numbers.

---

## 2. Branch & Commit Hygiene

- **In `Foundation-0/wc-opti`:** Use short descriptive branches (`docs/...`, `proto/...`, `lean/...`, `bench/...`) and open small, focused PRs or commits with reproducible verification commands.
- **In `<user>/halo-private` (Submission Repo):**
  - Keep total active branches strictly **`<= 50`** (target **`<= 12`**) so the `halo-competition` GitHub App logs every active experiment cleanly every ~30 minutes.
  - Land tested incremental commits early for Uniqueness priority; merge validated modules into `work` and delete retired branches.
  - **Never** rewrite history on App-timestamped branches, **never** modify `scripts/benchmarks/reference/`, and **never** add `pyproject.toml` installs inside `run.command`.

---

## 3. Lean Verification Collaboration (`Aletheia × Team Harnesses`)

- Core specifications live in pure Lean `4.36.0` (`packages = []`, axioms `<= [propext, Quot.sound]`, zero `sorryAx`, zero `Classical.choice`) so anyone can replay them cleanly with `lake build`.
- Collaborators using Mathlib or custom Lean harnesses are encouraged to import the core specs in a separate `bridge-*` package, independently cross-check theorems, or strengthen floating-point / rounding error bounds!

---

## 4. Strict Security & Zero-Leak Checklist

Before any commit or PR:
- [ ] **Zero** API keys, credit redemption codes, promo codes, claim URLs, or private invite links.
- [ ] **Zero** absolute local workstation or user home directory paths.
- [ ] **Zero** Python bytecode caches (`__pycache__/`, `*.pyc`), `.lake/` build trees, or binary blobs `> 10 MB`.
- [ ] **LF line endings** only (`0` CRLF).
- [ ] If touching GPU code or benchmark claims: exact GPU SKU, driver/PyTorch versions, `compare.py report` status, and NVML telemetry disclaimer included.
