# Day 1–8 Optimization Sprint Roadmap (`Dec 2 -> Dec 10, 22:59 UTC`)

**Hard Competition Cutoff:** **December 10, 2026 at 22:59 UTC** (`11:59 PM CET` / `5:59 PM EST` / `2:59 PM PST`)  
**Judging Window:** December 11–17, 2026 · **Winners Announced:** December 18, 2026

> [!NOTE]
> This roadmap tracks Play A (`opt-*`) engineering milestones and high-level provider GPU/tier budgets. **Credit redemption codes, promo codes, and claim links are intentionally excluded** — manage account claims directly via official partner onboarding channels.

---

## 1. High-Level Compute & Credit Allocation Plan (Play A Focus)

| Provider | Available Tier / Scope | Best Role in `opt-*` Sprint | Operational Notes |
|---|---|---|---|
| **Modal** | `$200` / member (**team-poolable** up to 4 members into 1 Workspace -> `$400–$800` pool) | Primary `H100` / `B200` / `H200` / `B300` shape sweeps, `torch.compile` profiling, & `<30 min` interleaved `compare.py` runs | Persist HF & `TRITON_CACHE_DIR` on Modal Volumes; use `modal run --detach` for long sweeps; shut down idle containers immediately |
| **HuggingFace Jobs** | `150` credits (`RTX 6000 PRO` `~$2.75/hr`, `H200` `~$5.00/hr`) + Spaces | CPU16 preprocessing checks, single-GPU unit parity (`RTX 6000 PRO` w/ `--attn_implementation=sdpa`, no DeepEP), and final public writeup Space | Ideal low-cost sandbox before burning multi-GPU Blackwell hours |
| **NVIDIA Brev** | `$100` cloud GPU tier (Hopper/Blackwell) | Overflow `H100`/`H200`/`B200` verification & baseline timing cross-checks | Confirm activation window early in the week |
| **Lovable** | `100` credits | Optional interactive waterfall/roofline showcase linked alongside HF Space writeup (`Platforms used`) | Low priority until Day 6–7 once numbers are locked |
| **AWS** | Judge evaluation cluster (`$0` participant access) | Final judge `<30m` rerun compliance & `AWS Best Overall` eligibility | Enforce strict `<30m` clean-container replay |

*(Note: Any companion post-training / evaluation credits from `White Circle`, `Nebius`, `Baseten`, `Firecrawl`, `OpenRouter`, `Meta` [deadline Dec 9 3:00 PM PST], `OpenAI`, and `Mistral` sit outside the pure `opt-*` kernel track unless the team opts into a dual-track sprint.)*

---

## 2. Day-by-Day Sprint Plan

### Day 1 (`Dec 2–3`): Baseline Lock, App Timestamp & CPU16 Quick Win
- Verify Luma-registered team GitHub handle(s) & email; run `whitecircle/halo` `competition/setup.sh` to create `<user>/halo-private` with `halo-competition` App active.
- Pool Modal Workspace credits among team members (`<=4`) and configure persistent HF + Triton cache Volumes.
- **Ship First Timestamped Win:** Prototype vectorized PyArrow/NumPy tokenization + `O(N log N)` deterministic LPT packing (`*-tokenization-cpu16` / `*-data-processing-cpu16`) with `silitok` `BOS=2` boundary parity. Verify bit-identical IDs on CPU locally and push branch `opt/arrow-tok-cpu16` to lock Day-1 **Uniqueness (`20%`)** priority.
- **Team Alignment:** Close votes on primary tracks (`opt-inkling`, `opt-gemma`, secondary `opt-gpt-oss` / `opt-meta`) in [Issue #1](https://github.com/Foundation-0/wc-opti/issues/1).

### Day 2 (`Dec 4`): Core Kernels & Numerical Parity
- Implement and unit-test three `<150 LoC` toggleable modules:
  1. `opt/glu-softcap`: `GluCombine.softcapped_silu(gate_cap, up_cap)` Triton fwd/bwd (`Inkling-2`) + head softcap prototype.
  2. `opt/gptoss-1gemm`: `EPGptOssMoELayer` de-interleaved `[gate | up]` single `F.grouped_mm` (`halo#267`).
  3. `opt/frozen-bank-cache`: `dequantize_bank_triton(..., out_dtype=...)` fused cast + VRAM-guarded microbatch/layer reuse (`Muse Spark` `9s/19s` + `Inkling-2`).
- Pass Gate 1 (CPU/Triton finite-difference parity) before launching Modal `H100`/`B200` runs; push passing modular branches so the GitHub App logs priority.

### Day 3 (`Dec 5`): Full Shape Grid Sweep & Regression Pruning
- Run `scripts/benchmarks/reference/compare.py report` across all target grid points (`1k..32k` at `b=1` & `b=max`, plus `64k/128k` where required) and `*-cpu16` on target GPUs (`H100`/`H200`/`B200`).
- **Ruthless Pruning:** Any shape-cell showing noise-floor delta or slowdown gets scoped out by `(seqlen, batch)` guard or dropped.
- Begin `opt-gemma` global attention (`head_dim=512`, `2 GiB` workspace SDPA fallback) & `torch.compile(fullgraph=True)` graph-break elimination.

### Day 4 (`Dec 6`): Attention Residuals, `torch.compile`, & Lean Certificates
- Benchmark `Inkling-2-Mini` `BlockAttentionResidual` / `MessageAttentionResidual` fusion (`~14.6 ms` target at 8k).
- Lock `core-pure-init/` Lean `4.36.0` proofs for core algebraic rewrites (`[gate | up]` equivalence, softcap derivative, LPT packing conservation, `BOS` prefix invariant, cache key soundness) and invite collaborator cross-harness verification in [Issue #3](https://github.com/Foundation-0/wc-opti/issues/3).
- Prune stale branches in `<user>/halo-private` (`keep << 50`).

### Day 5 (`Dec 7`): Waterfall Lock & `20 Hz` NVML Energy Telemetry
- Freeze feature set on `<user>/halo-private` `work` branch; delete merged/killed experiment branches.
- Run clean interleaved baseline vs. waterfall ablations (`baseline -> +cpu16 -> +glu -> +1gemm -> +cache -> +compile`) with `20 Hz` NVML `J/step` telemetry and `ptxas`/Triton register-spill checks.
- Verify total `<30 min` judge rerun time from a clean container with zero `pyproject.toml` installs.

### Day 6 (`Dec 8`): Clean-Room Replay & Writeup Drafting
- Execute full clean-container replay of `run.command` across `>=2` baseline + `>=2` modified runs (`<30 min`) on chosen target GPU SKU(s).
- Draft final technical writeup (roofline, waterfall table, NVML energy + disclaimer, Lean proof certificate summary, honest negative findings) on HF Space / Lovable.

### Day 7 (`Dec 9`): `submission.yaml` Validation & Hygiene Audit
- Populate `competition/submission.yaml` (`schema: 1`, `optimization.*`, `partner_tracks`, `run.command`, `Platforms used`, `Team lead: @handle`).
- Run `aletheia audit-check --safety-scan --include-host-hygiene` and secret scan (`0` secrets, `0` files `>10 MB`, `<100 MB` git diff, zero reference benchmark edits).

### Day 8 (`Dec 10`, Hard Cutoff `22:59 UTC`): Final Freeze & Verification
- Set `final_review: true` in `competition/submission.yaml`, push final commit cleanly well ahead of `22:59 UTC`, and confirm the `halo-competition` GitHub App has synced the final commit SHA and all Space/repo URLs return HTTP `200`.
