---
name: Optimization Proposal
about: Propose a modular (<150 LoC) kernel, CPU pipeline, or torch.compile optimization for HALO opt-*
title: "[Opt Proposal] <short title>"
labels: enhancement
---

## Target Track(s) & Upstream File(s)
- **Track(s):** (`opt-inkling` / `opt-gemma` / `opt-gpt-oss` / `opt-meta` / `opt-hf` / `all-cpu16`)
- **Upstream `whitecircle/halo` files:**

## Bottleneck & Hypothesis
<!-- What measured bottleneck does this attack (kernel launches, HBM round-trips, repeated dequant, Python loop, graph break)? -->

## Proposed Modular Change (`<150 LoC`, Toggleable)
- **Flag / Toggle name:**
- **Shape / Dtype / GPU guard:** (e.g., `H100/B200`, `RTX 6000 PRO sdpa`, `cpu16`)

## Parity & Verification Plan
- [ ] Numerical equivalence check (`max|Δloss|`, `max|Δgrad|`, cosine `>= 0.9999`)
- [ ] `scripts/benchmarks/reference/compare.py report` compatibility
- [ ] `<30 min` rerun budget impact checked
- [ ] Candidate Lean 4 invariant / algebraic equivalence spec (if applicable)
