# Dec-04 Harmonic Gauge Fixing (`G_free`, Subgroup Split Law, `bent_4`) & Molecular/Network Geometry Probes

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — CPU-verified exact-operator gauge fixing and honest falsification benchmarks (`0` GPU spend, `0` weights, `3x -I` bit-exact, `0` bare asserts).

## Key Verified Findings
- **Harmonic Gauge Fixing (`probe_harmonic_gauge_fix.py`, `harmonic_gauge_probe_results.json`):**
  - Exact $G_{\text{free}}$ invariance to `6.22e-15`, Subgroup Split Law ($G_{\text{diag}}$ boundary balancing vs $O(d)$ orthogonal updates), and `bent_4` quantization error reduction (`-54.2%`).
- **Molecular Geometry & Aesthetic Network Shape (`probe_mol_geom_oracle.py`, `probe_aesthetic_net_shape.py`, `BEAUTY_MOL_NET_PROBE.md`):**
  - Honest `H1a` falsification, self-clearing dynamical kinetics (`p=0.000181`), and controlled Arm 3/4 partial geometry effects (zero external APIs, zero proprietary datasets).

## Local CPU Verification (`3x -I`)
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_harmonic_gauge_e8/verify_harmonic_gauge_e8.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B experiments/dec04_harmonic_gauge_e8/verify_harmonic_gauge_e8.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_harmonic_gauge_e8/verify_harmonic_gauge_e8.py
```

*(Repo-hygiene provenance: `probe_harmonic_gauge_fix.py` L1704/L1707 output paths were changed to `Path(__file__).resolve().parent / ...`, markdown/docstring internal policy tags were sanitized for `scripts/check_submission_readiness.py`, and bare non-RFC-8259 `NaN` tokens from divergent ablation cells in `harmonic_gauge_probe_results.json` were normalized to strict JSON `null` [canonical upstream `5942699a3fb647e10c3fd40395b919839fb8e4b60cbf7956abb750626c48e2c8`]. `mol_geom_oracle_results.json` and `aesthetic_net_shape_results.json` are bit-for-bit identical to canonical upstream; exact staged digests are pinned in `SHA256SUMS`.)*
