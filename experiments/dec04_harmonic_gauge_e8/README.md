# Dec-04 Harmonic Gauge Fixing (`G_free`, Subgroup Split Law, `bent_4`) & Molecular/Network Geometry Probes

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — CPU-verified exact-operator gauge fixing and honest falsification benchmarks (`0` GPU spend, `0` weights, `3x -I` bit-exact, `0` bare asserts).

## Key Verified Findings
- **Harmonic Gauge Fixing (`probe_harmonic_gauge_fix.py`, `harmonic_gauge_probe_results.json`):**
  - Exact $G_{\text{free}}$ invariance to `6.22e-15`, Subgroup Split Law ($G_{\text{diag}}$ boundary balancing vs $O(d)$ orthogonal updates), and `bent_4` quantization error reduction (`-54.2%`).
- **Molecular Geometry & Aesthetic Network Shape (`probe_mol_geom_oracle.py`, `probe_aesthetic_net_shape.py`, `BEAUTY_MOL_NET_PROBE.md`):**
  - Honest `H1a` falsification, self-clearing dynamical kinetics (`p=0.000181`), and controlled Arm 3/4 partial geometry effects (zero external APIs, zero proprietary datasets).

## Local CPU Verification (`3x -I` + `--self-test` R5 Negative Controls)
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_harmonic_gauge_e8/verify_harmonic_gauge_e8.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B experiments/dec04_harmonic_gauge_e8/verify_harmonic_gauge_e8.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_harmonic_gauge_e8/verify_harmonic_gauge_e8.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_harmonic_gauge_e8/verify_harmonic_gauge_e8.py --self-test
```

*(Repo-hygiene provenance: `probe_harmonic_gauge_fix.py`, `probe_mol_geom_oracle.py`, and `probe_aesthetic_net_shape.py` enforce `allow_nan=False` and `-0.0 -> 0.0` normalization; `mol_geom_oracle_results.json` had its 4 signed `-0.0` entropy literals cleaned via deterministic replay of `probe_mol_geom_oracle.py`; `BENT4_32` was renamed/clarified as `FLAT_WHT_32` (lifted orthogonal flat Walsh-Hadamard matrix); `verify_harmonic_gauge_e8.py` performs deep quantitative invariant + `SHA256SUMS` + hygiene + `--self-test` R5 negative-control checks across all 3 JSON receipts. Exact file digests are pinned in `SHA256SUMS`.)*
