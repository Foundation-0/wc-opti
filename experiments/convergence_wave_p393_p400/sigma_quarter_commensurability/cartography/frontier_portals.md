# Study-Local Portal & Plan Anchor (`EXP-SIGMA-QUARTER-OPTIMALITY`)

- **Date (UTC):** `2026-12-03`
- **Preregistration Document:** `PREREGISTRATION.md` (committed strictly prior to all Lean proofs, Python scripts, and verification outputs).
- **Empirical Discovery Anchor:**
  - `Foundation-0/wc-opti` Round 04 (`@f2e79f536443`, `1x H200`): Arm C `Sigma^{1/4} ⊗ U_64` (`-36.2% / -35.6%` on `Gemma-4-31B-it`, `-9.8% / -9.3%` on `Qwen3-14B`, `Sigma^{1/2}` strictly degrading) and Arm A `U_64` block-commensurability (`3/3` wins on `INT4_g64` / `NVFP4_g64`, dilution on `NVFP4_g16`).
- **Classical & Prior-Art Foundations (`N1`):**
  - Cauchy-Schwarz / Lagrange sum-of-squares and Chebyshev sum inequality.
  - Sloane Class-III Hadamard matrix `Had.16.3` and Kronecker lift `U_64 = (1/2) H_4 ⊗ ((1/4) Had.16.3)` (`studies/p387_h4_had16_lift`).
  - SmoothQuant / AWQ activation-weight diagonal balancing (`D^* ∝ Sigma^{1/4} |W|^{-1/2}`).
- **Target Bridge:** Falsifiable Round 05 design rule for `Foundation-0/wc-opti` separating uniform `INT4_g16`/`INT4_g64` block-commensurability from logarithmic `NVFP4_g16`/`NVFP4_g64` inter-block precision reallocation vs intra-block max-pinning.
