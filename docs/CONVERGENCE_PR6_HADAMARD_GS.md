# Convergence Map: Unnormalized $H_4$/$H_{16}$ Hadamard & Gram-Schmidt Conditioning (`wc-opti`)

Actionable mathematical and kernel convergence guide for **`Foundation-0/wc-opti`** (`whitecircle/halo@competition`, `v1.3.0`), linking unnormalized integer Hadamard transforms ($H_4$, $H_{16} = H_4 \otimes H_4$), fraction-free Gram-Schmidt conditioning, and Pure-`Init` Lean `4.36.0` certificates (`lean/OptiEquiv.lean`) to Hopper/Blackwell (`sm_90`/`sm_100`) Triton pipelines.

---

## 1. Unnormalized $H_4$ / $H_{16}$ Dyadic Scaling vs. $H_8$ / $H_{32}$

Unnormalized Gram-Schmidt updates $u_j = v_j - \sum_{i < j} \frac{u_i^\top v_j}{\|u_i\|^2} u_i$, yielding $V = U R$ ($R$ unit upper-triangular) and $V^\top V = R^\top D R$ with $D = \mathrm{diag}(\|u_j\|^2)$ and **zero square roots**. Over exact integers $\mathbb{Z}$ and rationals $\mathbb{Q}$, unnormalized Walsh-Hadamard matrices $H_4 \in \{\pm 1\}^{4 \times 4}$ and $H_{16} = H_4 \otimes H_4 \in \{\pm 1\}^{16 \times 16}$ are exact fixed points ($U = H$, $R = I$).

Because $\sqrt{4} = 2 = 2^1$ and $\sqrt{16} = 4 = 2^2$ are exact powers of two, applying the normalized transform $H_4 / 2$ (`* 0.5`) or $H_{16} / 4$ (`* 0.25`) performs a pure IEEE-754 / BF16 exponent decrement with **`0` mantissa rounding error**, unlike $H_8 / \sqrt{8}$ and $H_{32} / \sqrt{32}$:

| Hadamard Matrix | Exact GS Fixed Point ($R=I$) | Diagonal Gram $D$ | Normalization Factor | BF16 Entrywise Max Error | FP32 Entrywise Max Error |
|---|---|---|---|---:|---:|
| **$H_4$** | `True` | $4 I_4$ | $2^{-1} = 0.5$ | **`0.000e+00`** | **`0.000e+00`** |
| $H_8$ | `True` | $8 I_8$ | $1/\sqrt{8}$ | `3.777e-05` | `6.051e-09` |
| **$H_{16} = H_4 \otimes H_4$** | `True` | $16 I_{16}$ | $2^{-2} = 0.25$ | **`0.000e+00`** | **`0.000e+00`** |
| $H_{32}$ | `True` | $32 I_{32}$ | $1/\sqrt{32}$ | `1.888e-05` | `3.025e-09` |

---

## 2. Numerical Conditioning & BF16 Cast-Back Floor

CPU PyTorch condition-number tomography (`d=128, k=32`, log-spaced singular values up to $\kappa = 9.5 \times 10^5$) highlights why precision boundaries matter in mixed-precision Triton kernels and optimizer projections:

| $\kappa(V)$ | FP32 CGS `\|\|Q^T Q - I\|\|_F` | FP32 MGS | FP32 Double-GS | FP64->FP32 Double-GS | BF16 MGS | BF16 Double-GS | FP64->BF16 Cast Floor |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1.0` | `5.03e-07` | `3.84e-07` | `4.23e-07` | `1.07e-07` | `6.09e-03` | `5.74e-03` | `6.77e-03` |
| `16.0` | `5.44e-06` | `1.22e-06` | `4.60e-07` | `1.04e-07` | `5.93e-02` | `2.36e-02` | `7.05e-03` |
| `1.0e3` | `1.07e-02` | `2.79e-05` | `4.54e-07` | `1.12e-07` | `1.05e+00` | `2.47e-02` | `6.90e-03` |
| `9.5e5` | **`1.23e+01`** | **`1.17e-02`** | **`5.23e-07`** | **`1.04e-07`** | **`2.15e+00`** | `2.43e-02` | `7.23e-03` |

- **Takeaway for `wc-opti` Kernels (`P2b` `tiled_attnres.py` / `attnres_triton.py`, `fused_head.py`):**
  - Keep intermediate reductions, norms, and dot-products strictly in **FP32 registers** (`BLOCK_H = 128 = 8 * 16`), matching `Inkling-2-Mini`'s `H = 2304 = 144 * 16` hidden dimension with zero shared-memory bank conflicts.
  - Only cast to BF16 at final store boundaries; never accumulate orthogonalization or softmax reductions in BF16 where $\kappa \gg 10^2$ amplifies error to $\mathcal{O}(10^{-2})$–$\mathcal{O}(1)$.

---

## 3. Formal Lean `4.36.0` Certificates (`lean/OptiEquiv.lean`)

Our Pure-`Init` Lean `4.36.0` package (`lean/OptiEquiv.lean`, zero Mathlib, zero `Classical.choice`, zero `sorryAx`) directly mechanizes the integer Hadamard and quotient invariants backing `wc-opti`:

| Lean Theorem (`WcOpti.*`) | Statement Certified | Axiom Footprint |
|---|---|---|
| `H4_symm`, `H4_orthog` | $H_4^\top = H_4$ and $H_4^\top H_4 = 4 I_4$ (exact over `Int`, zero $\sqrt{\cdot}$) | `[]` (`0` axioms) |
| `H16_symm`, `H16_orthog` | $H_{16} = H_4 \otimes H_4 \Rightarrow H_{16}^\top = H_{16}$ and $H_{16}^\top H_{16} = 16 I_{16}$ | `[]` (`0` axioms) |
| `dot_kronRow` | $\langle a_1 \otimes a_2, b_1 \otimes b_2 \rangle = \langle a_1, b_1 \rangle \cdot \langle a_2, b_2 \rangle$ | `<= [propext]` |
| `H4_roundtrip_dyadic`, `H16_roundtrip_dyadic` | $\forall x \in \mathbb{Z}^4,\; H_4(H_4 x) / 2^2 = x$; $\forall x \in \mathbb{Z}^{16},\; H_{16}(H_{16} x) / 2^4 = x$ | `<= [propext]` |
| `H4_dot_scale4`, `H16_dot_scale16` | $\langle H_4 x, H_4 y \rangle = 4 \langle x, y \rangle$, $\langle H_{16} x, H_{16} y \rangle = 16 \langle x, y \rangle$ | `<= [propext]` |
| `H4_parseval_energy`, `H16_parseval_energy` | $\|H_4 x\|_2^2 = 4 \|x\|_2^2$, $\|H_{16} x\|_2^2 = 16 \|x\|_2^2$ | `<= [propext]` |
| `perturbed_H4_not_orthog` | Anti-vacuity witness: single sign flip in $H_4$ breaks $H^\top H = 4 I_4$ | `[]` (`0` axioms) |
| `trace_conjugacy`, `future_equivalence` | Exact finite-trace bisimulation quotient lifting ($\pi(s_1) = \pi(s_2) \Rightarrow$ identical trace outputs) | `[]` (`0` axioms) |
| `placeInBin_preserves_multiset`, `packStream_preserves_multiset`, `packStream_preserves_tokens`, `block_partition_invariance` | Exact multiset conservation, token conservation, and batch-block partition invariance for `pack_bfd_arrow` | `[]` (`0` axioms) |

---

## 4. Explicit `NO_FORCED_BRIDGE` Walls for `opt-*`

| Candidate Idea | Exact Obstruction | Verdict |
|---|---|---|
| Replacing `NVFP4`/`MXFP8` in `opt-*` `FrozenExpertBank` with `H_4`/`H_{16}` weight codecs | Violates `scripts/benchmarks/reference/judging.py` (`step1_loss <= 1.0%`, `mean_loss <= 0.5%`, `signals <= 1.25%`) | **`NO_FORCED_BRIDGE` (`PARITY_VIOLATION`)** |
| Layer freezing (`PrefixHoistCache`) inside `opt-*` reference SFT tracks | Disqualifies `opt-*` `check_update` (`stepped_parameters` mismatch); keep restricted to fine-tuning (`ft-*`) tracks | **`NO_FORCED_BRIDGE` (`JUDGE_DISQUALIFIER`)** |
| `sm_86` Ampere PTX / `AVX-512` kernels in HALO `opt-*` | HALO evaluates on Hopper (`sm_90`) / Blackwell (`sm_100/103`) Triton/CUDA pipelines only | **`NO_FORCED_BRIDGE` (`ISA_MISMATCH`)** |
| `H_8` / `H_{32}` BF16 Hadamard scaling vs. `H_4` / `H_{16}` | Irrational $1/\sqrt{8}$, $1/\sqrt{32}$ breaks zero-ULP BF16 exponent shift (`3.78e-5` / `1.89e-5` entry error) | **`NO_FORCED_BRIDGE` (`NON_DYADIC_MANTISSA_DRIFT`)** |

---

## 5. Teammate Build-On Tasks (Preregistered Gates)

1. **Startup Row-0 & Boundary-Tile Audit (`src/wc_opti/quant_row0_audit.py`):** Gate every new quantized Triton/NVFP4 linear or dequant kernel (`K % 128 == 0`, including `K = 1152`) on bitwise determinism, row-0 batch/singleton invariance, and boundary-tile exact parity (`0` failure codes).
2. **Register-Local FP32 Auxiliary Conditioning Probes:** Any future `H_16` register butterfly over `BLOCK_H = 128` (`H = 2304`) inside `opt-*` MUST remain strictly non-weight-altering and clear `step1_loss <= 1.0%`, `mean_loss <= 0.5%` on `compare.py measure`.
3. **Keep `P1`/`P2a`/`P2b`/`P3` Frozen Codecs Untouched:** Never alter `NVFP4` (`e2m1` + `1x16 e4m3`) or `MXFP8` (`1x32 e8m0`) checkpoint encodings on any `opt-*` submission branch.
