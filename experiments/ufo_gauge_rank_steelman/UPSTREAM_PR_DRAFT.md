# Proposed Contribution to `fl97inc/are-ufos-real`: Missing `WD=0.0` Controls, Exact Sparse `IntracomponentAutoencoder`, and Spectral/Gauge Diagnostics

> **Status:** Local draft (not yet opened upstream). Prepared for `fl97inc/are-ufos-real` (commit `e1ee009c`, Apache-2.0 license, arXiv `2611.11862v1`).

## Summary

First, thank you for releasing such a clean, compact, and reproducible codebase for modular-arithmetic grokking with autoencoder-based organizers (`fl97inc/are-ufos-real`). While independently reproducing the `mod 97` division benchmark (`2`-layer decoder-only transformer, `d_model=128`, `4` heads, `d_mlp=512`, `50/50` train/val split `4656/4656`, `lr=1e-3`, AdamW `betas=(0.9, 0.98)`, `batch_size=512`, seeds `1..8`), we ran a few follow-up controls and implementation checks that we think may be useful to the repository:

1. **Completed the `WD=0.0` control table** (`updates0`, `updates1`, and a parameter-free closed-form linear rank-2 SVD control across `8` seeds at both `WD=0.03` and `WD=0.0`).
2. **Found an algebraically exact sparse-indexed reformulation of `IntracomponentAutoencoder`** (avoiding dense `9,312`-column domain scattering inside the `9,314`-column `[2 layer-meta + 9,312 domain]` encoder input and `9,312`-column decoder output; verified in FP32 against our clean-room local dense reference with elementwise forward `max_abs_diff = 4.47e-8` and scalar MSE loss diff `0.0`) and noted a minor remainder-batch quantile-trimming edge case (`4656 = 9 * 512 + 48`).
3. **Tested a hinged spectral-entropy rank floor on `intracomponent/mlp`** (honest negative result: preserving effective rank cleanly prevents early spectral collapse, yet still gives `0/8` grokking within `6k` steps, ruling out early rank-1 collapse as the sole cause).
4. **Evaluated gauge-invariant (`O(2)` subspace + `GL(d_h)` attention) early-warning diagnostics** and a cancellation-guarded Aitken $\Delta^2$ spectral-tail diagnostic across all `128` runs (with live FP64 gauge-transformation audits on `16` checkpoints, seed `1` per arm).

Below are the exact empirical results and a minimal, non-breaking proposed PR scope.

---

## 1. Independent 8-Seed Reproduction & Missing `WD=0.0` Controls

All `16` configurations (`128` total runs, seeds `1..8`, fixed `data_seed=0`) used the repository's architecture, `lambda` warmup (`250..500`), and trimmed MSE objective (`lam=5.0` for intercomponent attention, `lam=1.0` for intracomponent MLP). We report both `>=95%` and the repository's `>=99%` validation-accuracy grokking thresholds, along with Kaplan-Meier median steps-to-grok (`censored` when fewer than half of seeds reach threshold within the run horizon).

| Arm | `WD` | Horizon | Grok `>=95%` | KM Med95 | Grok `>=99%` | KM Med99 | Mean Final Val Acc | Mean Final MLP `r_eff` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `0.03` | `96k` | `5/8` | `92,000` | `5/8` | `92,000` | `91.93%` | `118.20` |
| `intercomponent/attn (scheduled)` | `0.03` | `24k` | `8/8` | `9,000` | `7/8` | `11,000` | `99.25%` | `73.03` |
| `intercomponent/attn (updates0)` | `0.03` | `24k` | `4/8` | `22,000` | `2/8` | `censored` | `88.32%` | `119.14` |
| `intercomponent/attn (updates1)` | `0.03` | `24k` | `1/8` | `censored` | `1/8` | `censored` | `59.92%` | `123.87` |
| `intercomponent/attn (linear rank-2 SVD)` | `0.03` | `24k` | `3/8` | `censored` | `2/8` | `censored` | `67.67%` | `116.18` |
| `baseline` | `0.0` | `24k` | `0/8` | `censored` | `0/8` | `censored` | `1.84%` | `137.50` |
| `intercomponent/attn (scheduled)` | `0.0` | `24k` | **`6/8`** | **`16,000`** | **`5/8`** | **`19,000`** | **`85.54%`** | `83.70` |
| `intercomponent/attn (updates0)` | `0.0` | `24k` | `1/8` | `censored` | `1/8` | `censored` | `37.21%` | `126.52` |
| `intercomponent/attn (updates1)` | `0.0` | `24k` | `0/8` | `censored` | `0/8` | `censored` | `25.50%` | `132.44` |
| `intercomponent/attn (linear rank-2 SVD)` | `0.0` | `24k` | `1/8` | `censored` | `0/8` | `censored` | `44.25%` | `119.00` |

### Key Takeaways

- **Core `WD=0.03` and `WD=0.0` findings reproduce cleanly:**
  - At `WD=0.03`, `intercomponent/attn (scheduled)` achieves `8/8` (`>=95%`) within `24k` steps (KM median `9,000`) vs. `0/8` within `24k` and `5/8` within `96k` for baseline (KM median `92,000`, `10.2x` median speedup). At the strict common `24k` horizon (`8/8` vs. `0/8`), exact two-sided Fisher `p = 0.000155` and exact Mann-Whitney `p = 0.000155`; because all `8/8` scheduled seeds grokked by `<= 23k` (`0` censored), an exact `96k` comparison (`8/8` vs. `5/8`) also gives Mann-Whitney `p = 0.000155` (Fisher `p = 0.200000`).
  - At `WD=0.0`, `intercomponent/attn (scheduled)` achieves `6/8` (`>=95%`, `5/8` `>=99%`) with KM median `16,000` steps — closely matching the `16k` median reported in the paper — vs. `0/8` for `WD=0.0` baseline (common `24k` horizon: exact two-sided Fisher `p = 0.006993`, Mann-Whitney `p = 0.006993`).
- **Adding the missing `WD=0.0` controls *strengthens* the paper's claim about selective scheduling:**
  - At `WD=0.03`, we independently reproduce the counterintuitive pattern that frozen random projection (`updates0`: `4/8`, mean acc `88.32%`) outperforms trained non-selective `updates1` (`1/8`, mean acc `59.92%`), and we find that a parameter-free closed-form linear rank-2 SVD bottleneck reaches `3/8` within `24k` (mean acc `67.67%`). Evaluated honestly at the common `24k` horizon (`3/8` vs. baseline `0/8`), SVD vs. baseline yields exact Fisher `p = 0.200000` and exact Mann-Whitney `p = 0.200000` (not statistically significant; baseline later reaches `5/8` by `96k`, and cross-horizon censoring imputation is avoided).
  - Crucially, at `WD=0.0`, frozen `updates0` (`1/8`, mean acc `37.21%`), non-selective `updates1` (`0/8`, mean acc `25.50%`), and closed-form linear rank-2 SVD (`1/8`, mean acc `44.25%`) all fall far short of `scheduled` (`6/8`, mean acc `85.54%`). Comparing `scheduled` vs. `updates0` at `WD=0.0` yields exact Fisher `p = 0.040559` and Mann-Whitney `p = 0.012587`. Thus, while static/linear low-rank bottlenecks can occasionally induce single-seed grokking without weight decay, adaptive selective scheduling accounts for the bulk of the `WD=0.0` effect.

---

## 2. Exact Sparse-Indexed `IntracomponentAutoencoder` & Remainder-Batch Note

### Exact Sparse Indexing (`ufo/autoencoders.py`)

In an intracomponent autoencoder for `mod 97` division (`N_domain = 97 * 96 = 9,312` domain slots plus `N_layers = 2` one-hot layer-metadata columns = `9,314` encoder input features, and `9,312` decoder output features), densely scattering each batch into a zero-filled `(N_comp, 9,312)` buffer leaves `94.5%` of domain columns identically zero (`512` active columns on full batches, or `48` on the last batch of an epoch). Because the encoder linear layer multiplies zeros by unused domain columns and the loss gathers only the active domain positions from the `9,312`-column decoder output, gathering only the active columns/rows of `W_in[:, 2:]` and `W_out` computes the algebraically identical forward pass and gradient:

```python
# Conceptually equivalent to concatenating comp_meta (N_comp, 2) with a zero-scattered (N_comp, 9312) tensor:
#   h1 = relu(responses @ W_in_dom[active_idx, :] + comp_meta @ W_in_meta.T + b_in)
#   decoded = h2 @ W_out[active_idx, :].T + b_out[active_idx]
```

In a direct FP32 CPU self-test against our clean-room local dense reference (`SingleIntraAutoencoder`, `9,314`-column encoder input / `9,312`-column decoder output), the sparse-indexed formulation matched with elementwise forward **`max_abs_diff = 4.47e-8`** (`< 1e-6`, FP32 accumulation rounding) and scalar active-position MSE loss difference **`0.0`** (`< 1e-5` selftest threshold) while avoiding the large zero-scatter allocation and redundant multiplies. (Because upstream `fl97inc/are-ufos-real` is not vendored in this standalone snapshot, exact parity against upstream `ufo/autoencoders.py` should be verified directly in upstream CI.)

### Remainder-Batch Quantile Trimming (`ufo/training.py`)

With `modulus = 97` and `train_percent = 50.0`, the training set has `4,656` samples (`9 * 512 + 48`). Because `DataLoader` uses `drop_last=False`, every 10th optimization step computes the per-batch quantile trim over `48` samples instead of `512`. This is minor and does not invalidate any result, but making `drop_last` configurable (or documenting the `48`-sample batch behavior) is helpful when comparing quantile thresholds across batch sizes.

---

## 3. Hinged Spectral-Rank Floor Ablation on `intracomponent/mlp` (Negative Result)

Because `intracomponent/mlp` rarely groks in the repository's reference results, we tested whether preventing early effective-rank collapse via a smooth hinged spectral-entropy floor would rescue grokking. Specifically, we added a hinge penalty on the normalized dual-Gram log-determinant entropy $S_{\text{epi}}(C) = \log_2 \det(I + \eta C / \operatorname{tr}(C))$ with $\eta = 10$ and target rank floor $r_{\text{floor}} = 6$ (chosen above the exact analytical inflection point $r^* \in [10000/2163, 5000/1081] \approx 4.6241$ where the uniform-spectrum bound becomes globally strict):

| Arm (`6k` horizon, `8` seeds) | `WD` | Grok `>=95%` | Mean Final Val Acc | Mean Final MLP `r_eff` | Mean Final MLP `S_epi` |
|---|---:|---:|---:|---:|---:|
| `intracomponent/mlp (scheduled)` | `0.03` | `0/8` | `1.77%` | `16.82` | `4.121` |
| `intracomponent/mlp (scheduled + hinged r>=6)` | `0.03` | `0/8` | `1.86%` | `50.43` | `5.604` |
| `intracomponent/mlp (scheduled)` | `0.0` | `0/8` | `1.78%` | `42.74` | `5.225` |
| `intracomponent/mlp (scheduled + hinged r>=6)` | `0.0` | `0/8` | `1.87%` | `49.44` | `5.518` |
| Negative control: wrong-sign hinge (`4k` horizon) | `0.0` | `0/8` | `1.51%` | `1.05` | `1.778` |

**Honest takeaway:** The hinged regularizer cleanly controlled effective rank (lifting `WD=0.03` `r_eff` from `16.82` to `50.43`, and collapsing to `1.05` under the reverse-sign control, MWU `p = 0.000155`), **but did not induce fast grokking (`0/8` at both `WD=0.03` and `WD=0.0`)**. This suggests that `intracomponent/mlp` failure is not merely caused by early spectral collapse to rank 1, and that preserving spectral diversity alone is insufficient without an alignment mechanism that couples across components.

---

## 4. Optional Gauge-Invariant & Spectral-Tail Diagnostics

If diagnostic hooks are of interest for future experiments, we also benchmarked two lightweight, zero-oracle trajectory probes across all `128` runs (`29` grokked / `99` non-grokked):

1. **Gauge-Invariant Subspace Coherence vs. Norm / Raw-Axis Probes:**
   - Transformer attention heads satisfy an exact continuous $GL(d_h)$ symmetry $(W_v, W_o) \mapsto (W_v A, A^{-1} W_o)$, and degenerate principal eigenspaces satisfy an $O(2)$ rotational symmetry. Across all `16` trained configurations (live FP64 gauge audit on the seed-1 checkpoint of each arm; `16` checkpoint audits total, while the trajectory probes span all `128` runs), applying an explicit $GL(d_h)$ gauge transformation preserved logits to `<= 6.8e-13` (FP64) while distorting the combined L2 norm $\sqrt{\|W_v\|_F^2 + \|W_o\|_F^2}$ by `7.63x–8.30x` relative change (`|v' - v|/v`, corresponding to `~74.4x–86.4x` in squared Frobenius norm $\|W_v\|_F^2 + \|W_o\|_F^2$), and an $O(2)$ basis rotation left projector invariants unchanged (`0.0` drift) while moving raw axis cosine to `0.600`.
   - Using an $O(2)$-invariant Grassmannian projector coherence + certified rank-growth score yields:
     - **Strict pre-80% early-warning AUROC:** **`0.7649`** vs. `0.5892` for a naive spectral-edge ratio (`+0.1757` AUROC gain before accuracy crosses `80%`).
     - **`WD=0.0` subset AUROC:** **`0.8728`** vs. `0.8571` spectral-edge ratio and `0.6250` negative parameter-L2 norm.
     - **Exploratory early detection lead-time:** using fixed, zero-oracle exploratory thresholds (subspace score `>= 0.45`, spectral-edge ratio `>= 15.0`; not preregistered thresholds), detected `29/29` grokking trajectories with `79.7%` mean pre-grokking lead fraction (vs. `28/29` and `30.8%` for the spectral-edge ratio).
     - **Caveat (reported transparently):** on full trajectories that include post-grokking checkpoints, the simpler spectral-edge ratio reaches higher overall AUROC (`0.8896` vs. `0.8262`), so the gauge-invariant score is specifically advantageous for *early* pre-grokking detection and weight-decay-free runs.
2. **Cancellation-Guarded Aitken $\Delta^2$ Tail Probe:**
   - Evaluated on `1,950` consecutive Ky-Fan tail triples (`120` trajectories with guarded triples; `100` matched pairs where phase-randomized IAAFT surrogates also had guarded triples) with a cancellation amplification guard $|1 - \rho|^{-1} \le 7$ (`24.97%` guard pass rate). The guard prevented `1` unguarded pole divergence (`7.1305` spike) and significantly outperformed an EMA baseline (`0.0438` vs. `0.0987`; paired Wilcoxon `p = 2.40e-9`, paired sign `p = 1.12e-7`, unpaired MWU `p = 1.11e-7`). However, it did not outperform simple linear extrapolation (`0.0409`; paired Wilcoxon `p = 0.0626`, paired sign `p = 0.0221` with `47/120` better / `73/120` worse, unpaired MWU `p = 0.4245`) and did not significantly beat phase-randomized IAAFT surrogates (`0.0628`; paired Wilcoxon `p = 0.3170`, paired sign `p = 0.2713` on `100` matched trajectories, unpaired MWU `p = 0.6806`). Given the lack of improvement over linear extrapolation, we would **not** recommend adding Aitken extrapolation to the core repository unless needed for a specialized diagnostic script.

### Implementation & Analysis Scope Notes

For full reproducibility, we note three minor implementation details of our standalone harness:
- **1-step LR warmup lag:** `cur_lr` initializes at `lr_at_step(0) = 0.0` and updates post-step, so step `1` executes at `lr = 0.0` and linear warmup completes at step `11` instead of `10` (shared uniformly across all `16` arms, negligible over `6k–96k` steps).
- **`torch.compile` on short controls:** `torch.compile` was enabled for all `14` experimental/ablation arms (`6k`, `24k`, `96k` steps), while the two `4k`-step negative-control arms (`wrong_sign_hinge`, `shuffled_labels`) ran eagerly in BF16 so compilation time did not exceed runtime.
- **Exploratory lead-time thresholds:** the lead-time cutoffs (`>= 0.45` subspace score, `>= 15.0` spectral-edge ratio) are fixed post-hoc analysis constants; all primary comparisons use threshold-free AUROC and common-horizon exact Fisher/MWU tests.

---

## 5. Proposed Minimal PR Scope

To keep any upstream PR small, well-tested, and strictly aligned with `fl97inc/are-ufos-real`'s design philosophy, we suggest scoping an initial PR to just two items:

1. **Controls & Reference Results:** Add the parameter-free `svd_rank2` baseline mode alongside `updates0`/`updates1` in the training CLI and include the `WD=0.0` control rows in `reference_results.csv` (or an accompanying appendix table).
2. **Exact Sparse `IntracomponentAutoencoder` + Unit Test:** Replace the dense `9,312`-column zero scatter (inside the `9,314`-column encoder input / `9,312`-column decoder output) with exact active-index projection, guarded by a deterministic CPU unit test verifying FP32 forward parity (`max_abs_diff < 1e-5`, observed `4.47e-8` on local reference) and scalar loss parity (`0.0` diff) against the upstream dense implementation.

Happy to adjust scope, style, or benchmark horizons to match repository conventions. All proposed code is clean-room Python/PyTorch compatible with the repository's **Apache-2.0** license.
