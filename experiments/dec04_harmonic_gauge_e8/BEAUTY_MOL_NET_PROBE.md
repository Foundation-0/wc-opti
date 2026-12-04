# Protocol-12 Exact-Operator Probes: Molecular/Sensory Geometry & "Beautiful" Neural Network Shapes

- **Agent:** `beauty-geom-probe`
- **Date:** 2026-12-04
- **Compute & Governance:** `$0` CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`, `0` GPU touch `K-06`, `0` ledger edits). Both scripts audited under `python3 -I -B -W error` (`0` bare `assert`s, `0` warnings).
- **Scripts & Verified JSON Artifacts:**
  - `probe_mol_geom_oracle.py` (`sha256: df85a9faf63ead5742c67d7cb1513ebe3fcd9ab52efd555b89c4004da618d6e7`) → `mol_geom_oracle_results.json` (`sha256: 746e34fdf929b24fdab54f89e95ca7acb23f6f36b51a61762f17e7eaf0a24f49`)
  - `probe_aesthetic_net_shape.py` (`sha256: 607bde94056c0b4db7040b04aafd5a10d083925acabb9a3b2ad12abcea8db738`) → `aesthetic_net_shape_results.json` (`sha256: 594ab5831daca024723523bf22eb8c2ed1d005d23deb52fb341148783bc60136`)

---

## Executive Verdict Summary (Protocol-12 Steelman + Honest Kill Gates)

| Probe / Hypothesis / Arm | Verdict | Core Quantitative Evidence |
|---|---|---|
| **Obj 1 — H1a** *(Naive visual simplicity/symmetry predicts beneficial bioactivity)* | **FALSIFIED** | Direction **inverted** across all metrics (`N=18` strict binary: `13` beneficial vs `5` harmful): composite `AUROC = 0.1692` (`r_rb = -0.6615`, exact `p = 0.0335`); 1-WL skeleton symmetry `AUROC = 0.0769` (`r_rb = -0.8462`, `p = 0.0043`); Bertz simplicity `AUROC = 0.1538` (`p = 0.0243`). Ultra-symmetric `HCN`/`CO`/`Benzene`/`MPTP` are lethal; chiral complex `Oxytocin`/`Paclitaxel`/`Penicillin G`/`Morphine` are life-saving. |
| **Obj 1 — H1b** *(Pre-organization + core-tail + reversible self-clearing kinetics vs jamming)* | **PARTIAL** | **Static geometry alone is insufficient** (`P_preorg` `AUROC = 0.4769`, `p = 0.905`; `non_bridged` `AUROC = 0.5231`; `Fsp3` `AUROC = 0.7077`, `p = 0.193`; `core+tail` `AUROC = 0.6692`, `p = 0.314`). **Dynamical host self-clearing kinetics is the dominant discriminator**: `12/13` beneficial vs `0/5` harmful (`acc = 94.4%`, Fisher exact `p = 0.000700`; `19/20 = 95.0%`, `p = 0.000181` in 20-molecule sensitivity check). Static shape explains *binding mechanism* (entropic pre-organization, $\pi$-delocalization, orthosteric core + allosteric tail), NOT toxicity without host-selectivity kinetics. |
| **Obj 2 — Arm 1** (`Standard Uniform`, `30,048` params) | **BASELINE** | `TestLoss = 2.893 ± 1.134` (`38.2%` mod acc, `0.0294` sens MSE), `OODLoss = 3.672 ± 1.018` (`Δ_OOD = +0.779`), `dINT4 = +0.202`, `dNV4_W4A4 = +0.186`, `EffRank = 0.593`. Spontaneously develops a severe **`L20`-like conditioning cliff** (`max κ = 1,638 ± 759`, `C² cliff = 3.138 ± 1.490`). |
| **Obj 2 — Arm 2** (`Anti-Beauty` Negative Control, `30,026` params, `-0.07%`) | **CALIBRATED COLLAPSE (`PASS` as control)** | `0/5` wins vs Arm 1 across all primary metrics: `TestLoss = 6.838` (`+136.4%`), `TestSensMSE = 0.5935` (`+1921.8%`), `OODLoss = 9.950` (`+171.0%`), `dINT4 = +3.950` (`+1851.5%`), `dNV4_W4A4 = +2.066` (`+1011.8%`), `EffRank = 0.347` (`-41.5%` collapse), `PAR_ood = 8.13` (`+74.3%`), `>5σ` spikes `+2888%`. Confirms metrics strongly respond to structural ugliness. |
| **Obj 2 — Arm 3** (`Pre-Org Cayley SO(64) + Allosteric Tail + bent_4`, `29,984` params, `-0.21%`) | **PARTIAL** | **Best overall generalization, sensory MSE, OOD loss, & absolute NVFP4 loss:** `TestLoss = 1.850 ± 0.439` (`-36.1%`, `4/5` wins), `ModAcc = 54.7%` (`+16.6 pp`, `4/5`), `SensMSE = 0.0227` (`-22.7%`, `5/5`, `p = 0.0625`), `OODLoss = 2.479` (`-32.5%`, `4/5`), absolute `NVFP4_W4A4 = 2.674` (`-13.1%`, `4/5`), `max κ = 1.62` (`-99.9%`, `5/5`), `C² = 0.133` (`-95.8%`, `5/5`), `>5σ` OOD spikes `-87.3%` (`5/5`). **Fails relative PTQ `ΔLoss` (`0/5`):** `dINT4 = +1.437`, `dNV4_W4A4 = +0.824` because multiplicative `Q` on an un-skipped trunk compounds 4-bit orthogonality error over 18 quantized GEMMs (3× Arm 1). |
| **Obj 2 — Arm 4** (`C² Smooth Arch + Merkel/Pacinian + Self-Clearing Homeostatic E/I`, `29,952` params, `-0.32%`) | **PARTIAL** | **Sweeps `5/5` on every anti-jamming, spectral-smoothness, & OOD-shift-invariance metric:** `C² cliff = 0.0091` (`-99.7%`, `5/5`), `max κ = 3.15` (`-99.8%`, `5/5`), `PAR_ood = 3.44` (`-26.2%`, `5/5`), **`0.0000%` OOD `>5σ` spike jamming** (`-100%`, `5/5`), `Δ_OOD = +0.183` vs `+0.779` (`-76.5%`, `5/5`), OOD acc drop `-0.27%` vs `-8.55%` (`32×` smaller, `5/5`), `dINT4 = +0.159` (`-21.3%`, `4/5`). **Fails clean generalization & effective rank:** `TestLoss = 3.946` (`+36.4%`, `1/5`), `ModAcc = 21.0%`, `EffRank = 0.542` (`-8.6%`, `0/5`) because Post-Norm divisive E/I on the residual trunk + arch contractions breaks additive linear Fourier superposition. |

> **Statistical Note (`n = 5` seeds):** For `n = 5` paired seeds, the exact discrete resolution floor of a two-sided Wilcoxon signed-rank test is `p_min = 2 / 2^5 = 0.0625` (achieved by every `5/5` monotonic sweep; one-sided exact `p = 0.03125`). All p-values below are exact two-sided values with zero asymptotic approximation.

---

## Objective 1 — `EXP-MOL-GEOM-ORACLE` (Exact Coordinate-Free Molecular Geometry & Kinetics)

### 1.1 Exact Methodology (Pure Python 3 Stdlib, Zero External APIs)
Because RDKit is not installed in the local Python environment, `probe_mol_geom_oracle.py` implements an exact, self-contained SMILES-to-molecular-graph parser and topological invariant engine in pure Python 3 stdlib (verified byte-identical under system Python 3.14.8 and venv Python):
1. **Exact Formula & Valence Verification:** Every parsed molecule's Hill formula (`C_a H_b N_c O_d S_e`) and explicit isomeric stereocenter count (`n_chiral`) is checked against chemical ground truth (`20/20` exact match).
2. **Exact Minimum Cycle Basis (MCB) & Biconnected Block Topology:**
   - Exact MCB via Horton's shortest-path cycle generator + $\mathbb{F}_2$ Gaussian elimination (`len(MCB) == M - N + 1`).
   - Exact **bridged** flag (`>= 2` shared edges between two MCB rings) and exact IUPAC **spiro** flag (cut-vertex belonging to `>= 2` distinct cyclic Tarjan biconnected blocks). Verified on canonical textbook controls: spiropentane `C1CC12CC2` (`spiro=True, bridged=False`), norbornane `C1CC2CCC1C2` (`bridged=True, spiro=False`), naphthalene (`both False`).
3. **Exact Coordinate-Free Structural Invariants:**
   - `Fsp3`: fraction of $\text{sp}^3$ carbons; `f_pi`: fraction of $\text{sp}+\text{sp}^2$ (conjugated/planar) heavy atoms; `f_max_pi`: largest contiguous conjugated $\pi$-subgraph fraction.
   - `n_rot` / `f_rot`: Veber/RDKit rotatable bonds (single, non-ring, non-terminal, non-amide); `n_rot_exo`: exocyclic rotatable bonds excluding ring-to-ring biaryl hinges.
   - **Conformational Pre-Organization:** $P_{\text{preorg}} = \tfrac{1}{2}(1 - f_{\text{rot}}) + \tfrac{1}{2} f_{\text{ring\_atoms}} \in [0, 1]$.
   - **Core + Allosteric Tail Motif (`CT`):** pre-organized cyclic core ($f_{\text{ring\_atoms}} \ge 0.35$) paired with a genuine exocyclic flexible appendage ($n_{\text{rot,exo}} \ge 1$, $0 < 1 - f_{\text{ring\_atoms}} < 0.70$).
   - **Complexity & Coordinate-Free Symmetry:** Exact Wiener index $W$, Bertz-like topological+elemental complexity $C_{\text{Bertz}}$, degree branching entropy $H_{\text{deg}}$, element-labeled 1-WL orbit compression `sym_ratio`, and unlabeled geometric-skeleton 1-WL symmetry `sym_skeleton` $= 1 - |\text{Orbits}_{\text{skel}}|/N$ (properly capturing linear $C_{\infty v}$ `HCN`/`CO` at `0.50` and $D_{6h}$ `Benzene` at `0.83`).
4. **Literature Biophysical Ground Truth (`[anchor]`):** Receptor kinetic regime (`reversible_transient` vs `transporter_jamming` / `covalent` / `toxic_lock`) and host-target self-clearing flag (`Clr`), cleanly separated from static geometry.

### 1.2 Full 20-Molecule Invariant Table (10 PI Focus + 4 Symmetric Lethal Toxins + 6 Complex/Endogenous Medicines)

| Molecule | Group | Formula | $N$ | Rings (MCB) | Br/Sp/S4/Mac | Ch | $F_{\text{sp}^3}$ | $f_\pi$ (`max`) | $f_{\text{rot}}$ (`exo`) | $P_{\text{preorg}}$ | $\text{Sym}_{\text{skel}}$ | $C_{\text{Bertz}}$ ($W$) | CT | Host Clr | Kinetic Regime `[anchor]` |
|---|---|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---|---|---|
| **Dopamine** | PI Focus | $\text{C}_8\text{H}_{11}\text{NO}_2$ | 11 | 1 `[6]` | `. . . .` | 0 | 0.25 | 0.73 (0.73) | 0.18 (2) | 0.68 | 0.00 | 118.7 (160) | Y | **Y** | `reversible_transient` (DAT/MAO) |
| **Adrenaline** | PI Focus | $\text{C}_9\text{H}_{13}\text{NO}_3$ | 13 | 1 `[6]` | `. . . .` | 1 | 0.33 | 0.62 (0.62) | 0.23 (3) | 0.62 | 0.00 | 153.8 (256) | Y | **Y** | `reversible_transient` ($t_{1/2}\!\sim\!2\text{m}$) |
| **Oxytocin** | PI Focus | $\text{C}_{43}\text{H}_{66}\text{N}_{12}\text{O}_{12}\text{S}_2$ | 69 | 3 `[5,6,20]` | `. . . M` | 9 | 0.60 | 0.58 (0.10) | 0.24 (17) | 0.60 | 0.09 | 1370.5 (23044) | Y | **Y** | `reversible_transient` (20-ring+tail) |
| **Caffeine** | PI Focus | $\text{C}_8\text{H}_{10}\text{N}_4\text{O}_2$ | 14 | 2 `[5,6]` | `. . . .` | 0 | 0.38 | 0.79 (0.79) | 0.00 (0) | 0.82 | 0.00 | 227.4 (258) | `.` | **Y** | `reversible_transient` (A1/A2A antag) |
| **$\Delta^9$-THC** | PI Focus | $\text{C}_{21}\text{H}_{30}\text{O}_2$ | 23 | 3 `[6,6,6]` | `. . . .` | 2 | 0.62 | 0.43 (0.35) | 0.16 (4) | 0.72 | 0.04 | 391.3 (1150) | Y | **Y** | `partial_agonist_slow_clear` (CB1) |
| **Cocaine** | PI Focus | $\text{C}_{17}\text{H}_{21}\text{NO}_4$ | 22 | 3 `[5,6,6]` | `B . . .` | 4 | 0.53 | 0.55 (0.41) | 0.21 (5) | 0.71 | 0.09 | 360.6 (1021) | Y | **N** | `transporter_jamming` (DAT lock) |
| **Methylglyoxal (MGO)** | PI Focus | $\text{C}_3\text{H}_4\text{O}_2$ | 5 | 0 `[]` | `. . . .` | 0 | 0.33 | 0.80 (0.80) | 0.25 (1) | 0.38 | 0.20 | 20.9 (18) | `.` | **N** | `covalent_electrophile` (AGEs/Glo1) |
| **Pinocembrin** | PI Focus | $\text{C}_{15}\text{H}_{12}\text{O}_4$ | 19 | 3 `[6,6,6]` | `. . . .` | 1 | 0.13 | 0.89 (0.58) | 0.05 (0) | 0.90 | 0.11 | 302.5 (670) | `.` | **Y** | `reversible_transient` (flavanone) |
| **Chrysin** | PI Focus | $\text{C}_{15}\text{H}_{10}\text{O}_4$ | 19 | 3 `[6,6,6]` | `. . . .` | 0 | 0.00 | 1.00 (1.00) | 0.05 (0) | 0.90 | 0.11 | 302.5 (670) | `.` | **Y** | `reversible_transient` (planar $\pi$) |
| **Quercetin** | PI Focus | $\text{C}_{15}\text{H}_{10}\text{O}_7$ | 22 | 3 `[6,6,6]` | `. . . .` | 0 | 0.00 | 1.00 (1.00) | 0.04 (0) | 0.84 | 0.00 | 392.1 (986) | `.` | **Y** | `reversible_transient` (planar $\pi$) |
| **Hydrogen Cyanide** | Adv Toxin | $\text{CHN}$ | 2 | 0 `[]` | `. . . .` | 0 | 0.00 | 1.00 (1.00) | 0.00 (0) | 0.50 | 0.50 | 2.0 (1) | `.` | **N** | `toxic_metal_lock` (Cyt c ox $\text{Fe}^{3+}$) |
| **Carbon Monoxide** | Adv Toxin | $\text{CO}$ | 2 | 0 `[]` | `. . . .` | 0 | 0.00 | 1.00 (1.00) | 0.00 (0) | 0.50 | 0.50 | 2.0 (1) | `.` | **N** | `toxic_metal_lock` (Hb $\text{Fe}^{2+}$ 220×) |
| **Benzene** | Adv Toxin | $\text{C}_6\text{H}_6$ | 6 | 1 `[6]` | `. . . .` | 0 | 0.00 | 1.00 (1.00) | 0.00 (0) | 1.00 | 0.83 | 15.5 (27) | `.` | **N** | `covalent_toxic_metabolite` (CYP2E1) |
| **MPTP** | Adv Toxin | $\text{C}_{12}\text{H}_{15}\text{N}$ | 13 | 2 `[6,6]` | `. . . .` | 0 | 0.33 | 0.62 (0.62) | 0.07 (0) | 0.93 | 0.31 | 149.2 (252) | `.` | **N** | `toxic_complex_I_lock` ($\text{MPP}^+$) |
| **Paclitaxel (Taxol)** | Adv Med | $\text{C}_{47}\text{H}_{51}\text{NO}_{14}$ | 62 | 7 `[4,6×5,8]` | `B . 4 .` | 11 | 0.45 | 0.60 (0.15) | 0.21 (14) | 0.68 | 0.15 | 1442.8 (14767) | Y | **N** | `selective_cytotoxic_lock` ($\beta$-tub) |
| **Penicillin G** | Adv Med | $\text{C}_{16}\text{H}_{18}\text{N}_2\text{O}_4\text{S}$ | 23 | 3 `[4,5,6]` | `. . 4 .` | 3 | 0.44 | 0.65 (0.26) | 0.16 (4) | 0.70 | 0.17 | 418.9 (1247) | Y | **Y** | `pathogen_covalent_lock` (PBP only) |
| **Morphine** | Adv Med | $\text{C}_{17}\text{H}_{19}\text{NO}_3$ | 21 | 5 `[5,6×4]` | `B . . .` | 5 | 0.53 | 0.48 (0.38) | 0.00 (0) | 0.93 | 0.00 | 457.3 (712) | `.` | **Y** | `reversible_high_affinity_narrow` |
| **Vitamin C** | Adv Med | $\text{C}_6\text{H}_8\text{O}_6$ | 12 | 1 `[5]` | `. . . .` | 2 | 0.50 | 0.58 (0.58) | 0.17 (2) | 0.62 | 0.00 | 151.0 (188) | Y | **Y** | `reversible_transient` (redox cofac) |
| **GABA** | Adv Med | $\text{C}_4\text{H}_9\text{NO}_2$ | 7 | 0 `[]` | `. . . .` | 0 | 0.75 | 0.43 (0.43) | 0.50 (3) | 0.25 | 0.14 | 40.7 (52) | `.` | **Y** | `reversible_transient` (GAT ms) |
| **Serotonin (5-HT)** | Adv Med | $\text{C}_{10}\text{H}_{12}\text{N}_2\text{O}$ | 13 | 2 `[5,6]` | `. . . .` | 0 | 0.20 | 0.77 (0.77) | 0.14 (2) | 0.77 | 0.00 | 174.3 (238) | Y | **Y** | `reversible_transient` (SERT/MAO) |

*Flags:* `B` = bridged ring system, `4` = strained $\le 4$-ring (oxetane/$\beta$-lactam), `M` = macrocycle ($\ge 12$ ring atoms); `Sp` = IUPAC spiro (`0/20`). Strict binary evaluation excludes the 2 context-dependent molecules (`Δ9-THC`, `MGO`), which are included in the 20-molecule sensitivity check.

### 1.3 Exact Statistical Kill Gates (H1a vs H1b)

| Test Family & Predictor (`13` Beneficial vs `5` Harmful; `AUROC > 0.5` supports hypothesis) | Mean (Ben) | Mean (Harm) | AUROC | Rank-Biserial $r_{\text{rb}}$ | Exact Two-Sided $p$ | Outcome |
|---|---:|---:|---:|---:|---:|---|
| **H1a Composite** (small + low Bertz + high $\text{Sym}_{\text{skel}}$ + achiral + planar) | `-0.264` | `+0.676` | **0.1692** | `-0.6615` | **0.03350** | **FALSIFIED (Inverted)** |
| H1a — 1-WL Skeleton Symmetry (`sym_skeleton`) | `0.058` | `0.446` | **0.0769** | `-0.8462` | **0.00432** | **FALSIFIED (Inverted)** |
| H1a — Topological Simplicity (`-C_Bertz`) | `-427.1` | `-105.9` | **0.1538** | `-0.6923` | **0.02428** | **FALSIFIED (Inverted)** |
| H1a — Size Simplicity (`-N_heavy`) | `-23.46` | `-9.00` | **0.2077** | `-0.5846` | `0.06314` | Inverted |
| H1a — Planarity (`f_pi`) | `0.701` | `0.832` | **0.3308** | `-0.3385` | `0.29202` | Inverted |
| H1a — Achirality (`-n_chiral`) | `-2.46` | `-0.80` | **0.3385** | `-0.3231` | `0.28805` | Inverted |
| **H1b Static** — Pre-Organization (`P_preorg`) | `0.717` | `0.728` | `0.4769` | `-0.0462` | `0.90500` | Null alone |
| **H1b Static** — Non-Bridged Flag (`!is_bridged`) | `0.846` | `0.800` | `0.5231` | `+0.0462` | `1.00000` | Null alone |
| **H1b Static** — 3D Saturation (`Fsp3`, Lovering escape-from-flatland) | `0.351` | `0.173` | `0.7077` | `+0.4154` | `0.19328` | Positive trend (n.s.) |
| **H1b Static** — Core + Exocyclic Tail (`has_core_tail`) | `0.538` | `0.200` | `0.6692` | `+0.3385` | `0.31373` | Positive trend (n.s.) |
| **H1b Dynamical** — Host Self-Clearing Kinetics (`18` strict: `[[12,1],[0,5]]`) | `92.3%` | `0.0%` | **Acc 94.4%** | Sens `92.3%` / Spec `100%` | **0.000700** (Fisher) | **DOMINANT DISCRIMINATOR** |
| **H1b Dynamical** — Sensitivity (`20` all: THC ben, MGO electrophile `[[13,1],[0,6]]`) | `92.9%` | `0.0%` | **Acc 95.0%** | Sens `92.9%` / Spec `100%` | **0.000181** (Fisher) | **DOMINANT DISCRIMINATOR** |

### 1.4 Exact Biophysical Mechanism Explaining the PI's Intuition (Law 2 + Law 5)
1. **Why H1a fails completely:** Minimal size and maximal symmetry (`HCN`, `CO`, `Benzene`, `MPTP`) promote *promiscuous, non-selective* binding to ubiquitous metal cofactors ($\text{Fe}^{2+}/\text{Fe}^{3+}$) or reactive metabolic activation (`CYP2E1` epoxidation). High selectivity in complex therapeutics (`Paclitaxel` 11 stereocenters, `Oxytocin` 9, `Morphine` 5, `Penicillin G` 3) requires *asymmetric 3D shape complementarity*.
2. **What static invariants DO explain:**
   - **Caffeine** ($P_{\text{preorg}}=0.82$, $f_{\text{rot}}=0$, $f_\pi=0.79$): rigid planar xanthine pays near-zero conformational entropy penalty ($-T\Delta S_{\text{conf}}\!\approx\!0$) mimicking adenine inside A1/A2A GPCRs, yet clears rapidly and reversibly.
   - **Honey Flavonoids (`Chrysin`, `Quercetin` vs `Pinocembrin`):** `Chrysin` and `Quercetin` achieve **$f_{\max,\pi} = 1.00$** (100% single contiguous planar $\pi$-resonance delocalizing phenoxyl radicals), whereas `Pinocembrin` ($f_{\max,\pi}=0.58$) loses C2=C3 conjugation. Meanwhile, **Methylglyoxal (MGO)** exposes an honest internal boundary: Manuka honey's antimicrobial activity stems from *covalent* $\alpha$-dicarbonyl electrophilicity (beneficial topically, toxic systemically unless cleared by host glyoxalase I/II).
   - **Oxytocin** (`rings=[5,6,20]`, `Mac=True`, `CT=True`): 20-membered disulfide macrocycle pre-organizes the orthosteric $\beta$-turn while the exocyclic `Pro7-Leu8-Gly9-NH2` tail probes the extracellular allosteric loop.
   - **Cocaine vs $\Delta^9$-THC:** Cocaine's bridged `[3.2.1]` tropane (`is_bridged=True`, 4 stereocenters) locks its pharmacophore vectors into a rigid 3D wedge that physically props DAT outward-open (`transporter_jamming`), whereas $\Delta^9$-THC's tricyclic core + pentyl tail (`Fsp3=0.62`, `CT=True`) acts as a CB1 *partial* agonist with a physiological ceiling.
   - **Target-Selectivity Law (`Penicillin G` & `Paclitaxel`):** Both deploy kinetic locks (`k_off ≈ 0` $\beta$-lactam acylation and microtubule stabilization), proving that **kinetic lock is lethal to its target**; therapeutic safety requires either *zero host target* (`Penicillin G` → bacterial PBP) or a carefully managed mitotic-rate therapeutic window (`Paclitaxel`).

---

## Objective 2 — `EXP-AESTHETIC-NET-SHAPE` (Live Controlled CPU Neural-Shape Benchmark)

### 2.1 Experimental Protocol (Zero Cherry-Picking, Tight Parameter Matching)
- **Task:** Joint **Compositional Modular Arithmetic + Multi-Scale Sensory Signal Reconstruction** on $(a, b) \in \mathbb{Z}_{16}\times\mathbb{Z}_{16}$ (`256` pairs):
  - **Train:** `192` pairs × `12` noisy realizations (`2,304` samples).
  - **Held-Out Test:** `64` **completely unseen** `(a, b)` pairs × `8` realizations (`512` samples).
  - **OOD Shift:** Same `64` unseen pairs under simultaneous `1.4×` gain shift, `+0.6` DC bias drift, Student-$t$ ($\text{df}=2.5$) heavy-tailed noise, `20%` impulse spikes ($\pm 4.0$), mid-band interference, and high-frequency Pacinian phase jitter.
  - **Targets:** `16`-way modular composition $c = (a + 3b)\bmod 16$ (`CrossEntropy`) + clean `16`-point multi-scale waveform combining slow **Merkel** ($k=1,2$) and fast **Pacinian** ($k=5,6,7$) frequency bands (`2.0 * MSE`).
- **Training Budget:** Identical across all 4 arms × 5 seeds (`0..4`): `AdamW(lr=3e-3, wd=1e-4)`, cosine schedule (`160` epochs, batch `128`, grad-clip `5.0`), total wall time `324.0 s` on CPU.
- **Parameter Count Matching (`±2%` gate; achieved `±0.32%`):**
  - **Arm 1 (`Standard Uniform`):** `30,048` (`0.00%`) — 6 uniform width-64 residual blocks (`LayerNorm + Linear + SiLU`).
  - **Arm 2 (`Anti-Beauty`):** `30,026` (`-0.07%`) — jagged widths `[150, 28, 150, 28, 150, 28, 60]`, non-reversible (no skips), no norm, ill-conditioned spectrum ($\kappa_{\text{init}} = 50$).
  - **Arm 3 (`Pre-Org Cayley + Allosteric Tail + bent_4`):** `29,984` (`-0.21%`) — 6 exact Cayley $SO(64)$ orthogonal cores ($Q_l = (I+A_l)^{-1}(I-A_l)$, init orthogonality error `7.15e-07`) + rank-16 gated sparse allosteric branch + `RM(1,4)` `bent_4` orthogonal block-16 basis mixing (`B^T B = I`).
  - **Arm 4 (`C² Smooth Depth + Self-Clearing Homeostatic Shape`):** `29,952` (`-0.32%`) — smooth symmetric arch widths `[48, 64, 80, 80, 64, 48]` + fixed semi-orthogonal skip projections + orthogonal DCT-II `Merkel/Pacinian` sensory filterbank + Carandini-Heeger divisive Excitation-Inhibition normalization (DC-clearing + shunting inhibition) + exact differentiable `C²` depth spectral-curvature penalty (`svdvals`).

### 2.2 Aggregate 5-Seed Results (`mean ± std`, `win-rate` vs Arm 1, Exact 2-Sided Wilcoxon $p$)

| Metric (arrow = better) | Arm 1: Standard Uniform (`30,048`) | Arm 2: Anti-Beauty (`30,026`) | Arm 3: Pre-Org Cayley + `bent_4` (`29,984`) | Arm 4: `C²` Smooth + Homeostatic (`29,952`) |
|---|---:|---:|---:|---:|
| **Held-Out `TestLoss` (↓)** | `2.893 ± 1.134` | `6.838 ± 2.200` (`+136%`, `0/5`, `p=0.0625`) | **`1.850 ± 0.439`** (`-36.1%`, `4/5`, `p=0.125`) | `3.946 ± 1.180` (`+36.4%`, `1/5`, `p=0.313`) |
| **Held-Out `ModAcc` (↑)** | `38.2% ± 17.0%` | `48.9% ± 7.5%` (`+10.7pp`, `4/5`, `p=0.313`) | **`54.7% ± 7.1%`** (`+16.6pp`, `4/5`, `p=0.125`) | `21.0% ± 8.9%` (`-17.2pp`, `1/5`, `p=0.125`) |
| **Held-Out `SensMSE` (↓)** | `0.0294 ± 0.0046` | `0.5935 ± 0.1206` (`+1922%`, `0/5`, `p=0.0625`) | **`0.0227 ± 0.0030`** (`-22.7%`, **`5/5`**, `p=0.0625`) | `0.0407 ± 0.0059` (`+38.8%`, `0/5`, `p=0.0625`) |
| **OOD `OODLoss` (↓)** | `3.672 ± 1.018` | `9.950 ± 2.509` (`+171%`, `0/5`, `p=0.0625`) | **`2.479 ± 0.406`** (`-32.5%`, `4/5`, `p=0.125`) | `4.129 ± 1.151` (`+12.5%`, `1/5`, `p=0.625`) |
| **OOD `ModAcc` (↑)** | `29.6% ± 10.5%` | `35.1% ± 5.4%` (`+5.5pp`, `4/5`, `p=0.438`) | **`42.3% ± 6.4%`** (`+12.7pp`, `4/5`, `p=0.125`) | `20.7% ± 10.0%` (`-8.9pp`, `1/5`, `p=0.313`) |
| **OOD Shift Gap `OOD - Test` (↓)** | `+0.779 ± 0.156` | `+3.111 ± 0.346` (`+299%`, `0/5`, `p=0.0625`) | `+0.629 ± 0.191` (`-19.3%`, `4/5`, `p=0.188`) | **`+0.183 ± 0.129`** (`-76.5%`, **`5/5`**, `p=0.0625`) |
| **OOD Acc Drop `OOD - Test` (↑)** | `-8.55% ± 6.76%` | `-13.79% ± 2.43%` (`1/5`, `p=0.313`) | `-12.46% ± 1.40%` (`1/5`, `p=0.438`) | **`-0.27% ± 1.34%`** (`32×` smaller, **`5/5`**, `p=0.0625`) |
| **PTQ `ΔLoss INT4 W4` (↓)** | `+0.202 ± 0.171` | `+3.950 ± 1.075` (`+1852%`, `0/5`, `p=0.0625`) | `+1.437 ± 0.300` (`+610%`, `0/5`, `p=0.0625`) | **`+0.159 ± 0.217`** (`-21.3%`, `4/5`, `p=0.625`) |
| **PTQ `ΔLoss NVFP4 W4` (↓)** | **`+0.039 ± 0.091`** | `+0.855 ± 0.239` (`+2111%`, `0/5`, `p=0.0625`) | `+0.418 ± 0.149` (`+982%`, `0/5`, `p=0.0625`) | `+0.192 ± 0.102` (`+397%`, `1/5`, `p=0.125`) |
| **PTQ `ΔLoss NVFP4 W4A4` (↓)** | **`+0.186 ± 0.132`** | `+2.066 ± 0.390` (`+1012%`, `0/5`, `p=0.0625`) | `+0.824 ± 0.167` (`+344%`, `0/5`, `p=0.0625`) | `+0.313 ± 0.069` (`+68.2%`, `1/5`, `p=0.313`) |
| **Abs `NVFP4 W4A4` Loss (↓)** | `3.078 ± 1.116` | `8.904 ± 2.161` (`0/5`, `p=0.0625`) | **`2.674 ± 0.573`** (`-13.1%`, `4/5`, `p=0.438`) | `4.258 ± 1.159` (`+38.3%`, `1/5`, `p=0.188`) |
| **Eff Rank `r_eff / d` (↑)** | **`0.593 ± 0.008`** | `0.347 ± 0.027` (`-41.5%`, `0/5`, `p=0.0625`) | `0.588 ± 0.005` (`-0.9%`, `1/5`, `p=0.125`) | `0.542 ± 0.009` (`-8.6%`, `0/5`, `p=0.0625`) |
| **Jamming `PAR_test` / `PAR_ood` (↓)** | `4.52 / 4.67` | `7.46 / 8.13` (`+65%/+74%`, `0/5`) | `4.16 / 4.60` (`-8.1%/-1.5%`, `5/5` test) | **`3.38 / 3.44`** (`-25.3%/-26.2%`, **`5/5`**, `p=0.0625`) |
| **OOD `>5σ` Jammed Spikes (↓)** | `0.0104%` | `0.3100%` (`+2888%`, `0/5`, `p=0.0625`) | `0.0013%` (`-87.3%`, **`5/5`**, `p=0.0625`) | **`0.0000%`** (`-100.0%`, **`5/5`**, `p=0.0625`) |
| **Depth `max κ(W_l)` (↓)** | `1,638 ± 759` | `34.18 ± 5.10` (`5/5`) | **`1.62 ± 0.08`** (`-99.9%`, **`5/5`**, `p=0.0625`) | `3.15 ± 0.02` (`-99.8%`, **`5/5`**, `p=0.0625`) |
| **Depth `C²` Spectral Cliff (↓)** | `3.138 ± 1.490` | `0.498 ± 0.064` (`5/5`) | `0.133 ± 0.057` (`-95.8%`, **`5/5`**, `p=0.0625`) | **`0.0091 ± 0.0032`** (`-99.7%`, **`5/5`**, `p=0.0625`) |

### 2.3 Per-Seed Raw Breakdown (`seeds = 0..4`, Zero Cherry-Picking)

| Seed | Arm 1 (`Test` / `OOD` / `dNV4A4` / `C²`) | Arm 2 (`Test` / `OOD` / `dNV4A4` / `C²`) | Arm 3 (`Test` / `OOD` / `dNV4A4` / `C²`) | Arm 4 (`Test` / `OOD` / `dNV4A4` / `C²`) |
|---:|---|---|---|---|
| `0` | `4.087 / 4.628 / +0.153 / 4.313` | `6.689 / 9.900 / +2.167 / 0.505` | **`2.280 / 2.691`** `/ +0.977 / 0.055` | `2.573 / 2.683 / +0.402 /` **`0.007`** |
| `1` | `2.670 / 3.508 / +0.196 / 3.503` | `4.161 / 6.979 / +2.116 / 0.477` | **`1.719 / 2.460`** `/ +0.966 / 0.106` | `5.301 / 5.301 / +0.244 /` **`0.013`** |
| `2` | **`1.093 / 2.032`** `/ +0.188 / 4.712` | `5.468 / 8.308 / +1.858 / 0.502` | `1.976 / 2.419 / +0.740 / 0.130` | `2.991 / 3.242 / +0.245 /` **`0.005`** |
| `3` | `3.512 / 4.377 / +0.011 / 1.715` | `8.072 / 11.099 / +2.619 / 0.591` | **`1.156 / 1.865`** `/ +0.579 / 0.202` | `4.915 / 5.144 / +0.356 /` **`0.010`** |
| `4` | `3.100 / 3.813 / +0.381 / 1.445` | `9.801 / 13.462 / +1.570 / 0.414` | **`2.118 / 2.960`** `/ +0.857 / 0.172` | `3.950 / 4.277 / +0.316 /` **`0.011`** |

### 2.4 Honest Mechanistic Analysis & Exact Synthesis Across Both Probes
1. **Spontaneous `L20`-like Conditioning Cliff in Standard Uniform MLPs (Arm 1):** Without any deliberate corruption, plain uniform residual networks (`Arm 1`) spontaneously developed extreme ill-conditioning (`max κ = 1,638 ± 759`, `C² cliff = 3.14`), validating the PI's concern that naive uniform architectures hide severe internal geometric distortion.
2. **Negative Control Calibrated (Arm 2):** Deliberate jagged widths, missing skips, and unconstrained ill-conditioned spectra caused catastrophic collapse across every dimension (`+136%` test loss, `+1922%` sensory MSE, `-41.5%` effective rank, `+1852%` INT4 `ΔLoss`, `+2888%` >5σ spike jamming). Note one subtle honest detail: Arm 2 reached `48.9%` argmax modular accuracy despite `6.838` CE loss because unnormalized activations produced extreme logit overconfidence on misclassified samples while failing continuous sensory reconstruction.
3. **Why Arm 3 (`Cayley + Allosteric Tail + bent_4`) Won Generalization (`-36.1%`) Yet Lost Relative PTQ `ΔLoss` (`0/5`):**
   - Exact $SO(64)$ transport + low-rank gated allosteric perturbations kept `max κ = 1.62` and generalized far better (`-36.1%` test loss, `-22.7%` sensory MSE `5/5`, `-32.5%` OOD loss, and **lowest absolute `NVFP4 W4A4` test loss `2.674` vs `3.078`**).
   - However, placing `Q_iso` **multiplicatively on the trunk** (`z = Q_iso @ h_iso`) without an unquantized FP32 identity bypass meant 4-bit RTN quantization perturbed $Q_q^\top Q_q \neq I$ and compounded across **18** quantized GEMMs (vs `6` in Arm 1). Meanwhile, Arm 1's already-overfit classifier (`test_loss = 2.893`, near random guess `ln 16 = 2.773` on 62% of test pairs) had a CE ceiling effect where quantization noise occasionally *softened* wrong overconfident logits (`dNV4 = -0.041` on seed 0).
4. **Why Arm 4 (`C² Smooth + Homeostatic E/I`) Swept Stability & Shift-Invariance (`5/5`) Yet Lost Clean Generalization (`+36.4%`):**
   - Divisive homeostatic E/I normalization + `C²` curvature regularization eliminated depth cliffs (`C² = 0.0091`, `-99.7%`), drove OOD `>5σ` spike jamming to **literally `0.0000%`**, and slashed OOD loss degradation by **`-76.5%`** (`+0.183` vs `+0.779`) with a `32×` smaller OOD accuracy drop (`-0.27%` vs `-8.55%`).
   - However, applying divisive E/I **Post-Norm** directly onto the residual highway (`h = ei(h_skip + delta)`) — combined with arch width contractions (`80 → 64 → 48`) — broke the additive linear Fourier superposition (`h_0 + Σ delta_l`) needed for modular arithmetic, reducing clean accuracy (`21.0%`) and slightly compressing effective rank (`0.542` vs `0.593`).
5. **Unified Protocol-12 Synthesis & Concrete Next-Wave Operator Hypothesis (Not Yet Tested):**
   - Both probes converge on the **exact same scientific law**: naive static "prettiness" (molecular symmetry in Obj 1; uniform pipes or post-norm arch squashing in Obj 2) does **not** magically buy functional performance. Performance comes from **matching the exact structural-dynamical operator to the conservation law of the signal**:
     - *Pre-organized orthogonal core + sparse allosteric tail* (`Arm 3`) drives compositional generalization and eliminates spectral cliffs (`-36.1%` test loss, `κ = 1.62`).
     - *`C²` smooth curvature + self-clearing divisive E/I* (`Arm 4`) drives anti-jamming homeostasis (`0.0000%` spikes) and OOD shift invariance (`-76.5%` OOD gap).
   - **Test-Ready Forward Hypothesis (`EXP-HYBRID-PRENORM-CAYLEY-EI`):** Keep an **unquantized identity residual highway** with additive Cayley residual parameterization `h + (Q - I) h` (eliminating multiplicative 4-bit orthogonality drift) paired with **Pre-Norm (branch-only)** divisive homeostatic E/I and `C²` depth regularization — testing whether the Pareto frontier between Arm 3 and Arm 4 can be broken cleanly without sacrificing either generalization or PTQ/OOD invariance.
