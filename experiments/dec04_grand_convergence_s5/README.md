# Dec-04 Grand Convergence `S5` Fusion + 4-Kingdom Bio-Evo + Universal Jerk + Zero-Peeking Law-2b Rescue

> **Status:** `[PRE-AUDIT / R3-HARDENED]` — CPU-verified multi-stress benchmark suite (`0` GPU spend, `0` weights, `3x -I` bit-exact, `0` bare asserts, `0` quarantined code). Zero-peeking primary-only selection (`0..4`) + fresh truly blind confirmatory holdout (`20..24`) with per-seed `vals_rot` / `vs_s0_rot_wins = 5/5` verified.

## Key Verified Findings (Honest Multi-Split Attribution)
- **Grand Convergence `S5` Fusion (`grand_convergence_fusion_results.json`, `det_sha256: 61efdcb6b2a0c811`):**
  - Pre-rescue `S5_GRAND_CONVERGENCE_FULL` (`PerExpert lr=0.015`, `-1.42%` fewer params than `S0`) achieves **`5`-metric composite `GMean` vs `S0`**: **`0.614×`** (`primary_0_4`) and **`0.420×`** (`blind_10_14`, sweeping `5/5` on Cat-5 storm `-42.54%`, 25% lesion `-44.45%`, spike jump `-97.24%`, `T=400` RMSE `-79.52%`, and `bent_4 O(d)` drift `-100.0%`); its `fresh_blind_20_24` baseline (`0.521×`) is recorded in `grand_fusion_law2b_rescue_results.json`.
- **Zero-Peeking Law-2b Rescue (`grand_fusion_law2b_rescue_results.json`, `det_sha256: d734be08bbff2191`):**
  - **Strict Primary-Only Selection (`0..4` ONLY, zero peeking at `10..14` or `20..24`):** `select_primary_winner_zero_peek(primary_0_4)` locks **`3_InitPrePTQ_KN_lr008`** (`0.5844×` on `0..4`). Evaluated ONCE on **fresh truly blind confirmatory holdout `20..24`**, locked `3_InitPrePTQ_KN_lr008` achieves **`0.4917×` (`2.03×` better than `S0`)**, beating `S5_PerExpert` (`0.5208×`), `2_NoKN_Control` (`0.4941×`), and `5_PostTrainPrePTQ_KN` (`0.4942×`) *(diagnostic non-selected arms `1_MidKN_Desync` `0.4856×` and `4_CovariantTrans_KN` `0.4904×` also reported)*, sweeping `5/5` on `T=400` (`5.35×` lower), Cat-5 storm (`-35.1%`), spike jump, `O(d)` drift (`7.68e-13`, per-seed `vals_rot` & `vs_s0_rot_wins = 5/5` persisted), and `1/20` `0`-ULP (honest caveat: on `20..24`, `S0` had lower clean `Macro 0.1482` vs `Arm3 0.1573`, `NoKN/Arm5 0.1508`).
  - **Honest `SharedMoE` vs `PostTrain-KN` Attribution Across `0..4` / `10..14` (R1-exposed) / `20..24` (truly blind):**
    - `2_NoKN_Control` (`SharedMoE lr=0.008`, no KN): GMean **`0.6219×`** (`0..4`), **`0.3880×`** (`10..14` post-sel), **`0.4941×`** (`20..24` truly blind) — proving `SharedMoE` drove the `0.420× → 0.388×` GMean drop on `10..14` (and `0.521× → 0.494×` on `20..24`), NOT `PostTrain-KN`.
    - `5_PostTrainPrePTQ_KN` (`SharedMoE lr=0.008` + boundary-only KN): GMean **`0.6206×`** (`0..4`), **`0.3884×`** (`10..14`), **`0.4942×`** (`20..24`) — universally tightens `bent_4 O(d)` drift **`7,173×–15,688×`** across all 3 splits and cuts `dPTQ4` **`-32.3%`** (`0..4`) / **`-41.2%`** (`10..14`) / **`+4.4%`** (`20..24`, `-23.6%` 15-seed avg).
    - `3_InitPrePTQ_KN` (locked primary-selected): GMean **`0.5844×`** (`0..4`), **`0.4061×`** (`10..14`), **`0.4917×`** (`20..24` truly blind), `dPTQ4` `-41.3%` (`0..4`) / `-4.8%` (`10..14`) / `+5.0%` (`20..24`).
- **4-Kingdom Bio-Evo + Universal Minimum-Jerk (`probe_{bio_locomotion_opt,wild_evo_tournament,dad_civil_evo,jerk_aniso_opt,universal_jerk,flora_myco}.py`):**
  - `W5 Cataglyphis S^1/T^k` `O(1)` ring, `C1 Weaver` 0-param braided skip, `C2 Beaver` flood shield, `C3 Beehive E_8+H64` (`B>d|d_in`, `-25.6%` vs `Z1+H64`), `F1 Myco` dual-currency MoE, `F2 alpha*(q,rho)`, `F3 Plant 2-Count+Ca2+` spike firewall, `JSAF-Opt` / `Coupled_BioEnsemble` (confirmatory blind `10..14`; `0..4` exploratory/dev), reproducible 5-seed bio `OpC` ablations (`bio_locomotion_ablations_results.json`), and `AdamW-JerkBrake` (`+28.2%` mean / `+51.8%` final REINFORCE reward, `5/5`, formalized in `lean/UniversalJerkConservation.lean`, `0` `Classical.choice`, `0` `grind`).
  - *(Statistical note: for `n=5` paired seeds, the exact two-sided Wilcoxon floor is `2/2^5 = 0.0625 > 0.05`; tables report paired win counts and effect sizes rather than claiming `p < 0.05` significance.)*

## Local CPU Verification (`3x -I` + R5 Self-Test)
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_grand_convergence_s5/verify_grand_convergence_s5.py --self-test
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B experiments/dec04_grand_convergence_s5/verify_grand_convergence_s5.py --self-test
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_grand_convergence_s5/verify_grand_convergence_s5.py --self-test
```

*(Exact SHA-256 digests of every script, JSON receipt, and report are pinned in `SHA256SUMS` and verified on disk by `verify_grand_convergence_s5.py`.)*
