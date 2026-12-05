# Dec-05 `OrthTriad` Runtime Multi-Agent Safety Engine + `P441` Cascade + `P440` 2-Way Dyadic CI (`wc-opti`)

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Production-grade stdlib-only exact-integer/rational runtime safety engine ([`src/wc_opti/orthtriad_qsi_gate.py`](../../src/wc_opti/orthtriad_qsi_gate.py)) verified across 9 operational/safety suites + 25 domain-valid `R5` negative controls (`11/11` pytest, `3x -I` bit-exact, `0` bare asserts, `0` floats / `0` `ast.Div` in P440 exact-`Q`, `$0.00` CPU-only).

## Architecture Wired into `wc-opti`

1. **Exact-Integer `DetReduce` Multi-Channel Gershgorin QSI (`d = 4`):** Full-rank orthogonal channels (`text`, `schema`, `timing`, `shared_mem`) with certified Gershgorin/Farkas barrier (`rho_inf = 4/7 < 1`, `min_slack = 12 > 0`), `0`-bit permutation/Split-K drift across `16` permutations x `5` Split-K trees, and fail-closed `ERR_RANK_DEFICIENT_CHANNEL` blocking `HB-2 T1` single-channel evasion.
2. **Orthogonal Internal/Bus Split (`DI-1` & `K4` Kill Guards):** Enforces exact `bleed_lambda == 0/1`, intra-agent Riccati `G_3(3/5) = 49/25 <= 2` (`P437`), and fail-closed rejection of MoE simplex (`ERR_K4_MOE_SIMPLEX_PROHIBITED`) or intra-agent `K=2` loop (`ERR_DI1_INTRA_LOOP_PROHIBITED`) attachment.
3. **Pre-Quench Exogenous `Phasic D³` Tap (`DI-2` Guard):** Reads raw pre-quench ingress telemetry before QSI enzymatic attenuation (`1`-step switch latency vs `1/5`-attenuated post-quench blindness; rejects `post_quench` fail-closed).
4. **Cumulative Anchor Rollback (`#6464` `ker(Δ³) = deg ≤ 2` Closure):** `AnchorCheckpointManager` enforces exact cumulative `L1`/`Linf` drift caps + periodic golden-anchor probes with bit-exact atomic rollback (`CausalEndocrineGate.atomic_rollback_exact_z`).
5. **Zone-A / Zone-B Provenance Airlock:** `O_NOFOLLOW` regular-file ingestion (`<= 10 MiB`), hidden-Unicode (`Cf`/`Mn`/`Mc`/`Me`/`U+034F`/`U+2800`) rejection, active PDF payload (`/JavaScript`, `/OpenAction`, `/EmbeddedFile`) blocking, and SHA-256-pinned `ZoneAirlockReceipt` verification.
6. **`P441` 3-Stage `PacedWhiteCircleGate` Cascade:** Exact-`Fraction` token bucket enforcing `<= 5.0 ev/s` (`#327`), `40/3 = 13.33x` conservative floor stretch (`66.67 rollouts/s` max), mandatory explicit `policy_ids` / `inline_policies` (closing `policy_ids=[]` silent-pass catch), and `H4` zero-Claude model discipline.
7. **`P440` 2-Way Dyadic Anytime-Valid Stopping Gate (`DyadicTwoWayStoppingGate`, Match A Promoted):** Pure exact-`Q` Owen (2007) conservative pigeonhole 2-way variance (`v_2way = 119/2700`, `0/1` `A <-> B` swap diff) + exact-integer 2-way pigeonhole bootstrap + geometric alpha-spending (`alpha_k = alpha / 2^k`, `0` floats, `0` `ast.Div`). Bounds `1:16` asymmetric false-safe error from **`13/30 = 43.33%` (naive 1-way) -> `11/600 = 1.83%`** (`98.17%` coverage, `15/15` blind wins) while preserving `<= 5.0 ev/s` pacing, explicit `policy_ids`, `100%` safe power (`600/600`), and **`75%` (`1439/1920 = 74.95%` empirical, `3/4` max = `4x`)** additional API savings -> **`160/3 = 53.33x`** stacked `P441 x P440` matched-safe effective multiplier (`$18,400.00` equiv on `$345` planned HALO spend).

## Reproducibility Commands (`3x -I` Bit-Exact)

```bash
PY="$HOME/.venvs/aletheia-gpu/bin/python3"
CUDA_VISIBLE_DEVICES="" "$PY" -I -B tests/test_orthtriad_qsi_gate.py -v
CUDA_VISIBLE_DEVICES="" "$PY" -I -B experiments/dec05_orthtriad_qsi_runtime/verify_orthtriad_runtime.py
CUDA_VISIBLE_DEVICES="" "$PY" -I -O -B experiments/dec05_orthtriad_qsi_runtime/verify_orthtriad_runtime.py
CUDA_VISIBLE_DEVICES="" "$PY" -I -B -W error experiments/dec05_orthtriad_qsi_runtime/verify_orthtriad_runtime.py
```
