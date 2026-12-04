# ALETHEION SURGE Strike 1: Blackwell `sm_120` Silicon, `holoemit` PTX, Privileged Root `ncu`, & 3-Family 2026 Frontier Zero-Op Gauge Verification (`EXP-BREV-BLACKWELL-PTX`)

- **Experiment ID:** `EXP-BREV-BLACKWELL-PTX` (`ALETHEION SURGE Strike 1` — R1 Honest Offline Closure)
- **Date (UTC):** `2026-12-03`
- **Verdict:** **`PARTIAL_ARCHITECTURE_CONDITIONAL`** (`engineering_integrity_passed = true`; `overall_pass = false`; **`5/7` kill gates full `PASS` [`G1, G2, G4, G5, G6`]**, **`2/7` honest `PARTIAL` [`G3` `PARTIAL_TRITON_PTXAS_SM120A_MISMATCH`, `G7` `PARTIAL_ARCHITECTURE_CONDITIONAL`]**; **`Law-4 Novelty: N1`**)
- **Canonical Study Directory:** `$HOME/Projects/expedition/studies/brev_blackwell_ptx/` (`62` regular files: `61` pinned artifacts + `SHA256SUMS`; `WEIGHTS=0`, `ELF=0`, `PYCACHE=0`; this report resides at `$HOME/Projects/expedition/verification/reports/BREV_BLACKWELL_PTX_REPORT.md` outside the study directory and is pinned by SHA-256 in `verification/AUDIT_LOG.md`)
- **Machine Verdict Receipt:** `$HOME/Projects/expedition/studies/brev_blackwell_ptx/STAGE1_VERDICT.json` (`schema: brev_blackwell_ptx_verdict.v2`, `sha256:e1903a5747bd3f866b14b184816c8ec004f81f040fdc71293d4b29e5a808c18a`)
- **Local Verification Gates (`CUDA_VISIBLE_DEVICES=""`, `0` local GPU, `$0.00` extra Brev spend):** `3x -I -B` bit-identical verifier (`-I -B`, `-I -O -B`, `-I -B -W error`) + strict `--check` parity + `10/10` unit tests (`3x -I -B`, `0` bare `assert`s); `aletheia mutate` **`196/196` (`100.0%`, `0` survivors, `truncated=False`, `132` covered guard lines `L94..L1158`)** under both default mode and `--guards require_ok`; `aletheia audit-check --safety-scan --include-host-hygiene` **`PASS` (`0` findings)**.

---

## 1. Executive Summary & Hardware / Budget Ground Truth

This study executes **real Blackwell `sm_120` silicon verification** on an AWS `g7e.2xlarge` NVIDIA Brev host equipped with a single **`NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB` GDDR7, `cc=12.0` / `sm_120`, `600.00 W` TDP, driver `595.112.07`, CUDA `13.2` `ptxas`/`cuobjdump`, Nsight Compute `2026.1.0`, PyTorch `2.11.0+cu128`, Triton `3.6.0`, `transformers 5.25.1`)**, strictly inside the `$12.00` hard budget cap and with verified zero-instance teardown (`BREV_INSTANCES=0`). *(Note: `results/cuda_tools.txt` records `ptxas`, `cuobjdump`, and `ncu`; `nvdisasm` is not recorded in `cuda_tools.txt` and was not invoked.)*

### 1.1 Cloud Provisioning, Exact Wall Time, & Mandatory Teardown Proof

| Field | Verified Measurement | Artifact Receipt & Provenance Scope |
|---|---|---|
| **GPU Ground Truth** | `NVIDIA RTX PRO 6000 Blackwell Server Edition`, `cc=12.0`, `97,887 MiB`, `600.00 W`, driver `595.112.07` | `results/gpu_summary.csv`, `results/nvidia_smi_q.txt`, `results/env_versions.txt` (verified in `G1`) |
| **Provider / Org / Instance** | NVIDIA Brev (org `aska`), AWS `g7e.2xlarge`, `1.7 TB` NVMe scratch at `/opt/dlami/nvme` | Disk/RAM receipted in `results/disk_before.txt`, `results/ram_info.txt`; instance label `brev-blackwell-ptx-s1` (`sc2tmycj0`) and hourly rate `$4.035744/hr` are **declared deployment metadata** (no Brev describe/billing API JSON archived on disk) |
| **Provision Start / Ready (UTC)** | `2026-12-03T22:19:04Z` (`1796336344`) / `2026-12-03T22:24:15Z` (`1796336655`) | `brev_provision_start.txt`, `brev_provision_ready.txt` (ISO == epoch verified in `G1`) |
| **Setup + GPU Workload Window (UTC)** | `2026-12-03T22:36:45Z` -> `2026-12-03T23:16:25Z` (**`2,380 s` setup + workload**, incl. `apt-get`/`uv` env setup at `run_all_blackwell.sh:21-46`) | `results/start_utc.txt`, `results/end_utc.txt` (verified in `G1`) |
| **Delete Issued / Done (UTC)** | `2026-12-03T23:16:55Z` (`1796339815`) / `2026-12-03T23:17:12Z` (`1796339832`) | `brev_delete_start.txt`, `brev_delete_done.txt` (ISO == epoch verified in `G1`) |
| **Billable Wall & Computed Spend** | **`3,471 s` (`57.85 min`) = `$3.8911`** to delete (`3,488 s` / `58.13 min` = **`$3.9102`** to teardown confirmation at declared `$4.035744/hr`; **`<= $12.00` cap**) | `STAGE1_VERDICT.json` (`G1`) |
| **Post-Teardown Instance Check** | **`BREV_INSTANCES=0`** (`No instances in org aska`, `{"workspaces": null}`, verified `2026-12-03T23:26:09Z` + re-verified offline via live `brev ls`) | `brev_ls_post_delete_zero.txt` (verified in `G1`) |
| **Manifest & Host Hygiene** | Full `SHA256SUMS` **`61/61 OK` (`0` skipped files)** verified inside `G1`; `0` secrets/keys stored; `0` local GPU (`K-06`) | `SHA256SUMS`, `audit-check` `0` findings |

### 1.2 Honest Headline Summary (`5/7` Full `PASS`, `2/7` Honest `PARTIAL`)

1. **Arm A1 — `holoemit` PTX on Real Blackwell `sm_120` Silicon (`G2 PASS`):**
   - **Unmodified PTX** (`kernels/holoemit.ptx`, `4,463 B`, `sha256:725bbc64...`; external upstream cross-reference `Moissanite-Labs/holoemit@e0e843e3a118`, `0` `.lean` files or Lean build receipts bundled inside `studies/brev_blackwell_ptx/`) assembled cleanly with standalone `ptxas -arch=sm_120` (`rc=0`, `8/8/10` registers, `0 B` stack/spill, `LDL=0`, `STL=0`, `LOP3.LUT=21`, `ULOP3.LUT=9`, `POPC=6`, `UPOPC=4`, `120` SASS instructions) and executed with **`0` mismatches across `1,024` contiguous head/tail 16-bit inputs (`0..511` and `65,024..65,535`, skipping `512..65,023`; `3,072` kernel evaluations)**.
   - **Vectorized exact-body wrapper** (`holoemit_vec_sm_120.ptx`, `PTX 8.7`, `sm_120`, standalone `ptxas -arch=sm_120` `rc=0`, `12/14/12` registers, `0 B` stack/spill, `LDL=0/STL=0`, preserving all 3 Lean-emitted bodies verbatim as verified by `lean_body_sha256`) executed with **`0` mismatches across all `65,536` 16-bit inputs (`196,608` total evaluations)**, matching exact 64-bit FNV-1a digest **`efff5bc400f37d25`**.
2. **Arm A2 — Blackwell `sm_120` Fused Kernels, `ABBABAAB` Thue-Morse, & `20 Hz` NVML (`G3 PARTIAL_TRITON_PTXAS_SM120A_MISMATCH`, `G5 PASS`):**
   - Slot-median re-derived geomean speedups: `1.9278x` (`bf16_dstar_u64_vs_gsr64`), `1.7365x` (`bf16_dstar_u64_vs_unfused_u64`, unfused BF16 `d_b` vs fused FP32 `d_f`), `1.5326x` (`bf16_dstar_had163_vs_block16`, **cross-transform** `Had.16.3` vs `Walsh H_16`), and **`3.5806x`** (`f32_dstar_u64_vs_gsr64`, slot-median `3.580640` vs receipt rounded `3.580652 -> 3.5807x`; **includes unfused per-call `.to(torch.float32)` allocation/cast totaling `22 B/el` actual vs `14 B/el` logged in receipt**).
   - Quantizer microkernels (all `3/3` Thue-Morse & NVML gated): bit-exact `NVFP4_g16` (`0.0` max abs err via `tl.div_rn`; `17.5695x` / `21.6735x` speedup, `26.055x` / `20.141x` `tok/J`) and native `sm_120` CUDA `bw16_int_cvp_kernel` (`1.000000` exact `BW_16^int` membership, `1.490e-8` `sqdist` diff, `34.3239x` speedup, `37.560x` `tok/J`).
   - **Honest `G3` `PARTIAL` Disclosures:**
     - **Standalone `ptxas -arch=sm_120` Target Mismatch (`ptxas_rc = 255` on `5/5` Triton kernels):** Only `holoemit.ptx`, `holoemit_vec_sm_120.ptx`, and native CUDA `bw16_int_cvp_sm_120.ptx` passed standalone `ptxas -arch=sm_120` (`rc=0`). All `5/5` Triton `.ptx` files emitted `.target sm_120a`, causing `ptxas -arch=sm_120` to exit **`255`**; register/spill counts fell back to Triton `compiled.n_regs` / `n_spills`, while `cuobjdump` disassembled Triton's compiled cubin (`LDL=0/STL=0`) and root `ncu` independently confirmed `0` local spill requests.
     - **Receipted-Only `BW_16^int` Triton Discrepancy:** On `512 x 1024` (`32,768` 16D groups), `_triton_bw16_int_cvp_kernel` recorded scalar exact-membership rate **`0.999969` (`32,767/32,768`)** vs **`1.000000`** for native CUDA `bw16_int_cvp_kernel`. **No failing group index, 16D vector, thread-slice dump, isolation ablation, or PTX/SASS dump for `_triton_bw16_int_cvp_kernel` was archived on disk; root-cause localization remains unreceipted / open.**
   - All `38/38` Arm A2 `20 Hz` NVML records complete (`throttle_mask_or = 0`, **`37.0–51.0 C`**).
3. **Arm A3 — Privileged Root `ncu 2026.1.0` Blackwell Hardware Counters (`G4 PASS`):** All `8/8` kernels profiled under root `ncu` (`cc=12.0`, `0` local spill requests across `8/8`), peaking at **`1,463.94 GB/s` (`91.73%` peak GDDR7 DRAM)** on `_triton_nvfp4_g16_quant_dequant_kernel`, **`1,428.64–1,460.47 GB/s` (`89.55%–91.62%`)** on `3/3` `holoemit` kernels, and **`1,444.29 GB/s` (`90.50%`)** on FP32 `D*+U_64`.
4. **Arm B — 3-Family 2026 Frontier Quantization & Zero-Op `V -> O` Symmetry Breaking (`G6 PASS`, `G7 PARTIAL_ARCHITECTURE_CONDITIONAL`):**
   - Proved **live 3-way `V -> O` symmetry breaking** (`G6 PASS`) on `Ministral-3-14B` (`GL(128)`, `f64_err <= 8.53e-14`), `Qwen3.5-27B` (`Diag(256)` exact `<= 6.39e-14`; `O(256)` obstructed `14.07–71.17`, SQNR collapses to `-5.63 dB`), and `Gemma-4-31B-it` (`O(256)` invariant `0.039–0.125`; `Diag`/`GL` obstructed `48.28–134.75`), plus `10/10` MLP bilinear FP64 invariance (`4.44e-16..7.11e-14`, `16`-row FP64 subset).
   - Across `70` stratified real projections (`Part B1`), all **`9/9` model x quantizer rows** (`NVFP4_g16`, `INT4_g64`, `BW_16^int_g16`) pass strict ordering (`SIH-Col(k=4) > D*+U_64 > S14+U_64 > Id`), with `BW_16^int + SIH-Col(k=4)` reaching `26.8739 / 28.0403 / 30.0813 dB`.
   - **Honest Part B3 `PARTIAL` Outcome (`G7`):** On decoder-layer held-out WikiText-2 (`32x512`, `100%` `R5` negative-control separation across `3/3` families), `d_star_u64_zero_op_gauge` cuts excess NLL by **`-63.01%`** on `Qwen3.5-27B` (`NVFP4_g16`), **`-13.91%`** on `Qwen3.5-27B` (`INT4_g64`), and **`-83.72%`** on `Gemma-4-31B-it` (`INT4_g64`), **but regresses vs `baseline_id`** on `Ministral-3-14B` (`NVFP4_g16`: `+26.51%` excess NLL; `INT4_g64`: `+16.04%`) and `Gemma-4-31B-it` (`NVFP4_g16`: `+234.47%`). Furthermore, `bw16_g16__full_stack_bw16` trails `nvfp4_g16__baseline_id` on **`3/3` models** (confounded with `SIH-Col(k=4)` `sih=14/37` on `Ministral-3`/`Qwen3.5`; `sih=0` on `Gemma-4`), and Part B3's `full_stack_sih_col_sinkhorn` arm had a **dead Sinkhorn branch (`arm_b:1141`)**, executing `D*_down` bilinear + `V->O` gauge + `SIH-Col(k=4)` instead of Sinkhorn.

---

## 2. Arm A1 — `holoemit` PTX to Real Blackwell `sm_120` Silicon (`G2 PASS`)

### 2.1 Upstream PTX Provenance & Study Boundary (`0` Bundled Lean Files)

- **Input PTX Artifact (Verified in Study):** `$HOME/Projects/expedition/studies/brev_blackwell_ptx/kernels/holoemit.ptx` (`4,463 B`, `sha256:725bbc64eff05e9d0baa4a028752c4d4d00211be92b1ba26dabbf8c13d9395fc`), containing three 12-op bitwise-only `HoloIR` kernels: `holo_a16_folded_parity`, `holo_a16_syndrome`, and `holo_a16_secded_heal`.
- **External Upstream Cross-Reference Scope:** `kernels/holoemit.ptx` originates from external repository `Moissanite-Labs/holoemit@e0e843e3a118`. **Zero `.lean` source files, `lake build` logs, `leanchecker` logs, or `AxiomAudit` outputs are archived inside `studies/brev_blackwell_ptx/`**; accordingly, this study makes no self-contained Lean-build receipt claim and verifies strictly the archived `kernels/holoemit.ptx` SHA-256, verbatim 3-kernel body preservation in `holoemit_vec_sm_120.ptx`, Blackwell `sm_120` `ptxas`/SASS receipts, and live GPU execution parity against the independent Python bitwise reference specification.

### 2.2 Live Blackwell `sm_120` Compilation, SASS Disassembly, & Execution Parity

Receipt: `$HOME/Projects/expedition/studies/brev_blackwell_ptx/results/arm_a1_holoemit/holoemit_blackwell_receipt.json` (`sha256:9a8fda72d5ed2686b04bf2fcc129207ec88ce316f2ba423ee474ee87cb7f37e8`).

| Build Variant | PTX SHA-256 (prefix) | SASS SHA-256 (prefix) | Standalone `ptxas -arch=sm_120` | Entry Regs (`parity / synd / heal`) | Stack / Spill (`B`) | `LDL / STL` | `LOP3.LUT` / `ULOP3.LUT` | `POPC` / `UPOPC` | Total SASS Insns | Live Blackwell Parity |
|---|---|---|---|---|---|---|---|---|---|---|
| **Unmodified `holoemit.ptx`** (`sm_120`) | `725bbc64eff0...` | `d1db9e924e97...` | **`rc=0` PASS** | `8 / 8 / 10` | `0 / 0 / 0` | `0 / 0` | `21 / 9` | `6 / 4` | `120` | **`1,024` contiguous head/tail 16-bit words (`0..511`, `65,024..65,535`; skipping `512..65,023`; `3,072` evals): `0` mismatches** |
| **Vectorized Exact-Body PTX** (`holoemit_vec_sm_120.ptx`, `PTX 8.7`, `sm_120`, disjoint `%rv*`/`%rdv*`/`%pv*` wrapper preserving all 3 bodies byte-for-byte) | `015118ef6f75...` | `26a35886043f...` | **`rc=0` PASS** | `12 / 14 / 12` | `0 / 0 / 0` | `0 / 0` | `30 / 0` | `10 / 0` | `144` | **Exhaustive all `65,536` 16-bit words (`196,608` evals): `0` mismatches**, exact FNV-1a **`efff5bc400f37d25`** |

- **Exact Kernel Body Integrity (`3/3` Verified Against Disk PTX):** `verify_blackwell_study.py` extracts each of the 3 kernel bodies from `kernels/holoemit.ptx`, confirms exact SHA-256 match against `lean_body_sha256` (`folded_parity = 890fcb51...`, `syndrome = 078eaa83...`, `secded_heal = cd4dc003...`), and verifies verbatim substring presence in `holoemit_vec_sm_120.ptx`.
- **16M-Word Throughput (Host `perf_counter` L2-Warm Timing vs Cold-DRAM `ncu` Disclosure):** Over `16,777,216` words (`134,217,728 B` R+W), **host `time.perf_counter()` + `cuCtxSynchronize()` median repeat timings** (`30` repeats after `5` warmups in `holoemit_blackwell_harness.py:485-488`; **zero `cuEvent*` calls**) measured **`2,727.67 GB/s`** (`340.96 Gwords/s`, `0.04921 ms`) for `folded_parity`, **`2,735.12 GB/s`** (`341.89 Gwords/s`, `0.04907 ms`) for `syndrome`, and **`2,662.65 GB/s`** (`332.83 Gwords/s`, `0.05041 ms`) for `secded_heal`. Because repeated launches cycle inside Blackwell's L2 cache (and host timing includes driver sync), these exceed physical GDDR7 DRAM bandwidth; Section 4 reports the authoritative **cold-DRAM root `ncu`** roofline (**`1,428.64–1,460.47 GB/s` = `89.55%–91.62%` peak GDDR7 DRAM**).

### 2.3 Formal Scope Boundary

- `Moissanite-Labs/holoemit@e0e843e3a118` targets **12-op bitwise-only `HoloIR`** (32-bit `and`/`or`/`xor`/`shl`/`shr`/`popc`/`not`/`mov`, zero arithmetic, zero floating-point, zero warp-shuffle/shared-memory ops). It does **not** formally certify the floating-point Triton or CUDA kernels tested in Arm A2.
- Separate companion studies (`studies/mlabs_c3_c5_exact_bridge/`, `studies/holoemit_ir_lift/`) address higher IR tiers independently of this study's receipts. IEEE-754 FP32/BF16/FP4 RNE semantics and `BW_16^int` PTX certification remain an open engineering frontier (highlighted by the unlocalized `0.999969` vs `1.000000` `BW_16^int` Triton/CUDA discrepancy receipted in Arm A2).

---

## 3. Arm A2 — Blackwell `sm_120` Fused Kernels, Parity, `ptxas` Provenance, & `ABBABAAB` Thue-Morse (`G3 PARTIAL`)

Receipt: `$HOME/Projects/expedition/studies/brev_blackwell_ptx/results/arm_a2_kernels/arm_a_blackwell_kernels_receipt.json` (`sha256:83efae1fff215315210f3dd5cf7f52d28daaeaaefd3f96926b6f19ca184d198b`), with `.ptx` and `.sass.txt` dumps in `results/arm_a2_kernels/triton_sass/`.

### 3.1 Hardware-in-the-Loop Parity, Standalone `ptxas_rc = 255` Disclosure, & Receipted `BW_16^int` Discrepancy

| Kernel / Parity Test | Measured Error / Membership | Standalone `ptxas -arch=sm_120` | Regs / Spill / SASS Provenance | Engineering Note |
|---|---|---|---|---|
| `bf16_ortho_errors` (`U_64` & `Had.16.3`) | **`0.0` / `0.0`** | — | — | Exact BF16 orthogonality verified |
| `f32_ieee_dstar_had163` max abs err | **`0.0`** | **`rc=255`** (`.target sm_120a` mismatch) | `83` regs (`triton_n_regs`), `0` Triton spills; cubin SASS `LDL=0/STL=0`, `512` `FFMA` | Exact FP32 IEEE parity |
| `f32_ieee_dstar_u64` forward / roundtrip | **`1.907349e-6` / `1.907349e-6`** | **`rc=255`** (`.target sm_120a` mismatch) | `84` regs (`triton_n_regs`), `0` Triton spills; cubin SASS `LDL=0/STL=0`, `512` `FFMA` | Non-symmetric `Had.16.3` inverse passes `H16` |
| `bf16_io_dstar_{u64,had163}` vs FP32 ref | `0.019836` / `0.021636` | **`rc=255` / `rc=255`** (`.target sm_120a`) | `86 / 72` regs (`triton_n_regs`), `0` Triton spills; cubin SASS `LDL=0/STL=0`, `16` `HMMA` | Expected BF16 7-bit mantissa truncation |
| `nvfp4_g16` Triton vs PyTorch ref | **`0.0` (bit-exact)** | **`rc=255`** (`.target sm_120a` mismatch) | `21` regs (`triton_n_regs`), `0` Triton spills; cubin SASS `LDL=0/STL=0`, `248` insns | Uses `tl.div_rn` for IEEE round-to-nearest |
| `_triton_bw16_int_cvp_kernel` diagnostic (Triton `3.6.0` on `sm_120`) | **`0.999969` (`32,767/32,768` groups) — DISCREPANCY** | *Not audited* | **Zero PTX/SASS archived** | **Receipted scalar only:** 1 of `32,768` 16D groups failed exact `BW_16^int` membership; failing index, output vector, isolation ablation, and PTX/SASS were **not archived** (root-cause localization is unreceipted / open) |
| `bw16_int_cvp_kernel` (native `sm_120` CUDA replacement) | **`1.000000` (`100%`) membership**, `1.490116e-8` `sqdist` max diff (`0.14789` tie-break $L_\infty$) | **`rc=0` PASS** | `96` regs (`ptxas`), `0 B` spill, `128 B` static local array stack (`LDL=6, STL=9`), `952` insns | Exact `r_lat = 7 * 2^0.75 = 11.772549813552003f`; `0` `ncu` local spilling requests |

**Explicit `ptxas_rc = 255` Provenance Disclosure (`G3 PARTIAL`):** In `remote/arm_a_blackwell_kernels.py:694`, standalone `ptxas -arch=sm_120 -v` failed with **`ptxas_rc = 255`** on all `5/5` Triton `.ptx` files (`dstar_had163_bf16`, `dstar_had163_f32`, `dstar_u64_bf16`, `dstar_u64_f32`, `nvfp4_g16`) because Triton `3.6.0` emitted `.target sm_120a` (which requires `-arch=sm_120a`). Consequently, the receipt's `ptxas_registers` (`72/83/86/84/21`) came from Triton's `compiled.n_regs` fallback and `ptxas_stack_bytes`/`spill_*` defaulted to `0` on regex non-match, while `cuobjdump --dump-sass` disassembled Triton's own compiled cubin (`LDL=0`, `STL=0` across `5/5`) and root `ncu` independently confirmed `0` local spilling requests on `5/5` (Section 4). Only `holoemit.ptx`, `holoemit_vec_sm_120.ptx`, and CUDA `bw16_int_cvp_sm_120.ptx` passed standalone `ptxas -arch=sm_120` (`rc=0`). Because `5/5` Triton PTX files did not pass standalone `ptxas -arch=sm_120`, `G3` is honestly scored **`PARTIAL_TRITON_PTXAS_SM120A_MISMATCH`** (`pass = false`, `kernel_parity_and_thue_morse_pass = true`).

### 3.2 `ABBABAAB` Thue-Morse Timing & `20 Hz` NVML Energy Telemetry (`38/38` Complete, `0` Throttles)

All `19` paired benchmarks (`16` fused rotation/scale + `3` quantizers = `38` NVML streams, **all `19/19` Thue-Morse + speedup + NVML gated in `verify_blackwell_study.py`**) used the 8-slot Thue-Morse schedule `ABBABAAB` (`linear_moment_diff = 0`, `quadratic_moment_diff = 0`) and sustained `2.150–2.162 s` `20 Hz` NVML sampling (`43–44` samples/stream, `poll_fail = 0`, `thr_fail = 0`, **`throttle_mask_or = 0` on all `38/38` records**, peak GPU temperature **`37.0–51.0 C`**).

#### Geomean Speedups Across All `4` Shapes (`{2048, 8192} x {5120, 14336}`)

| Benchmark Pair (With Exact Baseline Disclosures) | Slot-Median Geomean Speedup | `2048x5120` | `2048x14336` | `8192x5120` | `8192x14336` | `tok/J` Ratio Range (Fused / Ref) |
|---|---|---|---|---|---|---|
| **`bf16_dstar_u64_vs_gsr64`** | **`1.9278x`** | `1.5540x` | `3.2018x` | `1.6464x` | `1.6860x` | **`1.995x – 4.411x`** |
| **`bf16_dstar_u64_vs_unfused_u64`** *(same-op `U_64`; unfused uses BF16 `d_b` vs fused FP32 `d_f`)* | **`1.7365x`** | `1.2322x` | `2.6968x` | `1.6361x` | `1.6726x` | **`1.919x – 3.844x`** |
| **`bf16_dstar_had163_vs_block16`** *(**cross-transform:** fused `Had.16.3` vs unfused `Walsh H_16`)* | **`1.5326x`** | `1.0119x` | `2.4502x` | `1.2636x` | `1.7610x` | **`1.529x – 3.633x`** |
| **`f32_dstar_u64_vs_gsr64`** *(**includes unfused BF16->FP32 alloc/cast:** `22 B/el` true vs `14 B/el` logged)* | **`3.5806x`** *(receipt rounded: `3.5807x`)* | `3.9224x` | `3.4089x` | `3.4597x` | `3.5534x` | **`3.516x – 6.717x`** |

- **FP32 Cast & Bandwidth Disclosure:** In `remote/arm_a_blackwell_kernels.py:1171`, `unfused_gsr64_f32` executes `torch.mul(x_b.to(torch.float32), d_f, out=tmp_f)` inside the timed closure, allocating and reading/writing a fresh FP32 buffer (`2 B` read + `4 B` write + `4 B` read + `4 B` write + `4 B` read + `4 B` write = **`22 B/el`**, not the `14 B/el` logged in `rw_bytes_unfused`). Re-evaluated at `22 B/el` using slot medians, unfused effective bandwidth is **`1,713.77 GB/s`** (`2048x5120`, L2-warm), **`1,436.17 GB/s`** (`2048x14336`, vs `913.93 GB/s` logged at `14 B/el`), **`1,446.07 GB/s`** (`8192x5120`), and **`1,455.72 GB/s`** (`8192x14336`) — ~90–91% of GDDR7 roofline. Thus `3.5806x` reflects collapsing `22 B/el` (cast+scale+matmul) into `6 B/el` (fused BF16->FP32 register cast + scale + `U_64`), not pre-cast FP32 fusion alone.
- **1-ULP Geomean Precision Note:** Re-deriving from raw `slot_median_ms` gives `3.580640 -> 3.5806x` (`STAGE1_VERDICT.json`), whereas taking the geomean of the 4 rounded per-shape `speedup_x` values (`3.9224, 3.4089, 3.4597, 3.5534`) gives `3.580652 -> 3.5807x` (`arm_a_blackwell_kernels_receipt.json:1361`).
- **Cross-Transform & Scale-Precision Disclosures:** `bf16_dstar_had163_vs_block16` passes `walsh16_t_bf16` (`build_walsh_np(16)`) to the unfused block-16 kernel (`arm_a:1162`) and `h16_t_bf16` (`build_had163_np()`) to the fused kernel (`arm_a:1167`) — both are dense `16x16` BF16 transforms with identical FLOPs/memory layout, but distinct orthogonal matrices. In `bf16_dstar_u64_vs_unfused_u64`, unfused uses BF16 scale `d_b` (`arm_a:1150`) whereas fused uses FP32 `d_f` (`arm_a:1155`).

#### Quantizer Microkernels (`NVFP4_g16` Triton & `BW_16^int` Native `sm_120` CUDA)

| Kernel & Shape | Fused Median (`ms`) | Ref Median (`ms`) | Speedup | Fused BW (`GB/s`) | Fused `tok/J` (`W`) | Ref `tok/J` (`W`) | `tok/J` Gain | `throttle_mask_or` |
|---|---|---|---|---|---|---|---|---|
| **`nvfp4_g16` (`2048x5120`)** | `0.03679` | `0.64643` | **`17.5695x`** | `2,279.98` *(L2-warm)* | `222,030` (`410.4 W`) | `8,522` (`377.8 W`) | **`26.055x`** | `0 / 0` |
| **`nvfp4_g16` (`8192x14336`)** | `0.65662` | `14.23123` | **`21.6735x`** | **`1,430.85`** *(cold DRAM)* | `36,331` (`351.5 W`) | `1,804` (`318.9 W`) | **`20.141x`** | `0 / 0` |
| **`bw16_int_cuda` (`2048x5120`)** | `0.75858` | `26.03754` | **`34.3239x`** | `110.58` *(compute/L2 CVP)* | **`8,816.1`** (`315.5 W`) | `234.7` (`335.1 W`) | **`37.560x`** | `0 / 0` |

*NVML Disclaimer (from receipt): Energy readings are not guaranteed to be consistent across runs due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*

---

## 4. Arm A3 — Privileged Root `ncu 2026.1.0` Blackwell `sm_120` Hardware Counters (`8/8` Kernels, `G4 PASS`)

Every kernel was profiled under privileged root `ncu` (`NVIDIA Nsight Compute 2026.1.0.0`, build `37166530`, `cc=12.0`, default cache-flush replay) with raw CSV receipts archived in `$HOME/Projects/expedition/studies/brev_blackwell_ptx/results/ncu/*.csv`.

| Kernel (`ncu` CSV) | Duration (`us`) | Cold DRAM BW (`GB/s`) | DRAM % Peak | Mem % Peak | Compute SM % | Regs/Thr | Theo / Ach Occ (%) | L2 Hit (%) | CPI (cyc) | Dominant Hardware Stall (`ncu` CPIStall) | Local Spill Reqs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **`_triton_nvfp4_g16_quant_dequant_kernel`** | `606.75` | **`1,463.94`** | **`91.73%`** | `91.73%` | `21.23%` | `21` | `100.0 / 91.72` | `0.61%` | `51.26` | `45.5` cyc L1TEX long scoreboard (DRAM-bound) | **`0`** |
| **`holo_a16_folded_parity_vec`** | `58.11` | **`1,460.47`** | **`91.62%`** | `91.62%` | `20.82%` | `16` | `100.0 / 78.90` | `0.24%` | `76.06` | `65.9` cyc L1TEX long scoreboard (DRAM-bound) | **`0`** |
| **`holo_a16_syndrome_vec`** | `58.53` | **`1,447.24`** | **`90.76%`** | `90.76%` | `20.81%` | `16` | `100.0 / 78.49` | `0.26%` | `45.55` | `37.3` cyc L1TEX long scoreboard (DRAM-bound) | **`0`** |
| **`_triton_fused_scale_rot64_f32_kernel` (`D*+U_64`)** | `432.61` | **`1,444.29`** | **`90.50%`** | `90.50%` | `17.55%` | `84` | `41.67 / 39.21` | `30.46%` | `30.47` | `9.9` cyc L1TEX long scoreboard (DRAM-bound) | **`0`** |
| **`holo_a16_secded_heal_vec`** | `59.33` | **`1,428.64`** | **`89.55%`** | `89.55%` | `25.81%` | `16` | `100.0 / 79.31` | `0.24%` | `32.04` | `25.4` cyc L1TEX long scoreboard (DRAM-bound) | **`0`** |
| **`_triton_fused_scale_rot64_bf16_kernel` (`D*+Had.16.3`)** | `337.76` | **`1,257.39`** | **`78.79%`** | `78.79%` | `6.77%` | `72` | `58.33 / 56.45` | `39.10%` | `135.97` | `50.5` cyc MIO instruction queue | **`0`** |
| **`_triton_fused_scale_rot64_bf16_kernel` (`D*+U_64`)** | `349.89` | **`1,212.48`** | **`75.98%`** | `75.98%` | `6.49%` | `86` | `41.67 / 40.59` | `38.57%` | `69.71` | `51.4` cyc L1TEX long scoreboard (`73.7%` CPI) | **`0`** |
| **`bw16_int_cvp_kernel`** *(native `sm_120` CUDA)* | `857.70` | `67.06` | `4.20%` | **`86.90%`** | `12.05%` | `96` | `41.67 / 38.71` | **`97.28%`** | `37.10` | `23.4` cyc LG memory queue (L1/L2-resident CVP) | **`0`** |

**Roofline Synthesis:** Five of the eight kernels (`holoemit` `3/3`, `NVFP4_g16`, FP32 `D*+U_64`) sit at **`89.55%–91.73%` of physical Blackwell GDDR7 DRAM roofline** (`1,428.64–1,463.94 GB/s`) with `0` local spilling requests and `32.0` active threads/warp (`28.61` active threads/warp on `bw16_int_cvp_kernel`). On BF16 `D*+U_64` (`86` regs, `40.59%` occ, `75.98%` DRAM) vs FP32 `D*+U_64` (`84` regs, `90.50%` DRAM), `ncu` pinpoints register pressure (`86 -> <=64`) and global-load latency hiding as the remaining bottleneck.

---

## 5. Arm B — 3-Family 2026 Frontier Quantization & Live 3-Way Zero-Op `V -> O` Symmetry Breaking (`G6 PASS`, `G7 PARTIAL`)

We evaluated **three distinct modern 2026 frontier architectures** fitting natively inside the `96 GB` Blackwell RTX PRO 6000 (`100%` real weights, zero synthetic proxies, `0` train/test overlap on held-out WikiText-2):

| Model Family (`hf_id`) | Architecture & Layer Count | BF16 VRAM (`GB`) | Teardown VRAM (`MiB`) | Exact `V -> O` Gauge Class | Exact `up -> down` Class |
|---|---|---:|---:|---|---|
| **`mistralai/Ministral-3-14B-Instruct-2512-BF16`** | `40L` standard GQA (`32Q/8KV`, `d_h=128`) | `27.89` | `11,260.12` | **`GL(128)`** (`40/40` unobstructed) | Bilinear `Diag` (`40/40`) |
| **`Qwen/Qwen3.5-27B`** | `64L` hybrid (`48` Gated DeltaNet + `16` output-gated full attn, `d_h=256`) | `53.79` | `14,105.17` | **`Diag(256)`** (`16/16`; `O(256)` obstructed by `sigmoid(gate)`) + `48` DeltaNet | Bilinear `Diag` (`64/64`) |
| **`google/gemma-4-31B-it`** | `60L` hybrid sliding/global (`50` `v_proj` + `10` `k_eq_v`, `60` `v_norm`, `d_h=256/512`) | `62.55` | `14,552.21` | **`O(d_h)`** (`50/60`; non-orth `D`/`GL` obstructed by `v_norm`) + `10` `k_eq_v` | Bilinear `Diag` (`60/60`) |

### 5.1 Part B1 — Stratified Per-Layer Net SQNR (`70` Real Projections Total; `9/9` Rows Gated)

Mean net SQNR (`dB`, penalizing auxiliary side-information bits; `21` projs on `Ministral-3-14B`, `29` projs incl. DeltaNet on `Qwen3.5-27B`, `20` projs on `Gemma-4-31B-it`):

| Model (`N` projs) | Quantizer | `Id` | `S14+U_64` | `D*+U_64` | `SIH-Col(k=1)` | **`SIH-Col(k=4)`** | `R5 Shuf Cal` | `R5 Wrong Inv` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Ministral-3-14B`** (`21`) | `NVFP4_g16` | `23.4731` | `24.9066` | `25.0477` | `25.1382` | **`25.2889`** | `21.8782` | `1.7108` |
| | `INT4_g64` | `21.7379` | `24.2358` | `24.3069` | `24.3253` | **`24.3594`** | — | — |
| | **`BW_16^int_g16`** | `24.1517` | `26.7284` | `26.7958` | `26.8259` | **`26.8739`** | — | — |
| **`Qwen3.5-27B`** (`29`) | `NVFP4_g16` | `23.5590` | `26.0409` | `26.1369` | `26.4302` | **`26.4938`** | `21.9845` | `1.9244` |
| | `INT4_g64` | `21.5239` | `25.3340` | `25.4250` | `25.5100` | **`25.5276`** | — | — |
| | **`BW_16^int_g16`** | `23.5091` | `27.8244` | `27.9268` | `28.0332` | **`28.0403`** | — | — |
| **`Gemma-4-31B-it`** (`20`) | `NVFP4_g16` | `25.8317` | `28.1326` | `28.2389` | `28.3229` | **`28.3828`** | `21.4755` | `3.2191` |
| | `INT4_g64` | `23.5315` | `27.5134` | `27.5881` | `27.6179` | **`27.6183`** | — | — |
| | **`BW_16^int_g16`** | `26.1317` | `29.9642` | `30.0348` | `30.0600` | **`30.0813`** | — | — |

Across all `3` families and all `3` quantizers (`9/9` rows, all programmatically gated in `verify_blackwell_study.py`), `SIH-Col(k=4) > D*+U_64 > S14+U_64 > Id`, `BW_16^int` beats `NVFP4_g16` by `+1.75 to +1.80 dB` at `D*+U_64` (`+1.55 to +1.70 dB` at `SIH-Col(k=4)`), and both `R5` controls collapse decisively.

### 5.2 Part B2 — Live Proof of 3-Way Zero-Op `V -> O` Symmetry Breaking & Exact `up -> down` Invariance (`G6 PASS`)

*(Scope Disclosure: Part B2 FP64 pre-quant equivalence checks evaluate `16`-row activation subsets [`arm_b:785, 915`], whereas FP32/SQNR checks use the full eval activations. Part B2 `sig_v` is measured on `16` synthetic calibration prompts post-`v_norm`/post-`gate` [`arm_b:874-880`], whereas Part B3 `v_out_sq_mean` hooks raw `v_proj` outputs on `32x512` WikiText-2 train calibration chunks [`arm_b:1030-1033`].)*

#### A. Live `V -> O` Attention Gauge Classification (`0` Extra Runtime Ops)

| Model & Layer (`d_h`) | Predicted Class | Active Group FP64 Max Err (`16`-row) | `Diag` FP32 Err | `O(d_h)` (`QuaRot R_2`) FP32 Err | `GL(d_h)` FP32 Err | `R5` GQA Rigidity Err | `NVFP4` SQNR (`Id` / `Diag` / `O(d_h)` / `GL(d_h)`) |
|---|---|---:|---:|---:|---:|---:|---|
| `Ministral-3-14B` `L2` (`128`) | **`GL(128)`** | **`2.998e-15`** | `8.941e-7` | `1.669e-6` | `1.818e-6` | `0.489` | `17.07 / 17.09 / 16.83 / 16.65 dB` |
| `Ministral-3-14B` `L19` (`128`) | **`GL(128)`** | **`1.865e-14`** | `1.335e-5` | `2.432e-5` | `2.146e-5` | `1.746` | `16.55 / 16.64 / 16.56 / 16.62 dB` |
| `Ministral-3-14B` `L37` (`128`) | **`GL(128)`** | **`8.527e-14`** | `1.335e-5` | `3.052e-5` | `3.433e-5` | `3.989` | `17.50 / 17.53 / 17.44 / 17.46 dB` |
| `Qwen3.5-27B` `L3` (`256`) | **`Diag(256)`** | **`7.105e-15`** | **`5.722e-6`** | **`14.073` (OBSTRUCTED)** | **`14.331` (OBSTRUCTED)** | `1.412` | `27.65 /` **`28.74`** `/ 4.85 / 4.69 dB` |
| `Qwen3.5-27B` `L31` (`256`) | **`Diag(256)`** | **`8.882e-15`** | **`5.245e-6`** | **`17.613` (OBSTRUCTED)** | **`17.484` (OBSTRUCTED)** | `2.202` | `16.78 /` **`16.95`** `/ 1.29 / 1.32 dB` |
| `Qwen3.5-27B` `L63` (`256`) | **`Diag(256)`** | **`6.395e-14`** | **`3.815e-5`** | **`71.172` (OBSTRUCTED)** | **`71.095` (OBSTRUCTED)** | `6.870` | `19.61 /` **`19.97`** `/ -5.63 / -5.36 dB` |
| `Gemma-4-31B-it` `L2` (`256`) | **`O(256)`** | *(eps-scaled `v_norm`)* | **`134.748` (OBSTRUCTED)** | **`0.125` (INVARIANT)** | **`134.687` (OBSTRUCTED)** | `8.842` | `30.45 / 11.38 /` **`30.30`** `/ 11.44 dB` |
| `Gemma-4-31B-it` `L57` (`256`) | **`O(256)`** | *(eps-scaled `v_norm`)* | **`48.279` (OBSTRUCTED)** | **`0.039` (INVARIANT)** | **`48.260` (OBSTRUCTED)** | `4.359` | `17.94 / 9.39 /` **`17.21`** `/ 9.38 dB` |

*(Gemma-4 `L29` `d_h=512` is verified `k_eq_v_no_v_proj` and Qwen3.5 `L2` is verified `linear_attn_deltanet`, both automatically classified and skipped by the architecture-aware gauge dispatcher.)*

#### B. Live `up -> down` Bilinear Zero-Op Invariance (`0` Extra Runtime Ops)

- Exact FP64 pre-quant invariance (`16`-row subset) holds to **`4.44e-16 .. 7.11e-14`** across all `10/10` probed MLP blocks (`Ministral-3-14B` `<= 8.88e-15`, `Qwen3.5-27B` `<= 4.26e-14`, `Gemma-4-31B-it` `<= 7.11e-14`).
- Pure zero-op `D*_down` bilinear folding delivers large `NVFP4_g16` block SQNR boosts (`Gemma-4 L2`: `24.85 -> 28.91 dB`, `Gemma-4 L57`: `25.42 -> 28.05 dB`, `Qwen3.5 L63`: `22.43 -> 24.34 dB`), and `d_star_u64_plus_gfb_zero_down_scale` matches `d_star_u64_r05` **within `<= 0.0002 dB` across all `10/10` probed MLP blocks** (`0.0000 dB` on all `4` `Qwen3.5` blocks, `0.0000–0.0001 dB` on `Ministral-3`, and `0.0002 dB` on `Gemma-4 L2` [`29.7654` vs `29.7656`] and `L57` [`28.4754` vs `28.4756`]) while eliminating online `down_proj` scaling.
- **Part B2 Negative Result on `W_up`-Only Power-Sinkhorn Folding (Strictly Scoped to Part B2):** In Part B2 (`arm_b:820-831`), `W_up`-only Power-Sinkhorn folding (`full_stack_sih_col_sinkhorn_gfb`) genuinely degraded MLP block SQNR in outlier layers (`Qwen3.5 L63`: `24.99 -> 8.74 dB`, `Gemma-4 L57`: `28.48 -> 12.57 dB`, `Ministral-3 L37`: `20.75 -> 17.13 dB`). *(Note: as disclosed in §5.3 below, Power-Sinkhorn was NOT executed in Part B3 due to a dead `if` branch at `arm_b:1141`, so this Part B2 result does NOT explain Part B3 `full_stack_sih_col_sinkhorn`.)*

### 5.3 Part B3 — Decoder-Layer Held-Out WikiText-2 (`32x512`) & `20 Hz` NVML (`21/21` Complete, `G7 PARTIAL`)

**Mandatory Methodological, Telemetry, & Code-Path Disclosures:**
1. **Decoder-Layer Fake-Quant Scope:** Part B3 quantizes **decoder-layer `self_attn` / `linear_attn` / `mlp` linear projections** discovered by `discover_layer_linears(lay)`, leaving `embed_tokens`, `lm_head`, normalization layers, and non-decoder modules in BF16. Because quantized weights are dequantized into BF16 storage for numerical NLL evaluation, Part B3 `tok/s` and `tok/J` reflect Blackwell BF16 execution, not packed native FP4 GEMM throughput.
2. **`NVML_SW_POWER_CAP` (`throttle_mask_or = 4`) & `Ministral-3-14B` `40.74%` NVML Padding:** All `21/21` Part B3 NVML records are complete (`poll_fail = 0`, `thr_fail = 0`, `0` hardware/thermal throttles, `50.0–54.0 C`) with `throttle_mask_or = 4` (`NVML_SW_POWER_CAP`, `527.9–575.9 W` vs `600.0 W` TDP). On **`Ministral-3-14B`**, the single-pass test evaluation (`16,352` tokens, `16` batches) completed in `1.323–1.326 s < 2.15 s`, so `arm_b:405-412` appended `11` repeated first-batch passes (`nvml.steps = 27`, `nvml.total_tokens = 27,594`, **`40.74%` padding**); clean eval `tok/s` (`12,326 tok/s`, `16,352` tokens) and padded NVML `tok/J` (`21.62 tok/J`, `27,594` tokens) are therefore reported separately below. `Qwen3.5-27B` (`2.812–2.816 s`) and `Gemma-4-31B-it` (`3.636–3.645 s`) required **`0.0%` NVML padding**.
3. **`Gemma-4-31B-it` Native Chat-Turn Prefix:** Instruction-tuned `google/gemma-4-31B-it` was evaluated using its native 23-token chat-turn prefix (`score_start_idx = 23`), scoring strictly the held-out WikiText-2 body (`15,648` tokens across `32` chunks, achieving `BF16 PPL = 25.3857`). No unframed `Gemma-4-31B-it` evaluation receipt is archived in this study.
4. **Dead Power-Sinkhorn Branch (`arm_b:1141`) & `BW_16^int` `SIH-Col(k=4)` Confounding:** In `remote/arm_b_real_31b_32b_quant.py:1141`, `if arm_name == "sinkhorn_up_only_ablation":` is dead code (absent from `arm_schedule`). Thus raw receipt keys `nvfp4_g16__full_stack_sih_col_sinkhorn` and `int4_g64__full_stack_sih_col_sinkhorn` **never executed Power-Sinkhorn**; they executed **`D*_down` bilinear + `V->O` gauge + `SIH-Col(k=4)`** on `sih = 14` (`Ministral-3`), `sih = 37` (`Qwen3.5`), and `sih = 0` (`Gemma-4`, where NLL matches `d_star_u64_zero_op_gauge` identically for both NVFP4 and INT4). The Part B3 NLL degradation on `Ministral-3`/`Qwen3.5` in those rows therefore reflects **`SIH-Col(k=4)` applied to non-MLP-down outlier projections**, NOT Sinkhorn on `W_down`. Likewise, `bw16_g16__full_stack_bw16` also applied `SIH-Col(k=4)` (`sih = 14` on `Ministral-3`, `sih = 37` on `Qwen3.5`, `sih = 0` on `Gemma-4`), confounding `BW_16^int` with `SIH-Col(k=4)` on `2/3` models; no unconfounded `bw16_g16__d_star_u64_zero_op_gauge` arm was archived.

| Mode (`Part B3`, Decoder-Layer Linears Quantized; Raw Receipt Key & Actual Config) | `Ministral-3-14B` NLL (`ΔNLL` / PPL) | `Qwen3.5-27B` NLL (`ΔNLL` / PPL) | `Gemma-4-31B-it` NLL (`ΔNLL` / PPL) |
|---|---|---|---|
| **`bf16_reference`** | **`2.064704`** (`7.8830`) — eval `12,326 tok/s`; NVML `21.62 tok/J` (`575.1 W`, `40.74%` pad) | **`1.938256`** (`6.9466`) — eval `5,807 tok/s`; NVML `10.08 tok/J` (`575.9 W`, `0%` pad) | **`3.234186`** (`25.3857`) — eval `4,293 tok/s`; NVML `7.56 tok/J` (`567.6 W`, `0%` pad) |
| `nvfp4_g16__baseline_id` | `2.078177` (`+0.01347` / `7.9899`) | `1.963864` (`+0.02561` / `7.1268`) | `3.244190` (`+0.01000` / `25.6409`) |
| `nvfp4_g16__s14_u64` | `2.078638` (`+0.01393` / `7.9936`) | `1.947752` (`+0.00950` / `7.0129`) *(\*)* | `3.254256` (`+0.02007` / `25.9003`) |
| `nvfp4_g16__d_star_u64` | `2.083303` (`+0.01860` / `8.0309`) | `1.947752` (`+0.00950` / `7.0129`) *(\*)* | `3.300145` (`+0.06596` / `27.1166`) |
| **`nvfp4_g16__d_star_u64_zero_op_gauge`** | `2.081749` (`+0.01705` / `8.0185`, **`+26.51%` REGRESSION vs `Id`**) | **`1.947729`** (`+0.00947` / **`7.0127`**, **`-63.01%` vs `Id`**) | `3.267646` (`+0.03346` / `26.2495`, **`+234.47%` REGRESSION vs `Id`**; `-49.3%` vs `D*+U_64`) |
| `nvfp4_g16__full_stack_sih_col_sinkhorn` *(actual: `D*_down` + `V->O` + `SIH-Col(k=4)`; Sinkhorn dead)* | `2.104832` (`+0.04013` / `8.2057`, `sih=14`) | `1.977700` (`+0.03944` / `7.2261`, `sih=37`) | `3.267646` (`+0.03346` / `26.2495`, `sih=0`, identical to `zero_op_gauge`) |
| **`bw16_g16__full_stack_bw16`** *(actual: `BW_16^int` + `D*_down` + `V->O` + `SIH-Col(k=4)`)* | `2.085771` (`+0.02107` / `8.0508`, `sih=14`, **REGRESSION vs `nvfp4_id`**) | `1.971238` (`+0.03298` / `7.1796`, `sih=37`, **REGRESSION vs `nvfp4_id`**) | `3.259557` (`+0.02537` / `26.0380`, `sih=0`, **REGRESSION vs `nvfp4_id`**; beats `nvfp4 zero_op`) |
| `int4_g64__baseline_id` | `2.088854` (`+0.02415` / `8.0757`) | `1.966386` (`+0.02813` / `7.1448`) | `3.254015` (`+0.01983` / `25.8941`) |
| `int4_g64__s14_u64` | `2.087632` (`+0.02293` / `8.0658`, `-5.06%` vs `Id`) | **`1.953847`** (`+0.01559` / `7.0558`, `-44.58%` vs `Id`) | `3.186264` (`-0.04792` / `24.1979`, below BF16) |
| `int4_g64__d_star_u64` | `2.088312` (`+0.02361` / `8.0713`) | `1.961174` (`+0.02292` / `7.1077`) | `3.250150` (`+0.01596` / `25.7942`) |
| **`int4_g64__d_star_u64_zero_op_gauge`** | `2.092727` (`+0.02802` / `8.1070`, **`+16.04%` REGRESSION vs `Id`**) | `1.962473` (`+0.02422` / `7.1169`, **`-13.91%` vs `Id`**) | **`3.237414`** (`+0.00323` / **`25.4678`**, **`-83.72%` vs `Id`**) |
| `int4_g64__full_stack_sih_col_sinkhorn` *(actual: `D*_down` + `V->O` + `SIH-Col(k=4)`; Sinkhorn dead)* | `2.111340` (`+0.04664` / `8.2593`, `sih=14`) | `2.005774` (`+0.06752` / `7.4318`, `sih=37`) | `3.237414` (`+0.00323` / `25.4678`, `sih=0`, identical to `zero_op_gauge`) |
| `nvfp4_g16__r5_shuffled_cal` *(R5 neg)* | `3.758078` (`+1.69337`, `PPL 42.87`) — **CAUGHT** | `1.962034` (`+0.02378` > `+0.00950`) — **CAUGHT** | `3.399149` (`+0.16496`, `PPL 29.94`) — **CAUGHT** |
| `nvfp4_g16__r5_wrong_inv` *(R5 neg)* | `11.858297` (`PPL 141,251`) — **CAUGHT** | `14.294513` (`PPL 1.61M`) — **CAUGHT** | `24.736351` (`PPL 5.53e10`) — **CAUGHT** |

*(\*) Note on `Qwen3.5-27B` `nvfp4_g16__s14_u64` vs `nvfp4_g16__d_star_u64` exact tie: both ran as distinct quantization/eval passes (`quant_time_s = 1.744 s` vs `1.746 s`, `tok_per_s = 5818.2` vs `5814.29`), differ in Part B1 SQNR (`26.0409` vs `26.1369 dB`) and Part B3 `INT4_g64` (`1.953847` vs `1.961174`), and happened to agree to 6 decimal places (`1.947752` NLL / `7.0129` PPL) under `NVFP4_g16`.*

**Honest Interpretation of Architecture-Conditional Part B3 Results:**
- Zero-op gauge (`d_star_u64_zero_op_gauge`) produces strong end-to-end held-out NLL cuts on **`Qwen3.5-27B` (`NVFP4_g16` `-63.01%`, `INT4_g64` `-13.91%`)** and **`Gemma-4-31B-it` (`INT4_g64` `-83.72%`)** while eliminating online `down_proj` scaling and architecture-permitted `V -> O` scaling.
- However, improvement over `baseline_id` is **NOT universal (`3/6` zero-op model-quantizer pairs improve, `3/6` regress; `0/3` `bw16_g16__full_stack_bw16` rows beat `nvfp4_g16__baseline_id`)**. In particular, `Ministral-3-14B` (`NVFP4`/`INT4`) and `Gemma-4-31B-it` (`NVFP4`) regress under `d_star_u64_zero_op_gauge` vs `baseline_id`, `SIH-Col(k=4)` hurts full-model NLL on `Ministral-3`/`Qwen3.5` despite improving single-layer Part B1 SQNR (confounding `bw16_g16__full_stack_bw16`), and unconfounded `BW_16^int` (`sih=0` on `Gemma-4`) still trails `nvfp4_g16__baseline_id`. `verify_blackwell_study.py` therefore programmatically gates all `6` regression rows and assigns **`G7: PARTIAL_ARCHITECTURE_CONDITIONAL`** (`pass = false`).

---

## 6. Reproducibility, Cryptographic Receipts, & Verification Gates

- **Verifier & Tests:** `$HOME/Projects/expedition/studies/brev_blackwell_ptx/verify_blackwell_study.py` and `test_blackwell_study.py` (`0` bare `assert`s, `3x -I -B` bit-identical JSON across `-I -B`, `-I -O -B`, and `-I -B -W error`, strict `--check` parity).
- **Mutation Testing (`aletheia mutate`):** **`196/196` (`100.0%`, `0` survivors, `truncated=False`, `132` covered guard lines `L94..L1158`)** under both default mode and `--guards require_ok` across all `G1..G7` gates.
- **Integrity & Hygiene:**
  - `STAGE1_VERDICT.json`: `sha256:e1903a5747bd3f866b14b184816c8ec004f81f040fdc71293d4b29e5a808c18a`
  - `kernels/holoemit.ptx`: `sha256:725bbc64eff05e9d0baa4a028752c4d4d00211be92b1ba26dabbf8c13d9395fc`
  - `results/arm_a1_holoemit/holoemit_blackwell_receipt.json`: `sha256:9a8fda72d5ed2686b04bf2fcc129207ec88ce316f2ba423ee474ee87cb7f37e8`
  - `results/arm_a2_kernels/arm_a_blackwell_kernels_receipt.json`: `sha256:83efae1fff215315210f3dd5cf7f52d28daaeaaefd3f96926b6f19ca184d198b`
  - `results/arm_b_models/arm_b_ministral3_14b_receipt.json`: `sha256:6cd19927ef4e427cf6e13cc562aa60626b017e0798661e72a025027f53274174`
  - `results/arm_b_models/arm_b_qwen35_27b_receipt.json`: `sha256:b0f29c4cb9bae203ce25ac9faa542ae34a9e2f29f0591b03e639c7f40ff8f6d0`
  - `results/arm_b_models/arm_b_gemma4_31b_receipt.json`: `sha256:997baa645bf7744a6b9ae0a8bd3e944db7ace7e95697c3aa303baeaf0a659abe`
  - `SHA256SUMS` (62nd file in `studies/brev_blackwell_ptx/`) covers all `61` other files in `$HOME/Projects/expedition/studies/brev_blackwell_ptx/` (`61/61 OK`, `0` skipped, verified programmatically inside `G1`), with `WEIGHTS=0`, `ELF=0`, `PYCACHE=0`, `BREV_INSTANCES=0`, and `aletheia audit-check --safety-scan --include-host-hygiene` **`PASS` (`0` findings)**.
