#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Round 05 Modal 1x H200 Runner + Local CPU Preflight (`0` local GPU).

Executes all three preregistered Round 05 arms on live 1x NVIDIA H200 (`wc-spec-scale-cache` RO, $0 pull):
  - Arm A: D* = Sigma^{1/4}|W|^{-1/2} vs Sigma^{1/4} vs Id vs Sigma^{1/2} x Had.16.3 vs U_64 on real
           Qwen3-14B, Gemma-4-26B-A4B-it, and Gemma-4-31B-it held-out layer-output MSE (63 projections,
           NVFP4_g16 / NVFP4_g64 / INT4_g64, strictly disjoint cal/eval prompts).
  - Arm B: Calibration-frozen per-projection selector (7-operator pool, zero eval leakage) with L2_gate_proj
           dipole diagnostics, 100-permutation shuffled-selector matched null, and oracle upper bound.
  - Arm C: FP32-exact (`ieee`) & BF16-IO fused Triton D* (x) U_64 and D* (x) Had.16.3 kernels verified
           <= 1e-5 vs FP32 reference, benchmarked via Thue-Morse (`ABBABAAB`) palindromic co-timing and
           sustained 20 Hz steady-window NVML across 4 realistic 14B/31B shapes.

Usage:
  Local CPU preflight (0 local GPU):
    CUDA_VISIBLE_DEVICES="" nice -n 10 python3 -B modal_round5_h200.py --cpu-selftest
  Live Modal 1x H200 run (<= $2.00 / <= 1200 s hard cap):
    modal run modal_round5_h200.py --run-id r5-h200-live
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

# =============================================================================
# Section 1: Preregistered Constants, Models, Operators & Disjoint Prompts
# =============================================================================

PREREG_SHA256 = "11ca81691611acaa30969982c27b6897b28960924d1f631cbf149492c83289ad"
HALO_PINNED_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
HOPPER_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
H200_HOURLY_USD = 4.54
R5_SPEND_CAP_USD = 2.00
R5_H200_TIMEOUT_S = 1200
MAX_TEARDOWN_BYTES = 52428800  # 50 MiB

EXPECTED_CAL_PROMPTS_SHA256 = "5b87552468e3874353612a3019e8e0a5d7daa12aadceb3253fe2c27c2d22b9dd"
EXPECTED_EVAL_PROMPTS_SHA256 = "7d5dc03d355677a821c1339bb1bf7362a42812a6e90da0c52f2f92da90535793"

ENERGY_VARIANCE_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

# Exact canonical Sloane Class-III Had.16.3 row negative-entry bitmasks.
HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_14b": {
        "hf_id": "Qwen/Qwen3-14B",
        "cache_slug": "models--Qwen--Qwen3-14B",
        "layers": [2, 20, 37],
        "has_bos": False,
        "bos_token_id": None,
    },
    "gemma4_26b_a4b": {
        "hf_id": "google/gemma-4-26B-A4B-it",
        "cache_slug": "models--google--gemma-4-26B-A4B-it",
        "layers": [2, 14, 27],
        "has_bos": True,
        "bos_token_id": 2,
    },
    "gemma4_31b": {
        "hf_id": "google/gemma-4-31B-it",
        "cache_slug": "models--google--gemma-4-31B-it",
        "layers": [2, 30, 57],
        "has_bos": True,
        "bos_token_id": 2,
    },
}

MODEL_ORDER: tuple[str, ...] = ("qwen3_14b", "gemma4_26b_a4b", "gemma4_31b")
PROJECTIONS: tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)
QUANTIZERS: tuple[str, ...] = ("nvfp4_g16", "nvfp4_g64", "int4_g64")
ARM_A_OPERATORS: tuple[str, ...] = (
    "id",
    "s14_id",
    "d_star_id",
    "s14_had163",
    "d_star_had163",
    "s14_u64",
    "d_star_u64",
    "s12_u64",
    "d_star_u64_wrong_inv_r5",
)
SELECTOR_POOL: tuple[str, ...] = (
    "id",
    "s14_id",
    "d_star_id",
    "s14_had163",
    "d_star_had163",
    "s14_u64",
    "d_star_u64",
)
SHUFFLE_NULL_N_PERMS = 100
SHUFFLE_NULL_BASE_SEED = 20260501

THUE_MORSE_SCHEDULE = "ABBABAAB"
KERNEL_SHAPES: tuple[tuple[int, int], ...] = (
    (2048, 5120),
    (2048, 14336),
    (8192, 5120),
    (8192, 14336),
)
KERNEL_PAIRS: tuple[str, ...] = (
    "bf16_dstar_u64",
    "bf16_dstar_had163",
    "f32_dstar_u64",
    "f32_dstar_had163",
)

# 16 Calibration Prompts + 8 Strictly Disjoint Held-Out Eval Prompts (identical to Round 04 for continuity).
_CAL_TOPICS: tuple[tuple[str, str], ...] = (
    (
        "numerical_linear_algebra",
        "Householder reflections and Givens rotations preserve Euclidean norms because orthogonal matrices map the unit sphere onto itself without stretching or shearing principal axes. "
        "When computing singular value decompositions of ill-conditioned rectangular matrices, bidiagonal reduction followed by implicit QR shifts avoids squaring condition numbers that would otherwise destroy small singular values during normal-equation formation. "
        "In block-structured floating-point pipelines, power-of-two scaling constants prevent mantissa rounding drift across repeated forward and inverse transforms, ensuring exact round-trip orthogonality even in reduced-precision formats like brain float sixteen. "
        "Furthermore, preconditioning a linear system with its regularized inverse covariance square root transforms anisotropic ellipsoidal level sets into nearly spherical geometry where iterative conjugate gradient methods converge in far fewer steps. "
        "Analysts studying high-dimensional weight tensors observe that structured Kronecker factorizations reduce arithmetic complexity while simultaneously breaking periodic alignment resonances with low-order coordinate axes and structured outlier channels.",
    ),
    (
        "systems_memory_hierarchy",
        "Modern GPU accelerators achieve peak matrix throughput only when data movement across high-bandwidth memory, level-two caches, shared static memory, and register files remains carefully balanced. "
        "Fusing elementwise transformations directly into matrix-multiplication epilogues or loading tiles once into registers eliminates redundant round-trips to global memory that otherwise starve tensor cores of operands. "
        "Memory coalescing requires adjacent threads within a warp to access contiguous addresses aligned to cache-line boundaries so the memory controller issues minimal sector transactions per instruction. "
        "In low-precision quantized inference, micro-block scaling factors stored alongside packed four-bit nibbles dramatically reduce footprint, allowing larger models and longer sequence contexts to remain resident without host offloading. "
        "Latency hiding depends on maintaining sufficient active warps per streaming multiprocessor while keeping per-thread register counts low enough to avoid local-memory spills that degrade sustained bandwidth.",
    ),
    (
        "error_correcting_codes",
        "Reed-Muller binary linear codes construct nested hierarchies of codewords by evaluating low-degree multivariate Boolean polynomials over every point of a finite binary vector space. "
        "The first-order code in sixteen coordinates contains thirty-two codewords with minimum Hamming distance eight, corresponding precisely to affine Boolean functions and their bitwise complements. "
        "Liftings such as Construction A embed binary codes into Euclidean space by taking integer vectors whose modulo-two reductions belong to the chosen code, yielding dense periodic sphere packings. "
        "Restricting the even integer component further to the checkerboard lattice doubles the minimum squared Euclidean norm while preserving key discrete symmetries, producing the famous sixteen-dimensional Barnes-Wall lattice. "
        "Optimal vector quantization exploits these high kissing numbers and low normalized second moments so that each bit of codebook rate achieves measurably lower mean-squared distortion than independent scalar rounding.",
    ),
    (
        "compiler_optimization",
        "Static single assignment form simplifies dataflow analysis inside optimizing compilers by ensuring that every virtual register is defined at exactly one program point before any use. "
        "Loop-invariant code motion hoists pure computations out of inner loop nests whenever dominance relations prove execution safety, whereas common subexpression elimination reuses previously evaluated values across basic blocks. "
        "Polyhedral scheduling models affine loop iterations as integer points inside convex polytopes, enabling automatic loop tiling, skewing, and vectorization that maximize spatial and temporal cache locality. "
        "Register allocators formulate liveness conflicts as interference graphs and apply graph coloring with coalescing heuristics so copy instructions vanish whenever source and destination ranges never overlap. "
        "Verification passes running after lowering confirm that algebraic reassociations preserve floating-point rounding contracts, exception semantics, and memory ordering guarantees required by concurrent hardware.",
    ),
    (
        "molecular_biology",
        "Ribosomes translate messenger RNA transcripts into folded polypeptide chains by decoding sequential trinucleotide codons with aminoacyl transfer RNAs inside the peptidyl transferase center. "
        "Chaperone complexes assist nascent proteins in navigating rugged folding landscapes, preventing hydrophobic core residues from aggregating into non-functional amyloid fibrils under thermal stress. "
        "Post-translational modifications including phosphorylation, ubiquitination, and acetylation dynamically remodel protein surfaces, altering binding affinities and triggering rapid signal transduction cascades across the cytoplasm. "
        "Chromatin remodeling enzymes slide nucleosomes along genomic DNA in an ATP-dependent manner, exposing promoter motifs to transcription factors and RNA polymerase assemblies during tissue differentiation. "
        "Quantitative proteomics combines tandem mass spectrometry with isotopic labeling to track synthesis and degradation rates of thousands of distinct cellular enzymes across changing metabolic environments.",
    ),
    (
        "macroeconomics_policy",
        "Central banks manage inflation expectations and employment stability by adjusting short-term policy interest rates alongside open-market operations that influence aggregate liquidity across banking reserves. "
        "When supply shocks raise energy and transport costs simultaneously with slowing output, policymakers confront an asymmetric trade-off between anchoring long-run price stability and cushioning near-term labor displacement. "
        "Yield curve slopes aggregate market forecasts of future overnight rates together with term premia demanded by investors holding long-duration sovereign debt through periods of fiscal uncertainty. "
        "Cross-border capital flows respond rapidly to real interest differentials, transmitting monetary tightening through exchange-rate appreciation, trade-balance adjustments, and external debt servicing burdens in emerging economies. "
        "Empirical structural vector autoregressions attempt to isolate exogenous policy surprises from endogenous economic forecasts by imposing sign restrictions or high-frequency announcement windows.",
    ),
    (
        "oceanography_climate",
        "Thermohaline circulation transports vast quantities of thermal energy from tropical latitudes toward subpolar basins as warm surface currents cool, lose freshwater through evaporation, and sink into abyssal layers. "
        "Mesoscale ocean eddies spanning tens to hundreds of kilometers stir heat, salinity, and dissolved carbon horizontally across sharp density fronts, transferring kinetic energy back into large-scale jet streams. "
        "Phytoplankton blooms near coastal upwelling zones draw inorganic carbon and macronutrients from sunlit surface waters, fueling marine food webs and exporting organic particulate matter to deep sediments. "
        "Autonomous profiling floats drifting throughout global ocean basins continuously measure temperature and salinity profiles down to two kilometers, narrowing uncertainties in planetary heat uptake estimates. "
        "Coupled atmosphere-ocean climate simulations parameterize unresolved vertical mixing and sea-ice albedo feedbacks to project multi-decadal regional sea-level and precipitation shifts.",
    ),
    (
        "graph_algorithms",
        "Minimum spanning trees connect every vertex of an undirected weighted graph with minimal total edge cost, and both Kruskal and Prim algorithms exploit the cut property to grow optimal forests greedily. "
        "Shortest-path queries in sparse road networks accelerate dramatically through contraction hierarchies, which precompute shortcut edges across ordered node levels to support bidirectional search in microseconds. "
        "Maximum flow formulations model capacitated transport networks where the max-flow min-cut theorem equates peak throughput to the narrowest bottleneck separating source and terminal partitions. "
        "Spectral graph partitioning examines the second smallest eigenvalue and Fiedler eigenvector of the normalized graph Laplacian to uncover sparse community cuts with balanced cluster volumes. "
        "Dynamic graph data structures maintain connectivity invariants under rapid edge insertions and deletions by organizing spanning forests into Euler tour trees with logarithmic amortized update cost.",
    ),
    (
        "materials_physics",
        "Crystalline solids exhibit distinct electronic band structures determined by the periodic electrostatic potential of their atomic lattice and the symmetry operations of their Bravais space group. "
        "Semiconductor doping introduces trace donor or acceptor impurities whose shallow energy states shift the Fermi level, enabling precise control over carrier concentrations and junction rectification behavior. "
        "Dislocation glide along close-packed crystal planes governs plastic deformation in ductile metals, while grain boundaries and nanoscale precipitates impede dislocation motion to raise yield strength. "
        "Superconducting alloys transition below their critical temperature into a zero-resistance macroscopic quantum state characterized by Cooper pair condensation and expulsion of weak magnetic fields. "
        "High-resolution transmission electron microscopy paired with density functional theory calculations links atomic stacking faults directly to macroscopic thermal conductivity and fracture toughness.",
    ),
    (
        "urban_civil_engineering",
        "Suspension bridges carry long deck spans by transferring vertical dead and traffic loads through vertical hangers into parabolic main cables anchored inside massive gravity abutments. "
        "Aerodynamic deck fairings and tuned mass dampers suppress vortex-induced oscillations and torsional flutter during severe coastal wind storms, preventing fatigue cracks at welded steel joints. "
        "Geotechnical engineers characterize subsurface clay and bedrock strata using cone penetration soundings before designing deep pile foundations that limit differential settlement under tall towers. "
        "Modern stormwater networks integrate permeable pavements, bioswales, and underground retention vaults to attenuate peak runoff hydrographs and reduce combined-sewer overflows during extreme rainfall events. "
        "Seismic base isolation decouples superstructure columns from horizontal ground acceleration using laminated elastomeric bearings that lengthen fundamental vibration periods away from destructive earthquake frequencies.",
    ),
    (
        "agricultural_ecology",
        "Crop rotation schedules alternating nitrogen-fixing legumes with deep-rooted cereal grasses replenish soil organic matter while interrupting life cycles of specialized root nematodes and fungal blights. "
        "Mycorrhizal fungi form symbiotic hyphal networks around plant roots, extending effective absorption surface area for immobile phosphorus ions in exchange for photosynthetic carbohydrates. "
        "Precision drip irrigation guided by soil-moisture capacitance probes delivers water directly to active root zones, cutting evaporative losses and minimizing nitrate leaching into underlying aquifers. "
        "Integrated pest management combines pheromone monitoring traps, beneficial predatory insects, and targeted threshold interventions to stabilize yields without accelerating pesticide resistance. "
        "Agroforestry windbreaks reduce topsoil erosion across open plains while moderating microclimate humidity and providing habitat corridors for native wild pollinators throughout flowering seasons.",
    ),
    (
        "operating_systems",
        "Virtual memory subsystems translate process-private virtual addresses into physical page frames using multi-level page tables accelerated by associative translation lookaside buffers inside each processor core. "
        "Preemptive schedulers balance interactive responsiveness against batch throughput by maintaining per-core run queues, tracking virtual runtime weights, and migrating runnable threads across sockets only when imbalance exceeds cache-affinity penalties. "
        "Journaling filesystems write metadata transactions sequentially to an append-only log before updating in-place block bitmaps and inode tables, guaranteeing structural consistency after sudden power loss. "
        "Zero-copy network stacks map packet ring buffers directly into user-space descriptors or splice kernel page-cache extents straight into socket queues, eliminating redundant CPU memory copies at multi-gigabit line rates. "
        "Hardware performance counters expose branch mispredictions, last-level cache misses, and page-walk stalls so systems engineers can diagnose tail latency spikes under heavy multi-tenant contention.",
    ),
    (
        "signal_processing",
        "Discrete Fourier transforms decompose finite sampled waveforms into orthogonal complex sinusoids, and radix-two Cooley-Tukey factorizations compute the spectrum in log-linear arithmetic operations. "
        "Window functions such as Hann and Blackman-Harris taper time-domain frame edges smoothly toward zero, trading slight main-lobe broadening for strong sidelobe suppression against spectral leakage. "
        "Finite impulse response filters guarantee bounded-input bounded-output stability and exact linear phase response whenever their tap coefficients display symmetric reflection around the central sample. "
        "Adaptive least-mean-squares echo cancellers iteratively update filter weights along instantaneous stochastic gradients to track time-varying acoustic room reflections during full-duplex voice calls. "
        "Compressive sensing theory demonstrates that sparse signals can be recovered accurately from far fewer incoherent linear projections than classical Nyquist sampling limits require.",
    ),
    (
        "statistical_inference",
        "Maximum likelihood estimation selects parameter vectors that maximize the joint probability density of observed independent samples, achieving asymptotic efficiency under regular smoothness conditions. "
        "Cross-validation partitions datasets into strictly disjoint training and evaluation folds so hyperparameter selection cannot memorize idiosyncratic noise patterns present in held-out observations. "
        "Bootstrap resampling estimates sampling distributions and confidence intervals for complicated nonlinear statistics without relying on fragile Gaussian approximations when sample sizes remain moderate. "
        "Shrinkage estimators such as James-Stein and ridge regularization accept a controlled amount of estimation bias in exchange for substantial variance reduction when feature dimensions rival observation counts. "
        "Multiple hypothesis testing across thousands of simultaneous comparisons requires controlling the false discovery rate or family-wise error rate so random fluctuations are not mistaken for reproducible effects.",
    ),
    (
        "aviation_aerodynamics",
        "Subsonic airfoils generate lift by creating asymmetric pressure distributions where accelerated airflow over the curved upper surface drops static pressure relative to the lower stagnation region. "
        "Induced drag arises from wingtip vortices rolling up behind finite-span wings, motivating high-aspect-ratio planforms and blended winglets that reduce downward wash and improve cruise fuel efficiency. "
        "As flight speeds approach the transonic regime, local supersonic pockets terminate in normal shock waves that thicken boundary layers and trigger sharp wave-drag rises unless wings are swept backward. "
        "High-bypass turbofan engines extract energy from a compact high-pressure core to accelerate a wide column of cooler bypass air, achieving superior propulsive efficiency and lower acoustic footprints. "
        "Fly-by-wire flight control laws continuously blend pilot stick commands with inertial rate sensors to maintain envelope protection against stall, overspeed, and excessive structural load factors.",
    ),
    (
        "geology_tectonics",
        "Oceanic lithosphere forms continuously along mid-ocean spreading ridges as upwelling mantle peridotite undergoes decompression melting and solidifies into layered basaltic crust and underlying gabbro. "
        "Over tens of millions of years, conductive cooling increases plate density until aging oceanic slabs subduct beneath buoyant continental margins, driving deep-focus earthquakes and volcanic island arcs. "
        "Radiometric uranium-lead dating of resilient zircon crystals recovered from ancient metamorphic terranes provides precise absolute chronologies spanning more than four billion years of crustal evolution. "
        "Sedimentary basins record cyclic transgressions and regressions of ancient shallow seas through stacked limestone, shale, and sandstone strata whose fossil assemblages correlate continents across ocean basins. "
        "Seismic tomography inverts global travel-time anomalies from thousands of broadband stations to image sinking cold slabs and buoyant thermal plumes deep inside the lower mantle.",
    ),
)

_EVAL_TOPICS: tuple[tuple[str, str], ...] = (
    (
        "observational_astronomy",
        "Adaptive optics systems mounted on large ground-based reflectors measure atmospheric wavefront distortions using laser guide stars and deform thin secondary mirrors hundreds of times per second to restore diffraction-limited resolution. "
        "Transit photometry detects exoplanets by tracking minuscule periodic dips in stellar brightness, while radial velocity spectrographs measure tiny Doppler wobbles that constrain planetary masses and orbital eccentricities. "
        "Radio interferometry arrays combine phase-coherent signals collected across continental baselines to synthesize virtual apertures capable of resolving glowing plasma rings surrounding supermassive black hole shadows. "
        "Infrared space telescopes operating far from terrestrial thermal emission peer straight through opaque interstellar dust clouds to observe protostellar disks and redshifted galaxies assembled shortly after reionization. "
        "Careful calibration of dark currents, flat-field detector gradients, and barycentric clock corrections prevents subtle instrumental drifts from masquerading as astrophysical periodicities.",
    ),
    (
        "applied_cryptography",
        "Public-key encryption protocols rely on trapdoor mathematical problems whose forward evaluation executes in milliseconds while inverting without secret trapdoor material remains computationally infeasible. "
        "Lattice-based post-quantum schemes derive security from the worst-case hardness of finding short vectors or solving noisy linear systems over structured polynomial rings, resisting Shor quantum factoring attacks. "
        "Authenticated encryption modes bind ciphertext confidentiality together with cryptographic message authentication tags so any single bit modification during network transit is rejected before plaintext processing. "
        "Constant-time software implementations avoid secret-dependent memory table lookups and conditional branches, eliminating cache-timing side channels that could otherwise leak private signing exponents across shared cores. "
        "Zero-knowledge proof systems allow a prover to convince a skeptical verifier that a complex arithmetic circuit executed validly without revealing private witness inputs.",
    ),
    (
        "distributed_databases",
        "Consensus protocols such as Raft and Paxos replicate deterministic state-machine logs across fault-prone server clusters so surviving majorities agree on identical command sequences despite network partitions. "
        "Multi-version concurrency control stores timestamped row snapshots so long analytical scans read consistent historical states without blocking concurrent short transactional writes. "
        "Log-structured merge trees buffer incoming mutations inside sorted memory tables before flushing immutable sorted string runs to flash storage, trading background compaction work for high sequential write throughput. "
        "Distributed transactions spanning multiple shard ranges coordinate atomic commits using two-phase commit protocols paired with write-ahead coordinator logs to recover cleanly from mid-protocol crashes. "
        "Consistent hashing rings assign key partitions evenly across heterogeneous storage nodes while minimizing key migration overhead whenever individual servers join or depart the cluster.",
    ),
    (
        "classical_thermodynamics",
        "The second law of thermodynamics establishes that isolated macroscopic systems evolve toward states of maximum entropy, setting strict upper limits on the work extractable from heat engines operating between thermal reservoirs. "
        "Carnot cycles composed of reversible isothermal and adiabatic legs achieve the theoretical ceiling on thermal efficiency, whereas real turbines suffer irreversible losses from friction, finite temperature drops, and turbulent mixing. "
        "Phase diagrams map equilibrium coexistence curves separating solid, liquid, and vapor states, terminating at critical points where density distinctions and latent heat vanish continuously. "
        "Gibbs free energy combines enthalpy and entropy contributions to predict spontaneous chemical reaction directions under constant temperature and pressure conditions common in laboratory reactors. "
        "Statistical mechanics derives these macroscopic laws from microscopic phase-space ensembles, linking heat capacity directly to equilibrium energy fluctuations across constituent degrees of freedom.",
    ),
    (
        "acoustic_music_theory",
        "Plucked strings and open cylindrical wind columns vibrate simultaneously at fundamental frequencies and integer-multiple harmonic overtones whose relative amplitudes define instrumental timbre. "
        "Just intonation tunes intervals to exact small-integer frequency ratios such as three-to-two fifths and five-to-four major thirds, whereas twelve-tone equal temperament distributes the Pythagorean comma uniformly so composers can modulate freely across every key. "
        "Counterpoint treatises codify voice-leading principles that preserve melodic independence among simultaneous lines while resolving dissonant suspensions smoothly into consonant triadic harmonies. "
        "Concert hall acousticians balance early lateral reflections that create perceived spatial warmth against late reverberation decay times long enough for orchestral blend without blurring rapid articulated passages. "
        "Digital physical-modeling synthesizers solve waveguide difference equations in real time to reproduce bow-stick-slip excitations and nonlinear brass bell radiation characteristics.",
    ),
    (
        "historical_linguistics",
        "Comparative reconstruction identifies regular sound correspondences across cognate vocabularies to infer phonological systems and grammatical inflections of unattested ancestral proto-languages. "
        "Chain shifts occur when articulatory drift in one vowel or stop consonant encroaches on neighboring perceptual margins, prompting systematic compensatory movements across an entire phoneme inventory. "
        "Language contact along trade corridors produces lexical borrowing, syntactic calquing, and areal convergence zones where genealogically unrelated tongues develop shared evidential markers or tone contours. "
        "Grammaticalization gradually bleaches concrete nouns and motion verbs into abstract tense auxiliaries, case postpositions, and bound agreement affixes over centuries of everyday conversational repetition. "
        "Computational phylogenetics adapts Bayesian evolutionary models to dated lexical Swadesh lists to estimate divergence timelines and migration pathways across prehistoric populations.",
    ),
    (
        "autonomous_robotics",
        "Simultaneous localization and mapping fuses inertial measurement units with lidar point clouds and stereo camera features inside factor graphs to estimate six-degree-of-freedom robot trajectories and consistent spatial maps. "
        "Model predictive control optimizes finite-horizon torque sequences subject to kinematic joint limits, friction cones, and dynamic obstacle avoidance constraints, re-solving at every control tick to reject unexpected disturbances. "
        "Compliant force-controlled manipulators regulate end-effector impedance rather than rigid position targets, allowing smooth insertion of tight mechanical fasteners without jamming or damaging delicate workpieces. "
        "Kinodynamic motion planners sample feasible state-space trees that respect non-holonomic steering curvature and acceleration bounds across cluttered warehouse environments. "
        "Hardware-in-the-loop testbeds inject sensor dropouts, clock skew, and actuator latency into closed-loop simulations before deploying locomotion policies onto physical legged platforms.",
    ),
    (
        "constitutional_jurisprudence",
        "Separation-of-powers doctrines divide legislative, executive, and judicial authority across distinct institutional branches equipped with mutual checks that restrain unilateral overreach. "
        "Appellate courts articulate binding legal standards through reasoned written opinions whose holdings guide lower tribunals under principles of stare decisis while allowing narrow factual distinctions in novel disputes. "
        "Procedural due process guarantees require fair notice, an impartial adjudicator, and a meaningful opportunity to present evidence before administrative agencies revoke protected property or liberty interests. "
        "Statutory interpretation balances textual precision against structural harmony across related provisions, avoiding readings that render entire clauses superfluous or produce absurd enforcement contradictions. "
        "Comparative constitutional scholars examine how federal systems allocate regulatory competence between national parliaments and subnational states across taxation, commerce, and environmental stewardship.",
    ),
)

_TOPIC_EXTENSIONS: dict[str, str] = {
    "numerical_linear_algebra": "Empirical experiments confirm that careful orthogonal pivoting preserves trailing singular vectors across deeply stacked transformations, preventing subtle rank loss when matrices undergo repeated low-precision compression and subsequent linear reconstruction.",
    "systems_memory_hierarchy": "Profiling hardware counters across streaming multiprocessors exposes hidden bank conflicts in shared memory tiles, guiding stride padding adjustments that immediately lift effective sustained memory bandwidth closer to hardware limits.",
    "error_correcting_codes": "Algebraic decoding tables map received syndrome vectors directly to minimal-weight error patterns, allowing fast parallel hardware circuits to recover exact transmitted codewords within strict nanosecond latency budgets.",
    "compiler_optimization": "Profile-guided feedback loops merge runtime branch frequencies with static intermediate representations, enabling aggressive function inlining along hot paths while outlining cold error handlers to preserve instruction-cache capacity.",
    "molecular_biology": "Single-cell sequencing workflows now capture simultaneous chromatin accessibility and transcript abundance within thousands of individual nuclei, revealing rare transitional progenitor states that bulk tissue homogenates completely obscure.",
    "macroeconomics_policy": "Transparent forward guidance anchors private-sector wage and pricing contracts across multi-year horizons, dampening sudden bond-market volatility whenever incoming quarterly inflation releases diverge modestly from consensus expectations.",
    "oceanography_climate": "Satellite altimetry missions track millimeter-scale variations in global sea-surface height across entire ocean gyres, enabling researchers to quantify geostrophic volume transport and monitor seasonal freshwater redistribution accurately.",
    "graph_algorithms": "Parallel breadth-first traversal kernels switch dynamically between top-down frontier expansion and bottom-up parent probing so scale-free networks with skewed hub degrees avoid redundant edge scans at peak depth.",
    "materials_physics": "Additive laser powder-bed fusion creates rapid solidification gradients that refine cellular grain morphologies, although residual thermal stresses require carefully scheduled post-build annealing cycles to prevent micro-cracking.",
    "urban_civil_engineering": "Automated structural health monitoring arrays combine fiber-optic strain gauges with triaxial accelerometers to detect subtle modal frequency shifts long before visual inspections reveal concrete spalling or tendon corrosion.",
    "agricultural_ecology": "Remote multispectral drone imagery maps spatial chlorophyll variability across heterogeneous field blocks, allowing variable-rate fertilizer spreaders to reduce surplus nutrient application along riparian buffer zones without sacrificing harvest quality.",
    "operating_systems": "Capability-based sandboxes restrict untrusted user-space services to explicitly delegated file descriptors and bounded memory quotas, containing potential software vulnerabilities without imposing heavy system-call interposition penalties on normal workloads.",
    "signal_processing": "Polyphase filter banks combine decimation and spectral channelization into unified computational structures, reducing multiply-accumulate counts proportionally to the subband count while preserving near-perfect reconstruction across adjacent frequency bins in wideband digital software-defined radio receivers.",
    "statistical_inference": "Hierarchical Bayesian models share statistical strength across sparsely sampled subgroups through partial pooling, producing calibrated posterior predictive intervals that avoid both extreme over-fitting and rigid global averaging.",
    "aviation_aerodynamics": "Wind-tunnel particle image velocimetry captures instantaneous wake vorticity behind deployed high-lift flaps, validating computational fluid dynamics turbulence closures across steep angles of attack near low-speed approach speeds.",
    "geology_tectonics": "Borehole tiltmeters and continuous global navigation satellite stations detect slow aseismic slip transients unfolding quietly over weeks along deep subduction interfaces, illuminating how elastic strain accumulates between megathrust ruptures.",
    "observational_astronomy": "Wide-field robotic survey cameras scan thousands of square degrees nightly to alert spectroscopic follow-up facilities within minutes of supernova explosions, kilonova afterglows, and rapidly moving near-earth asteroids.",
    "applied_cryptography": "Threshold signature schemes distribute secret key shares across independent hardware security modules so quorum subsets jointly authorize transactions without ever reconstructing the complete private exponent inside any single machine.",
    "distributed_databases": "Deterministic simulation testing injects deterministic packet reordering, disk fsync delays, and clock jumps into virtualized cluster topologies, uncovering rare split-brain edge cases long before production deployment.",
    "classical_thermodynamics": "Supercritical working fluids operating above critical pressure eliminate abrupt boiling transitions inside compact heat exchangers, raising cycle thermal efficiency while mitigating localized film-boiling burnout across high-flux solar receivers.",
    "acoustic_music_theory": "Psychoacoustic masking experiments demonstrate how loud low-frequency spectral components elevate perceptual detection thresholds for quieter upper partials, informing transparent perceptual audio codecs that discard inaudible quantization noise.",
    "historical_linguistics": "Epigraphic corpora digitized with multispectral reflectance imaging recover faint ink traces on damaged parchment palimpsests, refining orthographic timelines and dialect boundary maps across ancient Mediterranean administrative archives and regional trade settlements.",
    "autonomous_robotics": "Tactile optical skin sensors embedded inside soft robotic fingertips measure three-axis shear distributions during delicate object manipulation, enabling closed-loop slip prevention before fragile payloads begin rotating unexpectedly.",
    "constitutional_jurisprudence": "Independent audit commissions review executive emergency decrees against statutory sunset clauses and proportionality benchmarks, safeguarding democratic accountability while preserving rapid institutional response capacity during genuine public crises.",
}


def _full_prompt_text(topic: str, base_text: str) -> str:
    return base_text + " " + _TOPIC_EXTENSIONS[topic]


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[{code}] {msg}")


def _nz(val: float, ndigits: int = 6) -> float:
    require(math.isfinite(val), "NON_FINITE_VALUE", f"Non-finite float: {val!r}")
    out = round(float(val), ndigits)
    return 0.0 if out == 0.0 else out


def _geomean(vals: list[float]) -> float:
    require(len(vals) > 0 and all(v > 0.0 and math.isfinite(v) for v in vals), "BAD_GEOMEAN", f"{vals}")
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _prompt_manifest() -> dict[str, Any]:
    cal_items = [hashlib.sha256(_full_prompt_text(k, t).encode("utf-8")).hexdigest() for k, t in _CAL_TOPICS]
    eval_items = [hashlib.sha256(_full_prompt_text(k, t).encode("utf-8")).hexdigest() for k, t in _EVAL_TOPICS]
    cal_sha = hashlib.sha256(
        json.dumps([[k, _full_prompt_text(k, t)] for k, t in _CAL_TOPICS]).encode("utf-8")
    ).hexdigest()
    eval_sha = hashlib.sha256(
        json.dumps([[k, _full_prompt_text(k, t)] for k, t in _EVAL_TOPICS]).encode("utf-8")
    ).hexdigest()
    require(cal_sha == EXPECTED_CAL_PROMPTS_SHA256, "CAL_SHA_MISMATCH", f"got {cal_sha}")
    require(eval_sha == EXPECTED_EVAL_PROMPTS_SHA256, "EVAL_SHA_MISMATCH", f"got {eval_sha}")
    require(len(set(cal_items) & set(eval_items)) == 0, "PROMPT_OVERLAP", "cal and eval prompts overlap")
    require(len(set(cal_items)) == len(_CAL_TOPICS), "DUP_CAL_PROMPT", "duplicate cal prompt")
    require(len(set(eval_items)) == len(_EVAL_TOPICS), "DUP_EVAL_PROMPT", "duplicate eval prompt")
    return {
        "cal_prompt_count": len(_CAL_TOPICS),
        "eval_prompt_count": len(_EVAL_TOPICS),
        "cal_prompts_sha256": cal_sha,
        "eval_prompts_sha256": eval_sha,
        "cal_prompt_item_sha256s": cal_items,
        "eval_prompt_item_sha256s": eval_items,
    }


# =============================================================================
# Section 2: Exact Dyadic Operators & Quantizers
# =============================================================================


def build_walsh_matrix_np(n: int) -> Any:
    import numpy as np

    require(n > 0 and (n & (n - 1)) == 0, "BAD_WALSH_N", f"n={n}")
    h = np.empty((n, n), dtype=np.float64)
    scale = 1.0 / math.sqrt(float(n))
    for r in range(n):
        for c in range(n):
            h[r, c] = (-scale) if ((r & c).bit_count() & 1) else scale
    return h


def build_had163_matrix_np() -> Any:
    import numpy as np

    h = np.empty((16, 16), dtype=np.float64)
    for r, mask in enumerate(HAD163_ROW_NEG_MASKS):
        for c in range(16):
            h[r, c] = -0.25 if ((mask >> c) & 1) else 0.25
    return h


def build_haar_orth_np(n: int, seed: int = 20260401) -> Any:
    import numpy as np

    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs[None, :]


def build_rotation_ops_np() -> dict[str, Any]:
    import numpy as np

    h4 = build_walsh_matrix_np(4)
    h16 = build_walsh_matrix_np(16)
    had163 = build_had163_matrix_np()
    u64 = np.kron(h4, had163)
    gsr64 = build_haar_orth_np(64, seed=20260401)
    # Exact mathematical checks.
    require(float(np.max(np.abs(had163 @ had163.T - np.eye(16)))) < 1e-14, "HAD163_ORTH", "Had.16.3 not orth")
    require(float(np.max(np.abs(u64 @ u64.T - np.eye(64)))) < 1e-14, "U64_ORTH", "U_64 not orth")
    require(float(np.max(np.abs(had163 @ had163 - np.eye(16)))) > 0.25, "HAD163_INV", "Had.16.3 unexpectedly involutive")
    require(float(np.max(np.abs(u64 @ u64 - np.eye(64)))) > 0.25, "U64_INV", "U_64 unexpectedly involutive")
    return {
        "h4": h4,
        "h16": h16,
        "had163": had163,
        "u64": u64,
        "gsr64": gsr64,
    }


def bf16_matrix_ortho_errors() -> dict[str, float]:
    import torch

    ops = build_rotation_ops_np()
    out: dict[str, float] = {}
    for name in ("h16", "had163", "u64", "gsr64"):
        mat = torch.from_numpy(ops[name]).to(torch.bfloat16)
        n = int(mat.shape[0])
        prod = mat.to(torch.float64) @ mat.to(torch.float64).T
        err = float(torch.linalg.norm(prod - torch.eye(n, dtype=torch.float64)).item())
        out[name] = _nz(err, 8)
    return out


def quantize_nvfp4_torch(x: Any, group_size: int) -> Any:
    """Two-level hardware-faithful NVFP4 (FP4 E2M1 + FP8 E4M3 micro-block scale + FP32 global scale)."""
    import torch

    require(group_size in (16, 64), "BAD_GROUP_SIZE", f"Unsupported group_size={group_size}")
    m, k = int(x.shape[0]), int(x.shape[1])
    require(k % group_size == 0, "BAD_K_DIM", f"K={k} not divisible by {group_size}")
    xf = x.to(torch.float32)
    row_amax = xf.abs().amax(dim=-1, keepdim=True)
    g_scale = torch.clamp(row_amax / (6.0 * 448.0), min=1e-12)

    xb = xf.reshape(m, k // group_size, group_size)
    b_amax = xb.abs().amax(dim=-1, keepdim=True)
    s_raw = torch.clamp(b_amax / (6.0 * g_scale.unsqueeze(-1)), min=0.0, max=448.0)
    s_fp8 = s_raw.to(torch.float8_e4m3fn).to(torch.float32)
    eff_s = torch.clamp(s_fp8 * g_scale.unsqueeze(-1), min=1e-12)

    y = xb / eff_s
    ay = y.abs()
    q_mag = torch.zeros_like(ay)
    q_mag = torch.where(ay >= 0.25, 0.5, q_mag)
    q_mag = torch.where(ay >= 0.75, 1.0, q_mag)
    q_mag = torch.where(ay >= 1.25, 1.5, q_mag)
    q_mag = torch.where(ay >= 1.75, 2.0, q_mag)
    q_mag = torch.where(ay >= 2.50, 3.0, q_mag)
    q_mag = torch.where(ay >= 3.50, 4.0, q_mag)
    q_mag = torch.where(ay >= 5.00, 6.0, q_mag)
    yq = torch.where(y < 0.0, -q_mag, q_mag)
    return (yq * eff_s).reshape(m, k)


def quantize_int4_g64_torch(x: Any) -> Any:
    """Symmetric INT4 [-7, 7] with per-64-element FP16 scale."""
    import torch

    m, k = int(x.shape[0]), int(x.shape[1])
    require(k % 64 == 0, "BAD_K_DIM", f"K={k} not divisible by 64")
    xb = x.to(torch.float32).reshape(m, k // 64, 64)
    scale = torch.clamp(xb.abs().amax(dim=-1, keepdim=True) / 7.0, min=1e-12).to(torch.float16).to(torch.float32)
    scale = torch.clamp(scale, min=1e-12)
    q = torch.clamp(torch.round(xb / scale), -7.0, 7.0)
    return (q * scale).reshape(m, k)


def apply_quantizer_torch(x: Any, qname: str) -> Any:
    if qname == "nvfp4_g16":
        return quantize_nvfp4_torch(x, 16)
    if qname == "nvfp4_g64":
        return quantize_nvfp4_torch(x, 64)
    if qname == "int4_g64":
        return quantize_int4_g64_torch(x)
    raise ValueError(f"Unknown quantizer: {qname!r}")


# =============================================================================
# Section 3: Arms A & B — Per-Projection D*, Block-Commensurability & Selector
# =============================================================================


def _geomean_norm_f32(v_f64: Any) -> Any:
    import torch

    clamped = torch.clamp(v_f64, min=1e-30)
    gm = torch.exp(torch.log(clamped).mean())
    return (clamped / gm).to(torch.float32)


def eval_projection_arms_ab(
    w_bf16: Any,
    x_cal_f32: Any,
    x_eval_f32: Any,
    had163_f32: Any,
    u64_f32: Any,
) -> dict[str, Any]:
    """Evaluate all 9 operators x 3 quantizers on BOTH strictly disjoint cal & eval splits."""
    import torch

    dev = w_bf16.device
    m, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    n_cal, n_eval = int(x_cal_f32.shape[0]), int(x_eval_f32.shape[0])
    require(k % 64 == 0, "BAD_K_64", f"K={k} not divisible by 64")
    require(int(x_cal_f32.shape[1]) == k and int(x_eval_f32.shape[1]) == k,
            "DIM_MISMATCH", f"W={tuple(w_bf16.shape)}, Xcal={tuple(x_cal_f32.shape)}, Xev={tuple(x_eval_f32.shape)}")

    w_f32 = w_bf16.to(torch.float32)
    x_cal = x_cal_f32.to(device=dev, dtype=torch.float32)
    x_eval = x_eval_f32.to(device=dev, dtype=torch.float32)

    # Exact reference output energies (FP64 reduction, IEEE FP32 matmul).
    y_cal_pow = max(float((x_cal @ w_f32.T).pow(2).sum(dtype=torch.float64).item()), 1e-30)
    y_eval_pow = max(float((x_eval @ w_f32.T).pow(2).sum(dtype=torch.float64).item()), 1e-30)

    # Strictly calibration-only channel second moments & static weight channel RMS (FP64).
    x_sq_raw = x_cal.to(torch.float64).pow(2).mean(dim=0)
    lam_s = 1e-4 * max(float(x_sq_raw.mean().item()), 1e-12)
    sigma = x_sq_raw + lam_s

    w_sq_raw = w_f32.to(torch.float64).pow(2).mean(dim=0)
    lam_w = 1e-4 * max(float(w_sq_raw.mean().item()), 1e-12)
    w_rms = torch.sqrt(w_sq_raw + lam_w)

    # Channel heterogeneity & correlation diagnostics.
    sigma_mean = float(sigma.mean().item())
    w_rms_mean = float(w_rms.mean().item())
    sigma_cv = float(sigma.std(unbiased=False).item()) / max(sigma_mean, 1e-30)
    w_rms_cv = float(w_rms.std(unbiased=False).item()) / max(w_rms_mean, 1e-30)
    kappa_sigma = float(sigma.max().item()) / max(float(sigma.min().item()), 1e-30)
    kappa_w_rms = float(w_rms.max().item()) / max(float(w_rms.min().item()), 1e-30)
    ls = torch.log(sigma)
    lw = torch.log(w_sq_raw + lam_w)
    ls_c = ls - ls.mean()
    lw_c = lw - lw.mean()
    corr_den = math.sqrt(max(float(ls_c.pow(2).sum().item()) * float(lw_c.pow(2).sum().item()), 1e-30))
    corr_log_sw = float((ls_c * lw_c).sum().item()) / corr_den

    # Diagonal scalings (all geometric-mean normalized).
    d_id = torch.ones(k, device=dev, dtype=torch.float32)
    d_s14 = _geomean_norm_f32(torch.pow(sigma, 0.25))
    d_star = _geomean_norm_f32(torch.pow(sigma, 0.25) * torch.pow(w_rms, -0.5))
    d_s12 = _geomean_norm_f32(torch.pow(sigma, 0.5))

    scales_map: dict[str, tuple[Any, Any]] = {
        "id": (d_id, d_id),
        "s14": (d_s14, 1.0 / d_s14),
        "d_star": (d_star, 1.0 / d_star),
        "s12": (d_s12, 1.0 / d_s12),
    }

    had163_t = had163_f32.T.contiguous()
    u64_t = u64_f32.T.contiguous()

    # Precompute scaled + rotated tensors once across all 3 quantizers.
    def _rot_fwd(mat: Any, rot: str) -> Any:
        if rot == "id":
            return mat
        if rot == "had163":
            return (mat.reshape(-1, 16) @ had163_t).reshape(m, k)
        if rot == "u64":
            return (mat.reshape(-1, 64) @ u64_t).reshape(m, k)
        raise ValueError(f"Unknown rot={rot!r}")

    def _rot_inv(mat: Any, rot: str, wrong_inv: bool = False) -> Any:
        if rot == "id":
            return mat
        if rot == "had163":
            return (mat.reshape(-1, 16) @ had163_f32).reshape(m, k)
        if rot == "u64":
            inv_m = u64_t if wrong_inv else u64_f32
            return (mat.reshape(-1, 64) @ inv_m).reshape(m, k)
        raise ValueError(f"Unknown rot={rot!r}")

    def _score_weff(w_eff: Any) -> dict[str, float]:
        dw = w_eff - w_f32
        cal_err = float((x_cal @ dw.T).pow(2).sum(dtype=torch.float64).item())
        eval_err = float((x_eval @ dw.T).pow(2).sum(dtype=torch.float64).item())
        cal_l2 = math.sqrt(cal_err / y_cal_pow)
        eval_l2 = math.sqrt(eval_err / y_eval_pow)
        cal_sqnr = 10.0 * math.log10(y_cal_pow / max(cal_err, 1e-30))
        eval_sqnr = 10.0 * math.log10(y_eval_pow / max(eval_err, 1e-30))
        return {
            "cal_rel_out_l2": _nz(cal_l2, 6),
            "cal_out_sqnr_db": _nz(cal_sqnr, 6),
            "eval_rel_out_l2": _nz(eval_l2, 6),
            "eval_out_sqnr_db": _nz(eval_sqnr, 6),
        }

    op_specs: tuple[tuple[str, str, str, bool], ...] = (
        ("id", "id", "id", False),
        ("s14_id", "s14", "id", False),
        ("d_star_id", "d_star", "id", False),
        ("s14_had163", "s14", "had163", False),
        ("d_star_had163", "d_star", "had163", False),
        ("s14_u64", "s14", "u64", False),
        ("d_star_u64", "d_star", "u64", False),
        ("s12_u64", "s12", "u64", False),
        ("d_star_u64_wrong_inv_r5", "d_star", "u64", True),
    )

    # Cache scaled matrices so each scaling is computed once.
    w_scaled: dict[str, Any] = {
        "id": w_f32,
        "s14": w_f32 * d_s14.unsqueeze(0),
        "d_star": w_f32 * d_star.unsqueeze(0),
        "s12": w_f32 * d_s12.unsqueeze(0),
    }

    # Cache forward-rotated tensors per (scale, rot).
    w_fwd: dict[tuple[str, str], Any] = {}
    for _, sc_k, rot_k, _ in op_specs:
        if (sc_k, rot_k) not in w_fwd:
            w_fwd[(sc_k, rot_k)] = _rot_fwd(w_scaled[sc_k], rot_k)

    ops_out: dict[str, dict[str, Any]] = {op_name: {} for op_name in ARM_A_OPERATORS}
    for qname in QUANTIZERS:
        # Cache quantized forward tensors per (scale, rot).
        q_cache: dict[tuple[str, str], Any] = {}
        for op_name, sc_k, rot_k, wrong_inv in op_specs:
            if (sc_k, rot_k) not in q_cache:
                q_cache[(sc_k, rot_k)] = apply_quantizer_torch(w_fwd[(sc_k, rot_k)], qname)
            wq = q_cache[(sc_k, rot_k)]
            _, d_inv = scales_map[sc_k]
            w_eff = _rot_inv(wq, rot_k, wrong_inv=wrong_inv)
            if sc_k != "id":
                w_eff = w_eff * d_inv.unsqueeze(0)
            ops_out[op_name][qname] = _score_weff(w_eff)
        q_cache.clear()

    return {
        "shape": [m, k],
        "n_cal_tokens": n_cal,
        "n_eval_tokens": n_eval,
        "sigma_cv": _nz(sigma_cv, 6),
        "w_rms_cv": _nz(w_rms_cv, 6),
        "kappa_sigma": _nz(kappa_sigma, 4),
        "kappa_w_rms": _nz(kappa_w_rms, 4),
        "corr_log_sigma_log_wsq": _nz(corr_log_sw, 6),
        "operators": ops_out,
    }


def summarize_arm_a_model(per_proj: dict[str, Any]) -> dict[str, Any]:
    pkeys = sorted(per_proj.keys())
    require(len(pkeys) > 0, "EMPTY_ARM_A", "No projections in Arm A model")
    out: dict[str, Any] = {}
    for op_name in ARM_A_OPERATORS:
        out[op_name] = {}
        for qname in QUANTIZERS:
            cal_l2s = [per_proj[pk]["operators"][op_name][qname]["cal_rel_out_l2"] for pk in pkeys]
            eval_l2s = [per_proj[pk]["operators"][op_name][qname]["eval_rel_out_l2"] for pk in pkeys]
            eval_sqs = [per_proj[pk]["operators"][op_name][qname]["eval_out_sqnr_db"] for pk in pkeys]
            out[op_name][qname] = {
                "mean_cal_rel_out_l2": _nz(statistics.mean(cal_l2s), 6),
                "mean_eval_rel_out_l2": _nz(statistics.mean(eval_l2s), 6),
                "mean_eval_out_sqnr_db": _nz(statistics.mean(eval_sqs), 6),
            }
    return out


def compute_arm_b_selector_for_model(
    model_key: str,
    per_proj: dict[str, Any],
    model_idx: int,
) -> dict[str, Any]:
    """Compute Arm B calibration-frozen per-projection selector, shuffled null, and oracle ceiling."""
    pkeys = sorted(per_proj.keys())
    n_p = len(pkeys)
    require(n_p > 0, "EMPTY_ARM_B", f"{model_key} has no projections")

    quant_out: dict[str, Any] = {}
    for q_idx, qname in enumerate(QUANTIZERS):
        cal_selected_map: dict[str, str] = {}
        oracle_map: dict[str, str] = {}
        cal_sel_eval_l2s: list[float] = []
        cal_sel_eval_sqs: list[float] = []
        oracle_eval_l2s: list[float] = []
        oracle_eval_sqs: list[float] = []
        id_eval_l2s: list[float] = []
        s14_u64_eval_l2s: list[float] = []
        dstar_u64_eval_l2s: list[float] = []
        per_proj_detail: dict[str, Any] = {}

        wins_vs_id = 0
        ties_vs_id = 0
        losses_vs_id = 0
        wins_vs_s14_u64 = 0
        ties_vs_s14_u64 = 0
        losses_vs_s14_u64 = 0
        wins_vs_dstar_u64 = 0
        agree_with_oracle = 0
        op_counts: dict[str, int] = {op: 0 for op in SELECTOR_POOL}

        for pk in pkeys:
            ops_q = per_proj[pk]["operators"]
            # Strictly calibration-only argmin (deterministic tie-break by SELECTOR_POOL order).
            best_cal_op = min(SELECTOR_POOL, key=lambda op: (ops_q[op][qname]["cal_rel_out_l2"], SELECTOR_POOL.index(op)))
            best_eval_op = min(SELECTOR_POOL, key=lambda op: (ops_q[op][qname]["eval_rel_out_l2"], SELECTOR_POOL.index(op)))
            cal_selected_map[pk] = best_cal_op
            oracle_map[pk] = best_eval_op
            op_counts[best_cal_op] += 1
            if best_cal_op == best_eval_op:
                agree_with_oracle += 1

            sel_l2 = ops_q[best_cal_op][qname]["eval_rel_out_l2"]
            sel_sq = ops_q[best_cal_op][qname]["eval_out_sqnr_db"]
            ora_l2 = ops_q[best_eval_op][qname]["eval_rel_out_l2"]
            ora_sq = ops_q[best_eval_op][qname]["eval_out_sqnr_db"]
            id_l2 = ops_q["id"][qname]["eval_rel_out_l2"]
            id_sq = ops_q["id"][qname]["eval_out_sqnr_db"]
            s14u_l2 = ops_q["s14_u64"][qname]["eval_rel_out_l2"]
            s14u_sq = ops_q["s14_u64"][qname]["eval_out_sqnr_db"]
            dsu_l2 = ops_q["d_star_u64"][qname]["eval_rel_out_l2"]

            cal_sel_eval_l2s.append(sel_l2)
            cal_sel_eval_sqs.append(sel_sq)
            oracle_eval_l2s.append(ora_l2)
            oracle_eval_sqs.append(ora_sq)
            id_eval_l2s.append(id_l2)
            s14_u64_eval_l2s.append(s14u_l2)
            dstar_u64_eval_l2s.append(dsu_l2)

            if sel_l2 < id_l2:
                wins_vs_id += 1
            elif sel_l2 == id_l2:
                ties_vs_id += 1
            else:
                losses_vs_id += 1

            if sel_l2 < s14u_l2:
                wins_vs_s14_u64 += 1
            elif sel_l2 == s14u_l2:
                ties_vs_s14_u64 += 1
            else:
                losses_vs_s14_u64 += 1

            if sel_l2 < dsu_l2:
                wins_vs_dstar_u64 += 1

            per_proj_detail[pk] = {
                "cal_selected_op": best_cal_op,
                "oracle_op": best_eval_op,
                "cal_selected_eval_rel_out_l2": sel_l2,
                "cal_selected_eval_out_sqnr_db": sel_sq,
                "oracle_eval_rel_out_l2": ora_l2,
                "oracle_eval_out_sqnr_db": ora_sq,
                "id_eval_rel_out_l2": id_l2,
                "id_eval_out_sqnr_db": id_sq,
                "s14_u64_eval_rel_out_l2": s14u_l2,
                "s14_u64_eval_out_sqnr_db": s14u_sq,
                "delta_l2_vs_id": _nz(sel_l2 - id_l2, 6),
                "delta_sqnr_vs_id": _nz(sel_sq - id_sq, 6),
                "delta_l2_vs_s14_u64": _nz(sel_l2 - s14u_l2, 6),
                "delta_sqnr_vs_s14_u64": _nz(sel_sq - s14u_sq, 6),
            }

        # Shuffled-selector matched null: permute cal_selected_map across projections (100 deterministic seeds).
        sel_list = [cal_selected_map[pk] for pk in pkeys]
        n_distinct = len(set(sel_list))
        cell_seed = SHUFFLE_NULL_BASE_SEED + model_idx * 100 + q_idx * 10
        rng = random.Random(cell_seed)
        perm_l2_means: list[float] = []
        perm_sq_means: list[float] = []
        primary_perm_map: dict[str, str] = {}
        for p_i in range(SHUFFLE_NULL_N_PERMS):
            perm_ops = list(sel_list)
            rng.shuffle(perm_ops)
            if n_distinct >= 2 and perm_ops == sel_list:
                # Guarantee non-identity permutation when >= 2 distinct ops exist.
                perm_ops = perm_ops[1:] + perm_ops[:1]
            if p_i == 0:
                primary_perm_map = {pk: perm_ops[idx] for idx, pk in enumerate(pkeys)}
            pl2 = [per_proj[pk]["operators"][perm_ops[idx]][qname]["eval_rel_out_l2"] for idx, pk in enumerate(pkeys)]
            psq = [per_proj[pk]["operators"][perm_ops[idx]][qname]["eval_out_sqnr_db"] for idx, pk in enumerate(pkeys)]
            perm_l2_means.append(statistics.mean(pl2))
            perm_sq_means.append(statistics.mean(psq))

        mean_cal_sel_l2 = statistics.mean(cal_sel_eval_l2s)
        mean_cal_sel_sq = statistics.mean(cal_sel_eval_sqs)
        mean_oracle_l2 = statistics.mean(oracle_eval_l2s)
        mean_oracle_sq = statistics.mean(oracle_eval_sqs)
        mean_shuf_l2 = statistics.mean(perm_l2_means)
        mean_shuf_sq = statistics.mean(perm_sq_means)
        mean_id_l2 = statistics.mean(id_eval_l2s)
        mean_s14u_l2 = statistics.mean(s14_u64_eval_l2s)
        mean_dsu_l2 = statistics.mean(dstar_u64_eval_l2s)

        quant_out[qname] = {
            "projection_count": n_p,
            "n_distinct_selected_ops": n_distinct,
            "selected_op_counts": op_counts,
            "cal_selected_map": cal_selected_map,
            "oracle_map": oracle_map,
            "cal_selected_mean_eval_rel_out_l2": _nz(mean_cal_sel_l2, 6),
            "cal_selected_mean_eval_out_sqnr_db": _nz(mean_cal_sel_sq, 6),
            "id_mean_eval_rel_out_l2": _nz(mean_id_l2, 6),
            "s14_u64_mean_eval_rel_out_l2": _nz(mean_s14u_l2, 6),
            "d_star_u64_mean_eval_rel_out_l2": _nz(mean_dsu_l2, 6),
            "wins_vs_id": wins_vs_id,
            "ties_vs_id": ties_vs_id,
            "losses_vs_id": losses_vs_id,
            "wins_vs_s14_u64": wins_vs_s14_u64,
            "ties_vs_s14_u64": ties_vs_s14_u64,
            "losses_vs_s14_u64": losses_vs_s14_u64,
            "wins_vs_d_star_u64": wins_vs_dstar_u64,
            "shuffled_null": {
                "seed": cell_seed,
                "n_permutations": SHUFFLE_NULL_N_PERMS,
                "primary_perm_map": primary_perm_map,
                "primary_perm_mean_eval_rel_out_l2": _nz(perm_l2_means[0], 6),
                "mean_eval_rel_out_l2": _nz(mean_shuf_l2, 6),
                "mean_eval_out_sqnr_db": _nz(mean_shuf_sq, 6),
                "degradation_rel_l2": _nz(mean_shuf_l2 - mean_cal_sel_l2, 6),
            },
            "oracle_upper_bound": {
                "scope_label": "CEILING_LEAKAGE_DIAGNOSTIC_ONLY",
                "mean_eval_rel_out_l2": _nz(mean_oracle_l2, 6),
                "mean_eval_out_sqnr_db": _nz(mean_oracle_sq, 6),
                "generalization_gap_rel_l2": _nz(mean_cal_sel_l2 - mean_oracle_l2, 6),
                "generalization_gap_sqnr_db": _nz(mean_oracle_sq - mean_cal_sel_sq, 6),
                "exact_agreement_count": agree_with_oracle,
                "exact_agreement_rate": _nz(agree_with_oracle / float(n_p), 6),
            },
            "per_projection": per_proj_detail,
        }
    return quant_out


# =============================================================================
# Section 4: Fail-Closed Thread-Safe 20 Hz Steady-Window NVML Monitor
# =============================================================================


class SteadyNvmlMonitor:
    """Thread-safe 20 Hz NVML monitor enforcing telemetry_complete & Lock pre-shutdown."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        poll_hz: float = 20.0,
        mock_power_w: float | None = None,
    ) -> None:
        self.device_index = int(device_index)
        self.interval_s = 1.0 / max(float(poll_hz), 1.0)
        self._mock_power_w = mock_power_w
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._pynvml: Any = None
        self._handle: Any = None
        self._fn_thr: Any = None
        self._initialized = False
        self.gpu_name = "mock-cpu" if mock_power_w is not None else "unknown"
        self.backend = "mock" if mock_power_w is not None else "uninitialized"
        self.poll_ok = 0
        self.poll_fail = 0
        self.thr_ok = 0
        self.thr_fail = 0
        self.peak_temp_c = 0.0
        self.max_mem_used_gib = 0.0
        self.throttle_mask_or = 0
        self._samples: list[tuple[float, float]] = []
        self._t0 = 0.0
        self._t1 = 0.0

    def start(self) -> None:
        if self._mock_power_w is None:
            import pynvml  # type: ignore[import-not-found]

            self._pynvml = pynvml
            try:
                pynvml.nvmlInit()
                self._initialized = True
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                name = pynvml.nvmlDeviceGetName(self._handle)
                self.gpu_name = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
                fn_thr = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
                if fn_thr is None:
                    fn_thr = getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
                require(fn_thr is not None, "NVML_NO_THROTTLE_FN", "Missing NVML clock throttle reason getter")
                self._fn_thr = fn_thr
                self.backend = "pynvml"
            except Exception:
                if self._initialized:
                    try:
                        pynvml.nvmlShutdown()
                    except Exception:
                        pass
                    self._initialized = False
                raise
        self._samples = []
        self._stop_evt.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._poll_loop, name="r5-nvml-20hz", daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_evt.is_set():
            ts = time.monotonic()
            if self._mock_power_w is not None:
                with self._lock:
                    self._samples.append((ts, float(self._mock_power_w)))
                    self.poll_ok += 1
                    self.thr_ok += 1
                    self.peak_temp_c = 44.0
                    self.max_mem_used_gib = 1.0
            else:
                try:
                    p_mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
                    temp = float(self._pynvml.nvmlDeviceGetTemperature(self._handle, self._pynvml.NVML_TEMPERATURE_GPU))
                    mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                    mem_gib = float(mem.used) / (1024.0 ** 3)
                    with self._lock:
                        self._samples.append((ts, float(p_mw) / 1000.0))
                        self.poll_ok += 1
                        if temp > self.peak_temp_c:
                            self.peak_temp_c = temp
                        if mem_gib > self.max_mem_used_gib:
                            self.max_mem_used_gib = mem_gib
                except Exception:
                    with self._lock:
                        self.poll_fail += 1
                try:
                    mask = int(self._fn_thr(self._handle))
                    with self._lock:
                        self.throttle_mask_or |= mask
                        self.thr_ok += 1
                except Exception:
                    with self._lock:
                        self.thr_fail += 1
            self._stop_evt.wait(self.interval_s)

    def stop(self, *, steps: int, total_tokens: int = 0, total_gb: float = 0.0) -> dict[str, Any]:
        require(steps > 0, "BAD_STEPS", f"steps must be > 0, got {steps}")
        self._stop_evt.set()
        thr = self._thread
        if thr is not None:
            thr.join(timeout=3.0)
        with self._lock:
            self._t1 = time.monotonic()
            samples = list(self._samples)
            if self._initialized and self._pynvml is not None and (thr is None or not thr.is_alive()):
                self._pynvml.nvmlShutdown()
                self._initialized = False
            self._thread = None
            poll_ok, poll_fail = self.poll_ok, self.poll_fail
            thr_ok, thr_fail = self.thr_ok, self.thr_fail
            peak_temp_c = self.peak_temp_c
            max_mem_gib = self.max_mem_used_gib
            throttle_mask_or = self.throttle_mask_or

        wall_s = max(self._t1 - self._t0, 1e-9)
        if len(samples) >= 2:
            e_j = samples[0][1] * max(samples[0][0] - self._t0, 0.0)
            for i in range(1, len(samples)):
                dt = max(samples[i][0] - samples[i - 1][0], 0.0)
                e_j += 0.5 * (samples[i - 1][1] + samples[i][1]) * dt
            e_j += samples[-1][1] * max(self._t1 - samples[-1][0], 0.0)
        elif len(samples) == 1:
            e_j = samples[0][1] * wall_s
        else:
            e_j = 0.0

        mean_w = e_j / wall_s if samples else 0.0
        telemetry_complete = bool(
            (self.backend in ("pynvml", "mock"))
            and poll_ok >= 35
            and poll_fail == 0
            and thr_ok >= 35
            and thr_fail == 0
            and wall_s >= 1.9
        )
        return {
            "gpu_name": self.gpu_name,
            "backend": self.backend,
            "wall_s": _nz(wall_s, 4),
            "steps": int(steps),
            "total_tokens": int(total_tokens),
            "sample_count": len(samples),
            "poll_ok": int(poll_ok),
            "poll_fail": int(poll_fail),
            "thr_ok": int(thr_ok),
            "thr_fail": int(thr_fail),
            "throttle_mask_or": int(throttle_mask_or),
            "telemetry_complete": telemetry_complete,
            "nvml_avg_power_w": _nz(mean_w, 2),
            "energy_joules": _nz(e_j, 3),
            "joules_per_step": _nz(e_j / float(steps), 5),
            "tok_per_j": _nz(float(total_tokens) / e_j, 3) if (total_tokens > 0 and e_j > 0.0) else 0.0,
            "gb_per_j": _nz(float(total_gb) / e_j, 3) if (total_gb > 0.0 and e_j > 0.0) else 0.0,
            "peak_temp_c": _nz(peak_temp_c, 1),
            "max_mem_used_gib": _nz(max_mem_gib, 3),
            "disclaimer": ENERGY_VARIANCE_DISCLAIMER,
        }


# =============================================================================
# Section 5: Arm C — Fused Triton D* (x) U_64 / Had.16.3 & Thue-Morse Co-Timing
# =============================================================================

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None  # type: ignore[assignment]

if triton is not None:
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=8, num_stages=2),
        ],
        key=["M", "K"],
    )
    @triton.jit
    def _triton_fused_scale_rot64_f32_kernel(
        x_ptr,
        d_ptr,
        h16_t_ptr,
        out_ptr,
        M,
        K,
        BLOCK_M: tl.constexpr,
        DO_H4: tl.constexpr,
    ):
        """FP32-exact (`input_precision='ieee'`) single-pass fused y = (x * d) @ R^T -> FP32."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_c = tl.arange(0, 16)
        k_base = pid_k * 64

        d0 = tl.load(d_ptr + k_base + 0 + offs_c).to(tl.float32)
        d1 = tl.load(d_ptr + k_base + 16 + offs_c).to(tl.float32)
        d2 = tl.load(d_ptr + k_base + 32 + offs_c).to(tl.float32)
        d3 = tl.load(d_ptr + k_base + 48 + offs_c).to(tl.float32)

        base = offs_m[:, None] * K + k_base + offs_c[None, :]
        x0 = tl.load(x_ptr + base + 0, mask=mask_m[:, None], other=0.0).to(tl.float32) * d0[None, :]
        x1 = tl.load(x_ptr + base + 16, mask=mask_m[:, None], other=0.0).to(tl.float32) * d1[None, :]
        x2 = tl.load(x_ptr + base + 32, mask=mask_m[:, None], other=0.0).to(tl.float32) * d2[None, :]
        x3 = tl.load(x_ptr + base + 48, mask=mask_m[:, None], other=0.0).to(tl.float32) * d3[None, :]

        h16_t = tl.load(h16_t_ptr + offs_c[:, None] * 16 + offs_c[None, :]).to(tl.float32)
        t0 = tl.dot(x0, h16_t, input_precision="ieee", out_dtype=tl.float32)
        t1 = tl.dot(x1, h16_t, input_precision="ieee", out_dtype=tl.float32)
        t2 = tl.dot(x2, h16_t, input_precision="ieee", out_dtype=tl.float32)
        t3 = tl.dot(x3, h16_t, input_precision="ieee", out_dtype=tl.float32)

        if DO_H4:
            s01 = t0 + t1
            d01 = t0 - t1
            s23 = t2 + t3
            d23 = t2 - t3
            y0 = (s01 + s23) * 0.5
            y1 = (d01 + d23) * 0.5
            y2 = (s01 - s23) * 0.5
            y3 = (d01 - d23) * 0.5
        else:
            y0 = t0
            y1 = t1
            y2 = t2
            y3 = t3

        tl.store(out_ptr + base + 0, y0, mask=mask_m[:, None])
        tl.store(out_ptr + base + 16, y1, mask=mask_m[:, None])
        tl.store(out_ptr + base + 32, y2, mask=mask_m[:, None])
        tl.store(out_ptr + base + 48, y3, mask=mask_m[:, None])

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 256}, num_warps=8, num_stages=2),
        ],
        key=["M", "K"],
    )
    @triton.jit
    def _triton_fused_scale_rot64_bf16_kernel(
        x_ptr,
        d_ptr,
        h16_t_ptr,
        out_ptr,
        M,
        K,
        BLOCK_M: tl.constexpr,
        DO_H4: tl.constexpr,
    ):
        """BF16-IO FP32-accumulated single-pass fused y = (x * d) @ R^T -> BF16 (4 B/elem)."""
        pid_k = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_c = tl.arange(0, 16)
        k_base = pid_k * 64

        d0 = tl.load(d_ptr + k_base + 0 + offs_c).to(tl.float32)
        d1 = tl.load(d_ptr + k_base + 16 + offs_c).to(tl.float32)
        d2 = tl.load(d_ptr + k_base + 32 + offs_c).to(tl.float32)
        d3 = tl.load(d_ptr + k_base + 48 + offs_c).to(tl.float32)

        base = offs_m[:, None] * K + k_base + offs_c[None, :]
        x0 = (tl.load(x_ptr + base + 0, mask=mask_m[:, None], other=0.0).to(tl.float32) * d0[None, :]).to(tl.bfloat16)
        x1 = (tl.load(x_ptr + base + 16, mask=mask_m[:, None], other=0.0).to(tl.float32) * d1[None, :]).to(tl.bfloat16)
        x2 = (tl.load(x_ptr + base + 32, mask=mask_m[:, None], other=0.0).to(tl.float32) * d2[None, :]).to(tl.bfloat16)
        x3 = (tl.load(x_ptr + base + 48, mask=mask_m[:, None], other=0.0).to(tl.float32) * d3[None, :]).to(tl.bfloat16)

        h16_t = tl.load(h16_t_ptr + offs_c[:, None] * 16 + offs_c[None, :]).to(tl.bfloat16)
        t0 = tl.dot(x0, h16_t, out_dtype=tl.float32)
        t1 = tl.dot(x1, h16_t, out_dtype=tl.float32)
        t2 = tl.dot(x2, h16_t, out_dtype=tl.float32)
        t3 = tl.dot(x3, h16_t, out_dtype=tl.float32)

        if DO_H4:
            s01 = t0 + t1
            d01 = t0 - t1
            s23 = t2 + t3
            d23 = t2 - t3
            y0 = (s01 + s23) * 0.5
            y1 = (d01 + d23) * 0.5
            y2 = (s01 - s23) * 0.5
            y3 = (d01 - d23) * 0.5
        else:
            y0 = t0
            y1 = t1
            y2 = t2
            y3 = t3

        tl.store(out_ptr + base + 0, y0.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(out_ptr + base + 16, y1.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(out_ptr + base + 32, y2.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(out_ptr + base + 48, y3.to(tl.bfloat16), mask=mask_m[:, None])

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 512}, num_warps=8, num_stages=2),
        ],
        key=["M16"],
    )
    @triton.jit
    def _triton_block16_unfused_bf16_kernel(
        x_ptr,
        h16_t_ptr,
        out_ptr,
        M16,
        BLOCK_M: tl.constexpr,
    ):
        """Unfused standalone 16D block rotation baseline (BF16 Tensor Cores)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M16
        offs_c = tl.arange(0, 16)
        h16_t = tl.load(h16_t_ptr + offs_c[:, None] * 16 + offs_c[None, :]).to(tl.bfloat16)
        base = offs_m[:, None] * 16 + offs_c[None, :]
        x = tl.load(x_ptr + base, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        y = tl.dot(x, h16_t, out_dtype=tl.float32)
        tl.store(out_ptr + base, y.to(tl.bfloat16), mask=mask_m[:, None])


def triton_fused_scale_rot(
    x: Any,
    d_f32: Any,
    h16_t: Any,
    *,
    do_h4: bool,
    out_fp32: bool,
    out: Any | None = None,
) -> Any:
    import torch

    require(triton is not None and x.is_cuda, "TRITON_CUDA_REQUIRED", "Triton CUDA required")
    m_rows, k = int(x.shape[0]), int(x.shape[1])
    require(k % 64 == 0 and int(d_f32.shape[0]) == k, "BAD_SHAPE", f"x={tuple(x.shape)}, d={tuple(d_f32.shape)}")
    x_c = x.contiguous()
    if out is None:
        out = torch.empty((m_rows, k), device=x.device, dtype=torch.float32 if out_fp32 else torch.bfloat16)
    grid = lambda meta: (k // 64, triton.cdiv(m_rows, meta["BLOCK_M"]))
    if out_fp32:
        _triton_fused_scale_rot64_f32_kernel[grid](x_c, d_f32, h16_t, out, m_rows, k, DO_H4=do_h4)
    else:
        _triton_fused_scale_rot64_bf16_kernel[grid](x_c, d_f32, h16_t, out, m_rows, k, DO_H4=do_h4)
    return out


def triton_block16_unfused_bf16(x_bf16: Any, h16_t_bf16: Any, out: Any | None = None) -> Any:
    import torch

    require(triton is not None and x_bf16.is_cuda, "TRITON_CUDA_REQUIRED", "Triton CUDA required")
    m_rows, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    require(k % 16 == 0, "BAD_K_16", f"K={k}")
    m16 = m_rows * (k // 16)
    x_c = x_bf16.contiguous()
    if out is None:
        out = torch.empty_like(x_c)
    grid = lambda meta: (triton.cdiv(m16, meta["BLOCK_M"]),)
    _triton_block16_unfused_bf16_kernel[grid](x_c, h16_t_bf16, out, m16)
    return out


def thue_morse_moments(schedule: str = THUE_MORSE_SCHEDULE) -> dict[str, int]:
    a_idx = [i for i, ch in enumerate(schedule) if ch == "A"]
    b_idx = [i for i, ch in enumerate(schedule) if ch == "B"]
    require(len(a_idx) == 4 and len(b_idx) == 4 and len(schedule) == 8, "BAD_TM_SCHED", f"{schedule!r}")
    a_lin, b_lin = sum(a_idx), sum(b_idx)
    a_quad, b_quad = sum(i * i for i in a_idx), sum(i * i for i in b_idx)
    return {
        "a_count": len(a_idx),
        "b_count": len(b_idx),
        "a_linear_sum": a_lin,
        "b_linear_sum": b_lin,
        "linear_moment_diff": a_lin - b_lin,
        "a_quadratic_sum": a_quad,
        "b_quadratic_sum": b_quad,
        "quadratic_moment_diff": a_quad - b_quad,
    }


def _bench_steady_nvml_only(
    fn: Callable[[], Any],
    *,
    med_ms_hint: float,
    bytes_per_call: int,
    tokens_per_call: int,
    steady_target_s: float = 2.15,
) -> dict[str, Any]:
    import torch

    batch_k = max(1, min(128, int(round(10.0 / max(med_ms_hint, 0.02)))))
    gb_per_call = float(bytes_per_call) / 1e9
    nvml = SteadyNvmlMonitor(device_index=0, poll_hz=20.0)
    torch.cuda.synchronize()
    nvml.start()
    t0 = time.monotonic()
    n_calls = 0
    while (time.monotonic() - t0) < steady_target_s or n_calls < 10:
        for _ in range(batch_k):
            fn()
        torch.cuda.synchronize()
        n_calls += batch_k
    return nvml.stop(
        steps=n_calls,
        total_tokens=tokens_per_call * n_calls,
        total_gb=gb_per_call * n_calls,
    )


def _bench_thue_morse_pair(
    fn_a: Callable[[], Any],
    fn_b: Callable[[], Any],
    *,
    m_rows: int,
    rw_bytes_a: int,
    rw_bytes_b: int,
    warmup: int = 12,
    slot_reps: int = 30,
    steady_target_s: float = 2.15,
) -> dict[str, Any]:
    """Run exact ABBABAAB Thue-Morse co-timing + steady 20 Hz NVML for pair (A=unfused, B=fused)."""
    import torch

    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    slot_medians: list[float] = []
    slot_means: list[float] = []
    for ch in THUE_MORSE_SCHEDULE:
        fn = fn_a if ch == "A" else fn_b
        times_ms: list[float] = []
        for _ in range(slot_reps):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            fn()
            ev1.record()
            torch.cuda.synchronize()
            times_ms.append(float(ev0.elapsed_time(ev1)))
        slot_medians.append(_nz(statistics.median(times_ms), 5))
        slot_means.append(_nz(statistics.mean(times_ms), 5))

    a_slots = [slot_medians[i] for i, ch in enumerate(THUE_MORSE_SCHEDULE) if ch == "A"]
    b_slots = [slot_medians[i] for i, ch in enumerate(THUE_MORSE_SCHEDULE) if ch == "B"]
    a_tm_ms = statistics.mean(a_slots)
    b_tm_ms = statistics.mean(b_slots)
    speedup_x = a_tm_ms / b_tm_ms
    fused_gb_per_s = (float(rw_bytes_b) / 1e9) / (b_tm_ms / 1000.0)
    unfused_eff_gb_per_s = (float(rw_bytes_a) / 1e9) / (a_tm_ms / 1000.0)

    nvml_a = _bench_steady_nvml_only(
        fn_a,
        med_ms_hint=a_tm_ms,
        bytes_per_call=rw_bytes_a,
        tokens_per_call=m_rows,
        steady_target_s=steady_target_s,
    )
    nvml_b = _bench_steady_nvml_only(
        fn_b,
        med_ms_hint=b_tm_ms,
        bytes_per_call=rw_bytes_b,
        tokens_per_call=m_rows,
        steady_target_s=steady_target_s,
    )

    return {
        "schedule": THUE_MORSE_SCHEDULE,
        "slot_reps": slot_reps,
        "slot_median_ms": slot_medians,
        "slot_mean_ms": slot_means,
        "unfused_tm_ms": _nz(a_tm_ms, 5),
        "fused_tm_ms": _nz(b_tm_ms, 5),
        "tm_delta_ms": _nz(a_tm_ms - b_tm_ms, 5),
        "speedup_x": _nz(speedup_x, 4),
        "rw_bytes_unfused": int(rw_bytes_a),
        "rw_bytes_fused": int(rw_bytes_b),
        "unfused_gb_per_s": _nz(unfused_eff_gb_per_s, 2),
        "fused_gb_per_s": _nz(fused_gb_per_s, 2),
        "nvml_unfused": nvml_a,
        "nvml_fused": nvml_b,
        "tok_per_j_ratio_fused_over_unfused": _nz(
            nvml_b["tok_per_j"] / max(nvml_a["tok_per_j"], 1e-12), 4
        ),
    }


def run_arm_c_triton_thue_morse(device: Any) -> dict[str, Any]:
    """Verify FP32-exact & BF16-IO Triton fused D* (x) U_64 / Had.16.3 and run ABBABAAB H200 benchmarks."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    ops_np = build_rotation_ops_np()
    ortho_errs = bf16_matrix_ortho_errors()

    had163_f32 = torch.from_numpy(ops_np["had163"].copy()).to(device=device, dtype=torch.float32).contiguous()
    had163_t_f32 = torch.from_numpy(ops_np["had163"].T.copy()).to(device=device, dtype=torch.float32).contiguous()
    had163_t_bf16 = had163_t_f32.to(torch.bfloat16).contiguous()
    h16_t_f32 = torch.from_numpy(ops_np["h16"].T.copy()).to(device=device, dtype=torch.float32).contiguous()
    h16_t_bf16 = h16_t_f32.to(torch.bfloat16).contiguous()
    u64_t_f32 = torch.from_numpy(ops_np["u64"].T.copy()).to(device=device, dtype=torch.float32).contiguous()
    gsr64_t_f32 = torch.from_numpy(ops_np["gsr64"].T.copy()).to(device=device, dtype=torch.float32).contiguous()
    gsr64_t_bf16 = gsr64_t_f32.to(torch.bfloat16).contiguous()

    # 1. Exact Numerical Parity Suite (FP32-in -> FP32-out, BF16-in -> FP32-out, Roundtrip, and BF16-IO).
    gen = torch.Generator(device="cpu").manual_seed(20260502)
    m_chk, k_chk = 512, 1024
    x_f32 = torch.randn((m_chk, k_chk), generator=gen, dtype=torch.float32).to(device)
    x_bf16 = x_f32.to(torch.bfloat16)
    d_raw = torch.exp(0.35 * torch.randn((k_chk,), generator=gen, dtype=torch.float32)).to(device)
    d_inv = 1.0 / d_raw
    ones_d = torch.ones((k_chk,), device=device, dtype=torch.float32)

    # Exact FP32 reference: (x * d) @ R^T
    ref_u64_f32in = ((x_f32 * d_raw.unsqueeze(0)).reshape(-1, 64) @ u64_t_f32).reshape(m_chk, k_chk)
    ref_u64_bf16in = ((x_bf16.float() * d_raw.unsqueeze(0)).reshape(-1, 64) @ u64_t_f32).reshape(m_chk, k_chk)
    ref_h163_f32in = ((x_f32 * d_raw.unsqueeze(0)).reshape(-1, 16) @ had163_t_f32).reshape(m_chk, k_chk)
    ref_h163_bf16in = ((x_bf16.float() * d_raw.unsqueeze(0)).reshape(-1, 16) @ had163_t_f32).reshape(m_chk, k_chk)

    # Triton FP32-exact (`ieee`) fused forward + roundtrip inverse.
    tri_u64_f32in = triton_fused_scale_rot(x_f32, d_raw, had163_t_f32, do_h4=True, out_fp32=True)
    tri_u64_bf16in = triton_fused_scale_rot(x_bf16, d_raw, had163_t_f32, do_h4=True, out_fp32=True)
    tri_u64_rt = triton_fused_scale_rot(tri_u64_f32in, ones_d, had163_f32, do_h4=True, out_fp32=True) * d_inv.unsqueeze(0)

    tri_h163_f32in = triton_fused_scale_rot(x_f32, d_raw, had163_t_f32, do_h4=False, out_fp32=True)
    tri_h163_bf16in = triton_fused_scale_rot(x_bf16, d_raw, had163_t_f32, do_h4=False, out_fp32=True)
    tri_h163_rt = triton_fused_scale_rot(tri_h163_f32in, ones_d, had163_f32, do_h4=False, out_fp32=True) * d_inv.unsqueeze(0)

    # Triton BF16-IO fused forward (FP32 scale + FP32 accum -> BF16 store).
    tri_u64_bf16io = triton_fused_scale_rot(x_bf16, d_raw, had163_t_bf16, do_h4=True, out_fp32=False)
    tri_h163_bf16io = triton_fused_scale_rot(x_bf16, d_raw, had163_t_bf16, do_h4=False, out_fp32=False)

    all_fin = bool(
        torch.isfinite(tri_u64_f32in).all().item()
        and torch.isfinite(tri_u64_bf16in).all().item()
        and torch.isfinite(tri_u64_rt).all().item()
        and torch.isfinite(tri_h163_f32in).all().item()
        and torch.isfinite(tri_h163_bf16in).all().item()
        and torch.isfinite(tri_h163_rt).all().item()
        and torch.isfinite(tri_u64_bf16io).all().item()
        and torch.isfinite(tri_h163_bf16io).all().item()
    )

    parity = {
        "check_shape": [m_chk, k_chk],
        "u64_f32in_to_f32_max_abs_err": _nz(float((tri_u64_f32in - ref_u64_f32in).abs().max().item()), 8),
        "u64_bf16in_to_f32_max_abs_err": _nz(float((tri_u64_bf16in - ref_u64_bf16in).abs().max().item()), 8),
        "u64_f32_roundtrip_max_abs_err": _nz(float((tri_u64_rt - x_f32).abs().max().item()), 8),
        "had163_f32in_to_f32_max_abs_err": _nz(float((tri_h163_f32in - ref_h163_f32in).abs().max().item()), 8),
        "had163_bf16in_to_f32_max_abs_err": _nz(float((tri_h163_bf16in - ref_h163_bf16in).abs().max().item()), 8),
        "had163_f32_roundtrip_max_abs_err": _nz(float((tri_h163_rt - x_f32).abs().max().item()), 8),
        "u64_bf16io_vs_f32_max_abs_err": _nz(float((tri_u64_bf16io.float() - ref_u64_bf16in).abs().max().item()), 6),
        "had163_bf16io_vs_f32_max_abs_err": _nz(float((tri_h163_bf16io.float() - ref_h163_bf16in).abs().max().item()), 6),
        "all_finite": all_fin,
    }
    del (
        x_f32, x_bf16, d_raw, d_inv, ones_d,
        ref_u64_f32in, ref_u64_bf16in, ref_h163_f32in, ref_h163_bf16in,
        tri_u64_f32in, tri_u64_bf16in, tri_u64_rt,
        tri_h163_f32in, tri_h163_bf16in, tri_h163_rt,
        tri_u64_bf16io, tri_h163_bf16io,
    )
    torch.cuda.empty_cache()

    # 2. Thue-Morse (ABBABAAB) Co-Timed Benchmarks + Steady 20 Hz NVML across all 4 shapes.
    shapes_out: dict[str, Any] = {}
    pair_speedups: dict[str, list[float]] = {pk: [] for pk in KERNEL_PAIRS}

    for s_idx, (m_rows, k_cols) in enumerate(KERNEL_SHAPES):
        slug = f"{m_rows}x{k_cols}"
        g_s = torch.Generator(device="cpu").manual_seed(20260510 + s_idx)
        x_b = torch.randn((m_rows, k_cols), generator=g_s, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        d_f = torch.exp(0.25 * torch.randn((k_cols,), generator=g_s, dtype=torch.float32)).to(device)
        d_b = d_f.to(torch.bfloat16)

        out_bf16_fused = torch.empty((m_rows, k_cols), device=device, dtype=torch.bfloat16)
        out_bf16_unfused = torch.empty((m_rows, k_cols), device=device, dtype=torch.bfloat16)
        out_f32_fused = torch.empty((m_rows, k_cols), device=device, dtype=torch.float32)
        out_f32_unfused = torch.empty((m_rows, k_cols), device=device, dtype=torch.float32)

        # Effective HBM read+write bytes (ignoring tiny K*4B scale vector cached in L2).
        rw_bf16_fused = m_rows * k_cols * 4       # 2B read + 2B write
        rw_bf16_unfused = m_rows * k_cols * 8     # pass 1 (2+2) + pass 2 (2+2)
        rw_f32_fused = m_rows * k_cols * 6        # 2B read + 4B write
        # Nominal two-pass model (14 B/elem = [2+4] + [4+4]); eager .to(f32) + *d_f may add 8 B/elem intermediate.
        rw_f32_unfused = m_rows * k_cols * 14     # pass 1 (2+4) + pass 2 (4+4)

        def _unfused_bf16_u64() -> Any:
            xs = x_b * d_b
            return torch.matmul(xs.view(-1, 64), gsr64_t_bf16, out=out_bf16_unfused.view(-1, 64)).view(m_rows, k_cols)

        def _fused_bf16_u64() -> Any:
            return triton_fused_scale_rot(x_b, d_f, had163_t_bf16, do_h4=True, out_fp32=False, out=out_bf16_fused)

        def _unfused_bf16_h16() -> Any:
            xs = x_b * d_b
            return triton_block16_unfused_bf16(xs, h16_t_bf16, out=out_bf16_unfused)

        def _fused_bf16_h163() -> Any:
            return triton_fused_scale_rot(x_b, d_f, had163_t_bf16, do_h4=False, out_fp32=False, out=out_bf16_fused)

        def _unfused_f32_u64() -> Any:
            xs = x_b.to(torch.float32) * d_f
            return torch.matmul(xs.view(-1, 64), gsr64_t_f32, out=out_f32_unfused.view(-1, 64)).view(m_rows, k_cols)

        def _fused_f32_u64() -> Any:
            return triton_fused_scale_rot(x_b, d_f, had163_t_f32, do_h4=True, out_fp32=True, out=out_f32_fused)

        def _unfused_f32_h16() -> Any:
            xs = x_b.to(torch.float32) * d_f
            return torch.matmul(xs.view(-1, 16), h16_t_f32, out=out_f32_unfused.view(-1, 16)).view(m_rows, k_cols)

        def _fused_f32_h163() -> Any:
            return triton_fused_scale_rot(x_b, d_f, had163_t_f32, do_h4=False, out_fp32=True, out=out_f32_fused)

        pair_fns: dict[str, tuple[Callable[[], Any], Callable[[], Any], int, int]] = {
            "bf16_dstar_u64": (_unfused_bf16_u64, _fused_bf16_u64, rw_bf16_unfused, rw_bf16_fused),
            "bf16_dstar_had163": (_unfused_bf16_h16, _fused_bf16_h163, rw_bf16_unfused, rw_bf16_fused),
            "f32_dstar_u64": (_unfused_f32_u64, _fused_f32_u64, rw_f32_unfused, rw_f32_fused),
            "f32_dstar_had163": (_unfused_f32_h16, _fused_f32_h163, rw_f32_unfused, rw_f32_fused),
        }

        pairs_res: dict[str, Any] = {}
        a_tm_idx = [i for i, ch in enumerate(THUE_MORSE_SCHEDULE) if ch == "A"]
        b_tm_idx = [i for i, ch in enumerate(THUE_MORSE_SCHEDULE) if ch == "B"]
        for pname in KERNEL_PAIRS:
            fna, fnb, rwa, rwb = pair_fns[pname]
            res = _bench_thue_morse_pair(
                fna, fnb, m_rows=m_rows, rw_bytes_a=rwa, rw_bytes_b=rwb, warmup=12, slot_reps=30, steady_target_s=2.15
            )
            pairs_res[pname] = res
            slots = res["slot_median_ms"]
            exact_sp = statistics.mean(slots[i] for i in a_tm_idx) / statistics.mean(slots[i] for i in b_tm_idx)
            pair_speedups[pname].append(exact_sp)
            print(
                f"[r5-arm-c] {slug} {pname}: unfused={res['unfused_tm_ms']}ms fused={res['fused_tm_ms']}ms "
                f"speedup={res['speedup_x']}x bw={res['fused_gb_per_s']}GB/s "
                f"nvml={res['nvml_fused']['nvml_avg_power_w']}W tok/J={res['nvml_fused']['tok_per_j']}",
                flush=True,
            )

        shapes_out[slug] = {"shape": [m_rows, k_cols], "pairs": pairs_res}
        del x_b, d_f, d_b, out_bf16_fused, out_bf16_unfused, out_f32_fused, out_f32_unfused
        torch.cuda.empty_cache()

    geomean_speedups = {pk: _nz(_geomean(pair_speedups[pk]), 4) for pk in KERNEL_PAIRS}
    return {
        "bf16_matrix_ortho_errors": ortho_errs,
        "thue_morse_schedule": THUE_MORSE_SCHEDULE,
        "thue_morse_moments": thue_morse_moments(THUE_MORSE_SCHEDULE),
        "parity": parity,
        "shapes": shapes_out,
        "geomean_speedup_x": geomean_speedups,
    }


# =============================================================================
# Section 6: Model Loading, Disjoint Forward Capture & Isolated Frame Teardown
# =============================================================================


def _find_snapshot_dir(hub_root: Path, cache_slug: str) -> Path:
    snaps_dir = hub_root / cache_slug / "snapshots"
    require(snaps_dir.is_dir(), "MISSING_SNAPSHOT_DIR", f"Missing snapshot dir: {snaps_dir}")
    snaps = sorted(p for p in snaps_dir.iterdir() if p.is_dir())
    require(len(snaps) > 0, "EMPTY_SNAPSHOT_DIR", f"No snapshot found in {snaps_dir}")
    return snaps[-1]


def _capture_model_activations_and_weights(
    mk: str,
    spec: dict[str, Any],
    snap_dir: Path,
    device: Any,
) -> tuple[dict[tuple[int, str], Any], dict[tuple[int, str], Any], dict[tuple[int, str], Any]]:
    """Load model, capture strictly disjoint cal & eval pre-inputs on CPU, clone 21 target weights to CPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    layers: list[int] = spec["layers"]
    has_bos = bool(spec["has_bos"])
    bos_id = spec["bos_token_id"]

    tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True, use_fast=True)
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "local_files_only": True}
    try:
        import accelerate  # noqa: F401
        load_kwargs["device_map"] = "cuda:0"
    except ImportError:
        pass

    try:
        model = AutoModelForCausalLM.from_pretrained(str(snap_dir), **load_kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(str(snap_dir), **load_kwargs)

    if "device_map" not in load_kwargs:
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    print(f"[r5] loaded {mk} in {time.monotonic()-t0:.1f}s | vram={torch.cuda.memory_allocated(device)/1e9:.2f}GB", flush=True)

    target_mods: dict[tuple[int, str], Any] = {}
    weights_cpu: dict[tuple[int, str], Any] = {}
    for l_i in layers:
        lay = backbone.layers[l_i]
        for p_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(lay.self_attn, p_name, None)
            require(mod is not None, "MISSING_ATTN_PROJ", f"{mk} L{l_i} missing self_attn.{p_name}")
            target_mods[(l_i, p_name)] = mod
            weights_cpu[(l_i, p_name)] = mod.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        for p_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(lay.mlp, p_name, None)
            require(mod is not None, "MISSING_MLP_PROJ", f"{mk} L{l_i} missing mlp.{p_name}")
            target_mods[(l_i, p_name)] = mod
            weights_cpu[(l_i, p_name)] = mod.weight.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()

    def _encode_fixed(prompts: tuple[tuple[str, str], ...], content_len: int = 128) -> list[list[int]]:
        seqs: list[list[int]] = []
        for topic, text in prompts:
            full_text = _full_prompt_text(topic, text)
            ids = [int(x) for x in tok.encode(full_text, add_special_tokens=False)]
            require(len(ids) >= content_len, "PROMPT_TOO_SHORT", f"{mk} {topic}: {len(ids)} < {content_len}")
            ids = ids[:content_len]
            if has_bos:
                require(bos_id is not None, "MISSING_BOS_ID", f"{mk} missing bos_token_id")
                ids = [int(bos_id)] + ids
            seqs.append(ids)
        return seqs

    cal_seqs = _encode_fixed(_CAL_TOPICS, 128)
    eval_seqs = _encode_fixed(_EVAL_TOPICS, 128)

    def _capture(seqs: list[list[int]], batch_size: int = 4) -> dict[tuple[int, str], Any]:
        bufs: dict[tuple[int, str], list[Any]] = {k: [] for k in target_mods}
        cur_bsz = [0]
        hooks = []

        def _make_pre(key: tuple[int, str]) -> Any:
            def _pre(_mod: Any, inp: tuple[Any, ...]) -> None:
                x = inp[0].detach()
                if has_bos:
                    if x.ndim == 3:
                        x = x[:, 1:, :]
                    elif x.ndim == 2 and x.shape[0] == cur_bsz[0] * 129:
                        x = x.reshape(cur_bsz[0], 129, -1)[:, 1:, :]
                bufs[key].append(x.reshape(-1, x.shape[-1]).to(dtype=torch.float32, device="cpu"))
            return _pre

        for k, mod in target_mods.items():
            hooks.append(mod.register_forward_pre_hook(_make_pre(k)))
        try:
            with torch.inference_mode():
                for i in range(0, len(seqs), batch_size):
                    sub = seqs[i : i + batch_size]
                    cur_bsz[0] = len(sub)
                    batch = torch.tensor(sub, dtype=torch.long, device=device)
                    _ = model(input_ids=batch, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        out_map: dict[tuple[int, str], Any] = {}
        expected_tokens = len(seqs) * 128
        for k, chunks in bufs.items():
            require(len(chunks) > 0, "EMPTY_HOOK_CAPTURE", f"{mk} {k} captured 0 chunks")
            cat = torch.cat(chunks, dim=0)
            require(int(cat.shape[0]) == expected_tokens, "BAD_CAPTURED_TOKENS",
                    f"{mk} {k}: expected {expected_tokens}, got {int(cat.shape[0])}")
            out_map[k] = cat
        return out_map

    cal_acts = _capture(cal_seqs, batch_size=4)
    eval_acts = _capture(eval_seqs, batch_size=4)
    return weights_cpu, cal_acts, eval_acts


def _run_model_arms_ab(
    mk: str,
    model_idx: int,
    spec: dict[str, Any],
    snap_dir: Path,
    had163_f32: Any,
    u64_f32: Any,
    device: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Arms A & B for one model with full model GPU release BEFORE evaluating weights."""
    import torch

    t0 = time.monotonic()
    # Isolated helper frame: model & hooks are completely released when this returns!
    weights_cpu, cal_acts, eval_acts = _capture_model_activations_and_weights(mk, spec, snap_dir, device)
    gc.collect()
    torch.cuda.empty_cache()

    torch.backends.cuda.matmul.allow_tf32 = False
    per_proj: dict[str, Any] = {}
    for l_i in spec["layers"]:
        for p_name in PROJECTIONS:
            key = (l_i, p_name)
            w_gpu = weights_cpu[key].to(device=device, non_blocking=False)
            per_proj[f"L{l_i}_{p_name}"] = eval_projection_arms_ab(
                w_gpu, cal_acts[key], eval_acts[key], had163_f32, u64_f32
            )
            del w_gpu
    weights_cpu.clear()
    cal_acts.clear()
    eval_acts.clear()
    gc.collect()
    torch.cuda.empty_cache()

    arm_a_model = {
        "hf_id": spec["hf_id"],
        "layers": spec["layers"],
        "projection_count": len(per_proj),
        "n_cal_prompts": len(_CAL_TOPICS),
        "n_eval_prompts": len(_EVAL_TOPICS),
        "summary": summarize_arm_a_model(per_proj),
        "projections": per_proj,
        "wall_s": _nz(time.monotonic() - t0, 2),
    }
    arm_b_model = compute_arm_b_selector_for_model(mk, per_proj, model_idx)
    return arm_a_model, arm_b_model


# =============================================================================
# Section 7: Preregistered Kill Gate Evaluator (G1..G7, Fail-Closed)
# =============================================================================


def evaluate_kill_gates(payload: dict[str, Any]) -> dict[str, Any]:
    arm_a = payload["arm_a"]["models"]
    arm_b = payload["arm_b"]["models"]
    arm_c = payload["arm_c"]
    meta = payload["meta"]

    # G1: D* vs S14 & Id + S12 overshoot + R5 wrong_inv collapse.
    dstar_vs_s14_nv64 = sum(
        arm_a[m]["summary"]["d_star_u64"]["nvfp4_g64"]["mean_eval_rel_out_l2"]
        < arm_a[m]["summary"]["s14_u64"]["nvfp4_g64"]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
    )
    dstar_vs_s14_i64 = sum(
        arm_a[m]["summary"]["d_star_u64"]["int4_g64"]["mean_eval_rel_out_l2"]
        < arm_a[m]["summary"]["s14_u64"]["int4_g64"]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
    )
    dstar_vs_id_all = all(
        arm_a[m]["summary"]["d_star_u64"][q]["mean_eval_rel_out_l2"]
        < arm_a[m]["summary"]["id"][q]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
        for q in ("nvfp4_g64", "int4_g64")
    )
    s12_overshoot_all = all(
        arm_a[m]["summary"]["s12_u64"][q]["mean_eval_rel_out_l2"]
        > arm_a[m]["summary"]["s14_u64"][q]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
        for q in QUANTIZERS
    )
    r5_wrong_inv_all = all(
        arm_a[m]["summary"]["d_star_u64_wrong_inv_r5"][q]["mean_eval_rel_out_l2"] > 0.50
        and arm_a[m]["summary"]["d_star_u64_wrong_inv_r5"][q]["mean_eval_out_sqnr_db"] < 6.0
        for m in MODEL_ORDER
        for q in QUANTIZERS
    )
    g1_pass = bool(
        dstar_vs_s14_nv64 >= 2
        and dstar_vs_s14_i64 >= 2
        and dstar_vs_id_all
        and s12_overshoot_all
        and r5_wrong_inv_all
    )

    # G2: Had.16.3 vs U_64 block-commensurability split.
    g16_had_wins = all(
        arm_a[m]["summary"]["d_star_had163"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        < arm_a[m]["summary"]["d_star_u64"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        and arm_a[m]["summary"]["s14_had163"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        < arm_a[m]["summary"]["s14_u64"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
    )
    g64_u64_wins = all(
        arm_a[m]["summary"]["d_star_u64"][q]["mean_eval_rel_out_l2"]
        < arm_a[m]["summary"]["d_star_had163"][q]["mean_eval_rel_out_l2"]
        and arm_a[m]["summary"]["s14_u64"][q]["mean_eval_rel_out_l2"]
        < arm_a[m]["summary"]["s14_had163"][q]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
        for q in ("nvfp4_g64", "int4_g64")
    )
    g2_pass = bool(g16_had_wins and g64_u64_wins)

    # G3: Calibration-frozen selector beats BOTH id AND s14_u64 across 3/3 models on nvfp4_g16 & nvfp4_g64.
    g3_pass = all(
        arm_b[m][q]["cal_selected_mean_eval_rel_out_l2"] < arm_a[m]["summary"]["id"][q]["mean_eval_rel_out_l2"]
        and arm_b[m][q]["cal_selected_mean_eval_out_sqnr_db"] > arm_a[m]["summary"]["id"][q]["mean_eval_out_sqnr_db"]
        and arm_b[m][q]["cal_selected_mean_eval_rel_out_l2"] < arm_a[m]["summary"]["s14_u64"][q]["mean_eval_rel_out_l2"]
        and arm_b[m][q]["cal_selected_mean_eval_out_sqnr_db"] > arm_a[m]["summary"]["s14_u64"][q]["mean_eval_out_sqnr_db"]
        for m in MODEL_ORDER
        for q in ("nvfp4_g16", "nvfp4_g64")
    )

    # G4: Qwen3-14B L2_gate_proj dipole protection + shuffled null degradation + oracle upper bound.
    l2_gate = arm_b["qwen3_14b"]["nvfp4_g16"]["per_projection"]["L2_gate_proj"]
    l2_gate_ok = bool(
        l2_gate["cal_selected_eval_out_sqnr_db"] >= l2_gate["id_eval_out_sqnr_db"] - 0.50
        and (l2_gate["cal_selected_eval_out_sqnr_db"] - l2_gate["s14_u64_eval_out_sqnr_db"]) >= 2.0
        and l2_gate["cal_selected_eval_rel_out_l2"] < l2_gate["s14_u64_eval_rel_out_l2"]
    )
    shuf_ok = all(
        (arm_b[m][q]["n_distinct_selected_ops"] < 2)
        or (arm_b[m][q]["shuffled_null"]["mean_eval_rel_out_l2"] > arm_b[m][q]["cal_selected_mean_eval_rel_out_l2"])
        for m in MODEL_ORDER
        for q in QUANTIZERS
    )
    oracle_ok = all(
        arm_b[m][q]["oracle_upper_bound"]["mean_eval_rel_out_l2"] <= arm_b[m][q]["cal_selected_mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
        for q in QUANTIZERS
    )
    g4_pass = bool(l2_gate_ok and shuf_ok and oracle_ok)

    # G5: FP32-exact Triton parity <= 1e-5 + BF16-IO <= 2e-2 + BF16 ortho == 0.0.
    par = arm_c["parity"]
    orth = arm_c["bf16_matrix_ortho_errors"]
    g5_pass = bool(
        par["all_finite"] is True
        and par["u64_f32in_to_f32_max_abs_err"] <= 1e-5
        and par["u64_bf16in_to_f32_max_abs_err"] <= 1e-5
        and par["u64_f32_roundtrip_max_abs_err"] <= 1e-5
        and par["had163_f32in_to_f32_max_abs_err"] <= 1e-5
        and par["had163_bf16in_to_f32_max_abs_err"] <= 1e-5
        and par["had163_f32_roundtrip_max_abs_err"] <= 1e-5
        and par["u64_bf16io_vs_f32_max_abs_err"] <= 2e-2
        and par["had163_bf16io_vs_f32_max_abs_err"] <= 2e-2
        and orth["u64"] == 0.0
        and orth["had163"] == 0.0
    )

    # G6: Thue-Morse ABBABAAB fused speedups >= 1.25x & >= 1500 GB/s on 8192x14336.
    tm = arm_c["thue_morse_moments"]
    gms = arm_c["geomean_speedup_x"]
    shapes = arm_c["shapes"]
    g6_pass = bool(
        tm["linear_moment_diff"] == 0
        and tm["quadratic_moment_diff"] == 0
        and gms["bf16_dstar_u64"] >= 1.25
        and all(shapes[s]["pairs"]["bf16_dstar_u64"]["speedup_x"] > 1.0 for s in shapes)
        and shapes["8192x14336"]["pairs"]["bf16_dstar_u64"]["fused_gb_per_s"] >= 1500.0
        and gms["bf16_dstar_had163"] >= 1.25
        and gms["f32_dstar_u64"] >= 1.25
        and gms["f32_dstar_had163"] >= 1.25
    )

    # G7: Steady 20 Hz NVML (32/32) + tok/J gain on 8192x14336 + <50 MiB teardown + <=$2.00 / <=1200s.
    nvml_recs: list[dict[str, Any]] = []
    for s in shapes:
        for p in KERNEL_PAIRS:
            nvml_recs.append(shapes[s]["pairs"][p]["nvml_unfused"])
            nvml_recs.append(shapes[s]["pairs"][p]["nvml_fused"])
    nvml_all_ok = len(nvml_recs) == 32 and all(
        r["sample_count"] >= 35
        and r["wall_s"] >= 1.9
        and r["poll_fail"] == 0
        and r["thr_fail"] == 0
        and r["telemetry_complete"] is True
        and r["nvml_avg_power_w"] > 50.0
        and r["tok_per_j"] > 0.0
        for r in nvml_recs
    )
    p8192 = shapes["8192x14336"]["pairs"]["bf16_dstar_u64"]
    tokj_ok = bool(p8192["nvml_fused"]["tok_per_j"] > p8192["nvml_unfused"]["tok_per_j"])
    g7_pass = bool(
        nvml_all_ok
        and tokj_ok
        and meta["final_gpu_alloc_bytes"] < MAX_TEARDOWN_BYTES
        and meta["estimated_usd"] <= R5_SPEND_CAP_USD
        and meta["gpu_wall_s"] <= R5_H200_TIMEOUT_S
        and meta["local_gpu_used"] is False
    )

    gates = {
        "G1_dstar_and_s12_overshoot": "PROMOTE" if g1_pass else "FALSIFIED",
        "G2_had163_vs_u64_block_split": "PROMOTE" if g2_pass else "FALSIFIED",
        "G3_cal_frozen_selector": "PROMOTE" if g3_pass else "FALSIFIED",
        "G4_l2_gate_dipole_and_controls": "PROMOTE" if g4_pass else "FALSIFIED",
        "G5_triton_fp32_exact_parity": "PROMOTE" if g5_pass else "FALSIFIED",
        "G6_thue_morse_fused_speedup": "PROMOTE" if g6_pass else "FALSIFIED",
        "G7_steady_nvml_and_budget": "PROMOTE" if g7_pass else "FALSIFIED",
    }
    promoted = sum(1 for v in gates.values() if v == "PROMOTE")
    return {
        "gates": gates,
        "promoted_count": promoted,
        "total_gates": len(gates),
        "overall_status": "ALL_PROMOTED" if promoted == len(gates) else "PARTIAL_OR_FALSIFIED",
        "diagnostics": {
            "dstar_vs_s14_wins_nvfp4_g64": dstar_vs_s14_nv64,
            "dstar_vs_s14_wins_int4_g64": dstar_vs_s14_i64,
            "s12_overshoot_9_of_9": s12_overshoot_all,
            "r5_wrong_inv_9_of_9": r5_wrong_inv_all,
            "g16_had163_beats_u64_3_of_3": g16_had_wins,
            "g64_u64_beats_had163_3_of_3": g64_u64_wins,
            "l2_gate_proj_ok": l2_gate_ok,
            "shuffled_null_ok": shuf_ok,
            "oracle_upper_bound_ok": oracle_ok,
            "nvml_records_checked": len(nvml_recs),
            "nvml_all_ok": nvml_all_ok,
            "tok_per_j_8192x14336_ok": tokj_ok,
        },
    }


# =============================================================================
# Section 8: Local CPU Preflight Selftest (`0` Local GPU!)
# =============================================================================


def run_cpu_selftest() -> dict[str, Any]:
    """Full offline CPU-only verification of all Round 05 math, selectors, Thue-Morse, and NVML."""
    import torch

    require(not torch.cuda.is_available(), "LOCAL_GPU_FORBIDDEN", "Run with CUDA_VISIBLE_DEVICES=''")
    t0 = time.monotonic()

    # 1. Verify locked PREREGISTRATION.md SHA-256.
    prereg_path = Path(__file__).resolve().parent / "PREREGISTRATION.md"
    require(prereg_path.is_file(), "MISSING_PREREG", f"Missing {prereg_path}")
    got_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    require(got_sha == PREREG_SHA256, "PREREG_SHA_MISMATCH", f"expected {PREREG_SHA256}, got {got_sha}")

    # 2. Verify disjoint prompt manifest.
    pman = _prompt_manifest()

    # 3. Verify dyadic orthogonality & Kronecker factorization.
    ops = build_rotation_ops_np()
    ortho = bf16_matrix_ortho_errors()
    require(ortho["u64"] == 0.0 and ortho["had163"] == 0.0 and ortho["h16"] == 0.0, "ORTHO_ERR", f"{ortho}")
    require(ortho["gsr64"] > 1e-3, "GSR_ORTHO", f"{ortho}")

    had163_f32 = torch.from_numpy(ops["had163"].copy()).to(torch.float32)
    u64_f32 = torch.from_numpy(ops["u64"].copy()).to(torch.float32)
    h4_f32 = torch.from_numpy(ops["h4"].copy()).to(torch.float32)

    # Verify Kronecker butterfly matches dense U_64 to < 1e-6 on CPU.
    gen = torch.Generator(device="cpu").manual_seed(20260599)
    x_k = torch.randn((32, 128), generator=gen, dtype=torch.float32)
    d_k = torch.exp(0.3 * torch.randn((128,), generator=gen, dtype=torch.float32))
    y_dense = ((x_k * d_k.unsqueeze(0)).reshape(-1, 64) @ u64_f32.T).reshape(32, 128)
    xs = (x_k * d_k.unsqueeze(0)).reshape(-1, 4, 16)
    t_b = xs @ had163_f32.T
    y_kron = torch.einsum("ij,njk->nik", h4_f32, t_b).reshape(32, 128)
    kron_err = float((y_dense - y_kron).abs().max().item())
    require(kron_err <= 1e-5, "KRON_PARITY_FAIL", f"kron_err={kron_err}")

    # 4. Synthetic correlated weight + spike test for Arms A & B.
    sigma_syn = torch.tensor([1.0] * 10 + [100.0, 25.0, 9.0, 4.0, 1.0, 1.0], dtype=torch.float32).repeat(8)
    w_scale = sigma_syn.pow(0.25)
    w_syn = (torch.randn((128, 128), generator=gen, dtype=torch.float32) * w_scale.unsqueeze(0)).to(torch.bfloat16)
    x_cal = torch.randn((256, 128), generator=gen, dtype=torch.float32) * sigma_syn.sqrt().unsqueeze(0)
    x_eval = torch.randn((128, 128), generator=gen, dtype=torch.float32) * sigma_syn.sqrt().unsqueeze(0)
    proj_res = eval_projection_arms_ab(w_syn, x_cal, x_eval, had163_f32, u64_f32)
    require(
        proj_res["operators"]["d_star_u64"]["nvfp4_g64"]["eval_rel_out_l2"]
        < proj_res["operators"]["s14_u64"]["nvfp4_g64"]["eval_rel_out_l2"],
        "DSTAR_DOMINANCE_FAIL",
        f"Expected D* < S14 on correlated synth: {proj_res['operators']}",
    )
    require(
        proj_res["operators"]["s12_u64"]["nvfp4_g64"]["eval_rel_out_l2"]
        > proj_res["operators"]["s14_u64"]["nvfp4_g64"]["eval_rel_out_l2"],
        "S12_OVERSHOOT_FAIL",
        "Expected S12 > S14 overshoot on correlated synth",
    )
    require(
        proj_res["operators"]["d_star_u64_wrong_inv_r5"]["nvfp4_g64"]["eval_rel_out_l2"] > 0.50,
        "R5_WRONG_INV_FAIL",
        "Expected wrong_inv collapse > 0.50",
    )

    # Second synthetic projection with spike favoring no rotation -> verifies selector + shuffled null.
    w_spike = (torch.randn((128, 128), generator=gen, dtype=torch.float32) * 0.1).to(torch.bfloat16)
    w_spike[:, 0] = 8.0
    proj_spike = eval_projection_arms_ab(w_spike, x_cal, x_eval, had163_f32, u64_f32)
    per_p = {"L2_down_proj": proj_res, "L2_gate_proj": proj_spike}
    arm_b_syn = compute_arm_b_selector_for_model("synth", per_p, 0)
    for q in QUANTIZERS:
        require(
            arm_b_syn[q]["oracle_upper_bound"]["mean_eval_rel_out_l2"]
            <= arm_b_syn[q]["cal_selected_mean_eval_rel_out_l2"],
            "ORACLE_INVARIANT",
            f"Oracle > cal_selected for {q}",
        )

    # 5. Verify Thue-Morse exact linear & quadratic drift cancellation.
    tm = thue_morse_moments(THUE_MORSE_SCHEDULE)
    require(tm["linear_moment_diff"] == 0 and tm["quadratic_moment_diff"] == 0, "TM_MOMENT_FAIL", f"{tm}")
    drift_vals = [10.0 + 1.7 * t + 0.43 * (t ** 2) for t in range(8)]
    a_mean = statistics.mean(drift_vals[i] for i, ch in enumerate(THUE_MORSE_SCHEDULE) if ch == "A")
    b_mean = statistics.mean(drift_vals[i] for i, ch in enumerate(THUE_MORSE_SCHEDULE) if ch == "B")
    require(abs(a_mean - b_mean) < 1e-12, "TM_QUAD_DRIFT_FAIL", f"{a_mean} vs {b_mean}")

    # 6. Verify mock SteadyNvmlMonitor (2.05 s steady window).
    nvml = SteadyNvmlMonitor(device_index=0, poll_hz=20.0, mock_power_w=320.0)
    nvml.start()
    time.sleep(2.05)
    nvml_rep = nvml.stop(steps=100, total_tokens=819200, total_gb=47.0)
    require(nvml_rep["telemetry_complete"] is True and nvml_rep["sample_count"] >= 35, "NVML_MOCK_FAIL", f"{nvml_rep}")

    return {
        "status": "PASS",
        "local_gpu_used": False,
        "preregistration_sha256": got_sha,
        "cal_prompts_sha256": pman["cal_prompts_sha256"],
        "eval_prompts_sha256": pman["eval_prompts_sha256"],
        "bf16_ortho_errors": ortho,
        "kronecker_max_abs_err": _nz(kron_err, 9),
        "synth_dstar_nv64_l2": proj_res["operators"]["d_star_u64"]["nvfp4_g64"]["eval_rel_out_l2"],
        "synth_s14_nv64_l2": proj_res["operators"]["s14_u64"]["nvfp4_g64"]["eval_rel_out_l2"],
        "synth_s12_nv64_l2": proj_res["operators"]["s12_u64"]["nvfp4_g64"]["eval_rel_out_l2"],
        "synth_r5_wrong_inv_l2": proj_res["operators"]["d_star_u64_wrong_inv_r5"]["nvfp4_g64"]["eval_rel_out_l2"],
        "thue_morse_moments": tm,
        "thue_morse_quad_drift_residual": _nz(abs(a_mean - b_mean), 12),
        "mock_nvml_sample_count": nvml_rep["sample_count"],
        "mock_nvml_complete": nvml_rep["telemetry_complete"],
        "wall_s": _nz(time.monotonic() - t0, 3),
    }


# =============================================================================
# Section 9: Remote Modal 1x H200 Orchestrator
# =============================================================================


def _run_remote_round5_h200(run_id: str) -> dict[str, Any]:
    import torch

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TRITON_CACHE_DIR"] = "/vol/triton"

    t_global = time.monotonic()
    require(torch.cuda.is_available(), "NO_CUDA", "Modal H200 CUDA required")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _warm = torch.empty((1,), device=device)
    del _warm
    torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = False

    props = torch.cuda.get_device_properties(device)
    hw = {
        "gpu_name": props.name,
        "total_vram_gib": _nz(props.total_memory / (1024.0 ** 3), 2),
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "triton_version": str(getattr(triton, "__version__", "none")),
    }
    print(f"[r5-h200] START run_id={run_id} | {hw}", flush=True)

    pman = _prompt_manifest()
    scale_hub = Path("/cache/hf/hub")
    require(scale_hub.is_dir(), "MISSING_SCALE_HUB", f"Missing RO scale cache at {scale_hub}")

    # Phase 1: Arm C — FP32-exact & BF16-IO Fused Triton D* (x) U_64 / Had.16.3 + Thue-Morse + NVML.
    print("[r5-h200] === Phase 1: Arm C Fused Triton + Thue-Morse (ABBABAAB) + Steady NVML ===", flush=True)
    t_c0 = time.monotonic()
    arm_c = run_arm_c_triton_thue_morse(device)
    arm_c["section_wall_s"] = _nz(time.monotonic() - t_c0, 2)
    gc.collect()
    torch.cuda.empty_cache()
    arm_c["post_teardown_alloc_bytes"] = int(torch.cuda.memory_allocated(device))
    print(
        f"[r5-h200] Arm C done in {arm_c['section_wall_s']}s | "
        f"parity_u64_f32={arm_c['parity']['u64_f32in_to_f32_max_abs_err']} "
        f"geomean={arm_c['geomean_speedup_x']} | teardown={arm_c['post_teardown_alloc_bytes']}",
        flush=True,
    )

    # Phase 2: Arms A & B across all 3 cached frontier models (14B / 26B-A4B / 31B).
    ops_np = build_rotation_ops_np()
    had163_f32 = torch.from_numpy(ops_np["had163"].copy()).to(device=device, dtype=torch.float32).contiguous()
    u64_f32 = torch.from_numpy(ops_np["u64"].copy()).to(device=device, dtype=torch.float32).contiguous()

    arm_a_models: dict[str, Any] = {}
    arm_b_models: dict[str, Any] = {}
    for m_idx, mk in enumerate(MODEL_ORDER):
        elapsed = time.monotonic() - t_global
        require(elapsed < R5_H200_TIMEOUT_S - 120, "WALL_BUDGET_GUARD", f"Stopping before {mk}: {elapsed:.1f}s")
        spec = MODEL_SPECS[mk]
        snap_dir = _find_snapshot_dir(scale_hub, spec["cache_slug"])
        print(f"[r5-h200] === Phase 2 ({mk}) snapshot={snap_dir.name} ===", flush=True)
        res_a, res_b = _run_model_arms_ab(mk, m_idx, spec, snap_dir, had163_f32, u64_f32, device)
        gc.collect()
        torch.cuda.empty_cache()
        res_a["post_teardown_alloc_bytes"] = int(torch.cuda.memory_allocated(device))
        arm_a_models[mk] = res_a
        arm_b_models[mk] = res_b
        print(
            f"[r5-h200] {mk} done in {res_a['wall_s']}s | "
            f"g16 id={res_a['summary']['id']['nvfp4_g16']['mean_eval_rel_out_l2']} "
            f"s14_u64={res_a['summary']['s14_u64']['nvfp4_g16']['mean_eval_rel_out_l2']} "
            f"cal_sel={res_b['nvfp4_g16']['cal_selected_mean_eval_rel_out_l2']} | "
            f"teardown={res_a['post_teardown_alloc_bytes']}",
            flush=True,
        )

    del had163_f32, u64_f32
    gc.collect()
    torch.cuda.empty_cache()
    final_alloc = int(torch.cuda.memory_allocated(device))

    gpu_wall_s = time.monotonic() - t_global
    est_usd = gpu_wall_s * H200_HOURLY_USD / 3600.0
    payload: dict[str, Any] = {
        "schema_version": "wc_opti_round05.v1",
        "run_id": run_id,
        "preregistration_sha256": PREREG_SHA256,
        "halo_pinned_commit": HALO_PINNED_COMMIT,
        "container_image": HOPPER_IMAGE_URI,
        "hardware": hw,
        "meta": {
            "gpu_wall_s": _nz(gpu_wall_s, 3),
            "h200_hourly_usd": H200_HOURLY_USD,
            "estimated_usd": _nz(est_usd, 4),
            "spend_cap_usd": R5_SPEND_CAP_USD,
            "wall_cap_s": R5_H200_TIMEOUT_S,
            "local_gpu_used": False,
            "scale_volume_read_only": True,
            "offline_mode": True,
            "final_gpu_alloc_bytes": final_alloc,
            "disclaimer": ENERGY_VARIANCE_DISCLAIMER,
        },
        "prompts": pman,
        "arm_a": {"models": arm_a_models},
        "arm_b": {
            "selector_pool": list(SELECTOR_POOL),
            "shuffle_null_n_perms": SHUFFLE_NULL_N_PERMS,
            "models": arm_b_models,
        },
        "arm_c": arm_c,
    }
    payload["kill_gates"] = evaluate_kill_gates(payload)

    out_dir = Path("/vol/runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{run_id}-modal_raw.json"
    raw_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[r5-h200] COMPLETE in {gpu_wall_s:.2f}s (${est_usd:.4f}) | final_alloc={final_alloc} B | "
        f"gates={payload['kill_gates']['promoted_count']}/{payload['kill_gates']['total_gates']} "
        f"({payload['kill_gates']['overall_status']})",
        flush=True,
    )
    return payload


try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    _EXP_DIR = Path(__file__).resolve().parent
    app = modal.App("wc-opti-round5-h200")
    scale_cache_vol = modal.Volume.from_name("wc-spec-scale-cache").read_only()
    opti_cache_vol = modal.Volume.from_name("wc-opti-cache", create_if_missing=True)

    _hopper_img = modal.Image.from_registry(HOPPER_IMAGE_URI).entrypoint([])

    @app.function(
        image=_hopper_img,
        gpu="H200",
        volumes={"/cache": scale_cache_vol, "/vol": opti_cache_vol},
        timeout=R5_H200_TIMEOUT_S,
    )
    def run_h200_round5(run_id: str) -> dict[str, Any]:
        rep = _run_remote_round5_h200(run_id)
        opti_cache_vol.commit()
        return rep

    @app.local_entrypoint()
    def modal_main(run_id: str = "r5-h200-live", out_json: str = "") -> None:
        t0 = time.monotonic()
        rep = run_h200_round5.remote(run_id=run_id)
        client_wall = _nz(time.monotonic() - t0, 2)
        rep["meta"]["client_wall_s"] = client_wall
        out_path = Path(out_json) if out_json else (_EXP_DIR / "round5_modal_raw.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"[modal-r5] saved {out_path} ({out_path.stat().st_size} B) | "
            f"gpu_wall={rep['meta']['gpu_wall_s']}s client_wall={client_wall}s "
            f"usd=${rep['meta']['estimated_usd']} | "
            f"gates={rep['kill_gates']['gates']}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round 05 H200 harness (CPU selftest locally, Modal H200 remotely).")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run full offline CPU selftest (0 local GPU).")
    args = parser.parse_args(argv)
    if args.cpu_selftest:
        rep = run_cpu_selftest()
        print(json.dumps(rep, indent=2))
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
