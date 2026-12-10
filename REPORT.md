# PRISMA: Plasmonic Resonance Inverse Sensor Modelling and Analysis

*Inverse design of long-range SPR biosensors*

Project: B.Tech minor project, Delhi Technological University (supervisor: Dr. Ajeet Kumar, Applied Physics).
Every number below comes from a file in `results/` (named next to it).

## 1. Summary

* **Task.** Given a target sensitivity S, dip width (FWHM) and dip depth R_min plus a sample's healthy and
  diseased refractive indices, return ranked designs of a prism-coupled long-range surface plasmon
  resonance (LRSPR) sensor: BK7 prism / buffer (MgF2, LiF, CYTOP, Teflon AF) / metal (Ag, Au, Cu) /
  top layer (BSA or one 2D material, 1–5 layers) / sample, at 633 nm, p-polarisation, with the
  design rule R_min ≤ 0.1 (a deep dip for a clean measurement). The search space has 372 discrete configurations.
* **Method.** An inverse MLP proposes the thicknesses; an exact transfer-matrix model (TMM) written in
  TensorFlow (complex128) computes R(θ) for both samples; differentiable dip metrics turn the curves into
  θ_res, R_min, FWHM and S; the loss gradient flows back through the optics into the network. There is no
  surrogate network. A short gradient refinement through the same optics polishes each proposal.
  Reported numbers always come from exact NumPy metrics on a 3-stage zoom grid.
* **Accuracy (test split, evaluated once).** The network alone meets the success criterion
  (|ΔS|/S ≤ 3 %, |ΔFWHM|/FWHM ≤ 10 %, |ΔR_min| ≤ 0.05, R_min ≤ 0.1, valid single dip) for **94.9 %**
  of 10,776 targets; with refinement **99.88 %** (`results/tables/nn_test_nn_final_seed1.csv`).
  After the second-dip fix found by the stress test (§4.6) the same model scores 95.24 % / 99.91 %
  (`results/tables/nn_test_nn_final_seed1_dipfix.csv`).
* **Against baselines** (300 fixed test targets, `results/tables/baselines.csv`): network + refinement
  100 % success at 0.097 s per target vs differential evolution 99.7 % at 11.8 s (**122× faster**),
  multi-start gradient 98.7 % at 4.0 s, nearest-neighbour lookup 32.7 %.
* **Physics findings** (§5). (i) The buffer index must match the sample index: MgF2/LiF suit
  n ≈ 1.36–1.41 (cancer cells, malaria), CYTOP/Teflon AF suit n ≈ 1.33–1.34. (ii) The best design for every
  cancer and malaria preset is MgF2/Ag/BSA (FoM 1892–3974 1/RIU), and CYTOP/Ag/BSA for a water-like sample
  (3251). (iii) Sensitivity stays 37–78 deg/RIU; the design freedom is in the dip width. (iv) 2D top layers
  never raise the best FoM in LRSPR (0 of 463 comparisons): −30 % (WS2) to −77 % (MXene) with Ag.
  (v) The narrowest dips (FWHM ≈ 0.02°) do not survive ±5 % thickness errors.

All performance goals set at the start of the project are met (§4.4).
An independent stress test (§4.6) re-measured every result with a separate optics package, found and
fixed three bugs (a conservative second-dip rule, design-tool input handling, rounding at the R_min limit)
and confirmed all reported numbers.

## 2. Method

### 2.1 Optics (TMM)
Characteristic-matrix TMM for p-polarisation in NumPy (`src/prisma/tmm_np.py`, reference)
and TensorFlow (`src/prisma/tmm_tf.py`, differentiable, element-wise 2×2 products, XLA-compiled), both in
float64/complex128. Branch rule for the normal wave-vector component: Im ≥ 0 (decaying), with Re > 0 when
Im is at rounding level. Materials (`configs/materials.yaml`): BK7 1.51508 (Schott Sellmeier gives
1.51509), Au 0.1838 + 3.4313i, Ag 0.0562 + 4.2776i, Cu 0.272 + 3.41i, MgF2 1.38, LiF 1.391, CYTOP 1.34,
Teflon AF 1.31, BSA 1.45 (assumed), graphene, MoS2, MoSe2, WS2, WSe2, MXene with monolayer thicknesses
0.34–0.993 nm. Au, Ag, Cu, MgF2 and LiF agree with the refractiveindex.info database within 2 %; the other
values are taken from the SPR literature and manufacturer datasheets. Sample presets
(`configs/samples.yaml`) use published healthy/diseased refractive indices of cancer cells and of
malaria-infected red blood cells.

### 2.2 Exact dip metrics
`src/prisma/metrics_np.py`: coarse scan from the sample's critical angle to 89.9° at 0.01°, the three
deepest local minima refined on 801-point medium and fine windows; θ_res and R_min from the parabolic
vertex, FWHM from linear half-depth crossings, S = Δθ_res/Δn, FoM = S/FWHM. A dip is **valid** if
θ_c + 0.05° < θ_res < 85°, R_min ≤ 0.1, no second dip deeper than half the main one, a defined FWHM,
the diseased dip also valid, and the dip shift continuous (§2.5).

### 2.3 Differentiable metrics and loss
Windows (which grid points matter) come from the exact routine and carry no gradient; on the fine window,
variant (I) computes θ_res and R_min from the parabolic vertex and FWHM from inverse-quadratic
interpolation of the half-depth crossings; variant (S) uses soft-min / sigmoid counting. Loss per target:
|S − S_t|/S_t + |log(FWHM/FWHM_t)| + |R_min − R_min,t|, optionally plus feasibility penalties (dip too
shallow, outside the angular range, second dip) (`src/prisma/physics_loss.py`, `penalties.py`).

### 2.4 Data, network and training
* **Dataset** (`docs/dataset.md`): random thicknesses within the bounds (buffer 500–2500 nm, metal
  15–50 nm, BSA 2–10 nm) and random sample indices (n_h 1.33–1.41, |Δn| 0.002–0.04, either sign);
  2,596,400 designs measured, 107,712 valid kept (4.2 % acceptance; most rejections: R_min > 0.1);
  split 80/10/10 per configuration (86,164 / 10,772 / 10,776).
* **Network** (`src/prisma/model.py`): MLP 4 × 256, SiLU; inputs = standardised S, log FWHM, R_min,
  n_h, n_d (+ θ_c, removed by ablation) and a 15-dim configuration code; 3 sigmoid outputs scaled to the
  thickness bounds (BSA output unused for 2D tops, whose thickness is layers × monolayer).
* **Stage A**: supervised warm start on the dataset thicknesses (MSE, 40 epochs).
* **Stage B**: training through the optics model (loss on the exact-physics metrics), Adam (lr 2·10⁻⁴, cosine decay, gradient clipping 1.0), batches of
  256, 24,576 fresh training rows per epoch, ≤ 12 epochs, early stopping on the exact success rate of
  2000 validation targets (patience 3).
* **Refinement** (`src/prisma/refine.py`): ≤ 100 Adam steps on sigmoid-parameterised thicknesses through
  the TF TMM (with penalties), keeping the best exact design (a success first), stopping at success.

### 2.5 Design choices
* Each dip is checked against the critical angle of **its own** sample instead of the larger of the two;
  measuring against the larger one excluded the narrowest LRSPR dips (FoM fell ~3×).
* **Dip-continuity rule**: 165 dataset rows (TeflonAF/Ag) had S of 327–2957 deg/RIU because the healthy and
  diseased dips were different modes. A design is now invalid when the dip at the mid index lies more
  than 0.15 × |Δθ| from the midpoint (all regular rows ≤ 0.1, all hops ≥ 0.219).
* Software: Python 3.13, TensorFlow-CPU 2.22, NumPy/SciPy; everything runs on a laptop CPU (the optics
  needs float64, where consumer GPUs are slow).

## 3. Validation of the physics code

| Check | Result | Source |
| --- | --- | --- |
| NumPy TMM vs `tmm` package, 200 random stacks × 40–89.9° | max 1.27·10⁻¹²; at that point ours is 4.6·10⁻¹³ from a 50-digit reference | `tests/test_tmm_np.py` |
| Fresnel single interface, lossless TIR (R = 1), R ∈ [0,1], zero-thickness layer | all pass (< 10⁻¹²) | `tests/test_tmm_np.py` |
| TF vs NumPy TMM, 1000 designs incl. extremes | max \|ΔR\| 6.6·10⁻¹³ | `tests/test_tmm_tf.py` |
| TF gradient vs 30-digit finite differences | median rel. error 9.4·10⁻⁹, p99 2.0·10⁻⁵ | `tests/test_tmm_tf.py` |
| Exact metrics vs brute-force 0.0002° grid, 300 designs | \|Δθ_res\| ≤ 8.4·10⁻⁶°, FWHM rel. ≤ 5.5·10⁻⁵, \|ΔR_min\| ≤ 1.1·10⁻⁷ | `docs/physics_checks.md` |
| Published LRSPR experiment (SF10/CYTOP/Cr/Au, 814 nm) | θ_c 50.910° (paper 50.91°); conventional FWHM 1.186° (1.19°); LRSPR FWHM 0.1456° (0.146°); lowest R_min at Au 30 nm (30 nm) | `results/tables/benchmark_check.csv`, `results/figures/benchmark_check.png` |
| Buffer matching | CYTOP best at n = 1.335 for all metals; MgF2 best at 1.38 (Ag 0.016°, Au 0.096°, Cu 0.145°, project bounds) | `results/tables/screen_buffer_project.csv` |
| Top-layer FoM ranking vs earlier screening | Spearman ρ 0.93/0.98/0.99 (legacy bounds: Ag/Au/all), 0.90/1.00/0.94 (project bounds) | `results/tables/screen_top_*.csv` |
| Differentiable metrics vs exact, 3000 designs | (I): median rel. error S 10⁻¹⁴, FWHM 1.5·10⁻⁵; (S) τ = κ = 0.01: S 4.7·10⁻⁵, FWHM 5.8·10⁻³ | `results/tables/metric_variants.csv`, `results/figures/report_metric_scatter.png` |
| Metric gradients vs finite differences of exact metrics | sign agreement ≥ 99.8 %; median rel. error (I) S 2.4·10⁻⁴, FWHM 6.4·10⁻⁴ | `results/tables/metric_gradients.csv` |

The full test suite (38 tests, including the slow brute-force metric test) passes.

## 4. Results

### 4.1 Baselines and the inverse network (300 fixed test targets)

| Method | Success | Median \|ΔS\|/S | Median \|ΔFWHM\|/FWHM | Median \|ΔR_min\| | Time per target | Parallelism |
| --- | --- | --- | --- | --- | --- | --- |
| Nearest-neighbour lookup | 32.7 % | 2.1 % | 12.3 % | 0.008 | 0.012 s | 1 process |
| Differential evolution | 99.7 % | ~0 | ~0 | ~0 | 11.8 s (117 s single-process) | 10 processes |
| Multi-start gradient (8 × 200 steps) | 98.7 % | 1.5 % | 6.0 % | 0.020 | 4.0 s | TF + 6 processes |
| **Inverse NN** | 93.3 % | 0.20 % | 0.82 % | 0.004 | 0.010 s | TF + 6 processes |
| **Inverse NN + refine (K = 100)** | **100 %** | 0.20 % | 0.80 % | 0.004 | 0.097 s | TF + 6 processes |

Source: `results/tables/baselines.csv`, figure `results/figures/report_baselines.png`. Differential evolution
reaches the targets exactly because the targets were generated by designs inside its search box; its cost
is the issue. The network + refinement is 122× faster than DE at equal-or-better success, and 41× faster
than multi-start gradient descent.

### 4.2 Full test split (10,776 targets)

| | Success | Valid dip | Median \|ΔS\|/S | Median \|ΔFWHM\|/FWHM | Median \|ΔR_min\| |
| --- | --- | --- | --- | --- | --- |
| NN only | 94.90 % | 97.4 % | 0.19 % | 0.82 % | 0.0037 |
| NN + refine | 99.88 % | 99.90 % | 0.19 % | 0.81 % | 0.0036 |

Source: `results/tables/nn_test_nn_final_seed1.csv`, `..._by_config.csv`, `..._failures.json`,
histograms `results/figures/nn_test_nn_final_seed1_errors.png`. Refinement needed 8.6 steps on average
for the targets the network missed.

**Failure analysis (NN only).** Of 550 misses, 281 have no valid dip (216 of those because R_min > 0.1,
i.e. the proposal is just too shallow) and 210 miss the R_min target by more than 0.05; S and FWHM are
rarely the problem (40 and 26 targets). By material, BSA tops are hardest (88.1 % success vs 94.6–95.7 %
for the 2D materials): a BSA configuration has a third continuous thickness to get right and only one
configuration per material pair, against five layer counts for each 2D material. After refinement only 13
targets remain (11 without a valid dip, 7 of them because the diseased dip is not valid; 2 with
|ΔS|/S > 3 %), spread over 13 configurations, the worst being Teflon AF ones.

### 4.3 Training, ablations and seeds

Training curves: `results/figures/report_training_curves.png` (final model). Stage A alone gives 89.5 %
validation success; Stage B adds ~5 points.

Ablations (Stage B 4 of 12 epochs, same seed, 2000 validation targets, NN only;
`results/tables/ablations.csv`, `results/figures/report_ablations.png`):

| Run | Success | Median \|ΔFWHM\|/FWHM | Kept? (≥ 1 point or ≥ 5 % FWHM error) |
| --- | --- | --- | --- |
| full (short) | 93.50 % | 0.948 % | reference |
| without feasibility penalties | 93.25 % | 0.942 % | penalties **dropped** (−0.25 points, no FWHM gain) |
| without warm start | 35.95 % | 6.37 % | warm start **kept** |
| without θ_c input | 94.00 % | 0.988 % | θ_c input **dropped** (−0.5 points, FWHM gain 4.1 % < 5 %) |
| soft metric variant (S) | 93.80 % | 1.002 % | variant (I) **kept** (5.4 % lower FWHM error) |

The final setup (warm start, variant I, no penalties in training, no θ_c input) was trained with two seeds
and evaluated on the full validation split (`results/tables/seeds.csv`, `seeds_summary.csv`):
NN only **94.46 ± 0.45 %**, NN + refine **99.85 ± 0.05 %** (mean ± std of 2 seeds; with two runs the
std is only a rough spread). Seed 1 (94.78 % / 99.89 %) is the final model (`results/model/`).
The earlier setup with penalties and θ_c (nn_base) scored 94.32 % / 99.81 % on the same split
(`results/tables/nn_val_nn_base.csv`).

### 4.4 Performance goals, test split

| Goal | Result |
| --- | --- |
| NN-only success ≥ 70 % | 94.9 % |
| NN + refine success ≥ 90 % | 99.9 % |
| NN + refine ≥ best baseline − 3 points (99.7 − 3) | 100 % on the 300 baseline targets |
| ≥ 20× faster than differential evolution | 122× (0.097 s vs 11.8 s per target) |

### 4.5 Design tool

`python -m prisma.design ...` (README). End-to-end runs (`results/tables/e2e_design.csv`,
`results/designs/e2e/*`): all 10 presets with a typical target return 5 successful, diverse designs; the
impossible target S = 150 deg/RIU returns the closest designs (S ≈ 57.7) with "limited by sensitivity";
the rules query "S ≥ 55, R_min ≤ 0.1, minimise FWHM" for blood_jurkat returns LiF/Ag/BSA with FWHM 0.091°.
A target-mode probe shows that 0.02° Ag dips reach only S ≈ 51 deg/RIU at those indices, so a narrower
dip with S ≥ 55 does not exist there.

**Query time** (`results/tables/design_speed.csv`, 3 queries, laptop CPU). For the design tool the exact
metrics use the same float64 TMM compiled with XLA (agreement with the NumPy reference: identical validity
flags, metrics within ~1e-12 relative; `tests/test_engines.py`), the healthy, diseased and mid-index curves
are evaluated in one batch, each refinement step (metrics, loss, gradient) is one compiled function, and the
robustness samples of the 5 returned designs form one batch. Warm queries take 8.5 s, 5.8 s and 11.9 s
(rules mode) without the PNG figures, as in the web app; before these changes they took 47.6 s, 30.0 s and
55.4 s with figures (the figures add about 1.5 s). The first query in a fresh process takes 6–15 s because
it also compiles the optics functions; the web app does this once at start-up. All returned designs and
their metrics are identical before and after.

**Robustness** (`results/figures/report_robustness.png`, from the e2e `designs.json` files): of the 50
returned designs with FWHM > 0.45°, 92 % keep a success yield ≥ 65 % under ±5 % random thickness errors
(median 79 %, lowest 16 %); all 5 returned designs with FWHM < 0.05° have 0 % yield, because their
resonance angle spreads by 0.037–0.040° (std), more than the dip width. Narrow dips need tighter fabrication control (or a
calibrated reference channel).

### 4.6 Stress test and independent verification

Every design-tool answer was re-measured by `scripts/indep_check.py`, which shares no code with the
project: reflectance from the third-party `tmm` package and its own brute-force dip analysis (0.004° scan,
0.0002° zoom, continuous minimisation of R(θ)).

* **Network claims on the test split.** 80 random test targets: the tool's and the independent success
  verdicts agree for 80/80 (`results/tables/indep_test_sample.csv`).
* **Final designs.** All 132 rows of `final_designs.csv` reproduce: θ_res within 4.7·10⁻⁶°, S within
  3.1·10⁻⁶ (relative), FWHM within 2.7·10⁻⁴, R_min within 6.9·10⁻⁸ (`results/tables/stress_final_designs.csv`).
* **45 tool queries** (`scripts/stress_test.py`, `results/tables/stress_queries.csv`, `stress_designs.csv`):
  18 realistic (generic and narrow-dip targets for all presets, gold-only, graphene-only, CYTOP forced at
  n = 1.38, Cu + MoS2), 4 physically impossible (S = 150, S = 200 with FWHM = 3°, FWHM = 0.001°, S = 20),
  18 edge cases (bad or out-of-range input) and 5 rules-mode queries. All 174 target-mode designs: the
  success verdict agrees with the independent check (174/174). When the tool reported "no design meets
  the target" (19 queries), differential evolution on the 8 most flexible stacks found no success either
  (0/19). Rules-mode answers satisfy their rules under the independent numbers; the contradictory rule
  S ≥ 100 is reported as unmet. Repeating a query gives identical designs.
* **Bugs found and fixed** by the stress test:
  1. *Second-dip false rejection* in `metrics_np.find_dips`: a shallow ripple near θ_c (R ≈ 0.95) got a
     refinement window containing the main dip and was counted as a second dip as deep as the main one.
     On 20,000 fresh random designs the old rule rejected 190 of 1,101 truly valid designs (17 %); the
     fix rejects 0 designs the old rule accepted, 30/30 recovered designs are valid independently, and
     validity agrees with the independent checker on 160/160 designs (`second_dip_fix*.csv`,
     `validity_agreement.csv`). The error was conservative: no invalid design was ever reported as valid.
     The dataset, training, baselines and FoM map were produced with the old rule (a smaller set of valid
     designs) and were not regenerated. Test split re-evaluated with the fixed rule
     (`results/tables/nn_test_nn_final_seed1_dipfix.csv`): NN only 95.24 %, NN + refine 99.91 %
     (previously 94.90 % / 99.88 %).
  2. *Input handling* in the design tool: n_h = n_d returned designs with S = NaN, a sample index above the
     prism index crashed, FWHM ≤ 0 returned NaN thicknesses, an unknown preset crashed, an unknown metal in
     a list was silently ignored. All now stop with a clear message; material names are case-insensitive;
     inputs outside the training range give a warning (`tests/test_design_inputs.py`).
  3. *Rounding at a constraint boundary*: best designs sit at R_min = 0.0999…; re-measured from the
     thicknesses printed to 0.01 nm, two exceeded 0.1. The tool now rounds first and reports the exact
     metrics of the rounded design.
* **What the stress test says about the physics.** Optimised designs ride their constraints: 91 % of the
  final designs have R_min within 0.001 of the 0.1 limit and a few have θ_res exactly θ_c + 0.05°.
  Because the R_min ≤ 0.1 rule applies to the healthy sample only, the diseased-sample dip of the best-FoM
  designs is often shallow: median R_min = 0.44 over the 132 final designs, above 0.5 for 48 and up to
  0.96 (cervical HeLa, MgF2/Ag/BSA, where the 0.024 index step breaks the buffer match). For realistic
  generic targets (S = 55, FWHM = 0.05°) the returned designs keep a usable diseased dip (median R_min
  0.23 for the ten rank-1 designs). The tool now reports the diseased R_min and flags values above 0.3.

### 4.7 Verification against published LRSPR designs

Details, all tables and the explanation of the ±5 % yield: [`docs/lrspr_verification.md`](docs/lrspr_verification.md)
(`scripts/verify_lrspr.py`).

* **Published LRSPR design study (633 nm, 23 structures).** PRISMA's TMM reproduces every row
  (`results/tables/lrspr_reproduction.csv`).
  * 21 rows match within 1.8 % in FoM and S.
  * In the 2 thickest-cavity rows the same dip is found with the published position and FWHM. It is not
    the deepest dip of the curve, so the automatic dip choice picks a neighbouring cavity mode there.
* **Published LRSPR experiment (814 nm, the regression benchmark).** Four further statements in the paper
  are reproduced (`results/tables/lrspr_wark_checks.csv`): the FWHM falls with thinner gold and levels
  off at 0.126–0.130° below 30 nm, an LRSP dip exists up to 60 nm Au, and the predicted 1500 nm CYTOP /
  24 nm Au chip has a narrower dip (0.079° vs 0.146°).
* **Same problem, better design?** The query is a water-like sample, n 1.340 → 1.350, with identical
  metrics and ±5 % test (`results/tables/lrspr_comparison.csv`, `results/figures/lrspr_comparison.png`).
  * The design tool's best gold design reaches FoM 648 against 257 for the best published structure with
    the same materials (2.5×); with silver allowed, FoM 3756 (14.6×).
  * S is unchanged (about 48 deg/RIU).
  * The price: the dynamic range is narrower (deep dip up to n ≈ 1.345 vs 1.366), the diseased dip is
    shallow (R_min 0.33–0.58), and the ±5 % yield is lower (0.51–0.74 vs 0.89–0.96).
* **The lab's two conventional-SPR designs** (appendix of the same note): all 37 published resonance
  angles are reproduced within 0.09° and the sensitivities within 1.1 %. Against them, PRISMA's designs
  have 8–72× the FoM but 5–7× lower S, a different sensor class.

## 5. Which materials suit which disease

### 5.1 Method
For each of the 10 presets and each of the 84 material combinations (2D tops at one layer), the best FoM
with a valid dip and R_min ≤ 0.1 was found by the design tool's rules mode (objective max FoM, starting
from three network proposals) followed by a differential-evolution polish seeded with that design
(`scripts/final_designs.py`, `scripts/polish_fom_map.py`). The polish was needed:
an independent large-budget DE (`results/tables/fom_check_de.csv`) showed the gradient optimiser alone
reached only half the best FoM for the malaria presets, whose optimum lies on the R_min = 0.1 boundary.
After the polish, 578 of 840 (preset, combination) cells have a valid deep dip
(`results/tables/fom_map.csv`; column FoM_tool keeps the pre-polish value).

### 5.2 Design-space map — `results/figures/fom_heatmap.png`

* **Buffer matching decides feasibility.** MgF2 and LiF (n = 1.38–1.39) give valid deep dips for all
  cancer and malaria presets (n_h 1.360–1.408) but are poor for the water-like sample (n = 1.333, best
  MgF2 FoM 350). CYTOP and Teflon AF (n = 1.34, 1.31) are best for water-like samples (CYTOP/Ag/BSA 3251,
  TeflonAF/Ag/BSA 1727), weak or invalid above n ≈ 1.37; for the cell samples Teflon AF gives only marginal designs
  (TeflonAF/Au/2D at skin_basal, FoM ≤ 84) and nothing valid above n_h = 1.36.
* **Silver wins** in every column: Ag stacks reach FoM 1892–3974, Au 367–1226, Cu 283–838 (MgF2 buffer).
* **BSA is the best top layer everywhere.** In none of the 463 cells where both a 2D and the BSA version
  are valid does the 2D layer give a higher FoM. Median FoM change vs BSA (`report_penalty_2d.png`):
  Ag — WS2 −30 %, WSe2 −33 %, graphene −39 %, MoSe2 −51 %, MoS2 −52 %, MXene −77 %;
  Au −11 to −44 %; Cu −10 to −37 % (MXene always worst, WS2/WSe2 least harmful, as in the earlier screens).
* **Sensitivity** of the best designs is 37–78 deg/RIU (5th–95th percentile 40–71); the FoM differences
  come from the dip width.

### 5.3 Best design per case family — `results/tables/final_designs.csv`

Best FoM (1/RIU) of each family, with R_min ≤ 0.1. A: MgF2/Ag/{BSA, WS2, WSe2, graphene};
B: MgF2/Au/{BSA, WS2, WSe2}; C: MgF2/Cu/{graphene, BSA}; D: CYTOP/{Ag, Au}/BSA (water-like only);
E: LiF/{Ag, Au}/{BSA, WS2}. In every family and preset the winner is the BSA member.

| Preset (n_h → n_d) | A (MgF2/Ag) | B (MgF2/Au) | C (MgF2/Cu) | D (CYTOP) | E (LiF) |
| --- | --- | --- | --- | --- | --- |
| skin_basal (1.360 → 1.380) | 1892 | 367 | 283 | – | 561 |
| cervical_hela (1.368 → 1.392) | 3021 | 529 | 350 | – | 1679 |
| blood_jurkat (1.376 → 1.390) | 3208 | 547 | 365 | – | 2293 |
| adrenal_pc12 (1.381 → 1.395) | 3534 | 599 | 400 | – | 2578 |
| breast_mda_mb_231 (1.385 → 1.399) | 3810 | 648 | 434 | – | 2971 |
| breast_mcf7 (1.387 → 1.401) | 3968 | 677 | 453 | – | 3098 |
| malaria_ring (1.408 → 1.396) | 3974 | 1226 | 838 | – | 3652 |
| malaria_trophozoite (1.408 → 1.381) | 3500 | 1083 | 744 | – | 3193 |
| malaria_schizont (1.408 → 1.371) | 3277 | 1011 | 696 | – | 2939 |
| water_like_generic (1.333 → 1.343) | 350 | 118 | 88 | 3251 | 282 |

The recommended designs (family A, MgF2/Ag/BSA) use 1138–2500 nm MgF2, 15.0–17.2 nm Ag and 2.0–2.9 nm
BSA (skin_basal: 10.0 nm), with S = 39–73 deg/RIU, FWHM = 0.016–0.021° and R_min = 0.100
(`results/tables/final_designs.csv`). Two patterns matter for fabrication: the optimum pushes the metal to
the 15 nm lower bound and R_min to the 0.1 limit (a thinner film gives a narrower dip but a shallower one),
and these narrow dips are the ones that are sensitive to thickness errors (§4.5). R(θ) curves of each
family's best design: `results/figures/final_designs_<preset>.png`.


## 6. Limitations

* Single wavelength (633 nm) and literature refractive indices; 2D-material and BSA indices are
  unverified drafts (BSA n = 1.45 assumed; literature 1.42–1.57).
* No adhesion layer (Cr/Ti) between buffer and metal and no surface roughness; real films below ~20 nm
  are often discontinuous (the 15 nm lower bound is an assumption) and most best-FoM designs sit at
  that bound.
* The disease indices are literature values for cells; real samples are heterogeneous.
* The diseased dip is required to be valid but not deep (R_min ≤ 0.1 applies to the healthy design
  sample). The best-FoM designs exploit this: their diseased dip has median R_min 0.44 and
  up to 0.96 (§4.6), which would be hard to track in a real measurement. Requiring R_min ≤ 0.1 (or ≤ 0.3)
  for both samples is a small change in the validity check (`metrics_np.measure_batch`) but changes the
  dataset and the FoM map; this work keeps the healthy-sample rule.
* Success targets were drawn from the dataset's own (random) designs; very ambitious targets (e.g. FWHM
  at the physical limit) are handled by refinement and rules mode, but the network's accuracy there is
  lower.
* Seed statistics come from 2 runs. FoM maps use a bounded optimisation budget (gradient optimiser + DE
  15 × 60) and are lower bounds of the truly achievable FoM; the DE cross-check cases agree within 0.1 %.

## 7. Next steps

1. Measure or fit the optical constants of the actual BSA, 2D-material and metal films (ellipsometry) and
   rerun the design maps.
2. Add an adhesion layer and roughness model; add wavelength as an input (multi-wavelength design).
3. Obtain achievable buffer and metal thickness tolerances from the fabrication lab; add robustness
   (yield) as an objective in rules mode.
4. Fabricate one Ag/MgF2/BSA design for a cancer preset and compare the measured R(θ) with the model.
