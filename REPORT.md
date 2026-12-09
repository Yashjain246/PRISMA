# SPRINT-AI — physics-in-the-loop inverse design of LRSPR biosensors

Project: B.Tech minor project, Delhi Technological University (supervisor: Dr. Ajeet Kumar, Applied Physics).
Every number below comes from a file in `results/` (named next to it). Decisions behind each choice are
logged in `DECISIONS.md`; the step-by-step record is `PROGRESS.md`.

## 1. Summary

* **Task.** Given a target sensitivity S, dip width (FWHM) and dip depth R_min plus a sample's healthy and
  diseased refractive indices, return ranked designs of a prism-coupled long-range surface plasmon
  resonance (LRSPR) sensor: BK7 prism / buffer (MgF2, LiF, CYTOP, Teflon AF) / metal (Ag, Au, Cu) /
  top layer (BSA or one 2D material, 1–5 layers) / sample, at 633 nm, p-polarisation, with the
  professor's requirement R_min ≤ 0.1. The search space has 372 discrete configurations.
* **Method.** An inverse MLP proposes the thicknesses; an exact transfer-matrix model (TMM) written in
  TensorFlow (complex128) computes R(θ) for both samples; differentiable dip metrics turn the curves into
  θ_res, R_min, FWHM and S; the loss gradient flows back through the optics into the network. There is no
  surrogate network. A short gradient refinement through the same optics polishes each proposal.
  Reported numbers always come from exact NumPy metrics on a 3-stage zoom grid.
* **Accuracy (test split, evaluated once).** The network alone meets the success criterion
  (|ΔS|/S ≤ 3 %, |ΔFWHM|/FWHM ≤ 10 %, |ΔR_min| ≤ 0.05, R_min ≤ 0.1, valid single dip) for **94.9 %**
  of 10,776 targets; with refinement **99.88 %** (`results/tables/nn_test_nn_final_seed1.csv`).
* **Against baselines** (300 fixed test targets, `results/tables/baselines.csv`): network + refinement
  100 % success at 0.097 s per target vs differential evolution 99.7 % at 11.8 s (**122× faster**),
  multi-start gradient 98.7 % at 4.0 s, nearest-neighbour lookup 32.7 %.
* **Physics findings.** (i) The buffer index must match the sample index: MgF2/LiF suit n ≈ 1.36–1.41
  (cancer cells, malaria), CYTOP/Teflon AF suit n ≈ 1.33–1.34. (ii) LRSPR sensitivity is ~40–75 deg/RIU
  for every stack; the design freedom is in the dip width. (iii) 2D top layers never raise the best
  achievable FoM in LRSPR; BSA barely changes it. (iv) The narrowest dips (FWHM ≈ 0.02°) are not robust
  to ±5 % thickness errors.

All goals of the plan (CLAUDE.md 8.1) are met; see §4.4.

## 2. Method

### 2.1 Optics (TMM)
Characteristic-matrix TMM for p-polarisation (CLAUDE.md B7) in NumPy (`src/sprint/tmm_np.py`, reference)
and TensorFlow (`src/sprint/tmm_tf.py`, differentiable, element-wise 2×2 products, XLA-compiled), both in
float64/complex128. Branch rule for the normal wave-vector component: Im ≥ 0 (decaying), with Re > 0 when
Im is at rounding level. Materials (`configs/materials.yaml`): BK7 1.51508 (Schott Sellmeier gives
1.51509), Au 0.1838 + 3.4313i, Ag 0.0562 + 4.2776i, Cu 0.272 + 3.41i, MgF2 1.38, LiF 1.391, CYTOP 1.34,
Teflon AF 1.31, BSA 1.45 (assumed), graphene, MoS2, MoSe2, WS2, WSe2, MXene with monolayer thicknesses
0.34–0.993 nm. Au, Ag, Cu, MgF2 and LiF agree with refractiveindex.info within 2 %; the other values are
literature drafts (DECISIONS.md 1.1).

### 2.2 Exact dip metrics
`src/sprint/metrics_np.py`: coarse scan from the sample's critical angle to 89.9° at 0.01°, the three
deepest local minima refined on 801-point medium and fine windows; θ_res and R_min from the parabolic
vertex, FWHM from linear half-depth crossings, S = Δθ_res/Δn, FoM = S/FWHM. A dip is **valid** if
θ_c + 0.05° < θ_res < 85°, R_min ≤ 0.1, no second dip deeper than half the main one, a defined FWHM,
the diseased dip also valid, and the dip shift continuous (§2.5).

### 2.3 Differentiable metrics and loss
Windows (which grid points matter) come from the exact routine and carry no gradient; on the fine window,
variant (I) computes θ_res and R_min from the parabolic vertex and FWHM from inverse-quadratic
interpolation of the half-depth crossings; variant (S) uses soft-min / sigmoid counting. Loss per target:
|S − S_t|/S_t + |log(FWHM/FWHM_t)| + |R_min − R_min,t|, optionally plus feasibility penalties (dip too
shallow, outside the angular range, second dip) (`src/sprint/physics_loss.py`, `penalties.py`).

### 2.4 Data, network and training
* **Dataset** (`docs/dataset.md`): random thicknesses in the plan's bounds (buffer 500–2500 nm, metal
  15–50 nm, BSA 2–10 nm) and random sample indices (n_h 1.33–1.41, |Δn| 0.002–0.04, either sign);
  2,596,400 designs measured, 107,712 valid kept (4.2 % acceptance; most rejections: R_min > 0.1);
  split 80/10/10 per configuration (86,164 / 10,772 / 10,776).
* **Network** (`src/sprint/model.py`): MLP 4 × 256, SiLU; inputs = standardised S, log FWHM, R_min,
  n_h, n_d (+ θ_c, removed by ablation) and a 15-dim configuration code; 3 sigmoid outputs scaled to the
  thickness bounds (BSA output unused for 2D tops, whose thickness is layers × monolayer).
* **Stage A**: supervised warm start on the dataset thicknesses (MSE, 40 epochs).
* **Stage B**: physics-in-the-loop, Adam (lr 2·10⁻⁴, cosine decay, gradient clipping 1.0), batches of
  256, 24,576 fresh training rows per epoch, ≤ 12 epochs, early stopping on the exact success rate of
  2000 validation targets (patience 3).
* **Refinement** (`src/sprint/refine.py`): ≤ 100 Adam steps on sigmoid-parameterised thicknesses through
  the TF TMM (with penalties), keeping the best exact design (a success first), stopping at success.

### 2.5 Changes from the original plan (all in DECISIONS.md)
* Each dip is checked against the critical angle of **its own** sample instead of the larger of the two;
  the plan's rule excluded the narrowest LRSPR dips (old screens' FoM fell ~3×).
* **Dip-continuity rule**: 165 dataset rows (TeflonAF/Ag) had S of 327–2957 deg/RIU because the healthy and
  diseased dips were different modes. A design is now invalid when the dip at the mid index lies more
  than 0.15 × |Δθ| from the midpoint (all regular rows ≤ 0.1, all hops ≥ 0.219).
* User-requested limits: optimisation ladder capped at 3 attempts (none needed), 2 seeds instead of 3.
* Python 3.13 / TensorFlow-CPU 2.22 (3.11 not installed); 6 instead of 10 worker processes when the
  laptop's free RAM was below ~2 GB.

## 3. Validation of the physics code

| Check | Result | Source |
| --- | --- | --- |
| NumPy TMM vs `tmm` package, 200 random stacks × 40–89.9° | max 1.27·10⁻¹²; at that point ours is 4.6·10⁻¹³ from a 50-digit reference | `tests/test_tmm_np.py`, PROGRESS 2.1 |
| Fresnel single interface, lossless TIR (R = 1), R ∈ [0,1], zero-thickness layer | all pass (< 10⁻¹²) | `tests/test_tmm_np.py` |
| TF vs NumPy TMM, 1000 designs incl. extremes | max \|ΔR\| 6.6·10⁻¹³ | `tests/test_tmm_tf.py` |
| TF gradient vs 30-digit finite differences | median rel. error 9.4·10⁻⁹, p99 2.0·10⁻⁵ | `tests/test_tmm_tf.py` |
| Exact metrics vs brute-force 0.0002° grid, 300 designs | \|Δθ_res\| ≤ 8.4·10⁻⁶°, FWHM rel. ≤ 5.5·10⁻⁵, \|ΔR_min\| ≤ 1.1·10⁻⁷ | `docs/physics_checks.md` |
| Wark, Lee & Corn 2005 (SF10/CYTOP/Cr/Au, 814 nm) | θ_c 50.910° (paper 50.91°); conventional FWHM 1.186° (1.19°); LRSPR FWHM 0.1456° (0.146°); lowest R_min at Au 30 nm (30 nm) | `results/tables/wark2005_check.csv`, `results/figures/wark2005_check.png` |
| Buffer matching (B8) | CYTOP best at n = 1.335 for all metals; MgF2 best at 1.38 (Ag 0.016°, Au 0.096°, Cu 0.145°, project bounds) | `results/tables/screen_buffer_project.csv` |
| Top-layer FoM ranking vs earlier screens (B8) | Spearman ρ 0.93/0.98/0.99 (legacy bounds: Ag/Au/all), 0.90/1.00/0.94 (project bounds) | `results/tables/screen_top_*.csv` |
| Differentiable metrics vs exact, 3000 designs | (I): median rel. error S 10⁻¹⁴, FWHM 1.5·10⁻⁵; (S) τ = κ = 0.01: S 4.7·10⁻⁵, FWHM 5.8·10⁻³ | `results/tables/metric_variants.csv`, `results/figures/report_metric_scatter.png` |
| Metric gradients vs finite differences of exact metrics | sign agreement ≥ 99.8 %; median rel. error (I) S 2.4·10⁻⁴, FWHM 6.4·10⁻⁴ | `results/tables/metric_gradients.csv` |

The full test suite (23 tests, including the slow brute-force metric test) passes.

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

### 4.4 Plan goals (CLAUDE.md 8.1), test split

| Goal | Result |
| --- | --- |
| NN-only success ≥ 70 % | 94.9 % |
| NN + refine success ≥ 90 % | 99.9 % |
| NN + refine ≥ best baseline − 3 points (99.7 − 3) | 100 % on the 300 baseline targets |
| ≥ 20× faster than differential evolution | 122× (0.097 s vs 11.8 s per target) |

### 4.5 Design tool

`python -m sprint.design ...` (README). End-to-end runs (`results/tables/e2e_design.csv`,
`results/designs/e2e/*`): all 10 presets with a typical target return 5 successful, diverse designs; the
impossible target S = 150 deg/RIU returns the closest designs (S ≈ 57.7) with "limited by sensitivity";
the rules query "S ≥ 55, R_min ≤ 0.1, minimise FWHM" for blood_jurkat returns LiF/Ag/BSA with FWHM 0.091°.
A target-mode probe shows that 0.02° Ag dips reach only S ≈ 51 deg/RIU at those indices, so a narrower
dip with S ≥ 55 does not exist there (DECISIONS 9.3).

**Robustness** (`results/figures/report_robustness.png`, from the e2e `designs.json` files): of the 50
returned designs with FWHM > 0.45°, 92 % keep a success yield ≥ 65 % under ±5 % random thickness errors
(median 79 %, lowest 16 %); all 5 returned designs with FWHM < 0.05° have 0 % yield, because their
resonance angle spreads by 0.037–0.040° (std), more than the dip width. Narrow dips need tighter fabrication control (or a
calibrated reference channel).

<!-- FINAL_DESIGNS -->

## 6. Limitations

* Single wavelength (633 nm) and literature refractive indices; 2D-material and BSA indices are
  unverified drafts (BSA n = 1.45 assumed; literature 1.42–1.57).
* No adhesion layer (Cr/Ti) between buffer and metal and no surface roughness; real films below ~20 nm
  are often discontinuous (the 15 nm lower bound is the plan's assumption) and most best-FoM designs sit at
  that bound.
* The disease indices are literature values for cells; real samples are heterogeneous.
* The diseased dip is required to be valid but not deep (R_min ≤ 0.1 applies to the healthy design
  sample, DECISIONS 2.3); for large |Δn| the diseased dip can be shallow (e.g. R ≈ 0.4).
* Success targets were drawn from the dataset's own (random) designs; very ambitious targets (e.g. FWHM
  at the physical limit) are handled by refinement and rules mode, but the network's accuracy there is
  lower.
* Seed statistics come from 2 runs; FoM maps use a bounded optimisation budget and are lower bounds of
  the truly achievable FoM.

## 7. Next steps

1. Measure or fit the optical constants of the actual BSA, 2D-material and metal films (ellipsometry) and
   rerun the design maps.
2. Add an adhesion layer and roughness model; add wavelength as an input (multi-wavelength design).
3. Ask the professor for achievable buffer and metal thickness tolerances; add robustness (yield) as an
   objective in rules mode.
4. Fabricate one Ag/MgF2/BSA design for a cancer preset and compare the measured R(θ) with the model.
