# Verification against published long-range SPR designs

This note answers three questions:

1. Does PRISMA's physics reproduce published LRSPR results?
2. On the same sensing problem, does PRISMA find designs that perform better than the published ones?
3. What does the "±5 % fabrication yield" in the design tool mean?

Every number below comes from a file in `results/tables/`. Two scripts regenerate them:
`scripts/verify_lrspr.py` (questions 1 and 2) and `scripts/compare_published.py` (the appendix).

## Summary

| Check | Result |
| --- | --- |
| A published LRSPR design study at 633 nm: 23 structures (conventional SPR, LRSPR by evanescent coupling, LRSPR through cavity modes) | **23 of 23 reproduced.** 21 rows: FoM within 1.8 % (20 within 1 %), S within 1.8 % (most within 0.1 %), FWHM within its printed precision. The 2 thickest-cavity rows (3500 and 4000 nm cavity): the same dip as in the table is found with the same position and FWHM; it is not the deepest dip in the curve. |
| The published LRSPR experiment used as the regression benchmark (814 nm, SF10 prism) | 4 of 4 earlier checks pass, and **4 of 4 further claims** in the same paper are reproduced (below). |
| Better designs on the same problem (water-like sample, n 1.340 → 1.350, BK7, 633 nm) | **Yes, by figure of merit.** With the same materials as the published structures (Au, n = 1.34 buffer): FoM 648 vs 257 (2.5×). With any material in the library (Ag): FoM 3756 (14.6×). Sensitivity is the same (about 48 deg/RIU). The trade-offs are a smaller dynamic range, a shallow diseased-sample dip and a lower ±5 % yield (below). |

## 1. Reproducing the published LRSPR design study

**The structure.** The study is open access, so every input and output can be checked.
* Stack: glass prism n₀ = 1.52 / dielectric cavity (index n₁, thickness d₁) / gold 0.18344 + 3.4332i
  (thickness d₂) / sample n₃, at λ = 633 nm, p-polarised.
* The table of 23 structures gives, for each one: the dynamic range D, the dip positions at both ends of D,
  the sensitivity S, the FWHM, and FoM.

**The table's definitions, used unchanged here:**
* The dip position is the normalised wave-vector k = n₀ sin θ.
* D is the range of sample index (searched from 1.34 to 1.45) over which the dip reflectance stays below
  0.25.
* S = Δk / Δn₃ between the two ends of D.
* FWHM is the width in k at the 0.5 reflectance level. It is measured on the zero-reflectance dip, or at
  n₃ = 1.34 for the Kretschmann and evanescent-coupling rows, where the table says so.
* FoM = S / FWHM. Both S and FWHM are in k units, so FoM is the same number as the angular
  S (deg/RIU) / FWHM (deg). It can therefore be compared directly with PRISMA's FoM.

PRISMA's TMM recomputes all 23 rows from the stated inputs (`results/tables/lrspr_reproduction.csv`):

| Structure (n₁, d₁ nm, d₂ nm) | D upper, paper / PRISMA | S, paper / PRISMA | FWHM, paper / PRISMA | FoM, paper / PRISMA |
| --- | --- | --- | --- | --- |
| Kretschmann (Au 48) | 1.3983 / 1.3983 | 1.0757 / 1.0760 | 0.0469 / 0.04691 | 22.93 / 22.94 |
| 1.34, 930, 20 | 1.3660 / 1.3659 | 0.6127 / 0.6126 | 0.0022 / 0.00224 | 273.6 / 273.6 |
| 1.34, 660, 30 | 1.3885 / 1.3884 | 0.5680 / 0.5679 | 0.0056 / 0.00558 | 101.85 / 101.80 |
| 1.34, 510, 40 | 1.4191 / 1.4191 | 0.5030 / 0.5030 | 0.0108 / 0.01084 | 46.40 / 46.40 |
| 1.34, 420, 50 | 1.4485 / 1.4485 | 0.4380 / 0.4378 | 0.0176 / 0.01755 | 24.95 / 24.95 |
| 1.34, 360, 60 | 1.4500 / 1.4500 | 0.3276 / 0.3276 | 0.0254 / 0.02539 | 12.90 / 12.90 |
| 1.34, 310, 70 | 1.4500 / 1.4500 | 0.2621 / 0.2621 | 0.0371 / 0.03710 | 7.063 / 7.063 |
| 1.3616, 500, 20 | 1.4157 / 1.4127 | 0.8927 / 0.9081 | 0.0165 / 0.01648 | 54.18 / 55.12 |
| 1.3616, 1000, 20 | 1.3778 / 1.3777 | 0.5374 / 0.5371 | 0.0024 / 0.00241 | 223.5 / 222.7 |
| 1.3616, 1500, 20 | 1.3404 / 1.3404 | 0.4198 / 0.4238 | 0.0011 / 0.00112 | 373.7 / 377.3 |
| 1.3616, 500, 30 | 1.4439 / 1.4440 | 0.6315 / 0.6317 | 0.0072 / 0.00720 | 87.51 / 87.73 |
| 1.39, 500, 20 | 1.4477 / 1.4459 | 0.8673 / 0.8700 | 0.0122 / 0.01214 | 71.08 / 71.66 |
| 1.39, 1000, 20 | 1.4029 / 1.4028 | 0.4836 / 0.4834 | 0.0026 / 0.00268 | 182.3 / 180.7 |
| 1.39, 1500, 20 | 1.3652 / 1.3651 | 0.3456 / 0.3453 | 0.0026 / 0.00261 | 132.3 / 132.1 |
| 1.39, 2000, 20 | 1.3512 / 1.3512 | 0.2490 / 0.2492 | 0.0018 / 0.00180 | 138.1 / 138.2 |
| 1.39, 2500, 20 | 1.3454 / 1.3453 | 0.1840 / 0.1836 | 0.0012 / 0.00119 | 154.7 / 154.3 |
| 1.39, 3000, 20 | 1.3425 / 1.3424 | 0.1391 / 0.1388 | 0.0008 / 0.00082 | 170.1 / 169.7 |
| 1.39, 500, 30 | 1.4500 / 1.4500 | 0.5903 / 0.5903 | 0.0077 / 0.00773 | 76.60 / 76.33 |
| 1.39, 1000, 30 | 1.3477 / 1.3476 | 0.5388 / 0.5386 | 0.0042 / 0.00422 | 127.65 / 127.61 |
| 1.39, 500, 40 | 1.4500 / 1.4500 | 0.5754 / 0.5754 | 0.0137 / 0.01366 | 42.09 / 42.12 |
| 1.39, 500, 48 | 1.4067 / 1.4067 | 0.6605 / 0.6606 | 0.0138 / 0.01375 | 48.05 / 48.06 |
| 1.39, 3500, 20 | 1.3408 / (see text) | 0.1073 / – | 0.0006 / 0.00058 | 185.1 / – |
| 1.39, 4000, 20 | 1.3397 (sic) / (see text) | 0.0840 / – | 0.0004 / 0.00042 | 199.8 / – |

**The two thickest cavities** (3500 and 4000 nm). These cavities support many interference modes.
* The table follows the dip on the long-range plasmon line, at k ≈ 1.389.
* At n₃ = 1.34, PRISMA finds that same dip at k = 1.38883 and 1.38904 (table: 1.3888 and 1.3890), with
  FWHM 0.00058 and 0.00042 (table: 0.0006 and 0.0004).
* Its reflectance is 0.21 and 0.27, so it is not the deepest dip in the curve. That is why the automatic
  "deepest dip" rule picks a neighbouring cavity mode for these two rows.
* For the 4000 nm cavity the dip is already above the 0.25 cut-off at n₃ = 1.34. This explains why the
  table prints an impossible dynamic range, "1.3400–1.3397".

**The small differences** in the remaining rows come from three sources:
* the table's 4-decimal rounding of k and FWHM (FoM is S / FWHM computed from those rounded values);
* the 0.0001 step in sample index used to find the ends of D;
* the dip reaching the sample's critical edge at the upper end of D (rows 1.3616/500/20 and 1.39/500/20).

## 2. The published LRSPR experiment (benchmark)

This is the 814 nm, SF10 / CYTOP / Cr / Au / water experiment, already used as the project's regression
benchmark (`results/tables/benchmark_check.csv`):
* critical angle 50.910° (paper 50.91°);
* conventional-SPR FWHM 1.186° (paper 1.19°);
* LRSPR FWHM 0.1456° (paper 0.146°);
* lowest reflectance at 30 nm Au (paper 30 nm).

The paper makes four more quantitative statements, now checked as well
(`results/tables/lrspr_wark_checks.csv`):

| Statement in the paper | PRISMA |
| --- | --- |
| FWHM decreases as the gold is made thinner | yes: 0.308° at 60 nm → 0.140° at 30 nm |
| FWHM reaches a constant value of about 0.13° below 30 nm | 0.126–0.130° for 10–25 nm Au |
| An LRSP dip exists for every gold thickness up to 60 nm | yes, 10–60 nm |
| 1500 nm CYTOP / 24 nm Au gives a narrower dip than 1180 nm / 32 nm | yes: 0.0789° vs 0.1456° |

## 3. Does PRISMA find better designs?

**The common problem.** For a like-for-like comparison every design is scored the same way:
* the same query: a water-like sample, n_h = 1.340 → n_d = 1.350, BK7 prism, 633 nm;
* the same exact metrics, FoM = S / FWHM of the healthy dip;
* the same ±5 % fabrication test, run on the same random perturbations.

**The published side.** The three published LRSPR structures that best cover this index range are
included, re-measured on BK7. Their numbers on the paper's own 1.52 glass are also in the CSV and differ by
less than 2 % in FoM. The published conventional gold film is included for reference.

**The PRISMA side.** The design tool was run in rules mode (R_min ≤ 0.1, objective max_fom):
* once restricted to gold, the metal of the published study;
* once with every material in the library.

Source: `results/tables/lrspr_comparison.csv`, figure `results/figures/lrspr_comparison.png`.

| Design | S (deg/RIU) | FWHM (deg) | FoM (1/RIU) | R_min healthy / diseased | dynamic range (R < 0.25) | ±5 % yield |
| --- | --- | --- | --- | --- | --- | --- |
| Published LRSPR: n 1.34 cavity 930 nm / Au 20 nm | 48.7 | 0.189 | 257 | 0.000 / 0.030 | 1.340–1.366 | 0.89 |
| Published LRSPR: n 1.3616 cavity 1000 nm / Au 20 nm | 42.9 | 0.266 | 162 | 0.028 / 0.000 | 1.340–1.378 | 0.96 |
| Published LRSPR: n 1.39 cavity 1000 nm / Au 20 nm | 37.5 | 0.537 | 70 | 0.178 / 0.110 | 1.340–1.403 | 0.44 |
| Published conventional SPR: Au 48 nm | 160.1 | 6.30 | 25 | 0.001 / 0.003 | 1.340–1.395 | 1.00 |
| **PRISMA, gold only:** CYTOP 1375 / Au 15.0 / BSA 2.5 nm | 48.4 | 0.075 | **648** | 0.099 / 0.377 | 1.340–1.346 | 0.72 |
| PRISMA, gold only: CYTOP 1321 / Au 15.0 / WS2 ×1 | 47.9 | 0.086 | 558 | 0.091 / 0.334 | 1.340–1.347 | 0.74 |
| **PRISMA, any material:** CYTOP 1992 / Ag 15.0 / BSA 2.2 nm | 47.3 | 0.0126 | **3756** | 0.096 / 0.577 | 1.340–1.344 | 0.51 |
| PRISMA, any material: CYTOP 1836 / Ag 15.0 / WS2 ×1 | 46.6 | 0.0189 | 2461 | 0.099 / 0.472 | 1.340–1.345 | 0.54 |

**Answer: yes.** For the property an LRSPR sensor is built for, the sharpness of the dip relative to its
shift (FoM), PRISMA's designs are clearly better:
* **2.5×** the best published structure with the same materials (gold, an n = 1.34 buffer);
* **14.6×** when silver is allowed.

Sensitivity barely changes (46–49 deg/RIU for every LRSPR design), because in LRSPR it is set by the sample
and prism indices, not by the layers. The gain comes from the FWHM, which drops from 0.19° to 0.075° (Au)
or 0.013° (Ag).

**What the better FoM costs.** These trade-offs should be stated whenever the comparison is presented:

* **Dynamic range.** The published structures keep a deep dip (R < 0.25) up to n = 1.366. PRISMA's designs
  are tuned for this exact pair of indices and keep a deep dip only up to n ≈ 1.345. The published study
  makes the same point: its sharpest structure (FoM 374) has a dynamic range of only 1.3400–1.3404.
* **Shallow diseased-sample dip.** PRISMA's design rule R_min ≤ 0.1 applies to the healthy sample only.
  For the diseased sample (n = 1.35) the PRISMA dips are shallow (R_min 0.33–0.58). The shift is still
  measurable, but the dip is harder to track (see REPORT §6, limitations).
* **Fabrication.** All PRISMA designs put the metal at the 15 nm lower bound, where real films may not be
  continuous. Their ±5 % yield (0.51–0.74) is lower than that of the best published LRSPR structures
  (0.89–0.96). The narrower the dip, the less error it tolerates (section 4).
* **Sensitivity in deg/RIU.** Conventional SPR has about 3× the S (160 deg/RIU) but a 33–500× wider dip.
  Its FoM is therefore 25, against 648–3756 for the PRISMA designs.

## 4. What the "±5 % fabrication yield" means

**The test.** A design is a list of layer thicknesses, but no coating machine hits a thickness exactly. A
film ordered as 1375 nm may come out as 1340 nm or 1410 nm. The yield estimates the fraction of sensors
from a real production run that would still behave like the design:

1. Make 200 virtual copies of the design. In each copy, every layer thickness is changed by a random
   amount between −5 % and +5 %, independently for each layer.
   * Example: a 15.0 nm metal film becomes anything from 14.25 to 15.75 nm.
   * The 2D-material layers (graphene, WS2, …) are whole atomic layers and cannot be "5 % thicker", so
     they are not changed.
2. Compute each copy's reflectance curve exactly, and its S, FWHM and R_min.
3. Count the copies that still meet the specification. The yield is that count divided by 200.
   * **In the design tool** the specification is the request itself: the targets within tolerance
     (S ± 3 %, FWHM ± 10 %, R_min ± 0.05, R_min ≤ 0.1) in target mode, or the rules in rules mode.
   * **In this comparison** it is the design's own nominal performance: S within 3 %, FWHM within 10 %,
     R_min within 0.05. This applies the same test to every design, published or not.

**Reading the numbers.** A yield of 0.72 means about 72 of every 100 fabricated chips would perform as
designed; the rest would need recalibration or would be rejected.

**Why narrow dips have lower yields.** A ±5 % thickness error moves the resonance angle by a few hundredths
of a degree (θ_res standard deviation 0.03–0.07° here). For a dip that is 6° wide (conventional SPR), that
shift is negligible, so the yield is 1.00. For a dip only 0.013° wide, the same shift is larger than the
dip itself. FWHM and R_min also change more, so fewer copies stay within tolerance (yield 0.51).

**Rules mode is stricter.** Its yield (`tool_yield` in the CSV, the number the web app shows) asks every
copy to keep R_min ≤ 0.1. The best-FoM designs sit right at R_min = 0.1, so about half of the copies end
up just above it. This is why their tool yield is about 0.45, even though their performance barely changes.

**What to do with it.** High yield and high FoM pull in opposite directions. In practice:
* choose a design with a slightly wider dip;
* ask for R_min ≤ 0.05 instead of 0.1, so the design does not sit on the limit;
* or plan for tighter thickness control (±2 %) or a reference channel for calibration.

## Appendix: the lab's conventional-SPR papers

**The two sensors.** Two recent papers from our lab design conventional (single-interface) SPR sensors for
the same cell types as the PRISMA presets:
* malaria: BK7 / Ag 55 nm / Si 1.5 nm / TiO2 1 nm;
* cancer: BK7 / MgO 5 nm / Ag 50 nm / HfO2 7 nm / WS2 0.8 nm.

They are a different sensor class from LRSPR, so they are not like-for-like competitors. They are still
useful as a check of PRISMA's optics code. Script: `scripts/compare_published.py`.

**What reproduces** (`results/tables/published_reproduction.csv`, `published_tolerance.csv`):
* All 10 resonance angles in the papers' result tables: within 0.05°.
* All 27 angles in their ±5 % thickness-tolerance tables: within 0.09°.
* All six sensitivities: within 1.1 % (to the last digit when computed, as the papers do, from angles
  rounded to 0.1°).
* FWHM: within 3.2 % for 7 of the 10 distinct dips. The other three are wider in PRISMA: the diseased
  Jurkat and HeLa dips by 9 % and 6 %, and the healthy malaria dip at 87.6°, close to grazing incidence,
  by 7.7 %.

**What differs.** PRISMA computes the depth of the healthy malaria dip as R_min = 0.64. The paper's
figure shows about 0.3. The angles and widths agree, so the difference is in the dip depth only.

**Head to head on the same presets** (`published_comparison.csv`, figure `published_vs_prisma.png`):
* **Sensitivity.** The published designs have 5–7× the S (248–423 deg/RIU) of PRISMA's best-FoM designs.
* **FoM.** PRISMA's best-FoM designs reach 8–72× the FoM, scored with each paper's own FoM rule (FWHM
  averaged for malaria, diseased FWHM for cancer): 797–4239 vs 59–117.
* **±5 % yield.** For the same nominal-performance test, the published cancer design reaches 0.71–0.91 and
  the malaria design 0.34–0.37. PRISMA's best-FoM designs reach 0.25–0.52.
* **PRISMA's design rules.** The published malaria design fails them: healthy dip at 87.6° (> 85°) and
  R_min 0.64. One PRISMA cervical-cancer answer ends with R_min = 0.1003 after rounding its thicknesses,
  just above the 0.1 limit.

## Sources

* Published LRSPR design study: Sensors 18, 2757 (2018), open access.
* Published LRSPR experiment: Anal. Chem. 77, 3904 (2005) (copy in `reference/`).
* The lab's malaria paper: J. Comput. Electron. 25, 36 (2026).
* The lab's cancer paper: Adv. Theory Simul. 9, e70590 (2026). Both are in `reference/`.
