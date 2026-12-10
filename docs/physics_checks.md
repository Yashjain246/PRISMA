# Physics checks

All numbers come from `results/tables/` (screens) and the test logs.

## Metric accuracy
300 random valid designs vs a brute-force 0.0002° grid: max |Δθ_res| = 8.4e-6°, max FWHM relative error
5.5e-5, max |ΔR_min| = 1.1e-7, max |ΔS| = 0.001 deg/RIU (FWHM range 0.04–2.07°).

## Published LRSPR experiment (SF10/CYTOP/Cr/Au, 814 nm) — `results/tables/benchmark_check.csv`
Critical angle 50.910° (published 50.91°); conventional FWHM 1.186° (1.19°); LRSPR FWHM 0.1456° (0.146°);
lowest R_min at Au = 30 nm (30 nm).

## Validity rule change
Each dip is checked against its own sample's critical angle. Measured against the larger of the two
indices, the narrowest LRSPR dips (≈1° above their own θ_c) were excluded, and the top-layer screen FoMs
were ~3× below the earlier screens.

## Buffer matching — `results/tables/screen_buffer_{legacy,project}.csv`
Narrowest valid FWHM per metal × buffer (buffer and metal thickness optimised).

| n_sample | setting | Au best | Ag best | Cu best |
| --- | --- | --- | --- | --- |
| 1.335 | legacy (metal ≥ 10 nm, R_min < 0.3) | CYTOP 0.024° | CYTOP 0.0073° | CYTOP 0.037° |
| 1.335 | project (metal ≥ 15 nm, R_min ≤ 0.1) | CYTOP 0.072° | CYTOP 0.012° | CYTOP 0.110° |
| 1.38 | legacy | MgF2 0.034° | MgF2 0.0058° | LiF 0.049° (MgF2 0.051°) |
| 1.38 | project | MgF2 0.096° | MgF2 0.016° | MgF2 0.145° |

Trend of the earlier screens confirmed: MgF2/LiF best at 1.38, CYTOP best at 1.335 (earlier: Ag+CYTOP ≈ 0.012°
at 1.335 — project setting gives 0.0122°). Teflon AF (1.31) has no valid dip at 1.38 for any metal. Our FWHMs at 1.38 are
narrower than the earlier screens' (Ag+MgF2 0.0058° vs ≈0.010°) because thicknesses are optimised continuously and the
legacy setting allows 10 nm metal (the old screen used a coarse grid with metal ≥ 12 nm).

## Top-layer FoM ranking — `results/tables/screen_top_{legacy,project}.csv`
BK7/MgF2/metal/top, 1.38 → 1.39, BSA 5 nm, 2D monolayers.

| setting | Spearman ρ vs earlier screens (Ag) | (Au) | (all 16) |
| --- | --- | --- | --- |
| legacy | 0.93 | 0.98 | 0.99 |
| project | 0.90 | 1.00 | 0.94 |

Legacy FoM (Ag): none 10468, BSA 10544, WS2 6941, WSe2 6389, MoS2 4470, MoSe2 4378, graphene 4227, MXene 1202.
Project FoM (Ag): none 3391, BSA 3208, WS2 2149, WSe2 2028, graphene 1595, MoSe2 1417, MoS2 1386, MXene 544.
S stays 52–62 deg/RIU throughout (earlier screens: 50–62). 2D layers cut FoM by 37–84 % (Ag, project) and BSA barely
changes it, as in the earlier screens. With the 15 nm metal minimum, absolute FoM drops ~3× (metal pinned at the 15 nm bound).
