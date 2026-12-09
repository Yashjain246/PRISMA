# DECISIONS

Format: date | subtask | choice | reason.

| Date | Subtask | Choice | Reason |
| --- | --- | --- | --- |
| 2026-12-09 | 0.2 | Use Python 3.13.15 (installed system Python) instead of 3.11; `tensorflow-cpu>=2.20` | Only 3.13 is installed (`py -0`); TF 2.20 ships Windows CPU wheels for 3.13. Installing another Python would need user action. |
| 2026-12-09 | 1.1 | Kept draft optical constants; marked Au/Ag/Cu/MgF2/LiF verified, graphene verified by Bruna formula, others unverified | refractiveindex.info (Johnson & Christy, Dodge, Li) agrees within 2 % (Au 0.1835+3.433i, Ag 0.056+4.277i, Cu 0.270+3.410i, MgF2-o 1.3770, LiF 1.3913). 2D-material pages could not be fetched; the WS2 value equals the professor's paper. MgF2 kept at 1.38 (0.2 % off) for comparability with B8 screens. |
| 2026-12-09 | 2.1 | `tmm` parity test: keep 1e-12, but where `tmm` and ours differ by > 1e-12, a 50-digit mpmath evaluation referees and ours must be within 1e-12 of it | The single failing point (1.27e-12 at 89.9 deg, 2038 nm evanescent buffer) is float64 rounding in both codes: ours −4.6e-13 vs exact, `tmm` +8.0e-13 vs exact (`tmm` also perturbs opaque layers). The threshold is unchanged; the reference was the noisier side. |
| 2026-12-09 | 2.3 | Coarse stage refines the 3 deepest coarse local minima and keeps the one with the lowest fine R_min; windows clipped to θ ≥ θ_c,max | An LRSPR dip of FWHM ≈ 0.01° is undersampled by the 0.01° coarse grid and can look shallower than a broad dip there. Below θ_c light is transmitted, so R drops for a reason unrelated to the plasmon. |
| 2026-12-09 | 2.3 | Diseased curve must also have a dominant in-range dip with a defined FWHM (R_min not constrained) | S needs a well-defined diseased θ_res; B6b's R_min ≤ 0.1 is applied to the healthy (design) sample as in B7. |
