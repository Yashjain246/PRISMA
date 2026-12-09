# Reference notes (Phase 0.3)

What each file in `reference/` gives the project. `reference/` is read-only.

## Code

| File | What it gives us | Used in |
| --- | --- | --- |
| `spr_tmm.py` | Vectorised NumPy p-pol TMM (`reflectance_p(n_layers, d_nm, λ, θ)`), characteristic-matrix form of B7, decaying-branch rule `Im(ncos) ≥ 0`. `dip_metrics`: parabolic vertex for θ_res, half-depth level `(R_min+1)/2`, linear interpolation of crossings for FWHM. Stated to match the `tmm` package to 1e-15. | Ported to `src/sprint/tmm_np.py` (2.1); FWHM/θ_res convention reused in `metrics_np.py` (2.3). |
| `reproduce_wark2005.py` | Wark 2005 regression at 814 nm: SF10 1.711, CYTOP 1.336, Cr 3.186+3.47i, Au 0.185+5.11i, water 1.328. Conventional SF10/Cr1/Au45/water and LRSPR SF10/CYTOP1180/Cr1/Au32/water; Au sweep 10–60 nm restricted to the long-range dip window 50.95–53.5°. Also a complex-β mode solver (propagation length). | Regression test 2.5. Note the Au sweep needs a window, because a thin-Au stack can also show a short-range dip. |
| `lrspr_screen.py` | Buffer × metal grid screen (buffers MgF2 1.38, LiF 1.391, CYTOP 1.34, Teflon AF 1.31; Au/Ag/Cu/Al) at n_sample = 1.335 and 1.38, narrowest FWHM with R_min < 0.3, buffer 500–2500 nm, metal 12–40 nm. | Re-run in 2.6 (buffer-matching check). |
| `binding_screen.py` | Top-layer screen on BK7/MgF2/{Au,Ag}/top/sample, 1.38→1.39: BSA 5 nm and 2D monolayers (graphene, MoS2, MoSe2, WS2, WSe2, MXene), FoM with thickness re-optimisation (buffer 1000–3000 nm, metal 10–30 nm, R_min < 0.3). Produced the B8 FoM ranking. | Re-run in 2.6 (top-layer FoM ranking, Spearman ρ). |

The screens use `scipy.signal.find_peaks(prominence=0.05)` and a grid-sample FWHM (no interpolation). Our metrics
use interpolation, so absolute FWHM values can differ by up to one grid step (0.0005°); rankings should not change.

## Papers

| File | Content | Relevance |
| --- | --- | --- |
| Garg & Kumar, *J. Comput. Electron.* 25:36 (2026), "Highly sensitive Kretschmann … Ag/Si/TiO2 … malaria" | Conventional SPR, BK7 prism (Sellmeier eq. 1, same Schott coefficients as plan 1.2), 633 nm, Ag 0.056206+4.2776i (Johnson & Christy). Table 2: RBC indices healthy 1.408, ring 1.396, trophozoite 1.381, schizont 1.371. TMM in the same characteristic-matrix form (eqs. 4–8). S up to 425 deg/RIU, FoM ~100–125 /RIU. | Malaria presets (B6), Ag index, TMM formula check. Text in Section 2 quotes slightly different values (1.395/1.383/1.373); we use Table 2, which matches B6. |
| Garg, Kumar & Tripathi, *Adv. Theory Simul.* 2026, e70590, "MgO/Ag/HfO2/2D-WS2 … cancer cell detection" | Conventional SPR, BK7, 633 nm. Table 1: Jurkat 1.376→1.390, HeLa 1.368→1.392, Basal 1.360→1.380. Table 2: Ag 0.056206+4.2776i, WS2 4.9+0.3124i (0.80 nm). S 245–364 deg/RIU. | Cancer presets (B6), WS2 index/monolayer thickness. Conventional SPR has much higher S but ~100× wider dips than LRSPR; our FoM-based comparison is the fair one. |
| Wark, Lee & Corn, *Anal. Chem.* 77, 3904 (2005) | First LRSPR imaging: SF10/CYTOP 1180 nm/Au 32 nm/water vs SF10/Au 45 nm/water at 814 nm, 1 nm Cr adhesion layer in models. | Regression test (2.5). |
| Fazeli, Horri & RostamiMonfared, *Results in Optics* 26, 101214 (2027) | PCF-SPR inverse design: Taguchi screening → ANN surrogate trained on Lumerical data → GA search. | Related-work contrast: surrogate + GA, whereas we differentiate through exact TMM with no surrogate. Useful for the report's method comparison. |
