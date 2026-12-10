# PlasmoForge — Implementation plan for Claude Code

Physics-in-the-loop inverse design of 3-layer prism-coupled long-range SPR (LRSPR) biosensors.
Owner: Rishabh (B.Tech, DTU). Supervisor: Dr. Ajeet Kumar (Applied Physics, DTU).
Plan version: 2026-12-09. This file is the single source of truth and supersedes any older handoff file
(e.g. `reference/PlasmoForge_HANDOFF.md`, if present).

---

## PART A — For Rishabh: do this before starting Claude Code

### A1. GPU verdict: do NOT set up CUDA. Use the CPU.

The RTX 2050 would not speed this project up, and setting it up costs hours. Reasons:

1. **Precision.** The TMM layer must run in `complex128` (64-bit floats). LRSPR dips are ~0.01° wide and the
   buffer layer is up to 2.5 µm thick, so 32-bit math loses accuracy. GeForce GPUs run 64-bit math at
   about 1/64 of their 32-bit speed, so the RTX 2050 is no faster than a laptop CPU here.
2. **Windows support.** TensorFlow dropped native-Windows GPU support after version 2.10. GPU use would need
   WSL2 + Linux CUDA + cuDNN, which is a lot of setup for no gain.
3. **Workload shape.** The network is a small MLP; the heavy part is many tiny 2×2 complex matrix products,
   which a multi-core CPU handles well. Expected training time on CPU: roughly 1–3 hours in total.

### A2. One-time setup (about 20 minutes)

1. **Python 3.11 (64-bit)** from python.org. Tick "Add python.exe to PATH". Check in a terminal:
   `python --version` → `Python 3.11.x`. (TensorFlow does not yet reliably support the newest Python versions;
   3.11 is the safe choice.)
2. **Git for Windows** (git-scm.com). Check: `git --version`.
3. **VS Code** with the **Claude Code** extension (or the `claude` CLI), signed in.
4. Create an empty folder, e.g. `D:\plasmoforge\`, and put in it:
   - this file, named exactly `CLAUDE.md` (Claude Code reads it automatically every session),
   - the `reference/` folder (see the separate message for its contents),
   - `.claude/settings.json` (permission allow-list, so Claude Code does not stop to ask for every command).
5. **Keep the laptop awake.** Plug in the charger. Windows Settings → System → Power → set "When plugged in,
   put my device to sleep after" to **Never**. Pause Windows Update for a day. Close heavy apps (browsers
   with many tabs, games). Free disk space: at least 5 GB. RAM: 8 GB minimum, 16 GB better.

### A3. Start Claude Code

1. Open the folder in VS Code, start Claude Code.
2. Model: **Opus 5.5** (`/model`), effort **high**. If an effort level of **xhigh** is offered, use it for
   Phases 3, 4, 7 and 8 (the hard numerical parts).
3. Permission mode: accept edits automatically (the settings file sets this; Shift+Tab also cycles modes).
4. Paste this kickoff prompt:

   > Read CLAUDE.md completely, including Parts B–E. Then execute the plan from Phase 0 to Phase 10
   > autonomously, following the autonomy rules in Part C. Do not ask me questions; make the decision,
   > log it in DECISIONS.md, and continue. Keep PROGRESS.md updated after every subtask. Start now.

5. If Claude Code stops (context limit, crash, or it ends its turn), type:
   `Continue the plan from PROGRESS.md. Same autonomy rules.`

---

## PART B — Project context (for Claude Code)

### B1. What we are building

Given a target sensor performance and a sample's healthy/diseased refractive indices, the tool returns ranked
LRSPR sensor designs: material stack + layer thicknesses. An **inverse neural network** proposes thicknesses;
an **exact, differentiable transfer-matrix-method (TMM) layer in TensorFlow** computes the reflectance curve;
dip metrics computed from that curve are compared with the targets; gradients flow back through TMM into the
network. No forward/surrogate network, no PINN, no COMSOL.

```
targets + sample n + config one-hot ─► inverse NN ─► thicknesses ─► TF TMM (healthy, diseased)
  ─► R(θ) ─► differentiable dip metrics (θ_res, R_min, FWHM, S) ─► loss (target error + feasibility)
  ◄────────────────────── gradients (only NN weights update) ◄──────────────────────┘
```

### B2. Fixed decisions (do not change; log any proposed change in DECISIONS.md with evidence)

| Topic | Decision |
| --- | --- |
| Sensor | Prism-coupled (Kretschmann) LRSPR |
| Stack | BK7 prism / buffer / metal / top layer / sample. Exactly 3 layers on the prism |
| Wavelength | 633 nm (632.8 nm He-Ne is equivalent at our precision; use 633.0) |
| Prism | BK7, n = 1.51508 (cross-check with Schott Sellmeier, see 1.2) |
| Polarization | p (TM) |
| Framework | TensorFlow 2.x (CPU only), NumPy/SciPy for reference and data generation |
| TMM precision | `complex128` / `float64` everywhere in physics code |
| Materials | Chosen by **enumeration** of discrete configurations; NN receives the configuration as one-hot |
| Top layer | BSA **or** one 2D material (not stacked). Pending professor confirmation; treat as fixed |
| Physics inputs | sample n (healthy, diseased) and the critical angle only |
| Reporting | Only exact (non-soft) metrics from exact TMM appear in results |

### B3. Materials (draft values at 633 nm; verify in Phase 1)

| Key | Role | Complex n at 633 nm | Monolayer thickness | Source / status |
| --- | --- | --- | --- | --- |
| BK7 | prism | 1.51508 | – | Schott; verify via Sellmeier |
| Au | metal | 0.1838 + 3.4313i | – | common SPR literature value; verify |
| Ag | metal | 0.0562 + 4.2776i | – | common SPR literature value; verify |
| Cu | metal | 0.272 + 3.41i | – | common SPR literature value; verify |
| MgF2 | buffer | 1.38 (ordinary ray ~1.3777) | – | verify |
| LiF | buffer | 1.391 | – | verify |
| CYTOP | buffer | 1.34 | – | AGC datasheet; verify |
| TeflonAF | buffer | 1.31 (AF1600) | – | Chemours datasheet; verify |
| BSA | top | 1.45 + 0i | continuous, 2–10 nm | **assumption**; literature range ~1.42–1.57 |
| graphene | top (2D) | 3.0 + 1.1487i | 0.34 nm | Bruna & Borini type value; verify |
| MoS2 | top (2D) | 5.0805 + 1.1724i | 0.65 nm | verify |
| MoSe2 | top (2D) | 4.6226 + 1.0063i | 0.70 nm | verify |
| WS2 | top (2D) | 4.9 + 0.3124i | 0.80 nm | verify |
| WSe2 | top (2D) | 4.5501 + 0.4332i | 0.70 nm | verify |
| MXene (Ti3C2Tx) | top (2D) | 2.38 + 1.33i | 0.993 nm | verify |

Dropped: Al (lossy at 633 nm, thick native oxide), antimonene (rare, unreliable optical data).

### B4. Thickness limits

| Layer | Range | How it is handled |
| --- | --- | --- |
| Buffer | 500–2500 nm | NN output, sigmoid-scaled |
| Metal | 15–50 nm | NN output, sigmoid-scaled (thinner films are not continuous) |
| BSA | 2–10 nm | NN output, sigmoid-scaled; ignored for 2D configs |
| 2D material | 1–5 layers (integer) | part of the discrete configuration; thickness = L × monolayer |

### B5. Discrete configurations (the search space)

- Buffers (4) × metals (3) × top layers, where top layer ∈ {BSA} ∪ {6 2D materials × L ∈ 1..5}
  → 4 × 3 × (1 + 30) = **372 configurations**. (84 material combinations; 2D layer count expands them.)
- Config one-hot input = buffer one-hot (4) + metal one-hot (3) + top-material one-hot (7) + L/5 (0 for BSA).

### B6. Sample presets (`configs/samples.yaml`)

Healthy → diseased refractive indices. Cancer: Garg, Kumar & Tripathi 2026, Table 1 (basal, HeLa, Jurkat)
plus widely used literature values (PC12, MDA-MB-231, MCF-7). Malaria: Garg & Kumar 2026, Table (RBC stages).
Note: for malaria the diseased index is **lower** than the healthy one (Δn < 0); S = Δθ/Δn stays positive.

| Preset | Healthy n | Diseased n | Source |
| --- | --- | --- | --- |
| skin_basal | 1.360 | 1.380 | professor's paper 1 |
| cervical_hela | 1.368 | 1.392 | professor's paper 1 |
| blood_jurkat | 1.376 | 1.390 | professor's paper 1 |
| adrenal_pc12 | 1.381 | 1.395 | literature; verify |
| breast_mda_mb_231 | 1.385 | 1.399 | literature; verify |
| breast_mcf7 | 1.387 | 1.401 | literature; verify |
| malaria_ring | 1.408 | 1.396 | professor's paper 2 |
| malaria_trophozoite | 1.408 | 1.381 | professor's paper 2 |
| malaria_schizont | 1.408 | 1.371 | professor's paper 2 |
| water_like_generic | 1.333 | 1.343 | generic test case |

### B6b. Professor's hard requirement

**R_min ≤ 0.1** for every design the tool returns and every design counted as a success (a deep dip is
needed for a clean measurement). This overrides any looser threshold elsewhere.

### B7. Physics

**TMM (p-polarization, characteristic matrices).** Layers j = 0 (prism) … N+1 (sample), complex index n_j,
thickness d_j (internal layers only), k0 = 2π/λ, β = n_0 sin θ.

```
ncos_j = sqrt(n_j² − β²)            # choose branch with Im(ncos_j) ≥ 0 (decaying); flip sign if Im < 0
q_j    = ncos_j / n_j²              # p-pol admittance
φ_j    = k0 · d_j · ncos_j
M_j    = [[cos φ_j, −i sin φ_j / q_j], [−i q_j sin φ_j, cos φ_j]]
M      = M_1 · M_2 · … · M_N
r      = ((M11 + M12 q_{N+1}) q_0 − (M21 + M22 q_{N+1})) / ((M11 + M12 q_{N+1}) q_0 + (M21 + M22 q_{N+1}))
R      = |r|²
```

A working, validated NumPy version is in `reference/spr_tmm.py` (matches the `tmm` package to 1e-15).

**Metrics** (all at the healthy index unless stated):
- θ_c = asin(n_sample / n_prism), computed for the larger of the two sample indices.
  Valid dip: θ_c + 0.05° < θ_res < 85°, R_min ≤ 0.1 (professor's requirement), one dominant dip
  (no other local minimum in [θ_c, 89.9°] whose depth 1 − R exceeds 50 % of the main dip's depth).
- θ_res: angle of minimum reflectance (parabolic vertex through the 3 points around the grid minimum).
- R_min: reflectance at the parabolic vertex.
- FWHM: width at the half-depth level h = (R_min + 1)/2, crossings linearly interpolated
  (same convention as `reference/spr_tmm.py`; beyond θ_c the shoulders approach R = 1).
- S = (θ_res(n_d) − θ_res(n_h)) / (n_d − n_h) in deg/RIU. FoM = S / FWHM in 1/RIU. DA = 1/FWHM.
- Do **not** round angles to 0.1° (the professor's papers did this for conventional SPR; it destroys LRSPR
  accuracy). Optionally add a "0.1°-rounded" column in final tables for comparison only.

**Angle grid (critical for narrow LRSPR dips, FWHM can be ~0.01°).** Use a 3-stage zoom:
1. Coarse: θ_c … 89.9° at 0.01°. Find the deepest valid local minimum.
2. Medium: window ±max(3 × coarse width estimate, 0.1°) around it, 801 points → exact FWHM estimate.
3. Fine: window θ_res ± max(3 × FWHM, 0.03°), 801 points → final metrics.

Stages 1–2 only choose the window (no gradient needed; `tf.stop_gradient`). Stage 3 is where the
differentiable metrics are computed. Validate against a brute-force 0.0002° grid (test in 2.4).

### B8. Known physics results the code must reproduce (sanity checks)

From earlier TMM screens (BK7, 633 nm):
1. **Buffer must match the sample index.** At n_sample = 1.38, MgF2/LiF give sharp dips
   (Ag + MgF2 FWHM ≈ 0.010°, Au + MgF2 ≈ 0.062°, Cu + MgF2 ≈ 0.080°) while CYTOP/Teflon give wide dips or
   none. At n_sample = 1.335, CYTOP/Teflon are best (Ag + CYTOP ≈ 0.012°).
2. **LRSPR sensitivity stays ~50–62 deg/RIU** for all stacks; design freedom is in FWHM, R_min, FoM.
3. **2D layers do not raise S in LRSPR**; they widen the dip and cut FoM by 25–90 %
   (WS2/WSe2 least, MXene most). BSA barely changes the dip.
   FoM, BK7/MgF2/metal/top, 1.38→1.39, thicknesses optimized (metal allowed down to 10 nm):
   Ag: none 7750, BSA 7538, WSe2 5695, WS2 5662, MoS2 4279, graphene 4210, MoSe2 2879, MXene 865.
   Au: none 1704, BSA 1638, WS2 980, WSe2 970, graphene 943, MoSe2 926, MoS2 920, MXene 633.
   With the 15 nm metal minimum, absolute FoM values will be lower; the **ranking** should hold.

Wark, Lee & Corn, Anal. Chem. 2005 (regression test; SF10 n = 1.711, CYTOP 1.336, Cr 3.186 + 3.47i,
Au 0.185 + 5.11i, water 1.328, λ = 814 nm):
- critical angle 50.91°;
- conventional SF10 / Cr 1 nm / Au 45 nm / water: FWHM ≈ 1.19°;
- LRSPR SF10 / CYTOP 1180 nm / Cr 1 nm / Au 32 nm / water: FWHM ≈ 0.146°;
- Au sweep 10–60 nm (CYTOP 1180 nm): lowest R_min near Au = 30 nm.

### B9. Use of the final tool

Input: target S, target FWHM, optional target R_min (default 0.05, never above 0.1), n_healthy, n_diseased, optional material
restrictions. The tool evaluates all allowed configurations and returns the top 5 **diverse** designs
(different material combinations), each with thicknesses, 2D layer count, achieved S/FWHM/R_min/FoM (exact),
asked-vs-achieved, ±5 % thickness robustness, and a feasibility note. Also: rules mode (inequalities, e.g.
"S ≥ 55 and narrowest dip") and an achievable-region (Pareto) plot with the target marked.

---

## PART C — Autonomy rules (Claude Code must follow)

1. **Do not ask the user anything.** When a choice is needed, pick the option most likely to give correct,
   publishable results, write it in `DECISIONS.md` (date, subtask, choice, reason), and continue.
2. **One subtask at a time.** For each subtask: implement → run its "Done when" check → if it passes,
   `git commit -m "<id>: <summary>"` → update `PROGRESS.md` → move to the next. Never mark a subtask done
   without the check's actual output.
3. **PROGRESS.md format.** A table: id | title | status (todo / in-progress / done / blocked) | key result.
   Below it: "Current subtask", "Next step", and a short log. On every new session, read PROGRESS.md and
   DECISIONS.md first, then resume.
4. **Failure policy.** If a check fails: debug with distinct hypotheses, up to 5 attempts. Still failing →
   mark `blocked` with evidence in PROGRESS.md, choose the safest fallback (documented), and continue with
   subtasks that do not depend on it. Return to blocked items at the end.
5. **Never fake results.** Every number in REPORT.md must come from a saved file in `results/`. Do not
   weaken a test or threshold to make it pass; if a test itself is wrong, fix it and justify in DECISIONS.md.
6. **Long runs.** Foreground commands must finish in under ~8 minutes. Run anything longer in the
   background, writing to `runs/<name>/log.txt`, and poll it (e.g. every 2–5 minutes with `tail`). Always do
   a **smoke run** first (tiny data, 1–2 epochs) before any long run. Single training run budget: ≤ 90 min.
7. **Windows-safe.** Detect the OS. Use a venv at `.venv`; call its interpreter directly
   (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` elsewhere); use `python -m pip`,
   `python -m pytest`. Use `pathlib` for paths. No bash-only scripts; scripts are Python.
8. **No GPU/CUDA installs.** CPU TensorFlow only. Set `TF_CPP_MIN_LOG_LEVEL=2`.
9. **Do not** push to any remote, delete `reference/`, or edit files in `reference/`.
10. **Reproducibility.** Fixed seeds (NumPy, TF, Python). All settings in YAML under `configs/`.
    Every script runnable as `python -m plasmoforge.<module>` or via `scripts/`.
11. **Code style.** Small, readable modules with docstrings; type hints; `# %%` cells in `notebooks/*.py`
    for beginner-friendly walkthroughs. Keep plots consistent (matplotlib, 150 dpi, labeled axes with units).

---

## PART D — Phase plan (each subtask is a checkpoint)

Expected total wall time on a laptop CPU: roughly 8–14 hours of autonomous work, much of it waiting for runs.

### Phase 0 — Project setup

- **0.1 Repository skeleton.** `git init`; create:
  ```
  src/plasmoforge/ (package)   configs/   tests/   scripts/   notebooks/   data/   runs/   results/{figures,tables}/
  docs/   PROGRESS.md   DECISIONS.md   README.md   .gitignore (data/, runs/, .venv/, __pycache__/)
  ```
  Done when: tree exists, first commit made.
- **0.2 Environment.** `.venv` with Python 3.11; `pyproject.toml` (src layout, editable install) and
  `requirements.txt`: numpy, scipy, pandas, matplotlib, pyyaml, tqdm, joblib, pytest, tmm,
  tensorflow (CPU; a version supporting the installed Python, e.g. ≥ 2.16). `pip install -e .`
  Done when: `python -c "import tensorflow as tf, numpy, scipy, tmm; print(tf.__version__)"` works and a
  `tf.complex128` matmul plus `tf.GradientTape` gradient through `tf.exp` of a complex tensor run.
- **0.3 Reference intake.** List `reference/`. Read any code there (`spr_tmm.py`,
  `reproduce_wark2005.py`, `lrspr_screen.py`, `binding_screen.py`) and skim any PDFs/text. Summarize in
  `docs/reference_notes.md` what each file gives us. Done when: notes file committed.

### Phase 1 — Materials, samples and configurations

- **1.1 Materials library.** `configs/materials.yaml` + `src/plasmoforge/materials.py` with all of B3: complex n,
  monolayer thickness, role, source, `verified` flag. If web access works, check each value against
  refractiveindex.info (632.8–633 nm) and a second source; update values with >2 % disagreement only when
  the new source is clearly better; log in DECISIONS.md. If no web access, keep draft values, `verified: false`.
  Done when: unit test loads all 15 materials + checks types and ranges.
- **1.2 BK7 check.** Schott Sellmeier (B1 1.03961212, B2 0.231792344, B3 1.01046945, C1 0.00600069867,
  C2 0.0200179144, C3 103.560653; λ in µm): n(0.633) ≈ 1.5151. Done when: test passes within 1e-4 of 1.51508.
- **1.3 Samples.** `configs/samples.yaml` with B6 presets. Done when: loader test passes.
- **1.4 Configuration enumerator.** `src/plasmoforge/configs.py`: the 372 configurations, their one-hot encodings,
  layer index/thickness builders, and filtering by allowed materials. Done when: test asserts 372 configs,
  unique encodings, correct 2D thickness (L × monolayer).

### Phase 2 — NumPy reference physics (ground truth)

- **2.1 NumPy TMM.** `src/plasmoforge/tmm_np.py`, vectorized over (designs × angles); port `reference/spr_tmm.py`.
  Done when: matches the `tmm` package (`tmm.coh_tmm('p', …)`) to ≤ 1e-12 on 200 random 5-medium stacks
  across 40–89.9°.
- **2.2 Physics unit tests.** Single interface equals Fresnel r_p; lossless stack beyond TIR gives R = 1
  (±1e-12); R ∈ [0, 1] for lossy stacks; zero-thickness layer equals removing the layer.
- **2.3 Exact metrics.** `src/plasmoforge/metrics_np.py`: 3-stage zoom grid (B7), validity checks, θ_res, R_min,
  FWHM, S, FoM, DA, plus a `measure(design, n_h, n_d)` convenience function returning a dict.
- **2.4 Metric accuracy test.** On 300 random valid designs, compare with a brute-force 0.0002° grid:
  |Δθ_res| ≤ 0.0005°, FWHM relative error ≤ 0.5 %, |ΔR_min| ≤ 1e-3. Done when: test passes.
- **2.5 Wark 2005 regression.** Reproduce B8 Wark numbers (critical angle ±0.01°, both FWHMs within 5 %,
  best Au within ±5 nm of 30 nm). Done when: test passes; figure `results/figures/wark2005_check.png`.
- **2.6 Physics screens.** Re-run the buffer-matching and top-layer screens of B8 with our code (use the
  10 nm metal bound and R_min < 0.3 for comparability with the old screens, then repeat with 15 nm and
  R_min ≤ 0.1). Done when: rankings agree with B8
  (Spearman ρ ≥ 0.9 for the FoM ranking; MgF2/LiF best at 1.38, CYTOP/Teflon best at 1.335). Save tables to
  `results/tables/screen_*.csv` and a short note to `docs/physics_checks.md`.

### Phase 3 — TensorFlow TMM layer

- **3.1 Implementation.** `src/plasmoforge/tmm_tf.py`: a `tf.function` (not a Keras layer, Keras dislikes complex
  dtypes) taking indices (complex128) and thicknesses (float64, batch × layers) and angles
  (batch × A or A) → R (batch × A). Write the 2×2 products element-wise (no `tf.linalg.matmul`). Same branch
  rule for the square root as NumPy.
- **3.2 Parity.** Max |R_tf − R_np| ≤ 1e-10 on 1000 random designs, including extreme cases
  (2500 nm buffer at 89.9°, 15 nm metal, 5-layer 2D top).
- **3.3 Gradient check.** ∂R/∂d for each thickness vs central finite differences (step 1e-4 nm in float64):
  median relative error ≤ 1e-6, 99th percentile ≤ 1e-4 (exclude points with |∂R/∂d| < 1e-10).
- **3.4 Speed.** Benchmark batch 256 × 801 angles × 2 samples forward + backward. Record in PROGRESS.md.
  Optimize (vectorization, `jit_compile=True` if it helps on CPU, thread settings) until one training-step
  equivalent is ≤ 150 ms if possible; record final timing either way.

### Phase 4 — Differentiable dip metrics and penalties

- **4.1 Window finder (TF, no gradient).** Stages 1–2 of B7 in TF (or NumPy via `tf.numpy_function` if
  faster), output the fine window per design and sample. Must match NumPy windows exactly.
- **4.2 Two differentiable metric variants.** On the fine grid:
  - **(I) Interpolation variant:** indices chosen with `stop_gradient`; θ_res and R_min from the parabolic
    vertex of the 3 points around the minimum; FWHM from linearly interpolated half-level crossings. These
    are differentiable with respect to the R values (and therefore thicknesses).
  - **(S) Soft variant:** softmin-weighted θ_res and R_min (temperature τ relative to dip depth), soft FWHM
    = step × Σ sigmoid((h − R_i)/κ).
- **4.3 Accuracy vs exact.** On 3000 random valid designs: median relative error ≤ 1 % for S and FWHM,
  95th percentile ≤ 3 %, |ΔR_min| ≤ 0.01. Tune τ, κ for (S). Report both variants in
  `results/tables/metric_variants.csv`.
- **4.4 Gradient sanity.** For 200 designs compare autodiff ∂(FWHM, θ_res, S)/∂d with finite differences of
  the **exact** metrics (step 0.05 nm): sign agreement ≥ 95 %, median relative error ≤ 10 %. Choose the
  default variant = better gradient agreement, tie → (I). Log choice in DECISIONS.md (keep the other as an
  ablation option).
- **4.5 Feasibility penalties.** `src/plasmoforge/penalties.py`, each returning a non-negative differentiable term:
  - dip not deep enough: relu(R_min − 0.1) (professor's R_min ≤ 0.1 rule);
  - dip position: relu(θ_c + 0.05° − θ_res) + relu(θ_res − 85°);
  - second dip: relu(depth₂ − 0.5 · depth₁), depth₂ = deepest other local minimum on the coarse grid
    (location by stop_gradient, value from R at that angle, which is differentiable).
  Done when: unit tests show each penalty is 0 on a good design and > 0 on a crafted bad one, with finite
  nonzero gradient.

### Phase 5 — Dataset and design-space map

- **5.1 Sampler.** For each configuration: buffer ~ U(500, 2500) nm, metal ~ U(15, 50) nm,
  BSA ~ U(2, 10) nm; n_h ~ U(1.33, 1.41), |Δn| ~ U(0.002, 0.04) with random sign (malaria has Δn < 0),
  n_d = n_h + Δn, keep 1.33 ≤ n_d ≤ 1.42.
- **5.2 Generate.** Exact NumPy metrics (`joblib` parallel). Keep valid designs (including R_min ≤ 0.1).
  Quota ~400 valid per
  configuration, cap attempts at 20× quota; record acceptance rate per config (many buffer/sample
  mismatches will fail — that is expected and informative). Target total ≥ 100k valid samples.
  Save `data/dataset.npz` (+ a parquet/CSV summary). Run in the background with progress logging.
- **5.3 Splits.** 80/10/10 train/val/test by random sample, stratified by configuration; save indices.
- **5.4 Exploration figures.** (a) acceptance rate heatmap (configs × n_h bins); (b) S vs FWHM scatter per
  material combination; (c) FWHM and FoM distributions per buffer and per top material;
  (d) best-FoM table per (buffer, metal, top) at n ≈ 1.38 and ≈ 1.335. Save to `results/figures/` and
  `results/tables/`. Done when: figures exist and a short summary in `docs/dataset.md` confirms the B8
  trends (or documents differences).

### Phase 6 — Baselines (cheap, needed for a publishable comparison)

Fix 300 test targets (from the test split, config = the configuration that generated them).
- **6.1 Nearest-neighbour lookup.** For a target, return the training design (same config) whose
  normalized (S, log FWHM, R_min, n_h, Δn) is closest. Re-measure with exact TMM.
- **6.2 Differential evolution.** `scipy.optimize.differential_evolution` on the exact NumPy loss over the
  continuous thicknesses (popsize 15, maxiter 60, seed fixed, `workers=-1` if stable on Windows).
- **6.3 Multi-start gradient.** TF TMM + chosen differentiable metrics; 8 random starts × 200 Adam steps on
  sigmoid-parameterized thicknesses; keep the best by exact loss.
- **6.4 Baseline table.** For each method: success rate (definition in 8.1), median |ΔS|/S, median
  |ΔFWHM|/FWHM, median |ΔR_min|, mean wall time per target. Save `results/tables/baselines.csv`.

### Phase 7 — Inverse network

- **7.1 Data pipeline.** `tf.data` from the dataset; inputs = [S_t, log FWHM_t, R_min,t, n_h, n_d, θ_c,
  config one-hot]; standardize continuous inputs with train-set statistics (saved to file).
- **7.2 Model.** `src/plasmoforge/model.py`: MLP, 4 × 256, SiLU, LayerNorm optional; 3 outputs →
  sigmoid → scaled to [lo, hi] of buffer, metal, BSA. Keep all physics in float64; cast the NN output to
  float64 before TMM.
- **7.3 Stage A — supervised warm start.** The generated designs give free thickness labels; train with MSE
  on normalized thicknesses for a few epochs. (Inverse problems can have several valid designs per target,
  so this is only a warm start; Stage B fixes it.) Done when: val MSE plateaus; save checkpoint.
- **7.4 Stage B — physics-in-the-loop training.** Custom loop with `tf.GradientTape`:
  NN → TF TMM (healthy + diseased) → differentiable metrics → loss
  `w_S·|S−S_t|/S_t + w_F·|log(FWHM/FWHM_t)| + w_R·|R_min−R_min,t| + Σ w_p·penalty`.
  Start w = (1, 1, 1), penalties w_p = 1. Adam with cosine decay, gradient clipping (global norm 1.0),
  early stopping on **validation success rate measured with exact NumPy metrics** every few epochs
  (subset of 2000). If the soft variant is used, anneal τ and κ downwards. Smoke run first.
- **7.5 Evaluation.** On the test split, exact metrics: success rate, median errors, per-config breakdown,
  failure analysis (which configs/targets fail). Save `results/tables/nn_test.csv`, error histograms.
- **7.6 Refinement.** `src/plasmoforge/refine.py`: start from the NN proposal, run K Adam steps (default 100,
  early stop at success) on sigmoid-parameterized thicknesses through TF TMM, batched over designs.
  Report NN-only vs NN + refine (success, errors, time).

### Phase 8 — Performance check and optimization loop

- **8.1 Acceptance thresholds** (exact metrics, test split, config = generating config).
  A target is a **success** if |ΔS|/S ≤ 3 %, |ΔFWHM|/FWHM ≤ 10 %, |ΔR_min| ≤ 0.05, R_min ≤ 0.1 and the
  dip is valid.
  Goals: NN-only success ≥ 70 %; NN + refine success ≥ 90 %; NN + refine success ≥ best baseline − 3 points
  while being ≥ 20× faster than differential evolution per target.
- **8.2 Optimization ladder.** If goals are not met, try in this order, one change per attempt, each a
  separate run logged in `results/tables/optimization_log.csv` (attempt, change, val success, test-free):
  1. loss weights / target normalization; 2. learning rate and schedule, more epochs;
  3. width/depth (e.g. 6 × 512), residual MLP; 4. switch metric variant (I ↔ S) or τ/κ schedule;
  5. more data for the worst configurations (oversample failures); 6. multi-head output (4 candidate
  designs per target, loss = min over heads); 7. curriculum (easy wide dips first, narrow LRSPR dips later);
  8. larger refinement budget (K = 300).
  Maximum 8 attempts. Keep the best checkpoint by **validation** success. Evaluate the test split once at
  the end. If goals are still not met, document the gap honestly in REPORT.md.
- **8.3 Ablations.** With the final setup, shorter runs (same seed, ~30 % epochs): without penalties;
  without warm start; without θ_c input; other metric variant. Keep a component in the final model only if
  it improves validation success by ≥ 1 point or median FWHM error by ≥ 5 % relative (user's rule: physics
  penalties stay only if they help). Save `results/tables/ablations.csv`.
- **8.4 Seeds.** Train the final setup with 3 seeds; report mean ± std for the key numbers.

### Phase 9 — Design tool

- **9.1 Core.** `src/plasmoforge/design.py` + CLI `python -m plasmoforge.design --S 58 --fwhm 0.02 --nh 1.381
  --nd 1.395 [--rmin 0.05] [--metals Ag,Au] [--top BSA] [--preset adrenal_pc12]`:
  filter allowed configs → batch NN over all of them → exact grading → refine the best 20 → rank by
  normalized target error (tie-break by FoM) → top 5 with distinct material combinations.
- **9.2 Robustness.** For each returned design: 200 Monte-Carlo samples with each thickness perturbed
  uniformly ±5 %; report yield (fraction still a success) and FWHM / θ_res spread.
- **9.3 Infeasible targets & rules mode.** If no design succeeds, return the closest designs with
  asked-vs-achieved and which constraint is limiting. Rules mode: `--rule "S>=55" --rule "Rmin<=0.1"
  --objective min_fwhm` (optimize from NN proposals with hinge penalties).
- **9.4 Achievable-region plot.** For the given n_h, n_d: best achievable FWHM vs S per material family
  (from the dataset + quick refinement), target marked. Saved next to the JSON output.
- **9.5 Output.** JSON + a markdown summary + R(θ) plot (healthy and diseased) for each returned design,
  under `results/designs/<timestamp>/`.
- **9.6 End-to-end tests.** Run on all 10 presets with sensible targets, one deliberately impossible target
  (e.g. S = 150 deg/RIU), and one rules-mode query. Done when: all complete without error and outputs are
  physically consistent (valid dips, thicknesses in range).

### Phase 10 — Final results, report and handover

- **10.1 Best designs per case.** For each preset disease, best design in each case family:
  A (MgF2/Ag/{BSA, WS2, WSe2, graphene}), B (MgF2/Au/{BSA, WS2, WSe2}), C (MgF2/Cu/{graphene, BSA}),
  D (CYTOP/{Ag, Au}/BSA, water-like preset), E (LiF/{Ag, Au}/{BSA, WS2}). Objective: max FoM with
  R_min ≤ 0.1. Save `results/tables/final_designs.csv` and R(θ) figures.
- **10.2 Design-space heatmap.** Best FoM per material combination (rows) × preset (columns), 2D layers at
  L = 1. This is the main "which materials suit which disease" figure.
- **10.3 Publication figures.** Pipeline diagram (matplotlib or simple schematic), training curves,
  soft/interpolated vs exact metric scatter, NN vs baselines (success and time), ablation bar chart,
  robustness plot, 2D-layer FoM penalty plot. 300 dpi PNG + PDF.
- **10.4 REPORT.md.** Sections: summary; method (TMM layer, differentiable metrics, loss, training);
  validation (TMM tests, Wark 2005, physics screens); results (accuracy, baselines, ablations, seeds,
  final designs, heatmap); key physics findings (buffer matching, 2D layers in LRSPR); limitations
  (single wavelength, literature n values, BSA n assumed, no adhesion layer, no fabrication roughness);
  next steps. Every number must reference a file in `results/`.
- **10.5 Beginner documentation for Rishabh.** `docs/EXPLAINER.md`: plain-language walk-through of every
  module (what it does, inputs, outputs, why), how to run the tool, and how to read each figure.
  `notebooks/walkthrough.py` with `# %%` cells running a small end-to-end example.
- **10.6 Reproducibility.** `scripts/run_all.py` that regenerates data (optionally a small version), trains,
  evaluates and redraws all figures. README with setup and commands. Final full `pytest` run green.
  Done when: PROGRESS.md shows every subtask done (or blocked with justification) and a final commit exists.

---

## PART E — Quick reference

- Success definition: |ΔS|/S ≤ 3 %, |ΔFWHM|/FWHM ≤ 10 %, |ΔR_min| ≤ 0.05, R_min ≤ 0.1, valid single dip.
- Valid dip: θ_c + 0.05° < θ_res < 85°, **R_min ≤ 0.1** (professor), no second dip deeper than 50 % of the main one.
- Physics in float64/complex128; NN in float32 is fine, cast outputs before TMM.
- Results use exact metrics only; differentiable metrics are for training and refinement.
- Open questions for the professor (do not block on them; defaults above apply): third-layer rule,
  target diseases and indices, 633 nm + BK7, achievable buffer/metal thicknesses in the lab, whether a 2D
  layer is needed for binding, dropping Al and antimonene.
