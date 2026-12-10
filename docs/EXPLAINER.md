# PRISMA explained (for a beginner)

PRISMA stands for *Plasmonic Resonance Inverse Sensor Modelling and Analysis*.

This document walks through the whole project in plain language: what problem it solves, what every
module does, how to run the tool and how to read each figure. Numbers quoted here come from files in
`results/`; the full write-up with all results is `REPORT.md`.

---

## 1. The problem in one paragraph

A long-range surface plasmon resonance (LRSPR) sensor is a glass prism (BK7) coated with three thin
layers: a low-index **buffer** (MgF2, LiF, CYTOP or Teflon AF, 0.5–2.5 µm thick), a thin **metal** film
(Ag, Au or Cu, 15–50 nm) and a **top layer** (a 2–10 nm BSA protein film, or 1–5 layers of a 2D material
such as graphene or WS2). Laser light (633 nm, p-polarised) hits the metal through the prism. At one
particular angle the light couples into a surface wave and the reflected intensity drops: the
**resonance dip**. When the sample on top changes its refractive index (healthy → diseased cells), the dip
moves. A good sensor has a dip that moves a lot (high **sensitivity S**, in degrees per refractive-index
unit), is narrow (small **FWHM**, full width at half minimum), and is deep (**R_min ≤ 0.1**, the
design rule). The question the tool answers: *which materials and which thicknesses give the
S, FWHM and R_min I want for my sample?*

## 2. How the tool answers it

```
targets (S, FWHM, R_min) + sample indices + material choice
      │
      ▼
inverse neural network ──► thicknesses (buffer, metal, BSA)
      │
      ▼
exact optics (transfer-matrix method, TMM) ──► reflectance curve R(θ) for healthy and diseased sample
      │
      ▼
dip metrics (θ_res, R_min, FWHM, S) ──► compare with the targets ──► loss
      ▲                                                               │
      └──────────── gradients flow back through the optics ◄──────────┘
```

The key idea: the optics are written in TensorFlow, so the network is trained **through the real
physics** (no "surrogate" network that imitates the physics). After training, the network proposes a
design in milliseconds; a short gradient **refinement** through the same physics then polishes it.

The material choice is discrete: 4 buffers × 3 metals × (BSA or 6 2D materials × 1–5 layers) = 372
**configurations**. The network is told the configuration (as a one-hot code) and only predicts
thicknesses; the tool simply tries every allowed configuration and ranks the results.

## 3. Module by module (`src/prisma/`)

| Module | What it does | Inputs → outputs | Why it exists |
| --- | --- | --- | --- |
| `settings.py` | Paths (`data/`, `results/`, `runs/`) and YAML loading | – | One place for all locations and settings |
| `materials.py` | Refractive indices of all 15 materials, BK7 Sellmeier formula, sample presets | `configs/materials.yaml`, `configs/samples.yaml` → complex n | Optical constants are the physics inputs |
| `configs.py` | The 372 configurations, their one-hot codes, layer index/thickness tables, filtering by allowed materials | – → list of `Config` | Defines the discrete search space |
| `tmm_np.py` | NumPy transfer-matrix method: reflectance of a layer stack at many angles | indices, thicknesses, angles → R(θ) | Ground-truth optics; tested against the `tmm` package to 1e-12 |
| `metrics_np.py` | **Exact** dip metrics with a 3-stage zoom grid (0.01° coarse scan, then two 801-point zooms), validity checks | design + n_h, n_d → θ_res, R_min, FWHM, S, FoM, valid flag | The only metrics used in reported results |
| `tmm_tf.py` | The same TMM in TensorFlow (complex128), differentiable | thickness tensor → R(θ) tensor | Lets gradients flow from the loss to the thicknesses |
| `metrics_tf.py` | Differentiable dip metrics: (I) interpolation variant (default), (S) soft variant | R on the fine window → θ_res, R_min, FWHM, S | Training needs metrics with gradients |
| `penalties.py` | Feasibility penalties: dip too shallow, dip in the wrong angular range, second dip too deep | metrics → non-negative penalties | Pushes the network toward valid designs |
| `physics_loss.py` | The training loss: relative S error + log FWHM error + R_min error + penalties | thicknesses + targets → loss | Ties the pieces together |
| `sampler.py` | Random designs inside the thickness bounds and random sample indices | – → designs | Dataset generation |
| `dataset.py` | Generates the dataset (exact metrics, keeps valid designs) with checkpoints | configs → `data/dataset.npz` | Training targets and warm-start labels |
| `data.py` | Loads the dataset, makes the 80/10/10 splits, standardises inputs, builds features and labels | dataset → arrays | Network input pipeline |
| `model.py` | The inverse network (MLP 4 × 256, SiLU) and the sigmoid mapping to thickness bounds | features → thicknesses | The learned part |
| `train.py` | Stage A: supervised warm start; Stage B: training through the optics model with early stopping on exact validation success | config YAML → `runs/<name>/` | Training |
| `refine.py` | Gradient refinement of a batch of designs through the TF TMM; multi-start baseline | starting designs + targets → better designs | Turns a good proposal into a precise one |
| `success.py` | The success definition (|ΔS|/S ≤ 3 %, |ΔFWHM|/FWHM ≤ 10 %, |ΔR_min| ≤ 0.05, R_min ≤ 0.1, valid dip) | metrics + targets → bool | One definition used everywhere |
| `baselines.py` | Nearest-neighbour lookup, differential evolution, multi-start gradient | targets → designs + timing | Fair comparison for the paper |
| `evaluate.py` | Scores a trained network (NN only and NN + refine), per-configuration breakdown, error histograms | run directory → tables, figures | 7.5 / 7.6 / 8.1 |
| `design.py` | **The design tool** (target mode and rules mode) | your query → top-5 designs, JSON, markdown, plots | The end product |
| `screens.py`, `benchmark.py` | Physics validation: buffer/top-layer screens and a published-paper regression test | – → tables, figures | Shows the optics code reproduces known physics |
| `plotting.py` | Common figure style and colours | – | Consistent figures |

## 4. Running the tool

Setup once (see `README.md`), then from the project folder:

```
.venv\Scripts\python.exe -m prisma.design --preset adrenal_pc12 --S 55 --fwhm 0.05
```

Useful options:

* `--nh 1.381 --nd 1.395` instead of `--preset` for your own sample indices;
* `--rmin 0.05` target dip depth (never above 0.1);
* `--metals Ag,Au`, `--buffers MgF2,LiF`, `--top BSA,WS2`, `--layers 1,2` restrict the materials;
* rules mode: `--rule "S>=55" --rule "Rmin<=0.1" --objective min_fwhm`
  (objectives: `min_fwhm`, `max_fom`, `max_s`, `min_rmin`).

Output goes to `results/designs/<timestamp>/`: `summary.md` (table of the 5 designs), `designs.json`
(everything, including asked-vs-achieved and robustness), `design_<k>_R_theta.png` and
`achievable_region.png`.

How to read the summary table: thicknesses in nm (a 2D top layer's thickness is layers × monolayer);
S in deg/RIU; FWHM in degrees; FoM = S / FWHM in 1/RIU; "ok" = meets all targets within tolerance;
"±5 % yield" = fraction of 200 random ±5 % thickness errors that still meet the targets (a fabrication
robustness measure); "note" says which constraint limits a design that misses.

**More on the ±5 % yield.** The tool makes 200 virtual copies of the design. In each copy, every
continuous layer is made thinner or thicker by a random amount of up to 5 %; 2D layers are whole atomic
layers and stay as they are. It then measures each copy exactly and counts how many still meet the
request. A yield of 0.72 means about 72 of 100 fabricated chips would work as designed.

Narrow dips have lower yields: a 5 % error moves the resonance angle by a few hundredths of a degree,
which hardly matters for a 6° wide dip but is more than the width of a 0.013° dip. In rules mode, designs
that sit exactly on R_min = 0.1 lose about half of their copies just above the limit. Worked examples
and a comparison with published designs: `docs/lrspr_verification.md`.

If no design can meet the request (for example S = 150 deg/RIU, far above the ~50–60 deg/RIU that LRSPR
gives), the tool still returns the closest designs and states the limiting constraint.

## 5. How to read each figure (`results/figures/`)

* `benchmark_check.png` — our code reproduces a published LRSPR experiment:
  conventional SPR dip (wide) vs LRSPR dip (narrow), and dip depth vs gold thickness.
* `dataset_acceptance_heatmap.png` — rows: material combinations; columns: sample index bins; colour:
  fraction of random designs that were valid. Bright where the buffer index matches the sample index.
* `dataset_S_vs_FWHM.png` — every valid design as a point; S barely changes while FWHM spans two
  orders of magnitude: the design freedom is in the dip width.
* `dataset_distributions.png` — FWHM and FoM distributions per buffer and per top material.
* `nn_*_errors.png` — histograms of the network's errors (blue: NN only, orange: after refinement);
  dashed lines are the success tolerances.
* `report_pipeline.png` — the method as a diagram (the dashed arrow is the gradient path).
* `report_training_curves.png` — Stage A error falling; Stage B validation success (exact metrics) rising
  and the physics loss falling.
* `report_metric_scatter.png` — how far the differentiable metrics are from the exact ones (log scale; the
  dashed line is the success tolerance — both variants are orders of magnitude below it).
* `report_baselines.png` — success and time per target for our method vs three baselines (time on a log
  scale: one step up = 10× slower).
* `report_ablations.png` — what happens when one part of the method is removed.
* `report_robustness.png` — each dot is a returned design: narrow dips (left) do not survive ±5 %
  thickness errors; wide dips (right) mostly do.
* `report_penalty_2d.png` — how much a 2D top layer lowers the best FoM compared with BSA.
* `fom_heatmap.png` — the main "which materials for which disease" map: rows are material combinations,
  columns are disease presets, colour/number is the best achievable FoM (– means no valid deep dip).
* `final_designs_<preset>.png` — R(θ) of the best design of each case family (A–E) for one disease:
  blue healthy, orange diseased; the distance between the two dips is the signal.

## 6. Words used

* **θ_res** — resonance angle (bottom of the dip). **θ_c** — critical angle of the prism/sample
  interface; real plasmon dips lie just above it.
* **S** — sensitivity, dip shift per refractive-index change (deg/RIU).
* **FWHM** — full width of the dip at half its depth (deg). **FoM** — figure of merit S / FWHM.
* **Valid dip** — inside (θ_c + 0.05°, 85°), R_min ≤ 0.1, no second dip deeper than half the main one, a
  defined FWHM, and healthy and diseased dips belonging to the same mode.
* **Exact metrics** — computed with the NumPy TMM on a fine zoom grid; always used for reported numbers.
* **Differentiable metrics** — the TensorFlow version used only for training and refinement.
