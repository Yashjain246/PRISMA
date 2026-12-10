# PRISMA: Plasmonic Resonance Inverse Sensor Modelling and Analysis

Long-range SPR biosensors, designed backwards from the disease: inverse design of 3-layer
prism-coupled long-range SPR (LRSPR) sensors
(BK7 prism / buffer / metal / top layer / sample, 633 nm, p-polarisation).

Give a target sensitivity S, dip width FWHM and dip depth R_min plus the healthy and diseased sample
indices; the tool returns ranked sensor designs (materials + layer thicknesses) whose performance is
computed with an exact transfer-matrix model. An inverse neural network is trained *through* a
differentiable TensorFlow TMM, so no surrogate model is involved.

* Results and method: [`REPORT.md`](REPORT.md)
* Beginner walk-through of every module and figure: [`docs/EXPLAINER.md`](docs/EXPLAINER.md)
* Verification against published LRSPR designs, and what the ±5 % yield means:
  [`docs/lrspr_verification.md`](docs/lrspr_verification.md)
* Plan / status / decisions: `CLAUDE.md`, `PROGRESS.md`, `DECISIONS.md`

## Setup (Windows, CPU only)

```
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
```

Tested with Python 3.13 and TensorFlow-CPU 2.22. No GPU is needed (the physics runs in float64,
where consumer GPUs are slow). On macOS/Linux use `.venv/bin/python`.

## Web app (for demonstrations)

```
.venv\Scripts\python.exe -m prisma.webapp
```

This starts a local server and opens http://127.0.0.1:8000 in the browser (`--port 8080` to change
the port, `--no-browser` to skip opening it). It runs entirely on this computer and works offline.
Stop it with Ctrl + C.

| Tab | What it shows |
| --- | --- |
| Design | pick a disease preset, set target S / FWHM / R_min (or rules), restrict materials, and get the top 5 designs with R(θ) curves, asked-vs-achieved, ±5 % fabrication yield and the achievable region (about 6–12 s per query; rules mode a little longer) |
| Explore physics | live playground: change materials, thicknesses and sample indices with sliders; exact reflectance, S, FWHM, FoM update instantly; optional conventional-SPR comparison |
| Materials map | best FoM for every material combination × disease preset (click a cell for the design) |
| Model & validation | test accuracy, independent verification, reproduction of published LRSPR and SPR designs, PRISMA vs published designs on the same problem (FoM, dynamic range, ±5 % yield), ablations, limitations |

The achievable-region plot needs `data/dataset.npz` (generated data, not in git); without it the rest
of the app still works. Design queries are saved under `results/designs/ui/`.

## Notebooks (easiest way to run and demonstrate)

Open `notebooks/00_start_here.ipynb` in VS Code, choose the kernel **PRISMA (.venv)** (or the `.venv`
Python) top right, and run cells with Shift + Enter. The notebooks are saved with their outputs.

| Notebook | Contents |
| --- | --- |
| `00_start_here` | environment check, project map, optional tests |
| `01_physics_basics` | materials, reflectance dip, healthy vs diseased shift, conventional vs LRSPR, buffer matching, published-experiment benchmark |
| `02_dataset` | the 107,712-design dataset and why designs are rejected |
| `03_training` | network, two training stages, training curves |
| `04_results_accuracy` | test accuracy, baselines, ablations, seeds, live re-evaluation |
| `05_design_tool_demo` | live design queries (stage demo) |
| `06_materials_map` | best materials per disease, 2D-layer penalty, robustness |
| `07_independent_verification` | independent `tmm` re-check and stress test |
| `walkthrough` | compact end-to-end example |

If the kernel is missing: `.venv\Scripts\python.exe -m pip install ipykernel nbformat nbconvert` and
`.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name prisma --display-name "PRISMA (.venv)"`.
Rebuild the notebooks from `scripts/make_notebooks.py`.

## Design tool

```
.venv\Scripts\python.exe -m prisma.design --preset adrenal_pc12 --S 55 --fwhm 0.05
.venv\Scripts\python.exe -m prisma.design --nh 1.381 --nd 1.395 --S 58 --fwhm 0.02 --rmin 0.05 --metals Ag,Au
.venv\Scripts\python.exe -m prisma.design --preset blood_jurkat --rule "S>=55" --rule "Rmin<=0.1" --objective min_fwhm
```

Options: `--buffers`, `--metals`, `--top`, `--layers` restrict materials; `--jobs` sets worker processes
(lower it on a laptop with little free RAM). Outputs (JSON, markdown table, R(θ) plots, achievable-region
plot) go to `results/designs/<timestamp>/`. Sample presets are in `configs/samples.yaml`.

## Reproducing the results

```
.venv\Scripts\python.exe scripts/run_all.py --small     # quick functional check (minutes)
.venv\Scripts\python.exe scripts/run_all.py             # full pipeline (many hours on a laptop CPU)
.venv\Scripts\python.exe -m pytest -q                   # all tests (add -m "not slow" to skip the long one)
.venv\Scripts\python.exe scripts/stress_test.py         # independent stress test (~1.5 h)
```

Individual steps: `python -m prisma.dataset`, `python -m prisma.train`, `python -m prisma.evaluate --run
runs/nn_base --split test`, `python -m prisma.baselines`, `python scripts/run_ablations.py`,
`python scripts/final_designs.py`, `python scripts/report_figures.py`. All settings live in `configs/*.yaml`.

## Layout

```
src/prisma/     package (optics, metrics, data, model, training, refinement, baselines, design tool, webapp/)
configs/        materials, samples, physics settings, dataset and training settings (YAML)
scripts/        pipeline scripts (dataset checks, evaluation, ablations, figures, run_all)
tests/          pytest suite (TMM parity, physics checks, metric accuracy, gradients, penalties)
notebooks/      Jupyter notebooks 00-07 + walkthrough (built by scripts/make_notebooks.py)
results/        tables/, figures/, model/ (final network), designs/
docs/           reference notes, physics checks, dataset notes, explainer
data/, runs/    generated data and training runs (not in git)
```
