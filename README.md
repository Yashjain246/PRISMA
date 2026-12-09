# SPRINT-AI

Physics-in-the-loop inverse design of 3-layer prism-coupled long-range SPR (LRSPR) biosensors
(BK7 prism / buffer / metal / top layer / sample, 633 nm, p-polarisation).

Give a target sensitivity S, dip width FWHM and dip depth R_min plus the healthy and diseased sample
indices; the tool returns ranked sensor designs (materials + layer thicknesses) whose performance is
computed with an exact transfer-matrix model. An inverse neural network is trained *through* a
differentiable TensorFlow TMM, so no surrogate model is involved.

* Results and method: [`REPORT.md`](REPORT.md)
* Beginner walk-through of every module and figure: [`docs/EXPLAINER.md`](docs/EXPLAINER.md)
* Plan / status / decisions: `CLAUDE.md`, `PROGRESS.md`, `DECISIONS.md`

## Setup (Windows, CPU only)

```
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
```

Tested with Python 3.13 and TensorFlow-CPU 2.22. No GPU is needed (the physics runs in float64,
where consumer GPUs are slow). On macOS/Linux use `.venv/bin/python`.

## Design tool

```
.venv\Scripts\python.exe -m sprint.design --preset adrenal_pc12 --S 55 --fwhm 0.05
.venv\Scripts\python.exe -m sprint.design --nh 1.381 --nd 1.395 --S 58 --fwhm 0.02 --rmin 0.05 --metals Ag,Au
.venv\Scripts\python.exe -m sprint.design --preset blood_jurkat --rule "S>=55" --rule "Rmin<=0.1" --objective min_fwhm
```

Options: `--buffers`, `--metals`, `--top`, `--layers` restrict materials; `--jobs` sets worker processes
(lower it on a laptop with little free RAM). Outputs (JSON, markdown table, R(θ) plots, achievable-region
plot) go to `results/designs/<timestamp>/`. Sample presets are in `configs/samples.yaml`.

## Reproducing the results

```
.venv\Scripts\python.exe scripts/run_all.py --small     # quick functional check (minutes)
.venv\Scripts\python.exe scripts/run_all.py             # full pipeline (many hours on a laptop CPU)
.venv\Scripts\python.exe -m pytest -q                   # all tests (add -m "not slow" to skip the long one)
```

Individual steps: `python -m sprint.dataset`, `python -m sprint.train`, `python -m sprint.evaluate --run
runs/nn_base --split test`, `python -m sprint.baselines`, `python scripts/run_ablations.py`,
`python scripts/final_designs.py`, `python scripts/report_figures.py`. All settings live in `configs/*.yaml`.

## Layout

```
src/sprint/     package (optics, metrics, data, model, training, refinement, baselines, design tool)
configs/        materials, samples, physics settings, dataset and training settings (YAML)
scripts/        pipeline scripts (dataset checks, evaluation, ablations, figures, run_all)
tests/          pytest suite (TMM parity, physics checks, metric accuracy, gradients, penalties)
notebooks/      walkthrough.py (# %% cells)
results/        tables/, figures/, model/ (final network), designs/
docs/           reference notes, physics checks, dataset notes, explainer
data/, runs/    generated data and training runs (not in git)
```
