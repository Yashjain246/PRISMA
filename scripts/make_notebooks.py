"""Build the Jupyter notebooks in notebooks/ (run: ``python scripts/make_notebooks.py``).

The notebooks call the package code in src/plasmoforge/ (which stays as .py files, because every module imports
the others); they are the easy, cell-by-cell way to run and demonstrate the project.
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = '''# Setup - run this cell first (kernel: the project's .venv Python, chosen top-right in VS Code)
import os, sys, subprocess, warnings
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore")
import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
from plasmoforge.settings import ROOT, FIGURES, TABLES, DATA, RESULTS

os.chdir(ROOT)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda v: f"{v:.4g}")


def fig(name, width=750):
    """Show a saved figure from results/figures/."""
    display(Image(filename=str(FIGURES / name), width=width))


def run_cmd(*args):
    """Run 'python <args>' in the project folder with the same interpreter, print the end of its output."""
    p = subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONUTF8": "1"})
    print(p.stdout[-5000:])
    if p.returncode:
        print("ERROR (exit", p.returncode, ")\\n", p.stderr[-3000:])


print("project folder:", ROOT)'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip("\n"))


def code(s):
    return nbf.v4.new_code_cell(s.strip("\n"))


def write(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "plasmoforge", "display_name": "PlasmoForge (.venv)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    nbf.write(nb, NB / name)
    print("wrote", NB / name)


# ----------------------------------------------------------------------------------------------------------
def nb00():
    write("00_start_here.ipynb", [
        md("""
# PlasmoForge — start here

Long-range SPR biosensors, designed backwards from the disease: inverse design of prism-coupled
long-range SPR (LRSPR) sensors.

**How to run a notebook in VS Code**
1. Open the notebook. Top right, click **Select Kernel → Python Environments → `.venv`** (the project's Python).
2. Run cells one by one with **Shift + Enter**, or **Run All** at the top.
3. Always run the first (setup) cell of a notebook first.

**The notebooks, in presentation order**

| Notebook | What it shows | Run time |
|---|---|---|
| `00_start_here` | environment check, project map, optional test suite | < 1 min (tests ~1.5 min) |
| `01_physics_basics` | materials, a reflectance dip, healthy vs diseased shift, conventional vs long-range SPR, buffer matching, published-experiment check | ~1 min |
| `02_dataset` | how the 107,712 training designs were made and what they show | < 1 min |
| `03_training` | the network, the two training stages, training curves (optional short training run) | < 1 min |
| `04_results_accuracy` | accuracy on the test split, baselines, ablations, seeds + a live re-evaluation | ~1 min |
| `05_design_tool_demo` | **the stage demo**: ask the tool for sensor designs | ~6–15 s per query |
| `06_materials_map` | which materials suit which disease; 2D-layer penalty; robustness | < 1 min |
| `07_independent_verification` | results re-checked with an independent optics package; stress test | ~1 min |
| `walkthrough` | the compact end-to-end example | ~1 min |

The source code lives in `src/plasmoforge/` (Python modules the notebooks import); results in `results/`.
"""),
        code(SETUP),
        code('''import platform, tensorflow as tf, plasmoforge
print("Python    ", platform.python_version())
print("TensorFlow", tf.__version__, "(CPU)")
print("NumPy     ", np.__version__)
print("plasmoforge package loaded from", os.path.dirname(plasmoforge.__file__))'''),
        md("""
## Project map

| Folder / file | Contents |
|---|---|
| `configs/` | all settings: materials, disease presets, physics rules, dataset and training settings (YAML) |
| `src/plasmoforge/` | the code: optics (`tmm_np.py`, `tmm_tf.py`), dip metrics (`metrics_np.py`, `metrics_tf.py`), dataset, network (`model.py`), training (`train.py`), refinement, baselines, evaluation, design tool (`design.py`) |
| `scripts/` | jobs that produce results and figures (`run_all.py` regenerates everything) |
| `tests/` | automated tests (physics correctness, gradients, metrics) |
| `results/figures`, `results/tables` | every figure and table used in the report |
| `results/model/` | the final trained network |
| `REPORT.md` | the full technical report; `docs/EXPLAINER.md` the plain-language guide |
"""),
        code('''from plasmoforge.configs import all_configs
from plasmoforge.materials import load_materials, load_samples

cfgs = all_configs()
print(len(cfgs), "sensor configurations (buffer x metal x top layer)")
print(len(load_materials()), "materials:", ", ".join(load_materials()))
print(len(load_samples()), "disease presets:", ", ".join(load_samples()))
print("final model files:", sorted(p.name for p in (RESULTS / "model").iterdir()))'''),
        md("## Optional: run the automated tests (about 1.5 minutes)"),
        code('''RUN_TESTS = False   # set to True to run
if RUN_TESTS:
    run_cmd("-m", "pytest", "-q", "-m", "not slow")'''),
    ])


def nb01():
    write("01_physics_basics.ipynb", [
        md("""
# 1. Physics basics — what the sensor does

Light (633 nm) passes through a BK7 glass prism onto a thin metal film. At one angle its energy couples
into surface plasmons and the reflected light nearly vanishes: a **dip**. The dip angle depends on the
refractive index of the sample, so a healthy → diseased change moves the dip.

Stack: **BK7 prism / buffer / metal / top layer / sample**.
"""),
        code(SETUP),
        code('''from plasmoforge.configs import by_name
from plasmoforge.materials import load_materials, load_samples, bk7_sellmeier
from plasmoforge.metrics_np import measure
from plasmoforge.sampler import design_arrays
from plasmoforge.tmm_np import critical_angle_deg, reflectance, stack

N_PRISM = 1.51508
mats = load_materials()
display(pd.DataFrame([dict(material=m.name, role=m.role, n=m.n.real, k=m.n.imag, monolayer_nm=m.monolayer_nm,
                           checked_against_database=m.verified) for m in mats.values()]))
print(f"BK7 from the Schott Sellmeier formula at 633 nm: {bk7_sellmeier(0.633):.5f} (used: {N_PRISM})")'''),
        md("## Disease presets (healthy → diseased refractive index)"),
        code('''display(pd.DataFrame([dict(preset=s.name, n_healthy=s.n_healthy, n_diseased=s.n_diseased,
                           delta_n=s.n_diseased - s.n_healthy, source=s.source) for s in load_samples().values()]))'''),
        md("""
## The dip moves when the sample changes

A helper computes the reflectance curve of any design with the exact transfer-matrix method (TMM).
The design below is the best one found for the adrenal PC12 preset (MgF2 1873 nm / Ag 15 nm / BSA 2 nm).
"""),
        code('''def curve(config, d_buffer, d_metal, d_top, n_sample, theta):
    c = by_name(config)
    nl, d = design_arrays(np.array([c.idx]), d_buffer, d_metal, d_top)
    return reflectance(stack(N_PRISM, nl[0], n_sample), d[0], theta)

n_h, n_d = 1.381, 1.395
theta = np.linspace(66.2, 67.5, 6000)
for n, lab in ((n_h, "healthy"), (n_d, "diseased")):
    plt.plot(theta, curve("MgF2/Ag/BSA", 1873.25, 15.0, 2.0, n, theta), label=f"{lab}, n = {n}")
plt.xlabel("Angle of incidence (deg)"); plt.ylabel("Reflectance R_p"); plt.legend()
plt.title("The dip shifts by about 0.8 deg for a 0.014 index change"); plt.show()

m = measure(by_name("MgF2/Ag/BSA"), 1873.25, 15.0, 2.0, n_h=n_h, n_d=n_d)
print(f"resonance angle {m['theta_res']:.4f} deg, R_min {m['R_min']:.4f}, FWHM {m['fwhm']:.4f} deg")
print(f"sensitivity S = {m['S']:.1f} deg/RIU, figure of merit FoM = S/FWHM = {m['FoM']:.0f} /RIU, valid: {m['valid']}")'''),
        md("""
## Conventional SPR vs long-range SPR

Without a buffer (conventional SPR) the dip is about 1 degree wide. A low-index buffer that matches the
sample makes the plasmon "long-range": far less loss, so a far narrower dip. A narrow dip means a small
shift can be read precisely — this is why the figure of merit is so much higher.
"""),
        code('''th = np.linspace(64, 75, 20000)
R_conv = reflectance(np.array([N_PRISM, mats["Ag"].n, 1.381]), np.array([50.0]), th)
R_lr = curve("MgF2/Ag/BSA", 1873.25, 15.0, 2.0, 1.381, th)
plt.plot(th, R_conv, label="conventional: BK7 / Ag 50 nm / sample")
plt.plot(th, R_lr, label="long-range: BK7 / MgF2 1873 nm / Ag 15 nm / BSA 2 nm / sample")
plt.xlabel("Angle of incidence (deg)"); plt.ylabel("Reflectance R_p"); plt.legend(fontsize=8); plt.show()'''),
        md("""
## Buffer matching: the buffer index must be close to the sample index

Best dip width found for each buffer and metal at two sample indices (thicknesses optimised;
from `results/tables/screen_buffer_project.csv`). MgF2/LiF (n ≈ 1.38–1.39) win at n = 1.38;
CYTOP/Teflon AF (n ≈ 1.31–1.34) win for watery samples (n = 1.335).
"""),
        code('''sb = pd.read_csv(TABLES / "screen_buffer_project.csv")
display(sb.pivot_table(index=["n_sample", "metal"], columns="buffer", values="fwhm").round(4)
          .style.set_caption("Best FWHM (deg) — smaller is better; empty = no valid deep dip"))'''),
        md("""
## Validation against a published long-range SPR experiment

Same code, the experiment's materials (SF10 prism, CYTOP, Cr, Au, water, 814 nm).
"""),
        code('''from plasmoforge.benchmark import run as benchmark
res = benchmark(save=False)
display(pd.read_csv(TABLES / "benchmark_check.csv"))
fig("benchmark_check.png", 650)'''),
    ])


def nb02():
    write("02_dataset.ipynb", [
        md("""
# 2. The dataset

2.6 million random designs (all 372 configurations, random thicknesses within the allowed ranges, random
healthy/diseased indices) were simulated with exact physics. Only **valid** designs were kept: a single
deep dip (R_min ≤ 0.1) in the allowed angle range, for both samples.
"""),
        code(SETUP),
        code('''z = np.load(DATA / "dataset.npz")
print(f"{len(z['cfg']):,} valid designs over {len(np.unique(z['cfg']))} configurations")
print(f"S range {z['S'].min():.1f}-{z['S'].max():.1f} deg/RIU,  FWHM range {z['fwhm'].min():.4f}-{z['fwhm'].max():.2f} deg")
acc = pd.read_csv(DATA / "dataset_acceptance.csv")
print(f"designs simulated: {acc.attempts.sum():,}; accepted {acc.valid.sum() / acc.attempts.sum():.1%}")'''),
        md("""
## Why designs were rejected (one design can fail several checks)
The diseased-sample curve is only computed for designs whose healthy dip already passed, so its count is
not shown. Most rejections: the dip is not deep enough (R_min > 0.1).
"""),
        code('''fails = acc.filter(like="fail_").drop(columns="fail_diseased_bad").sum().sort_values(ascending=False)
display((fails / acc.attempts.sum()).rename("fraction of all simulated designs").to_frame())'''),
        md("## Acceptance by buffer and metal — the buffer-matching effect again"),
        code('''g = acc.groupby(["buffer", "metal"]).apply(lambda d: d.valid.sum() / d.attempts.sum()).unstack()
display(g.style.format("{:.1%}").set_caption("Fraction of random designs that are valid"))'''),
        code('''fig("dataset_acceptance_heatmap.png")
fig("dataset_S_vs_FWHM.png")
fig("dataset_distributions.png")'''),
        md("""
## Optional: generate a small dataset yourself (6 configurations, ~10 s)
The full dataset took hours (`python -m plasmoforge.dataset --jobs 10`).
"""),
        code('''RUN_SMALL_DATASET = False
if RUN_SMALL_DATASET:
    run_cmd("-m", "plasmoforge.dataset", "--small", "--out", "nb_small", "--jobs", "4")'''),
    ])


def nb03():
    write("03_training.ipynb", [
        md("""
# 3. The network and its training

* **Inputs:** target S, log FWHM, R_min, healthy and diseased index, and a 15-number code for the
  configuration (buffer, metal, top material, 2D layer count).
* **Network:** 4 layers × 256 neurons (SiLU); 3 outputs → buffer, metal and BSA thicknesses inside their limits.
* **Stage A (warm start):** learn the thicknesses of the dataset designs directly (supervised).
* **Stage B (physics in the loop):** thicknesses → exact TensorFlow optics → reflectance curves →
  differentiable dip metrics → error vs targets; the gradient flows back through the optics into the network.
* Model selection uses the **exact** success rate on validation targets.
"""),
        code(SETUP),
        code('''import yaml
from plasmoforge.design import load_model
model, norm, heads = load_model()
model.summary()
cfg = yaml.safe_load((RESULTS / "model" / "config.yaml").read_text())
print({k: cfg[k] for k in ("name", "seed", "drop_theta_c", "use_penalties") if k in cfg})
print("stage A:", cfg["stage_a"]); print("stage B:", cfg["stage_b"])'''),
        md("## Training history of the final model"),
        code('''h = pd.read_csv(RESULTS / "model" / "history.csv")
a, b = h[h.stage == "A"], h[(h.stage == "B") & h.success.notna()]
f, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(a.epoch, a.train_mse, label="train"); ax[0].plot(a.epoch, a.val_mse, label="validation")
ax[0].set(yscale="log", xlabel="epoch", ylabel="thickness MSE (normalised)", title="Stage A: warm start"); ax[0].legend()
ax[1].plot(b.epoch, 100 * b.success, marker="o")
ax[1].set(xlabel="epoch", ylabel="validation success (%)", title="Stage B: physics in the loop")
plt.tight_layout(); plt.show()'''),
        code('fig("report_training_curves.png")'),
        md("""
## Optional: a 1-minute smoke training run
Full training: `python -m plasmoforge.train --config configs/train_final.yaml` (about 75 minutes).
"""),
        code('''RUN_SMOKE_TRAINING = False
if RUN_SMOKE_TRAINING:
    if not (DATA / "smoke_all.npz").exists():
        run_cmd("-m", "plasmoforge.dataset", "--small", "--out", "smoke_all", "--jobs", "4")
    run_cmd("-m", "plasmoforge.train", "--smoke", "--dataset", "smoke_all", "--out", "runs/nb_smoke", "--set", "n_jobs=4")'''),
    ])


def nb04():
    write("04_results_accuracy.ipynb", [
        md("""
# 4. Results: accuracy, baselines, ablations

**Success** = |ΔS|/S ≤ 3 %, |ΔFWHM|/FWHM ≤ 10 %, |ΔR_min| ≤ 0.05, R_min ≤ 0.1 and a valid single dip,
measured with exact physics.
"""),
        code(SETUP),
        md("## Test split (10,776 unseen targets, evaluated once)"),
        code('''t = pd.read_csv(TABLES / "nn_test_nn_final_seed1.csv")
display(t[["method", "n", "success", "valid", "med_rel_dS", "med_rel_dFWHM", "med_abs_dRmin", "sec_per_target"]])
fig("nn_test_nn_final_seed1_errors.png")'''),
        md("## Against classical optimisers (300 fixed test targets)"),
        code('''bl = pd.read_csv(TABLES / "baselines.csv")
names = {"nn": "nearest-neighbour lookup", "de": "differential evolution", "ms": "multi-start gradient", "multistart": "multi-start gradient",
         "nn_only": "inverse NN", "nn_refine_K100": "inverse NN + refine"}
bl["method"] = bl.method.map(names).fillna(bl.method)
display(bl[["method", "success", "med_rel_dS", "med_rel_dFWHM", "med_abs_dRmin", "sec_per_target"]])
de = bl.set_index("method").sec_per_target
print(f"NN + refine is {de['differential evolution'] / de['inverse NN + refine']:.0f}x faster than differential evolution")
fig("report_baselines.png")'''),
        md("## Ablations — keep a component only if it helps"),
        code('''display(pd.read_csv(TABLES / "ablations.csv")[["ablation", "success", "med_rel_dFWHM"]])
fig("report_ablations.png")'''),
        md("## Two training seeds"),
        code('display(pd.read_csv(TABLES / "seeds_summary.csv", header=[0, 1], index_col=0))'),
        md("""
## Live check: re-evaluate the network on 500 random test targets now
Network proposal → exact physics → success. Takes about 20–40 seconds.
"""),
        code('''from plasmoforge.data import features, load_dataset, load_splits, targets
from plasmoforge.design import load_model
from plasmoforge.metrics_np import measure_batch
from plasmoforge.sampler import design_arrays
from plasmoforge.settings import physics
from plasmoforge.success import success

data, sp = load_dataset(), load_splits()
model, norm, heads = load_model()
idx = np.random.default_rng(1).choice(sp["test"], 500, replace=False)
X, tg = features(data, idx, norm, model.drop_theta_c), targets(data, idx)
U = model(np.asarray(X, np.float32), training=False).numpy().astype(float)
U = U if U.ndim == 2 else U[:, 0]
b = np.array([physics()["bounds_nm"][k] for k in ("buffer", "metal", "bsa")], float)
d = b[:, 0] + U * (b[:, 1] - b[:, 0])
nl, dd = design_arrays(tg["cfg"], d[:, 0], d[:, 1], d[:, 2])
m = measure_batch(nl, dd, tg["n_h"], tg["n_d"])
ok = success(m, tg)
print(f"network-only success on 500 random test targets: {ok.mean():.1%}")'''),
    ])


def nb05():
    write("05_design_tool_demo.ipynb", [
        md("""
# 5. Design tool — the live demo

You give: target sensitivity S (deg/RIU), target dip width FWHM (deg), optionally R_min (default 0.05,
never above 0.1), and the healthy/diseased refractive indices (or a disease preset). The tool:

1. asks the network for thicknesses for **every** allowed configuration (372 at most),
2. grades every proposal with exact physics,
3. refines the 20 best through the differentiable optics,
4. returns the **top 5 designs with different materials**, with ±5 % thickness robustness.

Each query takes about 6–15 seconds (the first one longer: the optics functions are compiled once). Outputs are saved under `results/designs/notebook/<name>/`.
"""),
        code(SETUP),
        code('''from plasmoforge.design import main as design_tool

def ask(name, *args, jobs=6, plots=2):
    """Run one design query, show the ranked designs and the R(theta) curves of the best ones."""
    import contextlib, io
    out = RESULTS / "designs" / "notebook" / name
    log = io.StringIO()
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):   # keep the demo output clean
        rep = design_tool([*args, "--jobs", str(jobs), "--out", str(out)])
    for w in rep.get("warnings", []):
        display(Markdown(f"> **Warning:** {w}"))
    rows = []
    for d in rep["designs"]:
        a, th, rb = d["achieved"], d["thickness_nm"], d["robustness_pm5pct"]
        rows.append({"rank": d["rank"], "configuration": d["config"], "buffer nm": th["buffer"],
                     "metal nm": th["metal"], "top nm": th["top"], "S deg/RIU": a["S_deg_per_RIU"],
                     "FWHM deg": a["FWHM_deg"], "R_min": a["R_min"], "R_min diseased": a.get("R_min_diseased"),
                     "FoM /RIU": a["FoM"],
                     "meets target": d["success"], "yield ±5%": rb.get("yield_"), "note": d["feasibility_note"]})
    display(Markdown(f"**Query:** `{' '.join(args)}`  —  any design meets the target: **{rep['any_success']}**"))
    display(pd.DataFrame(rows).set_index("rank"))
    for r in range(1, plots + 1):
        p = out / f"design_{r}_R_theta.png"
        if p.exists():
            display(Image(filename=str(p), width=520))
    return rep'''),
        md("## Query 1 — adrenal PC12 cancer cells, narrow dip: S = 57 deg/RIU, FWHM = 0.02°"),
        code('rep1 = ask("q1_adrenal_narrow", "--preset", "adrenal_pc12", "--S", "57", "--fwhm", "0.02")'),
        md("## Query 2 — breast cancer (MCF-7), lab allows **gold only**: S = 55, FWHM = 0.08°"),
        code('rep2 = ask("q2_mcf7_gold", "--preset", "breast_mcf7", "--S", "55", "--fwhm", "0.08", "--metals", "Au")'),
        md("## Query 3 — rules mode: blood (Jurkat), S ≥ 55 deg/RIU and the narrowest possible dip"),
        code('rep3 = ask("q3_jurkat_rules", "--preset", "blood_jurkat", "--rule", "S>=55", "--objective", "min_fwhm")'),
        md("""
## Query 4 — an impossible request: S = 150 deg/RIU
(Conventional-SPR papers report such values; LRSPR sensitivity is physically limited to roughly 40–80.)
The tool returns the closest designs and says which target limits them.
"""),
        code('rep4 = ask("q4_impossible", "--preset", "blood_jurkat", "--S", "150", "--fwhm", "0.05", plots=1)'),
        md("""
## Your own query
Presets: skin_basal, cervical_hela, blood_jurkat, adrenal_pc12, breast_mda_mb_231, breast_mcf7,
malaria_ring, malaria_trophozoite, malaria_schizont, water_like_generic — or give `--nh` and `--nd`.
Optional restrictions: `--metals Ag,Au`, `--buffers MgF2,LiF`, `--top BSA` (or graphene, MoS2, MoSe2, WS2,
WSe2, MXene), `--layers 1,2`.
"""),
        code('''rep5 = ask("q5_custom", "--preset", "malaria_trophozoite", "--S", "55", "--fwhm", "0.05")
# e.g. ask("q6", "--nh", "1.36", "--nd", "1.37", "--S", "50", "--fwhm", "0.1", "--top", "graphene")'''),
        md("## Achievable region for the last query (what S / FWHM combinations exist at these indices)"),
        code('display(Image(filename=str(RESULTS / "designs" / "notebook" / "q5_custom" / "achievable_region.png"), width=600))'),
    ])


def nb06():
    write("06_materials_map.ipynb", [
        md("""
# 6. Which materials suit which disease

For every disease preset and every material combination (84; 2D layers at one layer) the highest figure
of merit (FoM = S/FWHM) with a valid deep dip (R_min ≤ 0.1) was found (design tool + differential-evolution
polish).
"""),
        code(SETUP),
        code('''fm = pd.read_csv(TABLES / "fom_map.csv")
best = fm[fm.ok].sort_values("FoM", ascending=False).groupby("preset").head(1)
display(best[["preset", "n_h", "n_d", "config", "d_buffer", "d_metal", "d_top", "S", "fwhm", "R_min", "FoM"]]
        .set_index("preset").sort_values("n_h"))'''),
        code('fig("fom_heatmap.png", 900)'),
        md("""
## 2D materials never raise the best FoM in LRSPR
They add absorption, which widens the narrow long-range dip.
"""),
        code('''two = fm[fm.ok & (fm.buffer == "MgF2")].pivot_table(index="top", columns="metal", values="FoM", aggfunc="median")
display(two.round(0).style.set_caption("Median best FoM over presets, MgF2 buffer"))
fig("report_penalty_2d.png")'''),
        md("## Final designs per disease and case family (A–E)"),
        code('''fd = pd.read_csv(TABLES / "final_designs.csv")
PRESET = "malaria_ring"   # change to any preset
display(fd[fd.preset == PRESET][["family", "config", "d_buffer", "d_metal", "d_top", "S", "fwhm", "R_min", "FoM"]])
fig(f"final_designs_{PRESET}.png")'''),
        md("""
## Fabrication robustness (±5 % random thickness errors)
Wide dips survive; the narrowest dips (FWHM ≈ 0.02°) do not — their angle spreads more than their width.
"""),
        code('fig("report_robustness.png")'),
    ])


def nb07():
    write("07_independent_verification.ipynb", [
        md("""
# 7. Independent verification

`scripts/indep_check.py` re-measures any design with the third-party **`tmm`** package and a brute-force
dip analysis that shares no code with the project. If the project's numbers were wrong, they would
disagree here.
"""),
        code(SETUP),
        code('''sys.path.insert(0, str(ROOT / "scripts"))
import indep_check as ic
fd = pd.read_csv(TABLES / "final_designs.csv")
r = fd.sort_values("FoM", ascending=False).iloc[0]
v = ic.measure(r.config, r.d_buffer, r.d_metal, r.d_top, r.n_h, r.n_d)
display(pd.DataFrame({"project": [r.theta_res, r.S, r.fwhm, r.R_min, r.FoM],
                      "independent": [v["theta_res"], v["S"], v["fwhm"], v["R_min"], v["FoM"]]},
                     index=["theta_res (deg)", "S (deg/RIU)", "FWHM (deg)", "R_min", "FoM (1/RIU)"]))
print(f"{r.preset}: {r.config}; diseased-sample dip R_min = {v['R_min_d']:.3f}")'''),
        md("## Random test targets re-checked independently (`scripts/indep_test_sample.py`)"),
        code('''p = TABLES / "indep_test_sample.csv"
if p.exists():
    s = pd.read_csv(p)
    print(f"{len(s)} targets: tool says success {s.success_claimed.mean():.1%}, independent check {s.success_indep.mean():.1%}, "
          f"same verdict for {(s.success_claimed == s.success_indep).mean():.0%} of targets")
else:
    print("run: python scripts/indep_test_sample.py")'''),
        md("""
## Stress test: real problems and edge cases (`scripts/stress_test.py`, about 1.5 hours)
45 queries: realistic disease queries, material restrictions, impossible targets, bad inputs, rules mode.
Every returned design re-measured independently; differential evolution looked for designs the tool missed.
The first run found bugs (crashes on bad input, a second-dip false rejection, rounding at the R_min
limit); they were fixed and the affected queries re-run.
"""),
        code('''cols = ["id", "description", "status", "n_designs", "any_success_claimed", "n_numbers_disagree",
        "claim_mismatches", "message"]
q = TABLES / "stress_queries.csv"
if q.exists():
    sq, sd = pd.read_csv(q), pd.read_csv(TABLES / "stress_designs.csv")
    display(Markdown("### First run (before the fixes)"))
    display(sq[cols].set_index("id"))
    v = sd[sd.tool_valid == True]
    t = sd[sd.success_indep.notna() & ~sd.id.str.startswith("M")]
    print(f"{len(v)} valid designs: numbers agree with the independent check for {(v.numbers_agree == True).sum()}; "
          f"success verdicts agree for {(t.success_claimed == t.success_indep).sum()}/{len(t)} target-mode designs")
    de = sq[sq.de_configs_tried.fillna(0) > 0]
    print(f"'infeasible' answers checked by differential evolution: {len(de)}, designs the tool missed: {int(de.de_found_success.sum())}")
else:
    print("run: python scripts/stress_test.py")'''),
        code('''display(Markdown("### After the fixes (affected queries re-run)"))
for tag in ("_fixed", "_fixedE"):
    p = TABLES / f"stress_queries{tag}.csv"
    if p.exists():
        display(pd.read_csv(p)[cols].set_index("id"))'''),
        md("## The second-dip fix, checked on fresh random designs"),
        code('''for f in ("second_dip_fix.csv", "validity_agreement.csv"):
    p = TABLES / f
    if p.exists():
        df = pd.read_csv(p)
        if "tool_valid" in df:
            display(pd.crosstab(df.tool_valid, df.indep_valid, rownames=["project says valid"], colnames=["independent says valid"]))
        else:
            display(df)'''),
        md("## Diseased-sample dip depth of the best-FoM designs (the R_min <= 0.1 rule applies to the healthy sample)"),
        code('''p = TABLES / "stress_final_designs.csv"
if p.exists():
    g = pd.read_csv(p)
    display(g.groupby("preset").R_min_d_indep.describe()[["count", "50%", "max"]].rename(columns={"50%": "median"}))'''),
    ])


def walkthrough():
    src = (NB / "walkthrough.py").read_text(encoding="utf-8")
    cells = []
    for block in re.split(r"^# %%", src, flags=re.M)[1:]:
        if block.startswith(" [markdown]"):
            body = block.split("\n", 1)[1]
            cells.append(md("\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.strip().splitlines())))
        else:
            cells.append(code(block.split("\n", 1)[1].strip()))
    cells.insert(1, code(SETUP))
    write("walkthrough.ipynb", cells)


if __name__ == "__main__":
    for f in (nb00, nb01, nb02, nb03, nb04, nb05, nb06, nb07, walkthrough):
        f()
