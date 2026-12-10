"""Regenerate the project's results end to end.

    python scripts/run_all.py            # full pipeline (many hours on a laptop CPU)
    python scripts/run_all.py --small    # small dataset + short training, a quick functional check

Steps: tests -> physics checks (published benchmark, screens) -> dataset (+ splits) -> exploration figures ->
metric-variant evaluation -> baselines -> training -> evaluation (val, test) -> ablations + seeds ->
design-tool end-to-end runs -> final designs, heatmap and report figures.
Each step is a separate process, so a failure stops the run with that step's message.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
ENV = dict(os.environ, PYTHONUTF8="1", TF_CPP_MIN_LOG_LEVEL="2")


SELECT = """
import shutil, pandas as pd
from plasmoforge.settings import DATA, RESULTS, ROOT, TABLES
sc = {s: pd.read_csv(TABLES / f"nn_val_nn_final_seed{s}.csv").set_index("method").loc["nn_refine_K100", "success"]
      + 1e-3 * pd.read_csv(TABLES / f"nn_val_nn_final_seed{s}.csv").set_index("method").loc["nn_only", "success"]
      for s in (0, 1)}
s = max(sc, key=sc.get)
run = ROOT / "runs" / f"nn_final_seed{s}"
dst = RESULTS / "model"
dst.mkdir(parents=True, exist_ok=True)
shutil.copy(run / "final.weights.h5", dst / "model.weights.h5")
for f in ("config.yaml", "history.csv", "val_summary.json"):
    shutil.copy(run / f, dst / f)
shutil.copy(DATA / "dataset_norm.json", dst / "norm.json")
(dst / "run.txt").write_text(f"runs/nn_final_seed{s}")
print("final model:", run)
"""


def step(name, args):
    print(f"\n=== {name}: {' '.join(args)}", flush=True)
    r = subprocess.run([PY, *args], cwd=ROOT, env=ENV)
    if r.returncode:
        raise SystemExit(f"step '{name}' failed (exit {r.returncode})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true", help="small dataset and short training")
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    j = str(a.jobs)
    ds = "smoke_all" if a.small else "dataset"
    step("tests", ["-m", "pytest", "-q", "-m", "not slow"])
    step("published LRSPR benchmark", ["-m", "plasmoforge.benchmark"])
    step("physics screens", ["-m", "plasmoforge.screens"])
    if a.small:
        # fresh small dataset every time: stale checkpoints/splits/normalizer would not match the new data
        from plasmoforge.settings import DATA
        shutil.rmtree(DATA / f"{ds}_parts", ignore_errors=True)
        for suffix in ("_splits.npz", "_norm.json"):
            (DATA / f"{ds}{suffix}").unlink(missing_ok=True)
        step("dataset (small)", ["-m", "plasmoforge.dataset", "--small", "--out", ds, "--jobs", j])
        step("training (smoke)", ["-m", "plasmoforge.train", "--smoke", "--dataset", ds, "--out", "runs/smoke_all",
                                  "--set", f"n_jobs={j}"])
        print("\nsmall run finished: functional check only (results/ is not overwritten by smoke outputs)")
        raise SystemExit(0)
    step("dataset", ["-m", "plasmoforge.dataset", "--jobs", j])
    step("splits", ["-c", "from plasmoforge.data import load_dataset, make_splits; make_splits(load_dataset())"])
    step("dataset exploration", ["scripts/explore_dataset.py"])
    step("metric variants", ["scripts/eval_metric_variants.py"])
    step("baselines", ["-m", "plasmoforge.baselines", "--jobs", j])
    step("training (initial setup)", ["-m", "plasmoforge.train", "--out", "runs/nn_base", "--set", f"n_jobs={j}"])
    step("evaluation (val)", ["-m", "plasmoforge.evaluate", "--run", "runs/nn_base", "--split", "val", "--jobs", j])
    step("ablations", ["scripts/run_ablations.py", "--jobs", j, "--only", "ablations"])
    for seed in (0, 1):  # final setup chosen by the ablations (configs/train_final.yaml)
        step(f"final training seed {seed}", ["-m", "plasmoforge.train", "--config", "configs/train_final.yaml",
                                              "--out", f"runs/nn_final_seed{seed}", "--set", f"n_jobs={j}",
                                              "--set", f"seed={seed}"])
        step(f"evaluation (val) seed {seed}", ["-m", "plasmoforge.evaluate", "--run", f"runs/nn_final_seed{seed}",
                                                "--split", "val", "--jobs", j])
    step("select final model by validation", ["-c", SELECT])
    best = (ROOT / "results" / "model" / "run.txt").read_text().strip()
    step("evaluation (test)", ["-m", "plasmoforge.evaluate", "--run", best, "--split", "test", "--jobs", j])
    step("design tool end-to-end", ["scripts/e2e_design.py", "--jobs", j])
    step("final designs (tool)", ["scripts/final_designs.py", "--jobs", j])
    step("FoM map DE cross-check", ["scripts/check_fom_optimum.py", "--jobs", j])
    step("FoM map DE polish", ["scripts/polish_fom_map.py", "--jobs", j])
    step("final designs + heatmap figures", ["scripts/final_designs.py", "--plot-only"])
    step("report figures", ["scripts/report_figures.py"])
