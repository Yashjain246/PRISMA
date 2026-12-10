"""Ablations (short runs, ~30 % of Stage-B epochs, same seed) and an extra training seed.

Each run trains with ``plasmoforge.train`` and is scored on the same 2000-row validation subset with exact
metrics (val_summary.json). Writes results/tables/ablations.csv and results/tables/seeds.csv.
Run: python scripts/run_ablations.py [--jobs 6] [--only ablations|seeds]
"""
import argparse
import json
import sys

import pandas as pd

from plasmoforge.settings import ROOT, TABLES
from plasmoforge.train import main as train

SHORT = ["stage_b.epochs=4"]
ABLATIONS = {
    "full_short": [],
    "no_penalties": ["loss.use_penalties=false"],
    "no_warm_start": ["stage_a.epochs=0"],
    "no_theta_c_input": ["drop_theta_c=true"],
    "soft_variant": ["loss.variant=S", "loss.tau=0.01", "loss.kappa=0.01"],
}


def run(name, sets, jobs):
    out = ROOT / "runs" / name
    s = train(["--out", str(out), "--set", f"n_jobs={jobs}", "--set", f"name={name}"]
              + sum([["--set", x] for x in sets], []))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", default="all")
    a = ap.parse_args()
    if a.only in ("all", "ablations"):
        rows = []
        for name, sets in ABLATIONS.items():
            s = run("abl_" + name, SHORT + sets, a.jobs)
            rows.append(dict(ablation=name, overrides=" ".join(SHORT + sets), **s))
            pd.DataFrame(rows).to_csv(TABLES / "ablations.csv", index=False)
            print("ABLATION", json.dumps(rows[-1]), flush=True)
    if a.only in ("all", "seeds"):
        rows = []
        for seed in (0, 1):
            vs = ROOT / "runs" / f"nn_base_seed{seed}" / "val_summary.json"
            if seed == 0:  # the main run is seed 0
                s = json.loads((ROOT / "runs" / "nn_base" / "val_summary.json").read_text())
            else:
                s = run(f"nn_base_seed{seed}", [f"seed={seed}"], a.jobs)
            rows.append(dict(seed=seed, **s))
            pd.DataFrame(rows).to_csv(TABLES / "seeds.csv", index=False)
            print("SEED", json.dumps(rows[-1]), flush=True)
    sys.exit(0)
