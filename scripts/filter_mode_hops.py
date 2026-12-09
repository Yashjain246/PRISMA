"""One-off migration (DECISIONS 5.2b): drop mode-hop rows from a dataset generated before the
continuity check existed. Run scripts/check_mode_hops.py first (it saves the mid-index dip angles).

New datasets do not need this: sprint.metrics_np.measure_batch applies the same rule.
"""
import shutil

import numpy as np
import pandas as pd

from sprint.settings import DATA, physics

if __name__ == "__main__":
    cmax = physics()["validity"]["continuity_max"]
    src = DATA / "dataset_unfiltered.npz"
    if not src.exists():
        shutil.copy(DATA / "dataset.npz", src)
        shutil.copy(DATA / "dataset_acceptance.csv", DATA / "dataset_acceptance_unfiltered.csv")
    z = dict(np.load(src))
    th_mid = np.load(DATA / "dataset_theta_mid.npy")
    nonlin = np.abs(th_mid - 0.5 * (z["theta_res"] + z["theta_res_d"])) / np.abs(z["theta_res_d"] - z["theta_res"])
    nonlin = np.where(np.isfinite(th_mid), nonlin, np.inf)
    drop = nonlin > cmax
    print(f"dropping {drop.sum()} of {len(drop)} rows (nonlin > {cmax}); S of dropped rows: "
          f"min {z['S'][drop].min():.1f}, max {z['S'][drop].max():.1f}; kept S max {z['S'][~drop].max():.1f}")
    keep = ~drop
    out = {k: v[keep] for k, v in z.items()}
    out["nonlin"] = nonlin[keep]
    np.savez_compressed(DATA / "dataset.npz", **out)
    acc = pd.read_csv(DATA / "dataset_acceptance_unfiltered.csv")
    hops = pd.Series(z["cfg"][drop]).value_counts()
    acc["fail_mode_hop"] = acc["cfg"].map(hops).fillna(0).astype(int)
    acc["valid"] -= acc["fail_mode_hop"]
    acc["acceptance"] = acc["valid"] / acc["attempts"]
    acc.to_csv(DATA / "dataset_acceptance.csv", index=False)
    print(acc.loc[acc.fail_mode_hop > 0, ["name", "valid", "fail_mode_hop"]].to_string(index=False))
    print("total valid:", len(out["cfg"]), " min per config:", acc["valid"].min())
