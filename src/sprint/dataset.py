"""Dataset generation (Phase 5.2) and splits (5.3).

For each configuration: sample designs (5.1 sampler), measure with exact NumPy metrics, keep valid
ones (R_min ≤ 0.1, single dominant dip, ...). Quota ~400 valid per configuration, at most 20× quota
attempts. Acceptance per configuration is recorded.

Run: ``python -m sprint.dataset [--quota 400] [--small]`` (writes data/dataset.npz, data/acceptance.csv,
data/splits.npz; log to stdout).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .configs import all_configs
from .metrics_np import measure_batch
from .sampler import design_arrays, sample_indices, sample_thicknesses
from .settings import DATA, load_yaml

KEEP = ["theta_c", "theta_c_d", "theta_res", "R_min", "fwhm", "theta_res_d", "R_min_d", "fwhm_d",
        "S", "FoM", "depth2", "theta2", "fine_lo", "fine_hi", "fine_lo_d", "fine_hi_d"]


def generate_config(cfg_id: int, quota: int, max_mult: int, batch: int, seed: int, part_dir=None) -> dict:
    """Valid designs for one configuration, plus attempt counts (all samples' reasons kept)."""
    rng = np.random.default_rng([seed, cfg_id])
    out = {k: [] for k in ["d_buffer", "d_metal", "d_bsa", "n_h", "n_d"] + KEEP}
    attempts, n_valid = 0, 0
    reasons = np.zeros(64, int)
    while n_valid < quota and attempts < quota * max_mult:
        db, dm, dbsa = sample_thicknesses(rng, batch)
        nh, nd = sample_indices(rng, batch)
        nl, d = design_arrays(np.full(batch, cfg_id), db, dm, dbsa)
        m = measure_batch(nl, d, nh, nd, early_reject=True)
        v = m["valid"]
        np.add.at(reasons, m["reason"], 1)
        for k, arr in zip(["d_buffer", "d_metal", "d_bsa", "n_h", "n_d"], [db, dm, dbsa, nh, nd]):
            out[k].append(arr[v])
        for k in KEEP:
            out[k].append(m[k][v])
        attempts += batch
        n_valid += int(v.sum())
    res = {k: np.concatenate(v)[:quota] for k, v in out.items()}
    res["cfg"] = np.full(len(res["n_h"]), cfg_id)
    res["_cfg"] = cfg_id
    res["_attempts"] = attempts
    res["_valid"] = n_valid
    res["_reasons"] = reasons
    if part_dir is not None:  # checkpoint: a crash or restart never loses finished configurations
        part_dir.mkdir(parents=True, exist_ok=True)
        tmp = part_dir / f"{cfg_id:03d}.tmp.npz"
        np.savez(tmp, **res)
        tmp.replace(part_dir / f"{cfg_id:03d}.npz")
    return res


def load_part(path) -> dict:
    z = np.load(path)
    out = {k: z[k] for k in z.files}
    for k in ("_cfg", "_attempts", "_valid"):
        out[k] = int(out[k])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quota", type=int, default=None)
    ap.add_argument("--max-mult", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--small", action="store_true", help="smoke run: 6 configs, quota 20")
    ap.add_argument("--out", default="dataset")
    a = ap.parse_args(argv)
    cfgd = load_yaml("dataset.yaml")
    quota = a.quota or cfgd["quota"]
    mult = a.max_mult or cfgd["max_attempt_mult"]
    cfgs = all_configs()
    ids = list(range(len(cfgs)))
    if a.small:
        ids, quota = ids[::62], 20
    DATA.mkdir(exist_ok=True)
    part_dir = DATA / f"{a.out}_parts"
    t0 = time.time()
    parts = [load_part(part_dir / f"{i:03d}.npz") for i in ids if (part_dir / f"{i:03d}.npz").exists()]
    todo = [i for i in ids if not (part_dir / f"{i:03d}.npz").exists()]
    print(f"resuming: {len(parts)} configurations already done, {len(todo)} to go", flush=True)
    # concurrent.futures waits on process handles; joblib's 10 ms sleep-polling loop died twice with
    # WinError 1450 under memory pressure (DECISIONS.md 5.2). On any pool error: resume from checkpoints.
    from concurrent.futures import ProcessPoolExecutor, as_completed

    k = len(parts)
    for attempt in range(20):
        todo = [i for i in ids if not (part_dir / f"{i:03d}.npz").exists()]
        if not todo:
            break
        try:
            with ProcessPoolExecutor(max_workers=a.jobs) as ex:
                futs = [ex.submit(generate_config, i, quota, mult, cfgd["batch"], cfgd["seed"], part_dir)
                        for i in todo]
                for f in as_completed(futs):
                    r = f.result()
                    parts.append(r)
                    k += 1
                    print(f"[{time.time() - t0:7.0f}s] {k}/{len(ids)} {cfgs[r['_cfg']].name:22s} "
                          f"valid={r['_valid']:5d}/{r['_attempts']:5d} "
                          f"total={sum(len(p['cfg']) for p in parts)}", flush=True)
        except Exception as e:  # noqa: BLE001 - logged, then resumed from checkpoints
            print(f"pool error ({e!r}); resuming from checkpoints (attempt {attempt + 1})", flush=True)
            time.sleep(10)
    parts = [load_part(part_dir / f"{i:03d}.npz") for i in ids if (part_dir / f"{i:03d}.npz").exists()]
    from .metrics_np import DISEASED_BAD, NO_DIP, NO_FWHM, OUT_OF_RANGE, SECOND_DIP, SHALLOW

    names = {NO_DIP: "no_dip", OUT_OF_RANGE: "out_of_range", SHALLOW: "rmin_gt_0p1",
             SECOND_DIP: "second_dip", NO_FWHM: "no_fwhm", DISEASED_BAD: "diseased_bad"}
    acc = []
    for r in parts:
        c = cfgs[r["_cfg"]]
        row = dict(cfg=c.idx, name=c.name, buffer=c.buffer, metal=c.metal, top=c.top, layers=c.layers,
                   attempts=r["_attempts"], valid=r["_valid"], acceptance=r["_valid"] / r["_attempts"])
        for bit, txt in names.items():  # how often each check failed
            row["fail_" + txt] = int(
                sum(n for code, n in enumerate(r["_reasons"]) if code & bit))
        acc.append(row)
    pd.DataFrame(acc).sort_values("cfg").to_csv(DATA / f"{a.out}_acceptance.csv", index=False)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if not k.startswith("_")}
    order = np.lexsort((data["n_h"], data["cfg"]))
    data = {k: v[order] for k, v in data.items()}
    np.savez_compressed(DATA / f"{a.out}.npz", **data)
    print(f"saved {len(data['cfg'])} valid designs in {time.time() - t0:.0f}s", flush=True)
    return data


if __name__ == "__main__":
    main()
