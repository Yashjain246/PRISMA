"""Impact of the second-dip false-rejection fix (metrics_np.DEDUP_CANDIDATES).

Fresh random designs (all configurations, the dataset sampler, a new seed) are measured with the old and
the fixed rule; designs whose validity changes are counted, and a sample of them is re-measured
independently (scripts/indep_check.py). Run: ``python scripts/check_second_dip_fix.py [--n 20000]``
-> results/tables/second_dip_fix.csv (summary) and second_dip_fix_changed.csv (independent check).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))


def _measure(cfg, db, dm, dbsa, nh, nd, flag):
    import plasmoforge.metrics_np as M
    from plasmoforge.sampler import design_arrays

    M.DEDUP_CANDIDATES = flag
    nl, d = design_arrays(cfg, db, dm, dbsa)
    m = M.measure_batch(nl, d, nh, nd)
    return m["valid"], m["reason"], d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--indep", type=int, default=30)
    a = ap.parse_args()
    import indep_check as ic
    from plasmoforge.configs import all_configs
    from plasmoforge.sampler import sample_indices, sample_thicknesses
    from plasmoforge.settings import TABLES

    rng = np.random.default_rng(424242)
    cfg = rng.integers(0, len(all_configs()), a.n)
    db, dm, dbsa = sample_thicknesses(rng, a.n)
    nh, nd = sample_indices(rng, a.n)
    chunks = np.array_split(np.arange(a.n), a.jobs * 4)
    res = {}
    for flag in (False, True):
        out = Parallel(n_jobs=a.jobs)(delayed(_measure)(cfg[c], db[c], dm[c], dbsa[c], nh[c], nd[c], flag) for c in chunks)
        res[flag] = (np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out]),
                     np.concatenate([o[2] for o in out]))
    v0, v1 = res[False][0], res[True][0]
    gained, lost = v1 & ~v0, v0 & ~v1
    summ = dict(n=a.n, valid_old=int(v0.sum()), valid_new=int(v1.sum()), gained=int(gained.sum()), lost=int(lost.sum()),
                gain_fraction_of_valid=float(gained.sum() / max(v0.sum(), 1)))
    print(summ)
    pd.DataFrame([summ]).to_csv(TABLES / "second_dip_fix.csv", index=False)
    idx = np.nonzero(gained)[0][: a.indep]
    names = [all_configs()[c].name for c in cfg[idx]]
    d = res[True][2]
    vs = Parallel(n_jobs=a.jobs)(delayed(ic.measure)(names[k], *d[i], nh[i], nd[i]) for k, i in enumerate(idx))
    df = pd.DataFrame([dict(config=names[k], d_buffer=d[i][0], d_metal=d[i][1], d_top=d[i][2], n_h=nh[i], n_d=nd[i],
                            indep_valid=v["valid"], indep_why=v["why"], depth2_ratio_indep=v["depth2_ratio"])
                       for k, (i, v) in enumerate(zip(idx, vs))])
    df.to_csv(TABLES / "second_dip_fix_changed.csv", index=False)
    print(f"newly valid designs re-checked independently: {df.indep_valid.sum()}/{len(df)} valid")
    print(df[~df.indep_valid].to_string())


if __name__ == "__main__":
    main()
