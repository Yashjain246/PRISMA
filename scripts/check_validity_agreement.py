"""Validity agreement between plasmoforge's exact metrics and the independent checker (scripts/indep_check.py).

Random fresh designs (dataset sampler, new seed); 80 that plasmoforge calls valid and 80 that it rejects for a
reason the independent checker also tests (dip position, R_min, second dip, FWHM). Reports the confusion
table. Run: ``python scripts/check_validity_agreement.py`` -> results/tables/validity_agreement.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).parent))
import indep_check as ic  # noqa: E402

from plasmoforge.configs import all_configs  # noqa: E402
from plasmoforge.metrics_np import MODE_HOP, measure_batch  # noqa: E402
from plasmoforge.sampler import design_arrays, sample_indices, sample_thicknesses  # noqa: E402
from plasmoforge.settings import TABLES  # noqa: E402

rng = np.random.default_rng(777)
n = 6000
cfg = rng.integers(0, len(all_configs()), n)
db, dm, dbsa = sample_thicknesses(rng, n)
nh, nd = sample_indices(rng, n)
nl, d = design_arrays(cfg, db, dm, dbsa)
m = Parallel(n_jobs=10)(delayed(measure_batch)(nl[c], d[c], nh[c], nd[c]) for c in np.array_split(np.arange(n), 40))
valid = np.concatenate([x["valid"] for x in m])
reason = np.concatenate([x["reason"] for x in m])
inv = np.nonzero(~valid & ((reason & MODE_HOP) == 0) & ((reason & 1) == 0))[0]  # dip found, no mode hop
pick = np.concatenate([rng.choice(np.nonzero(valid)[0], 80, replace=False), rng.choice(inv, 80, replace=False)])
names = [all_configs()[c].name for c in cfg[pick]]
vs = Parallel(n_jobs=10)(delayed(ic.measure)(names[k], *d[i], nh[i], nd[i]) for k, i in enumerate(pick))
df = pd.DataFrame(dict(config=names, tool_valid=valid[pick], indep_valid=[v["valid"] for v in vs],
                       indep_why=[v["why"] for v in vs], d_buffer=d[pick, 0], d_metal=d[pick, 1], d_top=d[pick, 2],
                       n_h=nh[pick], n_d=nd[pick]))
df.to_csv(TABLES / "validity_agreement.csv", index=False)
print(pd.crosstab(df.tool_valid, df.indep_valid, rownames=["plasmoforge"], colnames=["independent"]))
print(df[df.tool_valid != df.indep_valid].to_string())
