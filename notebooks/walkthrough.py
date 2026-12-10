# %% [markdown]
# # PlasmoForge walkthrough
# A small end-to-end example: optics of one sensor, its exact dip metrics, the trained network's
# proposal for a target, refinement, and the design tool. Run cell by cell in VS Code
# ("Run Cell" above each `# %%`), using the project's `.venv` interpreter.

# %%
import numpy as np

from plasmoforge.configs import all_configs, by_name
from plasmoforge.metrics_np import measure
from plasmoforge.sampler import design_arrays
from plasmoforge.tmm_np import critical_angle_deg, reflectance, stack

cfg = by_name("MgF2/Ag/BSA")
print(cfg, "| 372 configurations in total:", len(all_configs()))

# %% [markdown]
# ## 1. Reflectance of one design
# The best design found for the adrenal PC12 preset: MgF2 1873 nm, Ag 15 nm, BSA 2 nm, sample n = 1.381.
# The dip sits about 2.6 deg above the critical angle and is only ~0.016 deg wide.

# %%
nl, d = design_arrays(np.array([cfg.idx]), 1873.25, 15.0, 2.0)
th_c = float(critical_angle_deg(1.381, 1.51508))
theta = np.linspace(th_c, th_c + 3, 30000)
R = reflectance(stack(1.51508, nl[0], 1.381), d[0], theta)
print(f"critical angle {th_c:.3f} deg; minimum R {R.min():.3f} at {theta[R.argmin()]:.3f} deg")

# %%
import matplotlib.pyplot as plt

plt.plot(theta, R)
plt.xlabel("Angle of incidence (deg)")
plt.ylabel("Reflectance R_p")
plt.title("MgF2 1873 nm / Ag 15 nm / BSA 2 nm, n = 1.381")
plt.show()

# %% [markdown]
# ## 2. Exact metrics for healthy and diseased samples
# `measure` runs the 3-stage zoom grid and all validity checks.

# %%
m = measure(cfg, 1873.25, 15.0, 2.0, n_h=1.381, n_d=1.395)
for k in ("theta_res", "R_min", "fwhm", "S", "FoM", "valid", "reason_text"):
    print(f"{k:12s} {m[k]}")

# %% [markdown]
# ## 3. Ask the trained network for a design
# Target: S = 55 deg/RIU, FWHM = 0.05 deg, R_min = 0.05 for the adrenal PC12 preset (1.381 -> 1.395).

# %%
from plasmoforge.design import exact, load_model, nn_propose

model, norm, heads = load_model()
ids = np.array([cfg.idx])
U = nn_propose(model, norm, heads, ids, 55.0, 0.05, 0.05, 1.381, 1.395)[:, 0]
mm, dd = exact(ids, U, 1.381, 1.395)
print("thicknesses (nm):", dd[0].round(2))
print(f"S {mm['S'][0]:.2f}  FWHM {mm['fwhm'][0]:.4f}  R_min {mm['R_min'][0]:.4f}  valid {mm['valid'][0]}")

# %% [markdown]
# ## 4. Refine it through the differentiable optics

# %%
from plasmoforge.refine import refine

t = dict(cfg=ids, S=np.array([55.0]), fwhm=np.array([0.05]), R_min=np.array([0.05]),
         n_h=np.array([1.381]), n_d=np.array([1.395]))
r = refine(U, t, steps=100, n_jobs=1)
print("success after refinement:", r["success"][0], "in", r["steps"][0], "steps")
print(f"S {r['metrics']['S'][0]:.2f}  FWHM {r['metrics']['fwhm'][0]:.4f}  R_min {r['metrics']['R_min'][0]:.4f}")

# %% [markdown]
# ## 5. The full design tool (all allowed configurations, top 5 diverse designs)

# %%
from plasmoforge.design import main as design

rep = design(["--preset", "adrenal_pc12", "--S", "55", "--fwhm", "0.05", "--metals", "Ag,Au", "--jobs", "4"])
