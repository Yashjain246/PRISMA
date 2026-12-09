"""Reproduce Wark, Lee & Corn, Anal. Chem. 77 (2005) 3904-3907: conventional SPR vs LRSPR at 814 nm."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.optimize import fsolve
from spr_tmm import reflectance_p
WL = 814.0                        # nm
SF10, CYTOP, WATER = 1.711, 1.336, 1.328
CR, AU = 3.186 + 3.47j, 0.185 + 5.11j
CONV  = ([CR, AU], [1, 45])                    # prism / Cr 1 nm / Au 45 nm / water
LRSPR = lambda au=32, cy=1180: ([CYTOP, CR, AU], [cy, 1, au])   # prism / Cytop / Cr / Au / water
TH = np.arange(45, 75, 0.0005)

def curve(stack): n, d = stack; return reflectance_p([SF10, *n, WATER], d, WL, TH)
def main_dip(R, lo=None, hi=None):
    """Deepest clear dip, optionally only between angles lo and hi (to pick the long-range dip)."""
    w = np.ones_like(TH, bool) if lo is None else (TH > lo) & (TH < hi)
    idx = np.where(w)[0]; Rw = R[idx]
    pk, _ = find_peaks(-Rw, prominence=0.02)
    if len(pk) == 0: return np.nan, np.nan, np.nan
    k = idx[pk[np.argmin(Rw[pk])]]
    lev = (R[k] + 1) / 2
    L = np.where(R[:k] > lev)[0]; Rr = np.where(R[k:] > lev)[0]
    if not len(L) or not len(Rr): return TH[k], R[k], np.nan
    return TH[k], R[k], TH[k + Rr[0]] - TH[L[-1]]

print(f"critical angle: {np.degrees(np.arcsin(WATER/SF10)):.2f} deg   (paper: ~51 deg)")
th, rm, fw = main_dip(curve(CONV));     print(f"Conventional SPR: theta {th:.2f}  Rmin {rm:.3f}  FWHM {fw:.2f} deg   (paper FWHM 1.2 deg)")
th2, rm2, fw2 = main_dip(curve(LRSPR())); print(f"LRSPR:            theta {th2:.2f}  Rmin {rm2:.3f}  FWHM {fw2:.3f} deg  (paper FWHM 0.15 deg)")

print("\nFig 4: gold thickness sweep (Cytop 1180 nm)")
sweep = []
for au in (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60):
    t, r, f = main_dip(curve(LRSPR(au)), 50.95, 53.5); sweep.append((au, t, r, f))
    print(f"  Au {au:2d} nm: theta {t:.3f}  Rmin {r:.3f}  FWHM {f:.3f}")
best = min([s for s in sweep if s[2]==s[2]], key=lambda s: s[2]); print(f"  lowest reflectivity at Au = {best[0]} nm   (paper: 30 nm)")

# Propagation length from the plasmon mode itself (complex propagation constant, no prism)
k0 = 2*np.pi/WL
def mode_det(beta, n_layers, d_layers):
    # reflection-coefficient denominator for TM light coming from the first medium; its zero = guided mode
    n = np.array(n_layers, dtype=complex); kz = np.sqrt(n**2*k0**2 - beta**2 + 0j); kz = np.where(kz.imag < 0, -kz, kz)
    q = kz / n**2
    M = np.eye(2, dtype=complex)
    for j in range(1, len(n)-1):
        ph = kz[j]*d_layers[j-1]; c, s = np.cos(ph), np.sin(ph)
        M = M @ np.array([[c, -1j*s/q[j]], [-1j*q[j]*s, c]])
    return (M[0,0] + M[0,1]*q[-1])*q[0] + (M[1,0] + M[1,1]*q[-1])
def solve_mode(n_layers, d_layers, guess):
    f = lambda x: [mode_det(complex(x[0], x[1]), n_layers, d_layers).real, mode_det(complex(x[0], x[1]), n_layers, d_layers).imag]
    x = fsolve(f, [guess.real, guess.imag], xtol=1e-12); beta = complex(*x)
    return beta, 1/(2*beta.imag)/1000      # propagation length in micrometres
eps_m, eps_d = AU**2, WATER**2
g = k0*np.sqrt(eps_m*eps_d/(eps_m+eps_d))
b_sp, Lsp = solve_mode([AU, WATER], [], g)                 # true single interface Au | water
b_lr, Llr = solve_mode([CYTOP, CR, AU, WATER], [1, 32], k0*1.34+1e-6j)
print(f"\nPropagation length: conventional SP (Au|water) {Lsp:.0f} um  (paper ~25 um);  LRSP {Llr:.0f} um  (paper ~200 um, ~8x)")
print(f"  ratio LRSP/SP = {Llr/Lsp:.1f}x")

# Figure
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].plot(TH, curve(CONV), c="#2a6f97", label=f"Conventional (Au 45 nm): FWHM {fw:.2f}°")
ax[0].plot(TH, curve(LRSPR()), c="#e07a5f", label=f"LRSPR (Cytop 1180 / Au 32 nm): FWHM {fw2:.2f}°")
ax[0].axvline(np.degrees(np.arcsin(WATER/SF10)), c="k", ls=":", lw=1, label="critical angle")
ax[0].set(xlim=(49, 62), xlabel="Angle (deg)", ylabel="Reflectance", title="Fig. 3 analogue: SF10 prism, 814 nm, water"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
for au in (20, 30, 40, 50, 60):
    ax[1].plot(TH, curve(LRSPR(au)), lw=1.3, label=f"Au {au} nm")
ax[1].set(xlim=(51, 53.5), xlabel="Angle (deg)", ylabel="Reflectance", title="Fig. 4 analogue: LRSPR vs gold thickness"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig("wark2005_reproduction.png", dpi=140)
