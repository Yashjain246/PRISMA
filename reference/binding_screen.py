import numpy as np
from scipy.signal import find_peaks
from spr_tmm import reflectance_p
BK7=1.51508; MGF2=1.38
METALS={"Au":0.1838+3.4313j,"Ag":0.0562+4.2776j}
# (n at 633 nm commonly used in SPR papers, monolayer thickness nm) -- BSA n is an assumption to verify
TOP={"none":(None,0),"BSA 5 nm":(1.45+0j,5.0),"graphene x1":(3.0+1.1487j,0.34),"MoS2 x1":(5.0805+1.1724j,0.65),
     "MoSe2 x1":(4.6226+1.0063j,0.70),"WS2 x1":(4.9+0.3124j,0.80),"WSe2 x1":(4.5501+0.4332j,0.70),"MXene x1":(2.38+1.33j,0.993)}
TH=np.arange(64,75,0.0005)
def dip(nl,dl,na):
    R=reflectance_p([BK7,*nl,na],dl,633,TH); pk,_=find_peaks(-R,prominence=0.05)
    pk=[k for k in pk if TH[k]>np.degrees(np.arcsin(na/BK7))]
    if not pk: return None
    k=pk[int(np.argmin(R[pk]))]; lev=(R[k]+1)/2
    l=np.where(R[:k]>lev)[0]; r=np.where(R[k:]>lev)[0]
    return TH[k],R[k],(TH[k+r[0]]-TH[l[-1]]) if len(l) and len(r) else np.nan
for m,dm in (("Au",15),("Ag",18)):
    print(f"\nBK7 / MgF2 2000 nm / {m} {dm} nm / [top layer] / sample   (healthy 1.38 -> diseased 1.39)")
    for name,(n,t) in TOP.items():
        nl=[MGF2,METALS[m]]+([n] if n is not None else []); dl=[2000,dm]+([t] if n is not None else [])
        a=dip(nl,dl,1.38); b=dip(nl,dl,1.39)
        if a is None or b is None: print(f"  {name:12s}: no usable dip"); continue
        S=(b[0]-a[0])/0.01
        print(f"  {name:12s}: theta {a[0]:.2f}  Rmin {a[1]:.2f}  FWHM {a[2]:.3f}  S {S:5.0f} deg/RIU  FoM {S/a[2]:6.0f}")

print("\n=== Re-optimized buffer & metal thickness for each top layer (sample 1.38 -> 1.39), require Rmin < 0.3 ===")
for m in ("Au","Ag"):
    print(f"-- {m}")
    for name,(n,t) in TOP.items():
        best=None
        for db in (1000,1500,2000,2500,3000):
            for dm in (10,12,15,18,22,26,30):
                nl=[MGF2,METALS[m]]+([n] if n is not None else []); dl=[db,dm]+([t] if n is not None else [])
                a=dip(nl,dl,1.38)
                if a is None or a[1]>0.3 or not a[2]==a[2]: continue
                b=dip(nl,dl,1.39)
                if b is None: continue
                S=(b[0]-a[0])/0.01; fom=S/a[2]
                if best is None or fom>best[0]: best=(fom,S,a[2],a[1],db,dm)
        print(f"  {name:12s}: " + ("no usable dip (Rmin<0.3) in range" if best is None else
              f"FoM {best[0]:6.0f}  S {best[1]:3.0f}  FWHM {best[2]:.3f}  Rmin {best[3]:.2f}  (MgF2 {best[4]} nm, {m} {best[5]} nm)"))
