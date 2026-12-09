import numpy as np
from scipy.signal import find_peaks
from spr_tmm import reflectance_p
BK7=1.51508
METALS={"Au":0.1838+3.4313j,"Ag":0.0562+4.2776j,"Cu":0.272+3.41j,"Al":1.2+7.26j}   # common 633 nm values
BUFFERS={"MgF2":1.38,"LiF":1.391,"CYTOP":1.34,"Teflon AF":1.31}
TH=np.arange(55,89.9,0.002)
def best(metal,buf,na):
    out=None
    for db in (500,800,1200,1600,2000,2500):
        for dm in (12,15,18,22,26,30,35,40):
            R=reflectance_p([BK7,BUFFERS[buf],METALS[metal],na],[db,dm],633,TH)
            th_c=np.degrees(np.arcsin(na/BK7)); pk,_=find_peaks(-R,prominence=0.05)
            pk=[k for k in pk if TH[k]>th_c]
            for k in pk:
                if R[k]>0.3: continue
                lev=(R[k]+1)/2; l=np.where(R[:k]>lev)[0]; r=np.where(R[k:]>lev)[0]
                if not len(l) or not len(r): continue
                fw=TH[k+r[0]]-TH[l[-1]]
                if out is None or fw<out[0]: out=(fw,R[k],TH[k],db,dm)
    return out
for na in (1.335,1.38):
    print(f"\n=== analyte n = {na} (critical angle {np.degrees(np.arcsin(na/BK7)):.1f} deg) ===")
    for m in METALS:
        for b in BUFFERS:
            o=best(m,b,na)
            print(f"  {m:2s} + {b:9s}: " + ("no usable dip" if o is None else f"narrowest FWHM {o[0]:.3f} deg  Rmin {o[1]:.2f}  at {o[2]:.2f} deg  (buffer {o[3]} nm, metal {o[4]} nm)"))
