import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from scipy.signal import butter, sosfiltfilt
from segy_io import read_gather
from dataset import list_segy, labels_by_shot, PointBook, valid_trace_mask

sens, labs = labels_by_shot(); book = PointBook(sens)

def bp(x, dt, lo=5, hi=200):
    nyq=0.5/dt; sos=butter(4,[lo/nyq,min(hi,0.95*nyq)/nyq],btype="band",output="sos"); return sosfiltfilt(sos,x)

def onset(xf, dt, delay_s, off, k=4.0, sustain=3, vmax=4000, vmin=120, pad=8e-3):
    n=len(xf); n0=int((0.0-delay_s)/dt)
    noise=np.std(xf[:max(10,n0-5)])+1e-12
    klo=max(n0,int((off/vmax-pad-delay_s)/dt)); khi=min(n-3,int((off/vmin+pad-delay_s)/dt))
    if khi-klo<5: return None,0
    a=np.abs(xf); thr=k*noise
    for j in range(klo,khi):
        if np.all(a[j:j+sustain]>thr):
            snr=np.sqrt(np.mean(xf[j:j+10]**2)/(noise**2))
            return j, snr
    return None,0

def smoothness(off, t):
    """RMS of 2nd difference of t sorted by offset (lower=smoother)."""
    o=np.argsort(off); tt=np.array(t)[o]
    if len(tt)<3: return np.nan
    return np.sqrt(np.mean(np.diff(tt,2)**2))*1e3  # ms

all_res=[]; sm_auto=[]; sm_man=[]
for p in list_segy():
    g=read_gather(p); s_idx=book.index(g.src_x[0])
    if s_idx not in labs: continue
    man=labs[s_idx]; dt=g.dt_s
    offs=[]; t_auto=[]; t_man=[]
    for i in np.where(valid_trace_mask(g))[0]:
        gi=book.index(g.rec_x[i])
        if gi not in man: continue
        off=abs(g.rec_x[i]-g.src_x[0]); delay=g.delay_ms[i]/1000.0
        xf=bp(g.data[i].astype(float)-g.data[i].mean(), dt)
        on,snr=onset(xf,dt,delay,off)
        if on is None: continue
        ta=delay+on*dt
        offs.append(off); t_auto.append(ta); t_man.append(man[gi][0])
        all_res.append((ta-man[gi][0])*1e3)
    if len(offs)>=10:
        sm_auto.append(smoothness(offs,t_auto)); sm_man.append(smoothness(offs,t_man))

r=np.array(all_res)
print(f"n residuals={len(r)}")
print(f"residual ms: med={np.median(r):+.2f} mean={np.mean(r):+.2f} MAD={np.median(np.abs(r-np.median(r))):.2f} "
      f"std={np.std(r):.2f} P90|r|={np.percentile(np.abs(r),90):.2f}")
edges=np.arange(-12,13,1.0)
h,_=np.histogram(r,edges)
print("hist (-12..+12ms):")
for e,c in zip(edges[:-1],h):
    print(f"  {e:+5.0f}..{e+1:+5.0f} | {'#'*int(c/max(h)*50):50s} {c}")
print(f"\nmoveout smoothness (RMS 2nd-diff, lower better):  AUTO med={np.nanmedian(sm_auto):.2f}ms   MANUAL med={np.nanmedian(sm_man):.2f}ms")
