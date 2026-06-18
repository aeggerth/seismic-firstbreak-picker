import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from scipy.signal import butter, sosfiltfilt
from segy_io import read_gather
from dataset import list_segy, labels_by_shot, PointBook, valid_trace_mask

sens, labs = labels_by_shot(); book = PointBook(sens)

def bp(x, dt, lo=5, hi=200):
    nyq=0.5/dt; sos=butter(4,[lo/nyq,min(hi,0.95*nyq)/nyq],btype="band",output="sos"); return sosfiltfilt(sos,x)

def first_departure(xf, dt, delay_s, off, k, sustain, vmax=4000, vmin=120, pad=8e-3):
    n=len(xf)
    n0=int((0.0-delay_s)/dt)               # sample at absolute t=0 (source time)
    noise=np.std(xf[:max(10,n0-5)])+1e-12  # pre-source noise
    klo=max(n0, int((off/vmax - pad - delay_s)/dt))
    khi=min(n-3, int((off/vmin + pad - delay_s)/dt))
    if khi-klo<5: return None
    a=np.abs(xf)
    thr=k*noise
    for j in range(klo, khi):
        if np.all(a[j:j+sustain] > thr):
            # step back to last sample at/under noise (true onset just before rise)
            j0=j
            while j0>klo and a[j0-1] > 1.0*noise:
                j0-=1
            return j0
    return None

rows=[]
cache=[]
for p in list_segy():
    g=read_gather(p); s_idx=book.index(g.src_x[0])
    if s_idx not in labs: continue
    man=labs[s_idx]; dt=g.dt_s; delay=g.delay_ms/1000.0
    for i in np.where(valid_trace_mask(g))[0]:
        gi=book.index(g.rec_x[i])
        if gi not in man: continue
        t_man,err=man[gi]
        xf=bp(g.data[i].astype(float)-g.data[i].mean(), dt)
        cache.append((xf,dt,delay[i],abs(g.rec_x[i]-g.src_x[0]),t_man))

print(f"traces={len(cache)}")
for k in [3,4,5,6,8,12]:
    for sustain in [2,3]:
        res=[]
        npick=0
        for xf,dt,d,off,t_man in cache:
            on=first_departure(xf,dt,d,off,k,sustain)
            if on is None: continue
            npick+=1
            res.append((d+on*dt - t_man)*1e3)   # note: t = delay + on*dt ; delay=d
        res=np.array(res);
        # fix: t_auto = d + on*dt already; residual computed with delay term:
        med=np.median(res); mad=np.median(np.abs(res-med))
        print(f"k={k:2d} sustain={sustain}: pick={npick:4d} med={med:+.2f} MAD={mad:.2f} "
              f"P90={np.percentile(np.abs(res),90):.2f} w2={np.mean(np.abs(res)<=2)*100:4.1f}% "
              f"w1(shift)={np.mean(np.abs(res-med)<=1)*100:4.1f}%")
