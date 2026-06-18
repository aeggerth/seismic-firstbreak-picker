"""Which onset estimator best matches the manual picks? Measure med/MAD per method."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from scipy.signal import butter, sosfiltfilt, hilbert
from segy_io import read_gather
from dataset import list_segy, labels_by_shot, PointBook, valid_trace_mask
from picker import _stalta, _aic_onset

sens, labs = labels_by_shot()
book = PointBook(sens)

def bp(x, dt, lo=5, hi=200):
    nyq = 0.5/dt; sos = butter(4,[lo/nyq, min(hi,0.95*nyq)/nyq], btype="band", output="sos")
    return sosfiltfilt(sos, x)

methods = {k: [] for k in ["stalta_cross","aic_global","aic@slpeak","env_thr","mer_peak"]}
for p in list_segy():
    g = read_gather(p)
    s_idx = book.index(g.src_x[0])
    if s_idx not in labs: continue
    man = labs[s_idx]; dt = g.dt_s
    for i in np.where(valid_trace_mask(g))[0]:
        gi = book.index(g.rec_x[i])
        if gi not in man: continue
        t_man, err = man[gi]
        ms = int(round((t_man - g.delay_ms[i]/1000.0)/dt))   # manual sample
        if not (30 < ms < g.ns-30): continue
        x = g.data[i].astype(float); x -= x.mean(); x = bp(x, dt)
        e = x**2
        nsta=max(2,int(5e-3/dt)); nlta=max(nsta+2,int(40e-3/dt))
        sl = _stalta(e,nsta,nlta)
        # search window generous around the true region for a fair onset comparison
        a=max(5,ms-80); b=min(g.ns-2,ms+80)
        # stalta first crossing of 6 within window
        cross = np.where(sl[a:b]>=6)[0]; m1 = a+cross[0] if cross.size else a+int(np.argmax(sl[a:b]))
        # aic global in window
        m2 = a+_aic_onset(x[a:b])
        # aic in +-12ms around stalta peak
        slpk = a+int(np.argmax(sl[a:b])); h=int(12e-3/dt)
        aa,bb=max(a,slpk-h),min(b,slpk+h); m3 = aa+_aic_onset(x[aa:bb])
        # envelope threshold: first exceed of 3x pre-noise
        env = np.abs(hilbert(x))
        noise = np.median(env[max(0,a-40):a])+1e-9
        ex = np.where(env[a:b] > 5*noise)[0]; m4 = a+ex[0] if ex.size else m1
        # MER peak: (post energy / pre energy)
        w=nsta; mer=np.zeros(g.ns)
        for k in range(a,b):
            mer[k]=np.sum(e[k:k+w])/(np.sum(e[k-w:k])+1e-12)
        m5 = a+int(np.argmax(mer[a:b]))
        for name,mm in zip(methods, [m1,m2,m3,m4,m5]):
            methods[name].append((mm-ms)*dt*1e3)

print(f"{'method':12s}  n     med(ms)  MAD(ms)  P90|r|  within2  within1(after best shift)")
for name, arr in methods.items():
    a=np.array(arr); med=np.median(a); mad=np.median(np.abs(a-med))
    shifted=a-med
    print(f"{name:12s} {len(a):5d}  {med:+6.2f}  {mad:6.2f}  {np.percentile(np.abs(a),90):6.2f}  "
          f"{np.mean(np.abs(a)<=2)*100:5.1f}%  {np.mean(np.abs(shifted)<=1)*100:5.1f}%")
