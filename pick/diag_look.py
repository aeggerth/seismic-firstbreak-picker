import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from scipy.signal import butter, sosfiltfilt
from segy_io import read_gather
from dataset import labels_by_shot, PointBook, valid_trace_mask, list_segy

sens, labs = labels_by_shot(); book = PointBook(sens)
g = read_gather(list_segy()[0]); dt = g.dt_s
s_idx = book.index(g.src_x[0]); man = labs[s_idx]

def bp(x):
    nyq=0.5/dt; sos=butter(4,[5/nyq,200/nyq],btype="band",output="sos"); return sosfiltfilt(sos,x)

shown=0
for i in np.where(valid_trace_mask(g))[0]:
    gi=book.index(g.rec_x[i])
    if gi not in man: continue
    t_man,err=man[gi]; ms=int(round((t_man-g.delay_ms[i]/1000.0)/dt))
    if not (60<ms<g.ns-30): continue
    off=abs(g.rec_x[i]-g.src_x[0])
    x=g.data[i].astype(float); x-=x.mean(); xf=bp(x)
    seg_raw=x[ms-12:ms+13]; seg=xf[ms-12:ms+13]
    amp=np.max(np.abs(xf[ms-30:ms+30]))+1e-12
    print(f"\noff={off:.1f}m manual t={t_man*1e3:.0f}ms sample={ms} err={err*1e3:.2f}ms")
    print(" k-ms:  " + " ".join(f"{j-12:+3d}" for j in range(25)))
    print(" raw : " + " ".join(f"{v/np.max(np.abs(seg_raw)+1e-12)*9:+3.0f}" for v in seg_raw))
    print(" filt: " + " ".join(f"{v/amp*9:+3.0f}" for v in seg))
    shown+=1
    if shown>=5: break
