"""Confirm pick conventions: does manual sgt traveltime land on the waveform onset?"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from segy_io import read_gather

ROOT = "/Users/aeggerth/GitHub/geo_test"
SEGY = sorted(glob.glob(f"{ROOT}/stacked_segy_groups_of_3/*.segy"))
SGT = f"{ROOT}/3D_Picking_1-33.sgt"

lines = open(SGT).read().splitlines()
nsens = int(lines[0].split()[0])
sens = np.array([list(map(float, lines[2 + i].split())) for i in range(nsens)])
mstart = 2 + nsens + 2
meas = np.array([lines[mstart + i].split() for i in range(len(lines) - mstart) if lines[mstart + i].strip()], float)
sx_axis = sens[:, 0]

def nearest_pt(x):
    return int(np.argmin(np.abs(sx_axis - x)))  # 0-based; sgt index = +1

# pick the gather whose source maps to sgt shot index that has many picks
g = read_gather(SEGY[0])
s_idx = nearest_pt(g.src_x[0]) + 1
picks = meas[meas[:, 0].astype(int) == s_idx]
print(f"{os.path.basename(SEGY[0])} src_x={g.src_x[0]:.2f} -> sgt s={s_idx}, {len(picks)} manual picks")

delay_s = g.delay_ms[0] / 1000.0
dt = g.dt_s
hits = []
for s, gpt, t, err in picks[:12]:
    gpt = int(gpt)
    gx = sx_axis[gpt - 1]
    tr_i = int(np.argmin(np.abs(g.rec_x - gx)))
    dxmatch = abs(g.rec_x[tr_i] - gx)
    samp = (t - delay_s) / dt
    tr = g.data[tr_i]
    # energy ratio around the predicted sample
    k = int(round(samp))
    if 25 < k < g.ns - 25:
        pre = np.sum(tr[k-20:k]**2) + 1e-12
        post = np.sum(tr[k:k+20]**2)
        er = post / pre
    else:
        er = float("nan")
    off = g.rec_x[tr_i] - g.src_x[0]
    hits.append((gpt, off, t*1e3, samp, dxmatch, er))
    print(f"  g={gpt:3d} off={off:7.2f}m t={t*1e3:6.1f}ms samp={samp:6.1f} dxmatch={dxmatch:.3f} ER@pick={er:6.2f}")
print("median ER at manual picks (want >>1):", np.nanmedian([h[5] for h in hits]))
