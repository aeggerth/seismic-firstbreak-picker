"""Validate geometry mapping: SEG-Y headers vs the .sgt sensor/point list."""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from segy_io import read_gather

ROOT = "/Users/aeggerth/GitHub/geo_test"
SEGY = sorted(glob.glob(f"{ROOT}/stacked_segy_groups_of_3/*.segy"))
SGT = f"{ROOT}/3D_Picking_1-33.sgt"

# --- parse .sgt ---
lines = open(SGT).read().splitlines()
nsens = int(lines[0].split()[0])
sens = np.array([list(map(float, lines[2 + i].split())) for i in range(nsens)])
mstart = 2 + nsens + 2
meas = np.array([lines[mstart + i].split() for i in range(len(lines) - mstart) if lines[mstart + i].strip()], float)
print(f"sgt: {nsens} points, {len(meas)} picks; x {sens[:,0].min():.2f}..{sens[:,0].max():.2f}")
print(f"sgt shots(unique s): {sorted(set(meas[:,0].astype(int)))[:8]} ... n={len(set(meas[:,0].astype(int)))}")

# --- read first few gathers ---
for p in SEGY[:3]:
    g = read_gather(p)
    print(f"\n{os.path.basename(p)}: ntr={g.ntr} ns={g.ns} dt={g.dt_s*1e3:.1f}ms "
          f"delay[{g.delay_ms.min():.0f},{g.delay_ms.max():.0f}]ms")
    print(f"  src_x[{g.src_x.min():.2f},{g.src_x.max():.2f}] src_pt[{g.src_pt.min():.2f},{g.src_pt.max():.2f}]")
    print(f"  rec_x[{g.rec_x.min():.2f},{g.rec_x.max():.2f}] rec_pt[{g.rec_pt.min():.2f},{g.rec_pt.max():.2f}]")
    print(f"  offset[{g.offset.min():.0f},{g.offset.max():.0f}]")
    # does src_x match any sgt point?
    d = np.abs(sens[:, 0] - g.src_x[0]).min()
    print(f"  src_x[0]={g.src_x[0]:.2f} nearest sgt point dx={d:.3f}")
