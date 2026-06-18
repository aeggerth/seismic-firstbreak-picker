"""Verify the exported full-survey .sgt without reference picks.

Checks: format validity, per-gather moveout monotonicity & smoothness, apparent-velocity
consistency between auto and manual gathers, and source/receiver reciprocity
(t(A->B) ~= t(B->A)) -- an independent, label-free accuracy proxy.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from dataset import parse_sgt, labels_by_shot

OUT = "/Users/aeggerth/GitHub/geo_test/out"
sens, meas = parse_sgt(f"{OUT}/picks_full_survey.sgt")
_, labs = labels_by_shot()
labshots = set(labs)              # sgt indices of manual shots
x = sens[:, 0]
S = meas[:, 0].astype(int); G = meas[:, 1].astype(int); T = meas[:, 2]; E = meas[:, 3]

print("=== format ===")
print(f"points={len(sens)}  measurements={len(meas)}")
print(f"index range s[{S.min()},{S.max()}] g[{G.min()},{G.max()}] (valid 1..{len(sens)})")
assert S.min() >= 1 and S.max() <= len(sens) and G.min() >= 1 and G.max() <= len(sens)
print(f"t(ms) min={T.min()*1e3:.1f} max={T.max()*1e3:.1f}  negative t: {(T<0).sum()}")
print(f"err(ms) min={E.min()*1e3:.2f} max={E.max()*1e3:.2f}  nonpos err: {(E<=0).sum()}")

# split auto vs manual measurement rows
is_man = np.isin(S, list(labshots))
print(f"manual rows={is_man.sum()} auto rows={(~is_man).sum()}")

def per_gather_stats(mask, tag):
    mono_ok = []; vel = []; npg = []
    for s in np.unique(S[mask]):
        sel = mask & (S == s)
        off = np.abs(x[G[sel] - 1] - x[s - 1]); t = T[sel]
        if len(t) < 8:
            continue
        o = np.argsort(off); t_s = t[o]; off_s = off[o]
        # monotonic fraction (first breaks should not decrease with offset)
        d = np.diff(t_s); mono_ok.append(np.mean(d >= -0.0015))   # allow 1.5ms noise
        good = off_s > 1
        vel.append(np.median(off_s[good] / np.maximum(t_s[good], 1e-3)))
        npg.append(len(t))
    print(f"[{tag}] gathers={len(npg)} picks/gather med={np.median(npg):.0f} "
          f"monotonic_frac med={np.median(mono_ok):.3f}  app.vel med={np.median(vel):.0f} m/s "
          f"[{np.percentile(vel,10):.0f}-{np.percentile(vel,90):.0f}]")

print("\n=== moveout / velocity ===")
per_gather_stats(is_man, "MANUAL")
per_gather_stats(~is_man, "AUTO  ")

print("\n=== reciprocity (label-free accuracy proxy) ===")
# map (s,g)->t ; find pairs where both (a,b) and (b,a) exist
d = {(int(s), int(g)): t for s, g, t in zip(S, G, T)}
recip = []
for (a, b), t1 in d.items():
    if a < b and (b, a) in d:
        recip.append(abs(t1 - d[(b, a)]) * 1e3)
if recip:
    recip = np.array(recip)
    print(f"reciprocal pairs={len(recip)}  |dt| med={np.median(recip):.2f}ms "
          f"mean={recip.mean():.2f}ms P90={np.percentile(recip,90):.2f}ms")
else:
    print("no reciprocal source/receiver pairs found")
print("\nOK: file parses, indices valid, gather moveout & reciprocity reported above.")
