"""Moveout-consistency gate: 'fewer but correct'.

Given per-trace picks for one gather (offsets, times, confidences), keep only picks
that (a) clear a confidence floor and (b) lie close to a robust local moveout trend
t(|offset|). First breaks form a smooth, monotone-ish traveltime curve; outliers
(cycle skips, noise triggers, manual-style blunders) deviate and are dropped.
"""
from __future__ import annotations
import numpy as np


def robust_moveout_filter(off_abs, t, conf, *, min_conf, mad_k=3.0, deg=2,
                          min_keep=6, iters=3):
    """Return boolean mask of accepted picks."""
    off_abs = np.asarray(off_abs, float)
    t = np.asarray(t, float)
    conf = np.asarray(conf, float)
    keep = (conf >= min_conf) & np.isfinite(t)
    if keep.sum() < min_keep:
        return keep & False  # not enough to establish a trend -> reject all

    idx = np.argsort(off_abs)
    for _ in range(iters):
        k = keep.copy()
        if k.sum() < min_keep:
            break
        # robust polynomial fit on currently-kept picks
        d = min(deg, max(1, k.sum() // 4))
        c = np.polyfit(off_abs[k], t[k], d)
        pred = np.polyval(c, off_abs)
        resid = t - pred
        mad = np.median(np.abs(resid[k] - np.median(resid[k]))) + 1e-9
        newkeep = keep & (np.abs(resid - np.median(resid[k])) <= mad_k * mad)
        if newkeep.sum() == keep.sum():
            keep = newkeep
            break
        keep = newkeep
    # contract: if the trend can't be supported by enough picks, reject all
    if keep.sum() < min_keep:
        return keep & False
    return keep
