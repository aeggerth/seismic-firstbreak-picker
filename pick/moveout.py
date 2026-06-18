"""Per-shot moveout regularization: turn jittery independent picks into a smooth,
physically-consistent first-break traveltime curve.

First arrivals must increase smoothly and monotonically with distance from the source.
Independent per-trace picks snap to the 1 ms grid and zig-zag between neighbours. We:
  1. split a shot's picks into the two source-to-receiver branches (signed offset),
  2. robust confidence-weighted LOESS in |offset| (local linear, bisquare reweighting),
  3. enforce monotonic increase with |offset| (isotonic via cumulative max),
giving a smooth curve that follows the real trend (incl. refraction crossovers) but
removes sub-sample picking noise. Picks far from the smooth curve are dropped.
"""
from __future__ import annotations
import numpy as np


def _loess(x, y, w, frac=0.22, iters=2):
    n = len(x)
    if n < 4:
        return y.copy()
    k = max(3, int(frac * n))
    yhat = y.copy(); rw = np.ones(n)
    for _ in range(iters + 1):
        for i in range(n):
            d = np.abs(x - x[i]); idx = np.argsort(d)[:k]
            dmax = d[idx].max() + 1e-9
            u = d[idx] / dmax; tri = (1 - u ** 3) ** 3
            ww = tri * w[idx] * rw[idx]
            sw = ww.sum()
            if sw <= 1e-9:
                yhat[i] = y[i]; continue
            xb = np.sum(ww * x[idx]) / sw; yb = np.sum(ww * y[idx]) / sw
            sxx = np.sum(ww * (x[idx] - xb) ** 2)
            if sxx < 1e-12:
                yhat[i] = yb
            else:
                b = np.sum(ww * (x[idx] - xb) * (y[idx] - yb)) / sxx
                yhat[i] = yb + b * (x[i] - xb)
        resid = y - yhat
        mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
        rw = np.clip(1 - (resid / (6 * mad)) ** 2, 0, 1) ** 2
    return yhat


def _branch(absr, t, w):
    """smooth + monotonic for one branch; returns smoothed t aligned to input order."""
    o = np.argsort(absr)
    xs, ys, ws = absr[o], t[o], w[o]
    ys_s = _loess(xs, ys, ws)
    ys_s = np.maximum.accumulate(ys_s)        # enforce monotonic increase with offset
    out = np.empty_like(t); out[o] = ys_s
    return out


def regularize_shot(signed_off, t, conf, reject_ms=4.0):
    """Return (t_smooth, keep_mask). signed_off, t (s), conf in arrays of equal length."""
    t = np.asarray(t, float); r = np.asarray(signed_off, float); w = np.asarray(conf, float)
    ts = t.copy()
    for side in (r < 0, r >= 0):
        if side.sum() >= 4:
            ts[side] = _branch(np.abs(r[side]), t[side], w[side])
    # drop picks that disagree with the smooth curve beyond tolerance
    keep = np.abs(t - ts) <= reject_ms * 1e-3
    return ts, keep
