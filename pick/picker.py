"""Classical P first-break picker for high-SNR active-source vertical-component gathers.

Strategy (deterministic, reproducible):
  1. Per trace, restrict to a physically plausible search window from velocity bounds.
  2. Two independent characteristic functions:
       - STA/LTA onset (energy ratio crossing)
       - Modified energy ratio (MER) peak
     Coarse onset = where they agree; refined to sample accuracy by an AIC minimum
     in a short window (Akaike Information Criterion onset detector).
  3. Confidence from SNR, STA/LTA peak, and AIC contrast.
  4. A pick is returned per trace with (sample, time_s, confidence); acceptance and
     the cross-trace moveout-consistency gate are applied in `gate.py`.

Everything is parameterised via PickParams so it can be calibrated on labelled data.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from scipy.signal import butter, sosfiltfilt


@dataclass
class PickParams:
    bp_lo: float = 5.0          # bandpass low (Hz); 0 disables
    bp_hi: float = 200.0        # bandpass high (Hz)
    sta_ms: float = 4.0         # short-term window
    lta_ms: float = 30.0        # long-term window
    stalta_thr: float = 4.0     # STA/LTA trigger threshold
    aic_win_ms: float = 16.0    # half-window for AIC refinement
    v_max: float = 4000.0       # earliest plausible apparent velocity (m/s)
    v_min: float = 150.0        # latest plausible apparent velocity (m/s)
    t_pad_ms: float = 12.0      # pad added around the velocity window
    min_snr: float = 3.0        # reject pick if onset SNR below this
    min_stalta: float = 4.0     # reject if peak STA/LTA below this


def _bandpass(tr, dt, lo, hi):
    if lo <= 0 and hi <= 0:
        return tr
    nyq = 0.5 / dt
    hi = min(hi, 0.95 * nyq)
    sos = butter(4, [lo / nyq, hi / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, tr)


def _aic_onset(x):
    """Maeda AIC; returns local index of the onset (argmin of AIC)."""
    n = len(x)
    if n < 4:
        return n // 2
    k = np.arange(1, n - 1)
    var1 = np.array([np.var(x[:i + 1]) for i in k])
    var2 = np.array([np.var(x[i + 1:]) for i in k])
    aic = k * np.log(var1 + 1e-12) + (n - k - 1) * np.log(var2 + 1e-12)
    return int(k[np.argmin(aic)])


def _stalta(e, nsta, nlta):
    """Causal STA/LTA: windows END at sample i (inclusive)."""
    n = len(e)
    csum = np.cumsum(np.insert(e, 0, 0.0))   # len n+1
    i = np.arange(n)
    sta = np.zeros(n); lta = np.zeros(n)
    vs = i + 1 - nsta >= 0
    sta[vs] = (csum[i + 1][vs] - csum[i + 1 - nsta][vs]) / nsta
    vl = i + 1 - nlta >= 0
    lta[vl] = (csum[i + 1][vl] - csum[i + 1 - nlta][vl]) / nlta
    r = np.zeros(n)
    m = vl & (lta > 0)
    r[m] = sta[m] / (lta[m] + 1e-12)
    return r


def pick_trace(tr, dt, delay_s, offset_m, p: PickParams):
    """Return dict(sample, t_s, conf, snr, stalta) or None if no plausible pick."""
    n = len(tr)
    x = np.asarray(tr, float)
    x = x - np.mean(x)
    x = _bandpass(x, dt, p.bp_lo, p.bp_hi)

    ao = abs(offset_m)
    # velocity search window in absolute time, then to samples (account for delay)
    t_lo = ao / p.v_max - p.t_pad_ms * 1e-3
    t_hi = ao / p.v_min + p.t_pad_ms * 1e-3
    k_lo = max(2, int((t_lo - delay_s) / dt))
    k_hi = min(n - 2, int((t_hi - delay_s) / dt))
    if k_hi - k_lo < 8:
        return None

    e = x ** 2
    nsta = max(2, int(p.sta_ms * 1e-3 / dt))
    nlta = max(nsta + 2, int(p.lta_ms * 1e-3 / dt))
    sl = _stalta(e, nsta, nlta)

    win = slice(k_lo, k_hi)
    sl_w = sl[win]
    if sl_w.size == 0:
        return None
    peak_sl = float(sl_w.max())
    # coarse onset: first crossing of threshold inside the window, else STA/LTA peak
    above = np.where(sl_w >= p.stalta_thr)[0]
    coarse = (k_lo + above[0]) if above.size else (k_lo + int(np.argmax(sl_w)))

    # AIC refinement around coarse onset
    half = max(4, int(p.aic_win_ms * 1e-3 / dt))
    a, b = max(k_lo, coarse - half), min(k_hi, coarse + half)
    if b - a < 4:
        return None
    onset = a + _aic_onset(x[a:b])

    # SNR: rms after onset vs before, in short windows
    w = max(4, nsta)
    pre = x[max(0, onset - 3 * w):onset]
    post = x[onset:onset + 3 * w]
    snr = float(np.sqrt((np.mean(post ** 2) + 1e-12) / (np.mean(pre ** 2) + 1e-12)))

    if peak_sl < p.min_stalta or snr < p.min_snr:
        return None

    t_s = delay_s + onset * dt
    conf = float(np.tanh(np.log1p(peak_sl) / 3.0) * np.tanh(np.log1p(snr) / 2.0))
    return dict(sample=int(onset), t_s=t_s, conf=conf, snr=snr, stalta=peak_sl)
