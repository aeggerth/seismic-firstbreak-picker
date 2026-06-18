"""Supervised first-break picker: 1D U-Net regressing an onset-probability bump.

Trains on the 33 manually-picked gathers to learn the human first-break convention.
Window = WIN samples starting just before source-time (offset-invariant; the search
region where all real first breaks lie). Target = Gaussian bump at the manual onset.
Inference: argmax of the probability curve (parabolic sub-sample refinement); peak
height = confidence, consumed by the moveout gate for 'fewer but correct'.
"""
from __future__ import annotations
import os, sys, math
import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, os.path.dirname(__file__))
from segy_io import read_gather
from dataset import list_segy, labels_by_shot, PointBook, valid_trace_mask

WIN = 256            # samples in the analysis window
PRE = 8              # samples before source-time (t=0) where the window starts
SIGMA = 2.0          # target bump width (samples)
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def bandpass(x, dt, lo=5.0, hi=200.0):
    nyq = 0.5 / dt
    sos = butter(4, [lo / nyq, min(hi, 0.95 * nyq) / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def window_of(trace, dt, delay_s):
    """Return (win_signal[WIN], win_start_sample). Normalised to unit std."""
    n0 = int(round((0.0 - delay_s) / dt))          # sample at source time
    a = max(0, n0 - PRE)
    seg = trace[a:a + WIN]
    if len(seg) < WIN:
        seg = np.pad(seg, (0, WIN - len(seg)))
    s = seg.std() + 1e-9
    return (seg / s).astype(np.float32), a


def build_dataset():
    """Return X (N,WIN), Y_onset (N,) onset pos in window, SH (N,) shot id, OFF (N,)."""
    sens, labs = labels_by_shot(); book = PointBook(sens)
    X, Yon, SH, OFF = [], [], [], []
    for p in list_segy():
        g = read_gather(p); s_idx = book.index(g.src_x[0])
        if s_idx not in labs:
            continue
        man = labs[s_idx]; dt = g.dt_s
        for i in np.where(valid_trace_mask(g))[0]:
            gi = book.index(g.rec_x[i])
            if gi not in man:
                continue
            t_man, err = man[gi]
            xf = bandpass(g.data[i].astype(float) - g.data[i].mean(), dt)
            w, a = window_of(xf, dt, g.delay_ms[i] / 1000.0)
            onset = (t_man - g.delay_ms[i] / 1000.0) / dt - a   # onset pos within window
            if not (2 < onset < WIN - 2):
                continue
            X.append(w); Yon.append(onset); SH.append(s_idx)
            OFF.append(abs(g.rec_x[i] - g.src_x[0]))
    return (np.array(X, np.float32), np.array(Yon, np.float32),
            np.array(SH, int), np.array(OFF, np.float32))


def target_curve(onsets):
    k = np.arange(WIN)[None, :]
    return np.exp(-0.5 * ((k - onsets[:, None]) / SIGMA) ** 2).astype(np.float32)


class UNet1D(nn.Module):
    def __init__(self, ch=16):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU(),
                                 nn.Conv1d(o, o, 7, padding=3), nn.BatchNorm1d(o), nn.ReLU())
        self.e1 = block(1, ch); self.e2 = block(ch, ch * 2); self.e3 = block(ch * 2, ch * 4)
        self.pool = nn.MaxPool1d(2)
        self.b = block(ch * 4, ch * 8)
        self.u3 = nn.ConvTranspose1d(ch * 8, ch * 4, 2, 2); self.d3 = block(ch * 8, ch * 4)
        self.u2 = nn.ConvTranspose1d(ch * 4, ch * 2, 2, 2); self.d2 = block(ch * 4, ch * 2)
        self.u1 = nn.ConvTranspose1d(ch * 2, ch, 2, 2); self.d1 = block(ch * 2, ch)
        self.out = nn.Conv1d(ch, 1, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(self.pool(e1)); e3 = self.e3(self.pool(e2))
        b = self.b(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1).squeeze(1)         # logits (B, WIN)


def augment(x, y):
    """Random shift, polarity, gain, additive noise. x:(B,WIN) y:(B,) onset pos."""
    B = x.shape[0]
    sh = np.random.randint(-20, 21, B)
    out = np.zeros_like(x); yo = y.copy()
    for i in range(B):
        out[i] = np.roll(x[i], sh[i]); yo[i] = y[i] + sh[i]
    pol = np.random.choice([-1, 1], B)[:, None]
    gain = np.random.uniform(0.7, 1.4, B)[:, None]
    out = out * pol * gain + np.random.normal(0, 0.05, out.shape).astype(np.float32)
    ok = (yo > 2) & (yo < WIN - 2)
    return out[ok].astype(np.float32), yo[ok].astype(np.float32)


def argmax_subsample(prob):
    """Parabolic interpolation of the peak for each row (B,WIN) -> float positions."""
    k = np.argmax(prob, axis=1)
    pos = k.astype(float)
    for i, ki in enumerate(k):
        if 0 < ki < prob.shape[1] - 1:
            yl, yc, yr = prob[i, ki - 1], prob[i, ki], prob[i, ki + 1]
            d = yl - 2 * yc + yr
            if abs(d) > 1e-9:
                pos[i] = ki + 0.5 * (yl - yr) / d
    return pos, prob[np.arange(len(k)), k]
