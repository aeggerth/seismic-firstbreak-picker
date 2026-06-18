"""Pyckster-style rendering of the picks: shot gathers with first-break overlay,
plus the survey traveltime-offset curves (manual vs auto)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from segy_io import read_gather
from dataset import list_segy, labels_by_shot, PointBook, valid_trace_mask, parse_sgt
from ml_pick import bandpass

OUT = "/Users/aeggerth/GitHub/geo_test/out"
os.makedirs(OUT, exist_ok=True)
sens, labs = labels_by_shot(); book = PointBook(sens)
# full picks
psens, pmeas = parse_sgt(f"{OUT}/picks_full_survey.sgt")
px = psens[:, 0]
picks = {}
for s, g, t, e in pmeas:
    picks.setdefault(int(s), {})[int(g)] = t


def agc(d, w=60):
    """trace-wise automatic gain for display."""
    out = np.empty_like(d)
    for i in range(d.shape[0]):
        env = np.convolve(np.abs(d[i]), np.ones(w) / w, mode="same") + 1e-9
        out[i] = d[i] / env
    return out


def plot_gather(path, title, fname):
    g = read_gather(path); dt = g.dt_s
    s_idx = book.index(g.src_x[0])
    vi = np.where(valid_trace_mask(g))[0]
    off = g.rec_x[vi] - g.src_x[0]
    order = np.argsort(off)
    vi = vi[order]; off = off[order]
    D = np.array([bandpass(g.data[i].astype(float) - g.data[i].mean(), dt) for i in vi])
    Dg = agc(D)
    t0 = g.delay_ms[vi[0]] / 1000.0
    times = t0 + np.arange(g.ns) * dt
    # pick times for this shot
    pk = picks.get(s_idx, {})
    pt = []
    for i in vi:
        gi = book.index(g.rec_x[i]); pt.append(pk.get(gi, np.nan))
    pt = np.array(pt) * 1e3  # ms

    fig, ax = plt.subplots(figsize=(11, 6))
    ext = [off.min(), off.max(), times[-1] * 1e3, times[0] * 1e3]
    ax.imshow(Dg.T, aspect="auto", cmap="gray_r", extent=ext, vmin=-3, vmax=3, interpolation="bilinear")
    ax.plot(off, pt, ".", color="red", ms=4, label="first-break pick")
    ax.set_ylim(120, -20)
    ax.set_xlabel("offset (m)"); ax.set_ylabel("time (ms)")
    ax.set_title(title); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(fname, dpi=110); plt.close(fig)
    print("wrote", fname, "picks:", np.isfinite(pt).sum(), "/", len(vi))


def plot_traveltime_curves(fname):
    fig, ax = plt.subplots(figsize=(11, 6))
    for s, gg in picks.items():
        g_ids = np.array(list(gg)); t = np.array([gg[k] for k in g_ids]) * 1e3
        offs = np.abs(px[g_ids - 1] - px[s - 1])
        manual = s in labs
        ax.plot(offs, t, ".", ms=2.2,
                color=("#1f77b4" if manual else "#d62728"), alpha=0.35)
    ax.plot([], [], ".", color="#1f77b4", label="manual (shots 1-33)")
    ax.plot([], [], ".", color="#d62728", label="auto (shots 34-117)")
    ax.set_xlabel("offset (m)"); ax.set_ylabel("traveltime (ms)")
    ax.set_title("Survey first-break traveltimes  (manual vs auto)")
    ax.set_ylim(0, 90); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fname, dpi=110); plt.close(fig)
    print("wrote", fname)


if __name__ == "__main__":
    files = list_segy()
    # a manual-labelled gather and an auto-picked gather
    labeled = files[0]
    auto = files[80]
    plot_gather(labeled, "Shot gather (manual-labelled) + first breaks", f"{OUT}/fig_gather_manual.png")
    plot_gather(auto, "Shot gather (auto-picked) + first breaks", f"{OUT}/fig_gather_auto.png")
    plot_traveltime_curves(f"{OUT}/fig_traveltimes.png")
