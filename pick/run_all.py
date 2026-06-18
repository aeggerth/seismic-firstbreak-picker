"""Production pass: train ensemble on the 33 labelled gathers, pick the other 84,
gate ('fewer but correct'), and export a full-survey pyGIMLi .sgt.

Gating signals (a pick is kept only if all pass):
  - model confidence  (ensemble-mean peak height)
  - ensemble agreement (std of per-model onset positions <= AGREE_MS)
  - moveout consistency (robust t(|offset|) fit; outliers dropped)
Manual picks for shots 1-33 are kept verbatim (trusted ground truth).
"""
import os, sys, json, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from segy_io import read_gather
from dataset import (list_segy, labels_by_shot, PointBook, valid_trace_mask, parse_sgt)
from ml_pick import build_dataset, bandpass, window_of, UNet1D, target_curve, argmax_subsample, WIN, DEV
from train_cv import train_model, predict
from gate import robust_moveout_filter
from moveout import regularize_shot

OUT = "/Users/aeggerth/GitHub/geo_test/out"
N_MODELS = 3
CONF_THR = 0.60
AGREE_MS = 1.5
MIN_CONF_GATE = 0.60


def clean_rows(rows, labs, book):
    """Drop physically invalid picks (t<=0, err<=0) and gross per-gather moveout
    blunders (manual labels contain a few). Returns (clean_rows, stats)."""
    x = np.array([p[0] for p in book.xy])
    arr = np.array(rows, float)
    invalid = (arr[:, 2] <= 0) | (arr[:, 3] <= 0)
    keep = ~invalid
    blunder = np.zeros(len(arr), bool)
    for s in np.unique(arr[:, 0].astype(int)):
        sel = (arr[:, 0].astype(int) == s) & keep
        if sel.sum() < 8:
            continue
        off = np.abs(x[arr[sel, 1].astype(int) - 1] - x[s - 1]); t = arr[sel, 2]
        c = np.polyfit(off, t, 2); r = t - np.polyval(c, off)
        mad = np.median(np.abs(r - np.median(r))) + 1e-9
        bad = np.abs(r - np.median(r)) > 6 * mad
        idx = np.where(sel)[0][bad]; blunder[idx] = True
    keep &= ~blunder
    out = [tuple(rows[i]) for i in range(len(rows)) if keep[i]]
    return out, dict(invalid=int(invalid.sum()), blunder=int(blunder.sum()))


def train_ensemble(X, Yon, n=N_MODELS, epochs=55):
    models = []
    for s in range(n):
        torch.manual_seed(s); np.random.seed(s)
        t0 = time.time()
        m = train_model(X, Yon, epochs=epochs)
        models.append(m)
        print(f"  model {s+1}/{n} trained ({time.time()-t0:.0f}s)")
    return models


@torch.no_grad()
def ensemble_predict(models, Xw):
    """Xw (N,WIN) -> pos_mean, conf_mean, pos_std (samples)."""
    probs = []
    for m in models:
        m.eval(); out = []
        for s in range(0, len(Xw), 512):
            x = torch.from_numpy(Xw[s:s + 512]).unsqueeze(1).to(DEV)
            out.append(torch.sigmoid(m(x)).cpu().numpy())
        probs.append(np.concatenate(out))
    poss = np.stack([argmax_subsample(p)[0] for p in probs])      # (n, N)
    confs = np.stack([argmax_subsample(p)[1] for p in probs])     # (n, N)
    return poss.mean(0), confs.mean(0), poss.std(0)


def main():
    os.makedirs(OUT, exist_ok=True)
    print("building training set..."); X, Yon, SH, OFF = build_dataset()
    print(f"  {len(X)} labelled traces"); print("training ensemble on all 33 gathers...")
    models = train_ensemble(X, Yon)

    sens, labs = labels_by_shot(); book = PointBook(sens)
    rows = []                      # (s_idx, g_idx, t_s, err_s)
    stat = dict(manual=0, auto_kept=0, auto_rejected=0, gathers_labeled=0, gathers_auto=0)
    qc = []                        # per-pick QC for auto gathers

    for p in list_segy():
        g = read_gather(p); dt = g.dt_s
        s_idx = book.index(g.src_x[0])
        labeled = s_idx in labs
        vi = np.where(valid_trace_mask(g))[0]
        # manual shots: keep manual picks verbatim
        if labeled:
            man = labs[s_idx]
            for i in vi:
                gi = book.index(g.rec_x[i])
                if gi in man:
                    t, err = man[gi]
                    rows.append((s_idx, gi, t, err)); stat["manual"] += 1
            stat["gathers_labeled"] += 1
            continue
        # auto shots: ML pick + gate
        Xw = np.zeros((len(vi), WIN), np.float32); starts = np.zeros(len(vi), int)
        for j, i in enumerate(vi):
            xf = bandpass(g.data[i].astype(float) - g.data[i].mean(), dt)
            w, a = window_of(xf, dt, g.delay_ms[i] / 1000.0); Xw[j] = w; starts[j] = a
        pos, conf, pstd = ensemble_predict(models, Xw)
        onset = starts + pos
        t_s = g.delay_ms[vi] / 1000.0 + onset * dt
        signed_off = g.rec_x[vi] - g.src_x[0]
        off = np.abs(signed_off)
        # gates  (incl. physical validity: traveltime must be positive)
        keep = (conf >= CONF_THR) & (pstd <= AGREE_MS) & np.isfinite(t_s) & (t_s > 0)
        keep &= robust_moveout_filter(off, t_s, conf, min_conf=MIN_CONF_GATE)
        # per-shot moveout regularization: smooth, monotonic, physically-consistent curve
        t_reg = t_s.copy()
        if keep.sum() >= 8:
            ts, keep_sm = regularize_shot(signed_off[keep], t_s[keep], conf[keep])
            idx = np.where(keep)[0]
            t_reg[idx] = ts
            keep[idx] = keep_sm
        for j, i in enumerate(vi):
            gi = book.index(g.rec_x[i])
            if keep[j]:
                err = max(0.5e-3, 0.05 * t_reg[j] * (1.0 + (1.0 - conf[j])))
                rows.append((s_idx, gi, float(t_reg[j]), float(err))); stat["auto_kept"] += 1
            else:
                stat["auto_rejected"] += 1
            qc.append((s_idx, gi, off[j], float(t_reg[j]), float(conf[j]), float(pstd[j]), int(keep[j])))
        stat["gathers_auto"] += 1

    # --- final clean for inversion-readiness: drop physically invalid + manual blunders ---
    rows, clean_stat = clean_rows(rows, labs, book)
    print(f"\nfinal clean: removed {clean_stat['invalid']} invalid (t<=0 or err<=0), "
          f"{clean_stat['blunder']} manual moveout blunders")

    book.write_sgt(f"{OUT}/picks_full_survey.sgt", rows)
    # auto-only file (shots 34-117)
    auto_rows = [r for r in rows if r[0] not in labs]
    book.write_sgt(f"{OUT}/auto_picks_unlabeled.sgt", auto_rows)
    import csv
    with open(f"{OUT}/qc_auto_picks.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["s", "g", "offset_m", "t_s", "conf", "ens_std_ms", "kept"])
        w.writerows(qc)

    kept = stat["auto_kept"]; rej = stat["auto_rejected"]
    print(f"\n=== summary ===")
    print(f"labeled gathers: {stat['gathers_labeled']}  (manual picks kept: {stat['manual']})")
    print(f"auto gathers:    {stat['gathers_auto']}")
    print(f"auto picks kept: {kept}  rejected: {rej}  keep-rate: {kept/(kept+rej)*100:.1f}%")
    print(f"total measurements in .sgt: {len(rows)}  points: {len(book.xy)}")
    print(f"wrote -> {OUT}/picks_full_survey.sgt")
    print(f"        {OUT}/auto_picks_unlabeled.sgt")
    print(f"        {OUT}/qc_auto_picks.csv")
    json.dump(stat, open(f"{OUT}/run_summary.json", "w"), indent=2)


if __name__ == "__main__":
    main()
