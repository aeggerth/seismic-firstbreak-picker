"""Leave-shots-out cross-validation of the U-Net picker -> honest accuracy on unseen shots."""
import os, sys, time
import numpy as np
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from ml_pick import (build_dataset, target_curve, UNet1D, augment,
                     argmax_subsample, WIN, DEV)

torch.manual_seed(0); np.random.seed(0)


def train_model(Xtr, Ytr, epochs=60, bs=128, lr=2e-3):
    model = UNet1D().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.BCEWithLogitsLoss()
    N = len(Xtr)
    for ep in range(epochs):
        model.train(); idx = np.random.permutation(N)
        for s in range(0, N, bs):
            b = idx[s:s + bs]
            xa, ya = augment(Xtr[b], Ytr[b])
            if len(xa) < 4:
                continue
            x = torch.from_numpy(xa).unsqueeze(1).to(DEV)
            y = torch.from_numpy(target_curve(ya)).to(DEV)
            opt.zero_grad(); out = model(x); loss = lossf(out, y)
            loss.backward(); opt.step()
        sched.step()
    return model


@torch.no_grad()
def predict(model, X):
    model.eval()
    out = []
    for s in range(0, len(X), 512):
        x = torch.from_numpy(X[s:s + 512]).unsqueeze(1).to(DEV)
        out.append(torch.sigmoid(model(x)).cpu().numpy())
    prob = np.concatenate(out)
    return argmax_subsample(prob)   # pos (samples in window), confidence


if __name__ == "__main__":
    X, Yon, SH, OFF = build_dataset()
    shots = np.array(sorted(set(SH)))
    print(f"dataset: {len(X)} traces, {len(shots)} shots, WIN={WIN}, dev={DEV}")
    K = 5
    folds = np.array_split(np.random.permutation(shots), K)
    all_res, all_conf = [], []
    t0 = time.time()
    for f, val_shots in enumerate(folds):
        tr = ~np.isin(SH, val_shots); va = np.isin(SH, val_shots)
        model = train_model(X[tr], Yon[tr])
        pos, conf = predict(model, X[va])
        res = (pos - Yon[va])      # samples == ms (dt=1ms)
        all_res.append(res); all_conf.append(conf)
        med = np.median(res); mad = np.median(np.abs(res - med))
        print(f"  fold {f+1}/{K}: val_shots={len(val_shots)} n={va.sum():4d} "
              f"med={med:+.2f}ms MAD={mad:.2f}ms w1={np.mean(np.abs(res)<=1)*100:4.1f}% "
              f"w2={np.mean(np.abs(res)<=2)*100:4.1f}%")
    res = np.concatenate(all_res); conf = np.concatenate(all_conf)
    print(f"\nCV ALL: n={len(res)} med={np.median(res):+.2f}ms MAD={np.median(np.abs(res-np.median(res))):.2f}ms "
          f"w1={np.mean(np.abs(res)<=1)*100:.1f}% w2={np.mean(np.abs(res)<=2)*100:.1f}% "
          f"P90|r|={np.percentile(np.abs(res),90):.2f}ms  ({time.time()-t0:.0f}s)")
    # confidence-gated accuracy: 'fewer but correct'
    print("\nfewer-but-correct (gate on model confidence):")
    for q in [0.0, 0.3, 0.5, 0.7]:
        thr = np.quantile(conf, q); m = conf >= thr
        print(f"  conf>={thr:.2f}: keep={m.mean()*100:4.0f}%  MAD={np.median(np.abs(res[m]-np.median(res[m]))):.2f}ms "
              f"w2={np.mean(np.abs(res[m])<=2)*100:4.1f}%  w3={np.mean(np.abs(res[m])<=3)*100:4.1f}%")
