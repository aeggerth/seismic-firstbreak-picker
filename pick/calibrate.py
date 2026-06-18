"""Calibrate & validate the picker against the 33 manual gathers.

Honest evaluation: shots split into TRAIN (tune params) and TEST (report). Residual =
auto_pick - manual_pick (seconds). Manual blunders are flagged (gross moveout outliers)
and excluded from accuracy stats but counted separately.
"""
import json, os, sys, itertools
from dataclasses import asdict
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from segy_io import read_gather
from dataset import list_segy, labels_by_shot, PointBook, valid_trace_mask
from picker import PickParams, pick_trace
from gate import robust_moveout_filter

TOL_MS = 2.0  # accuracy tolerance


def build_eval_cache():
    """Read every gather that has manual labels; cache traces+geometry+manual picks."""
    sens, labs = labels_by_shot()
    book = PointBook(sens)
    cache = []  # list of dict per gather
    for p in list_segy():
        g = read_gather(p)
        s_idx = book.index(g.src_x[0])
        if s_idx not in labs:
            continue
        man = labs[s_idx]
        m = valid_trace_mask(g)
        rows = []
        for i in np.where(m)[0]:
            g_idx = book.index(g.rec_x[i])
            if g_idx in man:
                rows.append((i, g_idx, abs(g.rec_x[i] - g.src_x[0]), *man[g_idx]))
        if rows:
            cache.append(dict(g=g, s_idx=s_idx, rows=rows))
    return cache, book


def eval_params(cache, p: PickParams):
    """Return per-trace arrays across all cached gathers."""
    R, C, O, ACC, SH = [], [], [], [], []
    for ent in cache:
        g = ent["g"]; dt = g.dt_s
        offs, ts, confs, idxs, man_ts = [], [], [], [], []
        for (i, g_idx, off, t_man, err) in ent["rows"]:
            delay_s = g.delay_ms[i] / 1000.0
            res = pick_trace(g.data[i], dt, delay_s, off, p)
            offs.append(off); man_ts.append(t_man)
            if res is None:
                ts.append(np.nan); confs.append(0.0)
            else:
                ts.append(res["t_s"]); confs.append(res["conf"])
        offs = np.array(offs); ts = np.array(ts); confs = np.array(confs); man_ts = np.array(man_ts)
        keep = robust_moveout_filter(offs, ts, confs, min_conf=p_min_conf)
        for j in range(len(offs)):
            R.append(ts[j] - man_ts[j]); C.append(confs[j])
            O.append(offs[j]); ACC.append(bool(keep[j])); SH.append(ent["s_idx"])
    return (np.array(R), np.array(C), np.array(O), np.array(ACC, bool), np.array(SH))


def flag_manual_blunders(cache):
    """Manual picks that deviate grossly from their own gather moveout."""
    bad = 0; tot = 0
    for ent in cache:
        off = np.array([r[2] for r in ent["rows"]])
        t = np.array([r[3] for r in ent["rows"]])
        tot += len(t)
        if len(t) < 8:
            continue
        c = np.polyfit(off, t, 2); resid = t - np.polyval(c, off)
        mad = np.median(np.abs(resid - np.median(resid))) + 1e-9
        bad += int(np.sum(np.abs(resid - np.median(resid)) > 6 * mad))
    return bad, tot


def stats(R, ACC, label):
    a = ACC & np.isfinite(R)
    if a.sum() == 0:
        print(f"  [{label}] no accepted picks"); return
    res_ms = R[a] * 1e3
    within = np.mean(np.abs(res_ms) <= TOL_MS) * 100
    print(f"  [{label}] accepted={a.sum()} cover={a.sum()/len(R)*100:4.1f}%  "
          f"med={np.median(res_ms):+.2f}ms  MAD={np.median(np.abs(res_ms-np.median(res_ms))):.2f}ms  "
          f"P90|r|={np.percentile(np.abs(res_ms),90):.2f}ms  within±{TOL_MS:g}ms={within:4.1f}%")


# module-level so eval_params sees it during grid search
p_min_conf = 0.15

if __name__ == "__main__":
    cache, book = build_eval_cache()
    nshots = len({e["s_idx"] for e in cache})
    ntr = sum(len(e["rows"]) for e in cache)
    print(f"labeled gathers={len(cache)} shots={nshots} matched traces={ntr}")
    bad, tot = flag_manual_blunders(cache)
    print(f"manual blunders (gross moveout outliers): {bad}/{tot} ({bad/tot*100:.2f}%)")

    shots = sorted({e["s_idx"] for e in cache})
    train_sh = set(shots[::2]); test_sh = set(shots[1::2])

    grid = dict(stalta_thr=[3.0, 4.0, 6.0], lta_ms=[25.0, 40.0],
                sta_ms=[3.0, 5.0], min_snr=[3.0, 5.0])
    keys = list(grid)
    best = None
    for combo in itertools.product(*[grid[k] for k in keys]):
        p = PickParams(**dict(zip(keys, combo)))
        p.min_stalta = p.stalta_thr
        R, C, O, ACC, SH = eval_params(cache, p)
        tr = np.isin(SH, list(train_sh))
        a = ACC & tr & np.isfinite(R)
        if a.sum() < 50:
            continue
        res = np.abs(R[a]) * 1e3
        p90 = np.percentile(res, 90); cover = a.sum() / tr.sum()
        # objective: maximize coverage subject to P90<=TOL; penalize otherwise
        score = cover - 10 * max(0, p90 - TOL_MS)
        if best is None or score > best[0]:
            best = (score, combo, p)
    _, combo, p = best
    print("\nchosen params:", dict(zip(keys, combo)))
    R, C, O, ACC, SH = eval_params(cache, p)
    stats(R, ACC & np.isin(SH, list(train_sh)), "TRAIN")
    stats(R, ACC & np.isin(SH, list(test_sh)), "TEST ")
    stats(R, ACC, "ALL  ")
    out = dict(params=asdict(p), min_conf=p_min_conf, tol_ms=TOL_MS)
    json.dump(out, open(f"{os.path.dirname(__file__)}/params.json", "w"), indent=2)
    print("\nsaved -> pick/params.json")
