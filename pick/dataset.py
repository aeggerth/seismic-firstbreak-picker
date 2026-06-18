"""Survey geometry + label handling tying SEG-Y gathers to the pyGIMLi .sgt point list."""
from __future__ import annotations
import glob, os
import numpy as np
from segy_io import read_gather

ROOT = "/Users/aeggerth/GitHub/geo_test"
SEGY_DIR = f"{ROOT}/stacked_segy_groups_of_3"
SGT_LABELS = f"{ROOT}/3D_Picking_1-33.sgt"
COORD_TOL = 0.05  # m, max mismatch to consider two points identical


def list_segy():
    return sorted(glob.glob(f"{SEGY_DIR}/*.segy"))


def parse_sgt(path):
    lines = open(path).read().splitlines()
    nsens = int(lines[0].split()[0])
    sens = np.array([list(map(float, lines[2 + i].split())) for i in range(nsens)])
    mstart = 2 + nsens + 2
    meas = np.array([lines[mstart + i].split() for i in range(len(lines) - mstart)
                     if lines[mstart + i].strip()], float)
    return sens, meas  # sens (n,2) x y ; meas (m,4) s g t err  (1-based s,g)


def labels_by_shot(path=SGT_LABELS):
    """Return {sgt_shot_index: {geophone_index: (t_s, err_s)}} and the point list."""
    sens, meas = parse_sgt(path)
    out = {}
    for s, g, t, err in meas:
        out.setdefault(int(s), {})[int(g)] = (float(t), float(err))
    return sens, out


class PointBook:
    """Assigns a stable 1-based point index to every unique (x,y) in the survey,
    seeded from the manual .sgt so existing indices/picks stay valid."""
    def __init__(self, seed_xy):
        self.xy = [tuple(np.round(p, 3)) for p in seed_xy]   # 0-based list
        self._x = np.array([p[0] for p in self.xy])

    def index(self, x, y=0.0):
        if len(self._x):
            j = int(np.argmin(np.abs(self._x - x)))
            if abs(self._x[j] - x) <= COORD_TOL:
                return j + 1
        self.xy.append((round(float(x), 3), round(float(y), 3)))
        self._x = np.array([p[0] for p in self.xy])
        return len(self.xy)

    def write_sgt(self, path, rows):
        """rows: iterable of (s_idx, g_idx, t_s, err_s)."""
        with open(path, "w") as f:
            f.write(f"{len(self.xy)} # shot/geophone points\n# x\ty\n")
            for x, y in self.xy:
                f.write(f"{x}\t{y}\n")
            f.write(f"{len(rows)} # measurements\n# s\tg\tt\terr\n")
            for s, g, t, err in rows:
                f.write(f"{int(s)}\t{int(g)}\t{t:.5f}\t{err:.5f}\n")


def valid_trace_mask(g):
    """Exclude dead/reference traces (rec_x==0 placeholder, zero/NaN data)."""
    m = (g.rec_x > 1.0) & np.isfinite(g.rec_x)
    energy = np.sum(g.data ** 2, axis=1)
    m &= energy > 0
    return m
