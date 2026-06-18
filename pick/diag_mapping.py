import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from collections import Counter
from segy_io import read_gather
from dataset import list_segy, labels_by_shot, PointBook, valid_trace_mask

sens, labs = labels_by_shot(); book = PointBook(sens)

g = read_gather(list_segy()[0])
m = valid_trace_mask(g)
rx = g.rec_x[m]
print("valid traces:", m.sum())
print("unique rec_x:", len(np.unique(np.round(rx,3))), "of", len(rx))
# how many traces map to each sgt geophone index
gidx = [book.index(x) for x in rx]
c = Counter(gidx)
dups = {k:v for k,v in c.items() if v>1}
print("geophone indices hit by >1 trace:", len(dups), "example:", dict(list(dups.items())[:5]))
print("rec_x sorted sample:", np.sort(np.unique(np.round(rx,3)))[:10])
print("min spacing between unique rec_x:", np.min(np.diff(np.sort(np.unique(np.round(rx,3))))))
# offset distribution
off = np.sort(np.abs(rx - g.src_x[0]))
print("offsets: min %.2f max %.2f  n=%d"%(off.min(),off.max(),len(off)))
print("offset diffs head:", np.round(np.diff(off)[:15],2))
