"""Lean SEG-Y reader for Stryde source gathers (SEGY rev1, IEEE float, big-endian).

Reads only what the picking pipeline needs: trace samples + geometry from both
standard and the dataset's custom trace-header byte locations (documented in the
textual header):
  Byte 169-176  Source GPS Time (f8)
  Byte 177-180  Receiver Line (f4)
  Byte 181-184  Receiver Point (f4)
  Byte 185-188  Receiver Index (i4)
  Byte 189-192  Source Line (f4)
  Byte 193-196  Source Point (f4)
  Byte 197-200  Source Index (i4)
"""
from __future__ import annotations
import struct
from dataclasses import dataclass
import numpy as np

TEXT_HDR = 3200
BIN_HDR = 400
TRACE_HDR = 240


@dataclass
class Gather:
    path: str
    dt_s: float                # sample interval, seconds
    ns: int                    # samples per trace
    delay_ms: np.ndarray       # (ntr,) recording delay of first sample, ms
    src_x: np.ndarray          # (ntr,) source easting (standard sx*scalco)
    src_pt: np.ndarray         # (ntr,) source point (custom f4)
    rec_x: np.ndarray          # (ntr,) receiver easting (standard gx*scalco)
    rec_pt: np.ndarray         # (ntr,) receiver point (custom f4)
    offset: np.ndarray         # (ntr,) signed offset, header units
    data: np.ndarray           # (ntr, ns) float32

    @property
    def ntr(self) -> int:
        return self.data.shape[0]


def _scalco(v: int) -> float:
    if v == 0:
        return 1.0
    return float(v) if v > 0 else 1.0 / float(-v)


def read_gather(path: str) -> Gather:
    with open(path, "rb") as fh:
        raw = fh.read()
    bh = raw[TEXT_HDR:TEXT_HDR + BIN_HDR]
    ns = struct.unpack(">H", bh[20:22])[0]
    dt = struct.unpack(">H", bh[16:18])[0]            # microseconds
    fmt = struct.unpack(">h", bh[24:26])[0]
    if fmt != 5:
        raise ValueError(f"{path}: expected IEEE float (fmt 5), got {fmt}")
    trace_bytes = TRACE_HDR + ns * 4
    body = raw[TEXT_HDR + BIN_HDR:]
    ntr = len(body) // trace_bytes

    delay = np.empty(ntr, np.float64)
    sx = np.empty(ntr, np.float64); gx = np.empty(ntr, np.float64)
    spt = np.empty(ntr, np.float64); rpt = np.empty(ntr, np.float64)
    off = np.empty(ntr, np.float64)
    data = np.empty((ntr, ns), np.float32)

    for i in range(ntr):
        h = body[i * trace_bytes:i * trace_bytes + TRACE_HDR]
        off[i] = struct.unpack(">i", h[36:40])[0]
        scalco = _scalco(struct.unpack(">h", h[70:72])[0])
        sx[i] = struct.unpack(">i", h[72:76])[0] * scalco
        gx[i] = struct.unpack(">i", h[80:84])[0] * scalco
        delay[i] = struct.unpack(">h", h[108:110])[0]          # ms
        rpt[i] = struct.unpack(">f", h[180:184])[0]            # custom Receiver Point
        spt[i] = struct.unpack(">f", h[192:196])[0]            # custom Source Point
        s = i * trace_bytes + TRACE_HDR
        data[i] = np.frombuffer(body[s:s + ns * 4], dtype=">f4").astype(np.float32)

    return Gather(path=path, dt_s=dt * 1e-6, ns=ns, delay_ms=delay,
                  src_x=sx, src_pt=spt, rec_x=gx, rec_pt=rpt, offset=off, data=data)


def textual_header(path: str) -> str:
    with open(path, "rb") as fh:
        txt = fh.read(TEXT_HDR)
    return "\n".join(txt[i:i + 80].decode("ascii", "replace").rstrip()
                     for i in range(0, TEXT_HDR, 80))
