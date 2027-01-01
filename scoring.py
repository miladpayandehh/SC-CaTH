import ctypes as ct

import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

fn = ct.CDLL("./rank.so").measure
fn.argtypes = [ct.c_int] + [ct.c_void_p] * 7
fn.restype = None


def read(d, t, f=100):
    with np.load(f"tmp/{d}{t}_{f}.npz") as a:
        return [a[k] for k in ("x", "i", "j", "y")]


def training(d):
    return [np.concatenate(zz) for zz in zip(*(read(d, t) for t in range(2015, 2021)))]


class Scores:
    def __init__(self, d, t, f, rows, write=True):
        x, i, j, y = rows
        self.u, l, n = np.unique(i, return_index=True, return_counts=True)
        self.end = np.r_[l, len(i)].astype("i")
        self.tie = np.random.default_rng(880 + t).random(len(i))
        self.y = y
        self.j = j
        self.file = f"out/{d}_{t}_{f}"
        assert np.all(np.add.reduceat(y.astype(int), l) > 0)
        if write:
            np.savez_compressed(
                self.file + "_keys",
                u=self.u,
                count=n,
                docs=x[l, 0],
                degree=x[l, 11],
                size=np.add.reduceat(y.astype(int), l),
                target=j[y],
                candidates=j,
            )

    def rank(self, s):
        s = np.ascontiguousarray(s, "f")
        assert np.isfinite(s).all()
        top = np.full((len(self.u), 10), -1, "i")
        r = np.zeros(len(s), "i")
        fn(
            len(self.u),
            *[z.ctypes.data for z in [self.end, s, self.tie, self.y, self.j, r, top]],
        )
        r = r[self.y]
        assert (r > 0).all()
        return r, top

    def save(self, suffix, pairs):
        names = list(pairs)
        r, t = zip(*(self.rank(pairs[m]) for m in names))
        np.savez_compressed(self.file + "_" + suffix, methods=names, r=r, top=t)
