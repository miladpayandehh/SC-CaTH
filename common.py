"""Compact NCN comparator with one GCN layer and a summed common-neighbour channel."""

import sys

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch import nn

from features import csr, diag, events, off
from scoring import Scores, read


def basis(E, d, t):
    n = np.load(f"tmp/{d}{t}nodes.npz")["node"][1:]
    h = csr([e for yr, e, _ in E if yr < t], len(n))
    a = off(h.T @ h).sign()
    s = a + sp.eye(len(n), dtype="f")
    r = diag(1 / np.sqrt(s.sum(1).A1))
    x = torch.tensor((r @ s @ r) @ n, dtype=torch.float)
    return x, a


def pack(row, base):
    _, i, j, y = row
    x, a = base
    # Construct a ragged intersection without materialising a dense pair by node tensor.
    keys = []
    members = []
    for start in range(0, len(i), 100000):
        l = slice(start, start + 100000)
        w = a[i[l]].multiply(a[j[l]]).tocoo()
        keys.extend(start + w.row)
        members.extend(w.col)
    return (
        x,
        torch.tensor(i, dtype=torch.long),
        torch.tensor(j, dtype=torch.long),
        torch.tensor(keys, dtype=torch.long),
        torch.tensor(members, dtype=torch.long),
        torch.tensor(y, dtype=torch.float),
    )


class Common(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(8, 16), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, p):
        x, i, j, k, m, y = p
        z = self.enc(x)
        f = torch.zeros((len(i), 16))
        f.index_add_(0, k, z[m])
        return self.head(torch.cat([z[i] * z[j], f], 1)).flatten()


def run(d):
    E = events(d)
    obs = [pack(read(d, t), basis(E, d, t)) for t in range(2015, 2021)]
    models = []
    for s in range(10):
        torch.manual_seed(905 + s)
        rng = np.random.default_rng(401 + s)
        model = Common()
        opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.001)
        for step in range(100):
            p = obs[int(rng.integers(6))]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(p), p[-1])
            loss.backward()
            opt.step()
        models.append(model.eval())
    torch.save([m.state_dict() for m in models], "out/" + d + "_common.pt")
    with torch.no_grad():
        for t in range(2022, 2026):
            row = read(d, t)
            ev = Scores(d, t, 100, row, False)
            q = basis(E, d, t)
            pred = []
            for start in range(0, len(row[1]), 65536):
                p = pack([v[start : start + 65536] for v in row], q)
                pred.append(np.stack([m(p).numpy() for m in models]))
            for s, a in enumerate(np.hstack(pred)):
                ev.save("common" + str(s), dict(NCN=a))
            print(d, t, flush=True)


if __name__ == "__main__":
    for d in sys.argv[1:]:
        run(d)
