import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from scoring import Scores, read, training


def transform(x):
    z = torch.from_numpy(x.copy())
    z[:, 8:11] *= 50
    z[:, 16:20] *= 50
    z[:, 22:] *= 50
    return torch.log1p(z)


def net(k):
    return nn.Sequential(
        nn.Linear(k, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1)
    )


class Career(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = net(11)
        self.rel = net(19)
        self.bridge = net(24)
        self.route = nn.Sequential(nn.Linear(6, 12), nn.SiLU(), nn.Linear(12, 3))
        self.flat = net(24)
        self.small = net(19)

    def mix(self, z, p, r):
        g = self.route(z[:, [0, 1, 2, 3, 11, 13]]).softmax(1)
        b = self.bridge(z)
        return (g * torch.cat([p, r, b], 1)).sum(1), b.flatten(), g

    def forward(self, z, ablate=False):
        p = self.base(z[:, :11])
        r = self.rel(torch.cat([z[:, :8], z[:, 11:22]], 1))
        s, b, g = self.mix(z, p, r)
        res = dict(
            CaTH=s,
            Profile=p.flatten(),
            Graph=r.flatten(),
            Joint=b,
            Flat=self.flat(z).flatten(),
            NoTeam=self.small(torch.cat([z[:, :11], z[:, 11:19]], 1)).flatten(),
        )
        if ablate:
            res["Equal"] = (p.flatten() + r.flatten() + b) / 3
        return res, g


def fit(d, seed, x, y, val):
    torch.manual_seed(710 + seed)
    m = Career()
    opt = torch.optim.AdamW(m.parameters(), lr=0.006, weight_decay=0.001)
    trace = []
    v, w = val
    for step in range(100):
        ix = torch.randint(len(y), (2048,))
        opt.zero_grad()
        s, g = m(x[ix])
        losses = [F.binary_cross_entropy_with_logits(a, y[ix]) for a in s.values()]
        loss = losses[0] + sum(losses[1:4]) / 3 + sum(losses[4:])
        loss.backward()
        opt.step()
        if step % 10 == 9:
            with torch.no_grad():
                trace.append(
                    [
                        step + 1,
                        *[float(a.detach()) for a in losses],
                        float(F.binary_cross_entropy_with_logits(m(v)[0]["CaTH"], w)),
                    ]
                )
    return m.eval(), trace


def run(d):
    ts = time.perf_counter()
    x, _, _, y = training(d)
    x = transform(x)
    mu = x.mean(0)
    sd = x.std(0).clamp(min=0.15)
    norm = lambda z: ((z - mu) / sd).clamp(-6, 6)
    x = norm(x)
    y = torch.tensor(y, dtype=torch.float)
    v, _, _, w = read(d, 2021)
    val = norm(transform(v)), torch.tensor(w, dtype=torch.float)
    models = []
    reps = 10 if "_" not in d else 1
    for seed in range(reps):
        m, trace = fit(d, seed, x, y, val)
        models.append(m)
        torch.save(
            dict(weights=m.state_dict(), trace=trace, mu=mu, sd=sd),
            f"out/{d}_fit{seed}.pt",
        )
    print(
        d,
        "fit",
        reps,
        sum(p.numel() for p in m.parameters()),
        time.perf_counter() - ts,
        flush=True,
    )
    for t in range(2022, 2026):
        for f in [100, 50, 25] if reps > 1 else [100]:
            rows = read(d, t, f)
            ev = Scores(d, t, f, rows)
            raw = rows[0]
            if f == 100:
                ev.save(
                    "rules",
                    dict(
                        Random=np.zeros(len(raw)),
                        Activity=raw[:, 4],
                        Recent=raw[:, 5],
                        Text=raw[:, 8],
                        Decay=raw[:, 9],
                        Last=raw[:, 10],
                        CN=raw[:, 15],
                        RA=raw[:, 16],
                        Weighted=raw[:, 17],
                        Walk2=raw[:, 18],
                        Walk3=raw[:, 19],
                        Transfer=raw[:, 22] + raw[:, 23],
                    ),
                )
            with torch.no_grad():
                z = norm(transform(raw))
                for seed, model in enumerate(models if f == 100 else models[:1]):
                    st = time.perf_counter()
                    out = {}
                    gates = []
                    for xx in z.split(32768):
                        ss, gg = model(xx, True)
                        for key, item in ss.items():
                            out.setdefault(key, []).append(item.numpy())
                        gates.append(gg.numpy())
                    pred = {k: np.concatenate(l) for k, l in out.items()}
                    scoretime = time.perf_counter() - st
                    ev.save("net" + str(seed), pred)
                    np.save(
                        ev.file + "_gate" + str(seed),
                        np.concatenate(gates)[ev.end[:-1]],
                    )
                    print(
                        d,
                        t,
                        f,
                        seed,
                        len(z),
                        scoretime,
                        time.perf_counter() - st,
                        flush=True,
                    )
            del z, rows, ev, raw


if __name__ == "__main__":
    for d in sys.argv[1:]:
        run(d)
