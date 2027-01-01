from pathlib import Path

from features import build, simulated
from neural import run

for kind in ["aligned", "uniform"]:
    for s in range(10):
        d = f"{kind}_{s}"
        E = simulated(kind, s)
        with open("out/" + d + ".txt", "w") as f:
            for t, e, z in E:
                print(t, ",".join(map(str, e)), z, file=f)
        for t in range(2015, 2026):
            build(d, E, t)
        run(d)
        for p in Path("tmp").glob(d + "20*.npz"):
            p.unlink()
