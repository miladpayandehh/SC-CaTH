import concurrent.futures as cf
import subprocess as sp
from pathlib import Path


def url(key):
    return (
        "https://www.rfc-editor.org/rfc-index.xml"
        if key == "rfc"
        else "https://raw.githubusercontent.com/acl-org/acl-anthology/master/data/xml/"
        + key
        + ".xml"
    )


def keys():
    return ["rfc"] + [
        (c + str(y)[-2:] if y < 2020 else str(y) + "." + v)
        for c, v in [("P", "acl"), ("D", "emnlp")]
        for y in range(2008, 2026)
    ]


def get(k):
    p = Path("xml/" + k + ".xml")
    if not p.exists() or p.stat().st_size < 10000:
        sp.run(["curl", "--retry", "2", "-Ls", url(k), "-o", str(p)])
    print(k, p.stat().st_size, flush=True)


if __name__ == "__main__":
    Path("xml").mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(7) as pool:
        list(pool.map(get, keys()))
