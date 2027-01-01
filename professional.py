"""Build publication histories. No identity or role outside the selected corpus is inferred."""

import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from get import keys


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def events(d, raw=False):
    snapshot = Path(d + ".jsonl.gz")
    if snapshot.exists() and not raw:
        import gzip
        import json

        with gzip.open(snapshot, "rt") as reader:
            return [(t, tuple(e), s) for t, e, s in map(json.loads, reader)]
    out = []
    seen = set()
    for k in keys():
        group = (
            "RFC"
            if k == "rfc"
            else ("ACL" if k.startswith("P") or k.endswith("acl") else "EMNLP")
        )
        if d == "NAACL": group = "NAACL"
        if d != group:
            continue
        root = ET.parse("xml/" + k + ".xml").getroot()
        for a in root.iter():
            a.tag = a.tag.split("}")[-1]
        for a in root.iter("rfc-entry" if d == "RFC" else "paper"):
            if d == "RFC":
                y = int(a.findtext("date/year", "0"))
                if not 1990 <= y <= 2025:
                    continue
                names = [norm(v.text or "") for v in a.findall("author/name")]
            else:
                if a.get("id") == "0" or a.get("type") == "frontmatter":
                    continue
                y = int(k[:4]) if k[0].isdigit() else 2000 + int(k[1:])
                names = [
                    norm(v.findtext("first", "") + " " + v.findtext("last", ""))
                    for v in a.findall("author")
                ]
            if a.find("title") is None:
                continue
            title = norm("".join(a.find("title").itertext()))
            names = tuple(sorted(set(names) - {""}))
            if not title or not 1 <= len(names) <= 25 or (y, names, title) in seen:
                continue
            seen.add((y, names, title))
            out.append((y, names, title))
    ids = {a: i for i, a in enumerate(sorted({n for _, em, _ in out for n in em}))}
    return sorted((y, tuple(ids[i] for i in m), title) for y, m, title in out)


def risk(E, y, window=4):
    hist = [a for a in E if a[0] < y]
    years = defaultdict(list)
    past = defaultdict(set)
    target = defaultdict(set)
    for yr, e, _ in hist:
        for u in e:
            years[u].append(yr)
            past[u].update(e)
    V = {u for u, v in years.items() if max(v) >= y - window}
    for yr, e, _ in E:
        if yr == y:
            for u in V.intersection(e):
                target[u].update((V.intersection(e)) - past[u])
    return hist, years, past, sorted(V), {u: sorted(s) for u, s in target.items() if s}


if __name__ == "__main__":
    for d in ["ACL", "EMNLP", "RFC"]:
        E = events(d)
        print(d, len(E), len(set(u for _, e, _ in E for u in e)))
        for y in range(2015, 2026):
            h, c, p, v, q = risk(E, y)
            print(
                y,
                len(v),
                len(q),
                sum(map(len, q.values())),
                sum(len(c[u]) == 1 for u in q),
                sum(len(p[u]) == 1 for u in q),
            )
