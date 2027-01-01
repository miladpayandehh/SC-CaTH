"""Fit all scorers using the same historical rows. Vendor encoders are external."""

import hashlib
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def vendor():
    pkg = types.ModuleType("models")
    pkg.__path__ = []
    sys.modules["models"] = pkg
    # Only the sampler type hint is imported from utils; the sampler itself is supplied below.
    stub = types.ModuleType("utils.utils")
    stub.NeighborSampler = Sampler
    sys.modules["utils.utils"] = stub
    for name in ["modules", "TGAT", "GraphMixer"]:
        p = Path(name + ".py")
        if not p.exists():
            urllib.request.urlretrieve(
                "https://raw.githubusercontent.com/yule-BUAA/DyGLib/3aacc36b94b8d2d8293d70a74fdf6d39089b4163/models/"
                + p.name,
                p,
            )
        assert (
            hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name
            in Path("upstream.txt").read_text().splitlines()
        )
        mod = types.ModuleType("models." + name)
        sys.modules[mod.__name__] = mod
        exec(compile(p.read_bytes(), str(p), "exec"), mod.__dict__)


class Sampler:
    def get_historical_neighbors(self, node_ids, node_interact_times, num_neighbors):
        h = self.h[node_ids, -num_neighbors:]
        return h[:, :, 0], (h[:, :, 0] > 0).astype(int), -h[:, :, 1].astype(float)


class Encoder(nn.Module):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.s = Sampler()
        obj = getattr(sys.modules["models." + key], key)
        edge = np.zeros((2, 8))
        edge[1] = 1
        self.net = obj(
            np.zeros((1, 8)),
            edge,
            self.s,
            time_feat_dim=8,
            num_layers=1,
            dropout=0.1,
            **({"num_tokens": 12} if key == "GraphMixer" else {}),
        )
        self.out = nn.Sequential(nn.Linear(24, 32), nn.ReLU(), nn.Linear(32, 1))

    def encode(self, seq, nodes):
        self.s.h = seq
        self.net.node_raw_features = nodes
        ids = np.arange(1, len(nodes))
        zero = np.zeros(len(ids))
        if self.key == "TGAT":
            return self.net.compute_node_temporal_embeddings(ids, zero, 1, 12)
        return self.net.compute_node_temporal_embeddings(ids, zero, 12, 32)

    def score(self, z, i, j):
        return self.out(torch.cat([z[i], z[j], z[i] * z[j]], 1)).flatten()
