"""Independent small-instance tests for mixing, byline counts and list bounds."""

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits as loss

from analyse import bound, disc, ideal
from neural import Career


def check_lists():
    items = np.arange(13)
    targets = (np.arange(1, 1 << 13)[:, None] >> items) & 1
    norm = ideal[np.minimum(targets.sum(axis=1), 10) - 1]
    rng = np.random.default_rng(211)
    for _ in range(100):
        a, b = [rng.permutation(items)[:10] for _ in range(2)]
        delta = (targets[:, b] @ disc - targets[:, a] @ disc) / norm
        assert abs(delta.max() - bound(a, b)) < 1e-12
        assert abs(-delta.min() - bound(b, a)) < 1e-12


def check_gate():
    torch.manual_seed(56)
    model = Career().double()
    assert sum(p.numel() for p in model.parameters()) == 6112
    assert (
        sum(
            p.numel()
            for m in (model.base, model.rel, model.bridge, model.route)
            for p in m.parameters()
        )
        == 3582
    )
    z = torch.randn(512, 24, dtype=torch.float64)
    for col in [0, 1, 2, 3, 11, 13]:
        z[:, col] = z[0, col].item()
    out, g = model(z, True)
    assert torch.allclose(g, g[0].expand_as(g))
    scores = torch.stack([out[k] for k in ("Profile", "Graph", "Joint")], dim=1)
    delta = scores[1:] - scores[:-1]
    shift = out["CaTH"].diff() - out["Graph"].diff()
    assert torch.allclose(shift, ((delta - delta[:, 1:2]) * g[1:]).sum(1))
    scores = scores.detach().requires_grad_()
    g = g.detach()
    s = (g * scores).sum(1)
    label = torch.arange(len(z), dtype=s.dtype) % 2
    objective = (
        loss(s, label, reduction="sum")
        + loss(scores, label[:, None].expand_as(scores), reduction="sum") / 3
    )
    objective.backward()
    expected = (s.sigmoid() - label)[:, None] * g + (
        scores.sigmoid() - label[:, None]
    ) / 3
    assert torch.allclose(scores.grad, expected, atol=1e-12, rtol=0)
    gate_logits = g.log().requires_grad_()
    mixture = (gate_logits.softmax(1) * scores.detach()).sum(1)
    loss(mixture, label, reduction="sum").backward()
    residual = (mixture.sigmoid() - label)[:, None]
    expected_gate = residual * g * (scores.detach() - mixture[:, None])
    assert torch.allclose(gate_logits.grad, expected_gate, atol=1e-12, rtol=0)


def check_groups():
    for blocks, answer in [("123 145 246 356", 1), ("124 135 236 456", 0)]:
        matrix = np.array(
            [
                [str(i) in group for i in range(1, 8)]
                for group in ("27 37 " + blocks).split()
            ],
            dtype=int,
        )
        adjacency = (matrix.T @ matrix > 0).astype(int)
        np.fill_diagonal(adjacency, 0)
        hits = matrix @ adjacency
        counts = matrix.T @ (hits * (hits - 1) // 2)
        assert counts[0, 6] == answer and counts[5, 6] == 1 - answer
        assert counts[6, 0] == 0


if __name__ == "__main__":
    check_groups()
    check_gate()
    check_lists()
    print(
        "Verified bylines, parameter counts, margins, loss derivatives and list bounds."
    )
