"""Fixed symmetric propagation on a simple undirected graph."""
import torch

from src.analysis.rewiring import canonical_edges


@torch.no_grad()
def propagate(x, edge_index, steps):
    """Yield K and P^K X in float64. Self-loops are inserted exactly once."""
    n = x.size(0)
    pairs = canonical_edges(edge_index, n)
    coo = pairs + [(j, i) for i, j in pairs] + [(i, i) for i in range(n)]
    idx = torch.tensor(coo, device=x.device).t()
    scale = torch.bincount(idx[0], minlength=n).double().rsqrt()
    weights = scale[idx[0]] * scale[idx[1]]
    p = torch.sparse_coo_tensor(idx, weights, (n, n), check_invariants=True).coalesce()
    h, k = x.double(), 0
    for target in steps:
        if type(target) is not int or target < k:
            raise ValueError("Steps must be nonnegative and nondecreasing")
        while k < target:
            h = torch.sparse.mm(p, h)
            k += 1
        yield target, h
