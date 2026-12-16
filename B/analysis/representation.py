"""对整图节点表示做无标签统计，边余弦仅计唯一无向非自环边。"""
import torch


@torch.no_grad()
def representation_stats(h: torch.Tensor, edge_index: torch.Tensor) -> dict:
    if h.ndim != 2 or not h.size(0) or not torch.isfinite(h).all():
        raise ValueError("Expected a finite, nonempty node matrix")
    x = h.double()
    energy = x.square().sum()
    centered = (x - x.mean(dim=0)).square().sum()
    norms = x.norm(dim=1)
    zero = norms == 0
    u, v = edge_index.sort(dim=0).values
    if u.numel() and (u.min() < 0 or v.max() >= len(x)):
        raise ValueError("Invalid edge endpoint")
    ids = torch.unique((u * len(x) + v)[u != v])
    u, v = ids // len(x), ids % len(x)
    valid = ~(zero[u] | zero[v])
    u, v = u[valid], v[valid]
    total = 0.
    for a, b in zip(u.split(512), v.split(512)):
        total += ((x[a] * x[b]).sum(1) / (norms[a] * norms[b])).sum().item()
    return dict(
        nodes=len(x), width=x.size(1),
        representation_spread=centered.item() / len(x),
        normalized_spread=(centered / (energy + 1e-12)).item() if energy else None,
        edge_cosine_similarity=total / len(u) if len(u) else None,
        valid_edges=len(u), zero_fraction=zero.double().mean().item(),
    )
