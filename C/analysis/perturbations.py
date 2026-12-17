"""Deterministic random perturbations for Cora robustness evaluation."""
import torch


def _undirected_edges(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    u, v = edge_index.detach().cpu().long()
    keep = u != v
    u, v = u[keep], v[keep]
    lo, hi = torch.minimum(u, v), torch.maximum(u, v)
    pairs = torch.stack((lo, hi), dim=1)
    return torch.unique(pairs, dim=0, sorted=True)


def _directed(pairs: torch.Tensor, device: torch.device) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    return torch.cat((pairs.T, pairs.flip(1).T), dim=1).to(device)


def perturb_edges(edge_index: torch.Tensor, num_nodes: int, rate: float,
                  seed: int, mode: str) -> torch.Tensor:
    """Drop or add a rate fraction of unique undirected edges; preserve input."""
    if mode not in {"drop", "add"}:
        raise ValueError("mode must be 'drop' or 'add'")
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1]")
    pairs = _undirected_edges(edge_index, num_nodes)
    count = round(rate * len(pairs))
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if mode == "drop":
        if count:
            keep = torch.ones(len(pairs), dtype=torch.bool)
            keep[torch.randperm(len(pairs), generator=generator)[:count]] = False
            pairs = pairs[keep]
    elif count:
        existing = {(int(a), int(b)) for a, b in pairs.tolist()}
        candidates = [
            (a, b)
            for a in range(num_nodes)
            for b in range(a + 1, num_nodes)
            if (a, b) not in existing
        ]
        if count > len(candidates):
            raise ValueError("requested more edges than available non-edges")
        chosen = torch.randperm(len(candidates), generator=generator)[:count].tolist()
        added = torch.tensor([candidates[i] for i in chosen], dtype=torch.long)
        pairs = torch.cat((pairs, added), dim=0)
    return _directed(pairs, edge_index.device)


def mask_features(x: torch.Tensor, rate: float, seed: int) -> torch.Tensor:
    """Independently set each feature element to zero with probability rate."""
    if not 0 <= rate <= 1:
        raise ValueError("rate must be in [0, 1]")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    keep = torch.rand(x.shape, generator=generator, dtype=torch.float32) >= rate
    return x * keep.to(device=x.device, dtype=x.dtype)
