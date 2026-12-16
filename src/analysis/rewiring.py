"""Unlabelled, degree-preserving edge swaps on undirected simple graphs."""
import hashlib
import random

import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def canonical_edges(edge_index, n):
    if edge_index.ndim != 2 or edge_index.size(0) != 2 or edge_index.dtype != torch.long:
        raise ValueError("Expected a [2, E] int64 tensor")
    if n < 1 or (edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= n)):
        raise ValueError("Invalid node count or endpoint")
    return sorted({(min(i, j), max(i, j)) for i, j in edge_index.t().tolist() if i != j})


def _bidirectional(edges):
    return torch.tensor(sorted(edges + [(j, i) for i, j in edges]),
                        dtype=torch.long).reshape(-1, 2).t().contiguous()


def _validate(edge_index, n):
    pairs = canonical_edges(edge_index, n)
    if sorted(edge_index.t().tolist()) != _bidirectional(pairs).t().tolist():
        raise ValueError("Expected both directions exactly once and no loops")
    return pairs


def rewire_series(edge_index, n, targets, seed):
    """Yield (successful swaps, COO, cumulative attempts) at fixed points of one chain."""
    edges = _validate(edge_index, n)
    taken = set(edges)
    rng = random.Random(seed)
    count = attempts = 0
    for target in targets:
        if type(target) is not int or target < count:
            raise ValueError("Swap counts must be nonnegative and nondecreasing")
        while count < target:
            if attempts >= 100 * target or len(edges) < 2:
                raise RuntimeError(f"Reached {count}/{target} swaps after {attempts} attempts")
            attempts += 1
            i, j = rng.sample(range(len(edges)), 2)
            a, b = edges[i]
            c, d = edges[j]
            if len({a, b, c, d}) != 4:
                continue
            if rng.getrandbits(1):
                c, d = d, c
            left, right = tuple(sorted((a, c))), tuple(sorted((b, d)))
            if left in taken or right in taken:
                continue
            taken.remove(edges[i])
            taken.remove(edges[j])
            edges[i], edges[j] = left, right
            taken.update((left, right))
            count += 1
        yield count, (_bidirectional(edges) if count else edge_index.clone()), attempts


def graph_stats(original, current, n):
    reference = set(_validate(original, n))
    edges = _validate(current, n)
    if not reference or len(edges) != len(reference) or not torch.equal(
        torch.bincount(original[0], minlength=n), torch.bincount(current[0], minlength=n)
    ):
        raise ValueError("Empty graph or changed per-node degrees")
    u, v = current.cpu().numpy()
    graph = csr_matrix(([1] * len(u), (u, v)), shape=(n, n))
    components, groups = connected_components(graph, directed=False)
    largest = torch.from_numpy(groups).bincount().max().item()
    payload = torch.tensor(edges, dtype=torch.long).numpy().astype("<i8").tobytes()
    return dict(num_nodes=n, num_edges=len(u), undirected_edges=len(edges),
                degree_check=True, components=components, largest_component=largest,
                largest_fraction=largest/n, retention=len(reference.intersection(edges))/len(edges),
                edge_sha256=hashlib.sha256(payload).hexdigest())
