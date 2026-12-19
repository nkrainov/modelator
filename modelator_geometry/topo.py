from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Chain:
    """Край на поверхности детали: вершины в порядке обхода и признак замкнутости."""

    vertices: list[int]
    is_cycle: bool


def edge_counts(triangles: np.ndarray) -> dict[tuple[int, int], int]:
    """Число треугольников у каждого ребра (рёбра неориентированные)."""
    counts: dict[tuple[int, int], int] = {}
    for i, j, k in triangles.tolist():
        for u, v in ((i, j), (j, k), (k, i)):
            key = (u, v) if u < v else (v, u)
            counts[key] = counts.get(key, 0) + 1
    return counts


def boundary_chains(triangles: np.ndarray, selected: np.ndarray) -> list[Chain]:
    """Края из граничных рёбер (принадлежащих ровно одному треугольнику) с обоими концами в зоне."""
    counts = edge_counts(triangles)
    adj: dict[int, set[int]] = defaultdict(set)
    for (u, v), count in counts.items():
        if count == 1 and selected[u] and selected[v]:
            adj[u].add(v)
            adj[v].add(u)

    chains: list[Chain] = []
    visited: set[int] = set()
    for start in sorted(adj):
        if start in visited:
            continue
        chain = _walk_component(adj, start, visited)
        if chain is not None:
            chains.append(chain)
    return chains


def _walk_component(adj: dict[int, set[int]], start: int, visited: set[int]) -> Chain | None:
    nodes = [start]
    stack = [start]
    seen = {start}
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if w not in seen:
                seen.add(w)
                nodes.append(w)
                stack.append(w)
    visited.update(seen)

    degrees = {u: len(adj[u]) for u in nodes}
    if any(d > 2 for d in degrees.values()):
        return None
    ends = [u for u in nodes if degrees[u] == 1]
    if len(ends) == 2:
        return _walk_path(adj, ends[0], len(nodes))
    if not ends:
        return _walk_cycle(adj, start, len(nodes))
    return None


def _walk_path(adj: dict[int, set[int]], start: int, expected_len: int) -> Chain | None:
    order = [start]
    prev, cur = None, start
    while True:
        candidates = [w for w in adj[cur] if w != prev]
        if not candidates:
            break
        if len(candidates) > 1:
            return None
        prev, cur = cur, candidates[0]
        order.append(cur)
    if len(order) != expected_len:
        return None
    return Chain(order, is_cycle=False)


def _walk_cycle(adj: dict[int, set[int]], start: int, expected_len: int) -> Chain | None:
    if expected_len < 3:
        return None
    first = min(adj[start])
    order = [start]
    prev, cur = start, first
    while cur != start:
        order.append(cur)
        candidates = [w for w in adj[cur] if w != prev]
        if len(candidates) != 1:
            return None
        prev, cur = cur, candidates[0]
    if len(order) != expected_len:
        return None
    return Chain(order, is_cycle=True)


def connected_components(triangles: np.ndarray) -> int:
    """Число связных компонент сетки по общим рёбрам треугольников."""
    m = len(triangles)
    if m == 0:
        return 0
    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edge_owner: dict[tuple[int, int], int] = {}
    for idx, (i, j, k) in enumerate(triangles.tolist()):
        for u, v in ((i, j), (j, k), (k, i)):
            key = (u, v) if u < v else (v, u)
            owner = edge_owner.setdefault(key, idx)
            if owner != idx:
                ra, rb = find(owner), find(idx)
                if ra != rb:
                    parent[ra] = rb
    return len({find(i) for i in range(m)})
