from __future__ import annotations

import numpy as np

from .types import Joint, Part


def in_box(vertices: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Булева маска вершин, попавших в параллелепипед [lo, hi] (границы включительно)."""
    return np.all((vertices >= lo) & (vertices <= hi), axis=1)


def select(a: Part, b: Part, joint: Joint) -> dict:
    """Индексы вершин каждой детали, попавших в зону соединения.

    Возвращает {"aIds": [...], "bIds": [...]} — индексы в пределах своей детали.
    """
    lo, hi = joint.lo, joint.hi
    a_ids = np.flatnonzero(in_box(a.mesh.vertices, lo, hi)).tolist()
    b_ids = np.flatnonzero(in_box(b.mesh.vertices, lo, hi)).tolist()
    return {"aIds": a_ids, "bIds": b_ids}
