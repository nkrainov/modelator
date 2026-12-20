from __future__ import annotations

from typing import Sequence

import numpy as np

from .types import Joint, Mesh, Part, as_mesh, as_part


def buffer_zone(
    mesh: Mesh | dict,
    vertex_ids: Sequence[int],
    thickness: float | Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Границы (lo, hi) буферной зоны вокруг вершин vertex_ids детали mesh.

    Зона — параллелепипед со сторонами, параллельными осям: габариты выбранных
    вершин, расширенные на thickness в каждую сторону по каждой оси. Толщина —
    число или тройка [tx, ty, tz]. Пример: вокруг кромки из двух вершин
    получается плоский бокс с ненулевой толщиной, способный захватить вершины
    обеих деталей.

    Ошибочные входные данные (нецелые или вне диапазона индексы, неположительная,
    NaN или бесконечная толщина, NaN в координатах) возбуждают ValueError.
    """
    try:
        mesh = as_mesh(mesh)
    except KeyError as exc:
        raise ValueError(f"не удалось разобрать mesh: отсутствует ключ {exc}") from exc

    # приведение к канонической форме
    ids = _coerce_vertex_ids(vertex_ids)
    if ids.size == 0:
        raise ValueError("список вершин пуст")
    n = len(mesh.vertices)
    if n == 0:
        raise ValueError("сетка не содержит вершин")
    if ids.min() < 0 or ids.max() >= n:
        raise ValueError(f"индексы вершин вне диапазона 0..{n - 1}")

    # приведение к ожидаемой форме вектора
    t = _coerce_thickness(thickness)

    points = mesh.vertices[ids]
    if not np.isfinite(points).all():
        raise ValueError("координаты выбранных вершин содержат NaN или бесконечность")
    return points.min(axis=0) - t, points.max(axis=0) + t


def buffer_zone_joint(
    a: Part | dict,
    b: Part | dict,
    a_ids: Sequence[int],
    b_ids: Sequence[int],
    thickness: float | Sequence[float],
) -> Joint:
    try:
        a = as_part(a)
        b = as_part(b)
    except KeyError as exc:
        raise ValueError(f"не удалось разобрать деталь: отсутствует ключ {exc}") from exc
    t = _coerce_thickness(thickness)
    lo_a, hi_a = buffer_zone(a.mesh, a_ids, t)
    lo_b, hi_b = buffer_zone(b.mesh, b_ids, t)
    return Joint(a.id, b.id, np.minimum(lo_a, lo_b), np.maximum(hi_a, hi_b))


def _coerce_vertex_ids(vertex_ids) -> np.ndarray:
    if isinstance(vertex_ids, (int, np.integer)) and not isinstance(vertex_ids, bool):
        vertex_ids = [vertex_ids]
    try:
        items = list(vertex_ids)
    except TypeError as exc:
        raise ValueError("vertex_ids должен быть списком целых индексов") from exc
    raw = np.asarray(items)
    if raw.size == 0:
        return np.zeros(0, dtype=np.int64)
    if np.issubdtype(raw.dtype, np.integer):
        return raw.astype(np.int64)
    if np.issubdtype(raw.dtype, np.floating):
        if not np.isfinite(raw).all() or not np.all(raw == np.floor(raw)):
            raise ValueError("индексы вершин должны быть целыми числами")
        return raw.astype(np.int64)
    raise ValueError("индексы вершин должны быть целыми числами")


def _coerce_thickness(thickness) -> np.ndarray:
    if isinstance(thickness, str):
        raise ValueError("толщина должна быть числом или тройкой [tx, ty, tz]")
    t = np.asarray(thickness, dtype=np.float64)
    if t.ndim == 0:
        t = np.full(3, float(t))
    else:
        t = t.reshape(-1)
        if t.shape != (3,):
            raise ValueError("толщина должна быть числом или тройкой [tx, ty, tz]")
    if not np.isfinite(t).all():
        raise ValueError("толщина должна быть конечным числом")
    if (t <= 0).any():
        raise ValueError("толщина зоны должна быть положительной")
    return t
