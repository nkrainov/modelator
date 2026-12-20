from __future__ import annotations

import numpy as np

from .types import Mesh

_AREA_EPS = 1e-12


def mesh_problems(mesh: Mesh) -> list[str]:
    """Возвращает список проблем сетки: пустая, неверные индексы, нулевая площадь треугольников."""
    vertices, triangles = mesh.vertices, mesh.triangles
    n = len(vertices)
    problems: list[str] = []
    if n == 0:
        problems.append("нет вершин")
    if len(triangles) == 0:
        problems.append("нет треугольников")
    if problems:
        return problems

    if not np.isfinite(vertices).all():
        problems.append("координаты вершин содержат NaN или бесконечность")

    bad_low = np.flatnonzero(triangles < 0)
    if bad_low.size:
        values = np.unique(triangles[bad_low]).tolist()[:10]
        problems.append(f"отрицательные индексы вершин: {values}")
    bad_high = np.flatnonzero(triangles >= n)
    if bad_high.size:
        problems.append(f"индексы вне диапазона 0..{n - 1} в треугольниках {bad_high.tolist()[:10]}")
    if problems:
        return problems

    dup = (triangles[:, 0] == triangles[:, 1]) | (triangles[:, 1] == triangles[:, 2]) | (
        triangles[:, 0] == triangles[:, 2]
    )
    if dup.any():
        problems.append(f"треугольники с совпадающими вершинами: {np.flatnonzero(dup).tolist()[:10]}")

    tri_pts = vertices[triangles]
    normals = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
    areas = 0.5 * np.linalg.norm(normals, axis=1)
    degenerate = np.flatnonzero(areas <= _AREA_EPS)
    if degenerate.size:
        problems.append(f"треугольники нулевой площади: {degenerate.tolist()[:10]}")
    return problems
