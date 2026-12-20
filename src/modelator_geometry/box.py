from __future__ import annotations

import numpy as np

from .errors import INVALID_MESH
from .types import Failure, Mesh

_TOL = 1e-9  # мм; допуск на «совпадение» координат


def box(vertices) -> Mesh | Failure:
    """Строит прямоугольный параллелепипед по 8 вершинам.

    Ожидается, что 8 точек задают декартово произведение
    {x0, x1} × {y0, y1} × {z0, z1}: по два значения на каждую ось,
    все 8 комбинаций присутствуют ровно по одному разу.

    Возвращает Mesh (8 вершин, 12 треугольников с наружной ориентацией)
    или Failure(INVALID_MESH, ...), если правило нарушено.
    """
    arr = np.asarray(vertices, dtype=np.float64)
    if arr.size == 0:
        arr = arr.reshape(0, 3)
    if arr.ndim != 2 or arr.shape != (8, 3):
        return Failure(
            INVALID_MESH,
            f"ожидалось 8 вершин формы (8, 3), получено {arr.shape}",
        )
    
    if not np.all(np.isfinite(arr)):
        return Failure(INVALID_MESH, "вершины содержат NaN или бесконечность")

    # 1. По каждой оси — ровно два значения (нижнее и верхнее)
    bounds: list[tuple[float, float]] = []
    for axis, name in enumerate("xyz"):
        values = arr[:, axis]
        lo, hi = float(values.min()), float(values.max())
        if hi - lo <= 2 * _TOL:
            return Failure(
                INVALID_MESH,
                f"ось {name}: все вершины на одной плоскости (диапазон {hi - lo:g})",
            )
        is_lo = np.abs(values - lo) <= _TOL
        is_hi = np.abs(values - hi) <= _TOL
        if not np.all(is_lo | is_hi):
            bad = np.flatnonzero(~(is_lo | is_hi)).tolist()
            return Failure(
                INVALID_MESH,
                f"ось {name}: координаты вершин {bad} не сводятся к двум значениям",
            )
        bounds.append((lo, hi))

    (x0, x1), (y0, y1), (z0, z1) = bounds

    # 2. Все 8 углов {x0,x1}×{y0,y1}×{z0,z1} должны встретиться ровно по разу
    seen: set[tuple[int, int, int]] = set()
    for idx, (x, y, z) in enumerate(arr):
        corner = (
            0 if abs(x - x0) <= _TOL else 1,
            0 if abs(y - y0) <= _TOL else 1,
            0 if abs(z - z0) <= _TOL else 1,
        )
        if corner in seen:
            return Failure(
                INVALID_MESH,
                f"вершина {idx} дублирует угол {corner}",
            )
        seen.add(corner)

    # 3. Собираем Mesh: 8 вершин и 12 треугольников (наружные нормали)
    vertices = np.array(
        [
            [x0, y0, z0],  # 0
            [x1, y0, z0],  # 1
            [x1, y1, z0],  # 2
            [x0, y1, z0],  # 3
            [x0, y0, z1],  # 4
            [x1, y0, z1],  # 5
            [x1, y1, z1],  # 6
            [x0, y1, z1],  # 7
        ],
        dtype=np.float64,
    )
    triangles = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # низ     z=z0, нормаль -z
            [4, 5, 6], [4, 6, 7],  # верх    z=z1, нормаль +z
            [0, 1, 5], [0, 5, 4],  # перед   y=y0, нормаль -y
            [2, 3, 7], [2, 7, 6],  # зад     y=y1, нормаль +y
            [3, 0, 4], [3, 4, 7],  # лево    x=x0, нормаль -x
            [1, 2, 6], [1, 6, 5],  # право   x=x1, нормаль +x
        ],
        dtype=np.int64,
    )
    return Mesh(vertices, triangles)