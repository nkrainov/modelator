
"""Автоматический поиск стыков между деталями."""
from __future__ import annotations

import numpy as np

from .types import Joint, Part
from .zone import buffer_zone_joint


def find_joints(
    parts: list[Part],
    thickness: float = 1.0,
    tol: float = 1e-3,
    gap_tol: float = 1.0,
) -> list[Joint]:
    """Находит стыки между парами деталей и возвращает список Joint.

    Предполагается, что детали — осевые коробки (из box()), стыкующиеся
    грань-в-грань. Для каждой пары, у которой bbox'ы соприкасаются ровно
    по одной оси (с зазором не более gap_tol и пересечением по двум
    другим осям), строится Joint через buffer_zone_joint вокруг вершин
    стыкуемых граней.

    Параметры:
        parts: список деталей.
        thickness: толщина буфера зоны (мм) — расширение вокруг вершин
            стыкуемых граней. С зазором зона автоматически покрывает
            обе грани (buffer_zone_joint берёт min/max), но для аккуратных
            «мостиков» лучше thickness ≥ gap/2 + запас.
        tol: допуск на «совпадение» координат и на пересечение по
            не-стыкуемым осям (мм).
        gap_tol: максимальный зазор между гранями (мм). Положительный
            зазор — детали не касаются, но сшиваются «мостиком». Отрицательный
            (в пределах tol) — небольшое перекрытие, считается касанием.

    Возвращает:
        list[Joint] — по одному на каждую стыкующуюся пару.
        Пары, которые не стыкуются грань-в-грань, пропускаются молча.
    """
    joints: list[Joint] = []

    for i, a in enumerate(parts):
        if len(a.mesh.vertices) == 0:
            continue
        lo_a = a.mesh.vertices.min(axis=0)
        hi_a = a.mesh.vertices.max(axis=0)

        for b in parts[i + 1:]:
            if len(b.mesh.vertices) == 0:
                continue
            lo_b = b.mesh.vertices.min(axis=0)
            hi_b = b.mesh.vertices.max(axis=0)

            touching_axis: int | None = None
            a_face_value: float | None = None
            b_face_value: float | None = None

            for k in range(3):
                # B выше A вдоль оси k (с возможным зазором)
                gap_ab = lo_b[k] - hi_a[k]
                if -tol <= gap_ab <= gap_tol:
                    touching_axis = k
                    a_face_value = hi_a[k]
                    b_face_value = lo_b[k]
                    break
                # A выше B вдоль оси k
                gap_ba = lo_a[k] - hi_b[k]
                if -tol <= gap_ba <= gap_tol:
                    touching_axis = k
                    a_face_value = lo_a[k]
                    b_face_value = hi_b[k]
                    break

            if touching_axis is None:
                continue  # нет касания/зазора ни по одной оси

            # По двум другим осям должно быть пересечение
            overlaps_ok = True
            for k in range(3):
                if k == touching_axis:
                    continue
                overlap = min(hi_a[k], hi_b[k]) - max(lo_a[k], lo_b[k])
                if overlap <= tol:
                    overlaps_ok = False
                    break
            if not overlaps_ok:
                continue

            # Вершины на каждой детали — на своей плоскости стыка
            a_ids = np.flatnonzero(
                np.abs(a.mesh.vertices[:, touching_axis] - a_face_value) <= tol
            ).tolist()
            b_ids = np.flatnonzero(
                np.abs(b.mesh.vertices[:, touching_axis] - b_face_value) <= tol
            ).tolist()

            if not a_ids or not b_ids:
                continue

            try:
                joint = buffer_zone_joint(a, b, a_ids, b_ids, thickness)
            except ValueError:
                continue

            joints.append(joint)

    return joints