from __future__ import annotations

import numpy as np

from .errors import (
    DISCONNECTED,
    EMPTY_BUFFER,
    INCOMPATIBLE_LOOPS,
    INVALID_JOINT,
    INVALID_MESH,
    SEAM_NOT_CLOSED,
)
from .select import in_box
from .topo import Chain, boundary_chains, connected_components, edge_counts
from .types import Failure, Joint, Mesh, Part, as_joint, as_part
from .validate import mesh_problems


def join(a: Part, b: Part, joint: Joint) -> Mesh | Failure:
    """Соединяет детали a и b вдоль зоны joint, возвращает общую сетку или Failure.

    Вершины деталей должны быть в мировых координатах (мм). Зона задаёт
    параллелепипед, в котором ищутся края обеих деталей. Если у детали в зоне
    нет вершин, её положение один раз корректируется (ближайшая вершина
    переносится в центр зоны), затем выборка повторяется.
    """
    try:
        a = as_part(a)
        b = as_part(b)
        joint = as_joint(joint)
    except (KeyError, ValueError) as exc:
        return Failure(INVALID_MESH, f"не удалось разобрать входные данные: {exc}")

    for part in (a, b):
        problems = mesh_problems(part.mesh)
        if problems:
            return Failure(INVALID_MESH, f"деталь {part.id!r}: " + "; ".join(problems))
    if joint.a != a.id or joint.b != b.id:
        return Failure(
            INVALID_JOINT,
            f"joint ссылается на детали {joint.a!r}/{joint.b!r}, переданы {a.id!r}/{b.id!r}",
        )

    lo, hi = joint.lo, joint.hi
    mesh_a, corrected_a = _ensure_zone_vertices(a.mesh, lo, hi)
    mesh_b, corrected_b = _ensure_zone_vertices(b.mesh, lo, hi)

    sel_a = in_box(mesh_a.vertices, lo, hi)
    sel_b = in_box(mesh_b.vertices, lo, hi)
    if not sel_a.any() or not sel_b.any():
        missing = [pid for pid, sel in ((a.id, sel_a), (b.id, sel_b)) if not sel.any()]
        return Failure(EMPTY_BUFFER, f"в зоне стыка нет вершин деталей: {', '.join(missing)}")

    chain_a = _single_boundary_chain(mesh_a, sel_a)
    chain_b = _single_boundary_chain(mesh_b, sel_b)
    for chain, part_id, corrected in (
        (chain_a, a.id, corrected_a),
        (chain_b, b.id, corrected_b),
    ):
        if chain is None:
            if corrected:
                return Failure(
                    EMPTY_BUFFER,
                    f"даже после коррекции положения детали {part_id!r} зона стыка не захватывает её край",
                )
            return Failure(
                INCOMPATIBLE_LOOPS,
                f"у детали {part_id!r} в зоне стыка не найден ровно один край "
                "(например, зона режет стенку замкнутого тела или захватывает несколько краёв)",
            )

    if chain_a.is_cycle != chain_b.is_cycle:
        return Failure(
            INCOMPATIBLE_LOOPS,
            f"края деталей {a.id!r} и {b.id!r} разного типа: один открытый, другой замкнутый",
        )
    n_a, n_b = len(chain_a.vertices), len(chain_b.vertices)
    min_n = 3 if chain_a.is_cycle else 2
    if n_a != n_b or n_a < min_n:
        return Failure(
            INCOMPATIBLE_LOOPS,
            f"несовместимые края: {n_a} вершин у {a.id!r} против {n_b} у {b.id!r}",
        )

    b_aligned = _align_chains(mesh_a, mesh_b, chain_a, chain_b)
    merged = _stitch(mesh_a, mesh_b, chain_a, b_aligned, chain_a.is_cycle)

    seam_vertices = set(chain_a.vertices)
    seam_vertices.update(v + len(mesh_a.vertices) for v in chain_b.vertices)
    allowed_open = 0 if chain_a.is_cycle else 2
    if not _seam_is_closed(merged.triangles, seam_vertices, allowed_open):
        return Failure(SEAM_NOT_CLOSED, "шов не замкнут: у шва остались свободные рёбра")

    components = connected_components(merged.triangles)
    if components != 1:
        return Failure(DISCONNECTED, f"после соединения сетка распалась на {components} компонент")

    return merged


def _ensure_zone_vertices(mesh: Mesh, lo: np.ndarray, hi: np.ndarray) -> tuple[Mesh, bool]:
    if in_box(mesh.vertices, lo, hi).any():
        return mesh, False
    center = (lo + hi) / 2.0
    nearest = int(np.argmin(np.linalg.norm(mesh.vertices - center, axis=1)))
    return mesh.translated(center - mesh.vertices[nearest]), True


def _single_boundary_chain(mesh: Mesh, selected: np.ndarray) -> Chain | None:
    chains = boundary_chains(mesh.triangles, selected)
    if len(chains) != 1:
        return None
    return chains[0]


def _align_chains(mesh_a: Mesh, mesh_b: Mesh, chain_a: Chain, chain_b: Chain) -> list[int]:
    pts_a = mesh_a.vertices[chain_a.vertices]
    bverts = list(chain_b.vertices)
    n = len(bverts)
    shifts = range(n) if chain_b.is_cycle else (0,)
    best_cost = None
    best_seq = bverts
    for seq in (bverts, bverts[::-1]):
        for shift in shifts:
            rolled = [seq[(i - shift) % n] for i in range(n)]
            cost = float(((pts_a - mesh_b.vertices[rolled]) ** 2).sum())
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_seq = rolled
    return best_seq


def _stitch(mesh_a: Mesh, mesh_b: Mesh, chain_a: Chain, b_aligned: list[int], is_cycle: bool) -> Mesh:
    offset = len(mesh_a.vertices)
    vertices = np.vstack((mesh_a.vertices, mesh_b.vertices))
    a_ids = chain_a.vertices
    n = len(a_ids)
    stitch = []
    for i in range(n if is_cycle else n - 1):
        j = (i + 1) % n
        ai, aj = a_ids[i], a_ids[j]
        bi, bj = b_aligned[i] + offset, b_aligned[j] + offset
        stitch.append((ai, bi, bj))
        stitch.append((ai, bj, aj))
    triangles = np.vstack(
        (
            mesh_a.triangles,
            mesh_b.triangles + offset,
            np.asarray(stitch, dtype=np.int64).reshape(-1, 3),
        )
    )
    return Mesh(vertices, triangles)


def _seam_is_closed(triangles: np.ndarray, seam_vertices: set[int], allowed_open: int) -> bool:
    counts = edge_counts(triangles)
    open_edges = [
        (u, v)
        for (u, v), count in counts.items()
        if count == 1 and u in seam_vertices and v in seam_vertices
    ]
    return len(open_edges) <= allowed_open
