import numpy as np

from agent.models import State
from modelator_geometry import Part, Mesh, Failure, join, INCOMPATIBLE_LOOPS


def _open_face(part: Part, axis: int, value: float, tol: float = 1e-3) -> Part:
    """Удаляет треугольники `part`, лежащие на плоскости axis=value."""
    mesh = part.mesh
    if len(mesh.triangles) == 0:
        return part
    tri_pts = mesh.vertices[mesh.triangles]
    on_plane = np.all(np.abs(tri_pts[:, :, axis] - value) <= tol, axis=1)
    keep = ~on_plane
    if not keep.any():
        return part  # не удаляем всё
    return Part(part.id, Mesh(mesh.vertices.copy(), mesh.triangles[keep]))


def _prepare_open_pair(a: Part, b: Part, tol: float = 1e-3) -> tuple[Part, Part]:
    """Открывает общую грань, если коробки соприкасаются по плоскости."""
    av, bv = a.mesh.vertices, b.mesh.vertices
    if len(av) == 0 or len(bv) == 0:
        return a, b
    lo_a, hi_a = av.min(axis=0), av.max(axis=0)
    lo_b, hi_b = bv.min(axis=0), bv.max(axis=0)

    for axis in range(3):
        if abs(hi_a[axis] - lo_b[axis]) <= tol:
            v = hi_a[axis]
            return _open_face(a, axis, v), _open_face(b, axis, v)
        if abs(hi_b[axis] - lo_a[axis]) <= tol:
            v = hi_b[axis]
            return _open_face(a, axis, v), _open_face(b, axis, v)
    return a, b  # соприкосновения не найдено


def create_merge_joints():
    """Фабрика узла графа: соединяет детали по `state.joint` в общие Mesh.

    Алгоритм:
      1. Группы: каждая деталь — отдельная группа (id → Part).
      2. Для каждого joint:
         - найти текущие группы, содержащие joint.a и joint.b;
         - если группа одна — пропустить (уже соединены);
         - попробовать join(a, b, joint);
         - при INCOMPATIBLE_LOOPS открыть общую грань и повторить;
         - при успехе — объединить группы, обновить owner.
      3. Результат — по одному Mesh на связную компоненту графа.

    Ошибки по отдельным joint не валят узел — идут в `error_message`,
    остальные соединения продолжают применяться.
    """

    def merge_joints(state: State) -> State:
        if not state.parts:
            state.error_message = "нет деталей для соединения"
            state.merged_meshes = []
            return state
        if not state.joints:
            state.merged_meshes = [p.mesh for p in state.parts]
            state.error_message = ""
            return state

        groups: dict[str, Part] = {p.id: p for p in state.parts}
        owner: dict[str, str] = {p.id: p.id for p in state.parts}
        errors: list[str] = []

        for joint in state.joints:
            ga = owner.get(joint.a)
            gb = owner.get(joint.b)

            if ga is None or gb is None:
                errors.append(f"joint {joint.a}+{joint.b}: деталь отсутствует")
                continue
            if ga == gb:
                continue  # уже в одной группе (через другие joint)

            pa, pb = groups[ga], groups[gb]

            # 1. Пробуем как есть
            result = join(pa, pb, joint)

            # 2. Если границы закрыты — открываем общую грань и пробуем ещё раз
            if isinstance(result, Failure) and result.code == INCOMPATIBLE_LOOPS:
                pa2, pb2 = _prepare_open_pair(pa, pb)
                result = join(pa2, pb2, joint)

            if isinstance(result, Failure):
                errors.append(
                    f"{joint.a}+{joint.b}: {result.code}: {result.message}"
                )
                continue

            # 3. Успех — объединяем группы
            groups[ga] = Part(ga, result)
            del groups[gb]
            for oid, g in list(owner.items()):
                if g == gb:
                    owner[oid] = ga

        state.merged_meshes = [p.mesh for p in groups.values()]

        # subtasks: склеиваем описания объединённых деталей через " + "
        new_subtasks: dict[str, str] = {}
        for oid, g in owner.items():
            st = state.subtasks.get(oid)
            if st is None:
                continue
            if g in new_subtasks:
                new_subtasks[g] += " + " + st
            else:
                new_subtasks[g] = st
        state.subtasks = new_subtasks

        state.error_message = "; ".join(errors) if errors else ""
        return state

    return merge_joints