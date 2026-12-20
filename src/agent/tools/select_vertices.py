from typing import Any

from langchain_core.tools import tool

from modelator_geometry import Mesh, select, INVALID_MESH
from modelator_geometry.types import as_part, as_joint


@tool
def select_vertices_tool(
    mesh: Mesh | None,
    part_b: dict[str, Any],
    joint: dict[str, Any],
) -> dict[str, Any]:
    """
    Pass `mesh=null` to use the current mesh from context.
    Return vertex indices of parts a and b that fall inside the joint box.
    Useful to preview which vertices will be involved in a join."""
    if mesh is None:
        return {"ok": False, "error": INVALID_MESH}

    try:
        a, b, j = as_part({"mesh": mesh, "id": 0}), as_part(part_b), as_joint(joint)
    except Exception as exc:
        return {"ok": False, "error": INVALID_MESH, "message": str(exc)}
    return {"ok": True, **select(a, b, j)}