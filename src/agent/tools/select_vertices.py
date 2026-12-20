from typing import Any

from langchain_core.tools import tool
from pydantic import ConfigDict, BaseModel

from agent.tools.tool_models import MeshInput
from modelator_geometry import Mesh, select, INVALID_MESH
from modelator_geometry.types import as_part, as_joint

class _SelectArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput
    part_b: dict[str, Any]
    joint: dict[str, Any]


@tool(args_schema=_SelectArgs)
def select_vertices_tool(
    mesh: Mesh | dict,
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