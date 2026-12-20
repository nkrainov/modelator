from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict

from agent.tools.tool_models import MeshInput
from modelator_geometry import Mesh, Failure, EMPTY_BUFFER

class _BoundsArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput

@tool(args_schema=_BoundsArgs)
def mesh_bounds_tool(mesh: Mesh | dict = {}) -> dict[str, Any] | Failure:
    """
    Pass `mesh=null` to use the current mesh from context.
    Axis-aligned bounding box {lo, hi, size}. Pass mesh=null for context mesh."""
    if len(mesh.vertices) == 0:
        return Failure(EMPTY_BUFFER, "mesh is empty")
    lo = mesh.vertices.min(axis=0)
    hi = mesh.vertices.max(axis=0)
    return {"lo": lo.tolist(), "hi": hi.tolist(), "size": (hi - lo).tolist()}