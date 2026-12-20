from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict

from agent.tools.tool_models import MeshInput
from modelator_geometry import Mesh, mesh_problems


class _CheckerArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput

@tool(args_schema=_CheckerArgs)
def mesh_problems_tool(mesh: Mesh | dict) -> dict[str, Any]:
    """
    Pass `mesh=null` to use the current mesh from context.
    Validate a 3D mesh. Returns a list of human-readable problems.
    Empty list means the mesh is valid (non-degenerate triangles, valid indices)."""
    problems = mesh_problems(mesh)
    return {"problems": problems, "valid": not problems}