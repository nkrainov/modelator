from typing import Any

from langchain_core.tools import tool

from modelator_geometry import INVALID_MESH, Mesh, mesh_problems


@tool
def mesh_problems_tool(mesh: Mesh | None) -> dict[str, Any]:
    """
    Pass `mesh=null` to use the current mesh from context.
    Validate a 3D mesh. Returns a list of human-readable problems.
    Empty list means the mesh is valid (non-degenerate triangles, valid indices)."""
    problems = mesh_problems(mesh)
    return {"problems": problems, "valid": not problems}