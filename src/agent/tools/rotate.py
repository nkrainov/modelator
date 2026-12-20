import numpy as np
from langchain_core.tools import tool
from pydantic import ConfigDict, BaseModel

from agent.tools.tool_models import MeshInput
from modelator_geometry import Mesh

class _RotateArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput
    axis: str

@tool(args_schema=_RotateArgs)
def rotate_current_mesh_90(mesh: Mesh | None, axis: str) -> dict:
    """
    Pass `mesh=null` to use the current mesh from context.
    rotate the current context mesh 90 degrees around X, Y, or Z.
    axis must be one of 'x', 'y', 'z'."""
    origin = mesh.vertices.mean(axis=0)
    v = mesh.vertices - origin
    axis = axis.lower()
    if axis == "x":
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    elif axis == "y":
        v = np.stack([v[:, 2], v[:, 1], -v[:, 0]], axis=1)
    elif axis == "z":
        v = np.stack([-v[:, 1], v[:, 0], v[:, 2]], axis=1)
    else:
        return {"ok": False ,"error": "axis must be one of 'x', 'y', 'z'"}
    return {"ok": True, "mesh": v}