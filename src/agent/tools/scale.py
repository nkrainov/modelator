from typing import Any

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict

from agent.tools.tool_models import MeshInput
from modelator_geometry import Mesh, Failure, EMPTY_BUFFER

class _ScaleArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput
    factor: float | tuple[float, float, float] = 1.0,
    origin: tuple[float, float, float] | None = None,


@tool(args_schema=_ScaleArgs)
def scale_mesh_tool(
    mesh: Mesh | dict,
    factor: float | tuple[float, float, float] = 1.0,
    origin: tuple[float, float, float] | None = None,
) -> dict[str, Any] | Failure:
    """
    Pass `mesh=null` to use the current mesh from context.
    Scale the mesh about an origin point (default: centroid).
    factor = scalar or [sx, sy, sz]. Pass mesh=null for context mesh."""

    if len(mesh.vertices) == 0:
        return Failure(EMPTY_BUFFER, "mesh is empty")
    origin_v = (
        np.asarray(origin, dtype=np.float64)
        if origin is not None
        else mesh.vertices.mean(axis=0)
    )
    scale = np.asarray(factor, dtype=np.float64)
    if scale.ndim == 0:
        scale = np.full(3, float(scale))
    vertices = origin_v + (mesh.vertices - origin_v) * scale
    return {"ok": True, "mesh": Mesh(vertices, mesh.triangles.copy())}
