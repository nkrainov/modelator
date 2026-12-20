from typing import Any

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict

from agent.tools.tool_models import MeshInput
from modelator_geometry import Mesh, Failure, EMPTY_BUFFER
from modelator_geometry.topo import edge_counts

class _StatsArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput

@tool(args_schema=_StatsArgs)
def mesh_stats_tool(mesh: Mesh | dict) -> dict[str, Any] | Failure:
    """
    Pass `mesh=null` to use the current mesh from context.
    Return mesh statistics: vertex/triangle counts, bounding box,
    centroid, surface area, is_closed. Pass mesh=null for current context mesh."""
    m = mesh
    if len(m.vertices) == 0:
        return Failure(EMPTY_BUFFER, "mesh is empty")
    lo = m.vertices.min(axis=0)
    hi = m.vertices.max(axis=0)
    tri_pts = m.vertices[m.triangles]
    areas = 0.5 * np.linalg.norm(
        np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]),
        axis=1,
    )
    counts = edge_counts(m.triangles)
    boundary = sum(1 for c in counts.values() if c == 1)
    return {
        "n_vertices": int(len(m.vertices)),
        "n_triangles": int(len(m.triangles)),
        "bbox": {
            "lo": lo.tolist(),
            "hi": hi.tolist(),
            "size": (hi - lo).tolist(),
        },
        "centroid": m.vertices.mean(axis=0).tolist(),
        "area": float(areas.sum()),
        "is_closed": boundary == 0,
        "n_boundary_edges": int(boundary),
    }