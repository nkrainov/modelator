from typing import Any

import numpy as np
from langchain_core.tools import tool

from modelator_geometry import Mesh


@tool
def translate_mesh_tool(
    mesh: Mesh | None = None,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, Any]:
    """
    Pass `mesh=null` to use the current mesh from context.
    Translate the mesh by [dx, dy, dz] mm. Pass mesh=null for context mesh."""
    return {"ok": True, "mesh": mesh.translated(np.asarray(shift, dtype=np.float64))}
