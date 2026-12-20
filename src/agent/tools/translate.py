from typing import Any

import numpy as np
from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict

from agent.tools.tool_models import MeshInput
from modelator_geometry import Mesh

class _TranslateArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),


@tool(args_schema=_TranslateArgs)
def translate_mesh_tool(
    mesh: Mesh | None = None,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, Any]:
    """
    Pass `mesh=null` to use the current mesh from context.
    Translate the mesh by [dx, dy, dz] mm. Pass mesh=null for context mesh."""
    return {"ok": True, "mesh": mesh.translated(np.asarray(shift, dtype=np.float64))}
