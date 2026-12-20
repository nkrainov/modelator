from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict

from agent.tools.tool_models import MeshInput
from modelator_geometry import Mesh, Failure
from modelator_geometry.box import box

class _BoxArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput
    vertices: list[list[float]]

@tool(args_schema=_BoxArgs)
def make_box_tool(mesh:Mesh | dict, vertices: list[list[float]]) -> Mesh | Failure:
    """
    Pass `mesh=null` to use the current mesh from context.
    Build a rectangular box Mesh from 8 corner vertices forming
    {x0,x1} x {y0,y1} x {z0,z1}. Returns Mesh or Failure."""
    return box(vertices)