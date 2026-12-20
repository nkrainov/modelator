from langchain_core.tools import tool

from modelator_geometry import Mesh, Failure
from modelator_geometry.box import box


@tool
def make_box_tool(mesh:Mesh, vertices: list[list[float]]) -> Mesh | Failure:
    """
    Pass `mesh=null` to use the current mesh from context.
    Build a rectangular box Mesh from 8 corner vertices forming
    {x0,x1} x {y0,y1} x {z0,z1}. Returns Mesh or Failure."""
    return box(vertices)