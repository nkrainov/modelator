from agent.tools.bounds import mesh_bounds_tool
from agent.tools.box import make_box_tool
from agent.tools.checker import mesh_problems_tool
from agent.tools.rotate import rotate_current_mesh_90
from agent.tools.scale import scale_mesh_tool
from agent.tools.script import run_mesh_script
from agent.tools.select_vertices import select_vertices_tool
from agent.tools.stats import mesh_stats_tool
from agent.tools.translate import translate_mesh_tool

tools = [
    mesh_bounds_tool,
    make_box_tool,
    mesh_problems_tool,
    rotate_current_mesh_90,
    scale_mesh_tool,
    run_mesh_script,
    select_vertices_tool,
    mesh_stats_tool,
    translate_mesh_tool
]
