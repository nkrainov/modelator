"""LangChain-тул: исполнить Python-скрипт над Mesh."""
from __future__ import annotations

from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, ConfigDict

from agent.tools.tool_models import MeshInput
from agent.utils.script_execution import run_script
from modelator_geometry.types import Mesh, Failure

class _ScriptArgs(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    mesh: MeshInput
    script: str


@tool(args_schema=_ScriptArgs)
def run_mesh_script(mesh: Mesh | dict, script: str) -> dict[str, Any]:
    """Execute a Python script that transforms a 3D triangle mesh.

    Pass `mesh=null` to use the current mesh from context.

    The tool is useful for geometric operations that the model cannot do
    natively: building a box, joining two meshes along a joint zone,
    selecting vertices in a box, moving/scaling the mesh, etc.

    Input `mesh` must be a JSON object with two keys:
      - "vertices":  list of [x, y, z] coordinates (float, millimeters)
      - "triangles": list of [i, j, k] vertex indices (int, 0-based)

    The script runs in a restricted namespace. It receives a variable
    `mesh` (a copy of the input). The script must EITHER:
      - define `def run(mesh): ...` returning a new Mesh or None, OR
      - set a top-level variable `result = Mesh(...)` (or `result = None`).

    Names injected into the namespace:
      Mesh, Part, Joint, Failure, join, select, box, np, numpy, math
      plus restricted builtins (no open/eval/exec/__import__).

    Allowed imports (whitelist):
      math, numpy, collections, itertools, functools, typing,
      dataclasses, json, re

    Common patterns:
      # Scale mesh by 2x
      def run(mesh):
          return Mesh(mesh.vertices * 2, mesh.triangles)

      # Build a box from 8 corners and join it to the input mesh
      def run(mesh):
          b = box([[0,0,0],[10,0,0],[10,5,0],[0,5,0],
                   [0,0,3],[10,0,3],[10,5,3],[0,5,3]])
          j = Joint(a="a", b="b", min=[0,0,0], max=[10,5,3])
          return join(mesh, b, j)

    Returns a JSON object:
      - {"ok": true,  "mesh": {...} | null}   on success
      - {"ok": false, "error": code, "message": text}  on failure
    """


    result = run_script(script, mesh)

    if result is None:
        return {"ok": True, "mesh": None}

    if isinstance(result, Failure):
        return {"ok": False, "error": result.code, "message": result.message}

    return {"ok": True, "mesh": result.to_dict()}


# Обычная функция-обёртка (если нужна без LangChain-обвязки)
def run_mesh_script_fn(mesh: Mesh | dict, script: str) -> Mesh | None | Failure:
    """То же, что и тул, но возвращает Mesh/Failure напрямую, без JSON."""
    return run_script(script, mesh)