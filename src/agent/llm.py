import json
import logging
from typing import Any, Callable, Sequence

import numpy as np
from langchain_core.messages import BaseMessage, ToolMessage, AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from modelator_geometry import Mesh, Failure
from modelator_geometry.topo import edge_counts

logger = logging.getLogger(__name__)


def mesh_for_llm(mesh: Mesh | None, *, full: bool = False) -> str:
    if mesh is None:
        return json.dumps({"mesh": None})

    if full:
        return json.dumps(
            {
                "vertices": mesh.vertices.tolist(),
                "triangles": mesh.triangles.tolist(),
            },
            ensure_ascii=False,
        )

    if len(mesh.vertices) == 0:
        return json.dumps({"empty": True}, ensure_ascii=False)

    lo = mesh.vertices.min(axis=0)
    hi = mesh.vertices.max(axis=0)
    centroid = mesh.vertices.mean(axis=0)

    if len(mesh.triangles) > 0:
        tri_pts = mesh.vertices[mesh.triangles]
        areas = 0.5 * np.linalg.norm(
            np.cross(
                tri_pts[:, 1] - tri_pts[:, 0],
                tri_pts[:, 2] - tri_pts[:, 0],
            ),
            axis=1,
        )
        area = float(areas.sum())
        counts = edge_counts(mesh.triangles)
        n_boundary = sum(1 for c in counts.values() if c == 1)
    else:
        area = 0.0
        n_boundary = 0

    return json.dumps(
        {
            "n_vertices": int(len(mesh.vertices)),
            "n_triangles": int(len(mesh.triangles)),
            "bbox": {"lo": lo.tolist(), "hi": hi.tolist()},
            "size": (hi - lo).tolist(),
            "centroid": centroid.tolist(),
            "area": round(area, 6),
            "is_closed": n_boundary == 0,
            "n_boundary_edges": int(n_boundary),
        },
        ensure_ascii=False,
    )


def _tool_result_str(result):
    if isinstance(result, dict):
        return json.dumps(
            {k: v for k, v in result.items() if k != "mesh"},
            ensure_ascii=False,
        )
    if isinstance(result, Failure):
        return f"ERROR [{result.code}]: {result.message}"
    if isinstance(result, Mesh):
        return json.dumps({"ok": True, "mesh_summary": mesh_for_llm(result, full=False)})
    return str(result)

def _find_human_index(history: list[BaseMessage]) -> int | None:
    for i, m in enumerate(history):
        if isinstance(m, HumanMessage):
            return i
    return None

class LLM:

    def __init__(self, base_url: str, api_key: str, model: str):
        self.client = ChatOpenAI(
            base_url=base_url,
            api_key=(lambda x: x)(api_key),
            model=model
        )
        self.model = model

    def response(
        self,
        messages: list[BaseMessage],
        validate_function: Callable | None = None,
    ) -> dict[str, Any]:

        llm_response = self.client.invoke(messages)
        content = llm_response.content

        if validate_function is not None and not validate_function(content):
            raise ValueError(f"Ответ не прошёл валидацию: {content!r}")

        if not isinstance(content, dict):
            raise ValueError(f"Ответ не прошёл валидацию: {content!r}")

        return content


    def with_tools(self, tools: Sequence[BaseTool]) -> Runnable:
        return self.client.bind_tools(list(tools))

    def response_with_tools(
            self,
            messages: list[BaseMessage],
            tools: Sequence[BaseTool],
            mesh: Mesh,
            validate_function: Callable | None = None,
            max_iterations: int = 10,
    ) -> Mesh:
        bound = self.client.bind_tools(list(tools))
        tool_map: dict[str, BaseTool] = {t.name: t for t in tools}

        history: list[BaseMessage] = list(messages)

        human_idx = _find_human_index(history)
        if human_idx is None:
            history.append(HumanMessage(content="Task"))
            human_idx = len(history) - 1

        base_content = history[human_idx].content
        if isinstance(base_content, list):
            base_content = "".join(
                p.get("text", "") for p in base_content if isinstance(p, dict)
            )
        history[human_idx] = HumanMessage(
            content=base_content + f"\ninitial mesh:\n{mesh_for_llm(mesh, full=False)}"
        )

        token = mesh

        for step in range(max_iterations):
            logger.info(f"Edit step: {step}")
            ai_msg: AIMessage = bound.invoke(history)
            history.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                content = ai_msg.content

                if isinstance(content, str):
                    try:
                        content = json.loads(content)
                    except json.JSONDecodeError:
                        pass

                # 1. Извлечь mesh (только если dict!) ДО валидации
                if isinstance(content, dict) and isinstance(content.get("mesh"), dict):
                    try:
                        token = Mesh.from_dict(content["mesh"])
                    except Exception:
                        pass

                # 2. Валидация
                if validate_function is not None and not validate_function(content):
                    raise ValueError(f"Ответ не прошёл валидацию: {content!r}")
                if not isinstance(content, dict):
                    raise ValueError(f"Ответ не прошёл валидацию: {content!r}")

                return token

            results: list[tuple[dict, Any]] = []
            for tc in tool_calls:
                name, call_id = tc["name"], tc["id"]
                args = {k: v for k, v in tc["args"].items() if k != "mesh"}
                tool = tool_map.get(name)

                if tool is None:
                    history.append(ToolMessage(
                        content=f"ERROR: unknown tool {name!r}. "
                                f"Available: {sorted(tool_map)}",
                        tool_call_id=call_id, name=name,
                    ))
                    continue

                try:
                    invoke_args = {**args, "mesh": token}
                    result = tool.invoke(invoke_args)
                except Exception as exc:
                    history.append(ToolMessage(
                        content=f"ERROR: {type(exc).__name__}: {exc}",
                        tool_call_id=call_id, name=name,
                    ))
                    continue

                results.append((tc, result))

            for tc, result in results:
                history.append(ToolMessage(
                    content=_tool_result_str(result),
                    tool_call_id=tc["id"],
                    name=tc["name"],
                ))

            mesh_changed = False
            for tc, result in results:
                if isinstance(result, Mesh):
                    token = result
                    mesh_changed = True
                elif isinstance(result, dict) and result.get("ok") and "mesh" in result:
                    token = Mesh.from_dict(result["mesh"])
                    mesh_changed = True

            if mesh_changed:
                history.append(HumanMessage(
                    content=f"[Mesh update] {mesh_for_llm(token, full=False)}"
                ))

        return token