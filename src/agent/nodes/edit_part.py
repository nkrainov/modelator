"""Тулы, мутирующие текущий mesh в ContextVar."""
from __future__ import annotations

from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from agent.models import State
from agent.tools import tools
from modelator_geometry import Mesh, mesh_problems, Part


def validate_final_response(content: Any) -> bool:
    """Финальный ответ LLM — dict с полями `status` и `summary`."""
    if not isinstance(content, dict):
        return False
    if content.get("status") not in ("ok", "error"):
        return False
    if not isinstance(content.get("summary"), str):
        return False
    return True


def validate_mesh_after(mesh: Mesh | None) -> list[str]:
    """Итоговый mesh должен быть непустым и без проблем (mesh_problems)."""
    if mesh is None:
        return ["mesh не установлен в контексте"]
    if len(mesh.vertices) == 0:
        return ["mesh пуст (нет вершин)"]
    if len(mesh.triangles) == 0:
        return ["mesh пуст (нет треугольников)"]
    return mesh_problems(mesh)


SYSTEM_PROMPT = """Ты — модификатор 3D-сеток. У тебя в контексте одна деталь (Part).
Используй инструменты, чтобы применить запрос пользователя к этой детали.
Можно комбинировать инструменты в любом порядке.

Когда закончишь — верни СТРОГО JSON (без markdown и пояснений):
  {"status": "ok", "summary": "<что сделано, коротко>"}

Если выполнить не удалось — верни:
  {"status": "error", "summary": "<причина>"}"""


def create_modify_parts(llm):
    """Фабрика узла графа: модифицирует каждую Part своим набором вызовов тулов.

    На каждую Part:
      1. Установить её mesh в ContextVar (копию).
      2. Вызвать LLM с тулами, мутирующими контекст.
      3. Проверить: (а) ответ LLM валиден (dict с status/summary),
                     (б) итоговый mesh валиден (mesh_problems пуст).
      4. Успех → заменить Part, ошибка → оставить оригинал + записать в error_message.
    """

    def modify_parts(state: State) -> State:
        new_parts: list[Part] = []
        errors: list[str] = []

        for part in state.parts:
            try:
                part.mesh = llm.response_with_tools(
                    messages=[
                        SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(
                            content=(
                                f"Part id={part.id!r} "
                                f"({len(part.mesh.vertices)} vertices, "
                                f"{len(part.mesh.triangles)} triangles).\n"
                                f"Task: {state.query}"
                            )
                        ),
                    ],
                    tools=tools,
                    validate_function=validate_final_response,
                    mesh=part.mesh,
                )

                new_mesh = part.mesh
                problems = validate_mesh_after(new_mesh)
                if problems:
                    errors.append(f"{part.id}: {problems}")
                    new_parts.append(part)
                    continue

                new_parts.append(Part(part.id, new_mesh))

            except Exception as exc:
                errors.append(f"{part.id}: {type(exc).__name__}: {exc}")
                new_parts.append(part)

        state.parts = new_parts
        state.error_message = "; ".join(errors)
        return state

    return modify_parts