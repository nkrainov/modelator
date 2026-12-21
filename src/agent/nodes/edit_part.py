"""Тулы, мутирующие текущий mesh в ContextVar."""
from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from agent.models import State
from agent.tools import tools
from modelator_geometry import Mesh, mesh_problems, Part

logger = logging.getLogger(__name__)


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


SYSTEM_PROMPT = """Ты — модификатор 3D-сеток. У тебя в контексте одна деталь (Part)
с текущей сеткой: вершины (vertices) и треугольники (triangles).

ИНСТРУМЕНТЫ
У тебя есть инструменты, которые получают текущий mesh и возвращают
обновлённый mesh (в виде {"ok": true, "mesh": {"vertices": [...], "triangles": [...]}}).
Используй их, чтобы применить запрос пользователя. Можно комбинировать
инструменты в любом порядке. Последний успешный результат инструмента
содержит актуальный mesh — именно его нужно вернуть в финальном ответе.

ПРАВИЛА
1. Не придумывай координаты и индексы треугольников «от себя» —
   бери их из последнего результата инструмента или из исходного mesh.
2. Если инструмент вернул ошибку ("ok": false) — не игнорируй её:
   либо исправь вызов, либо заверши с "status": "error".
3. Если пользователь просит изменить геометрию (масштаб, сдвиг, поворот,
   построить новую форму и т.п.) — обязательно примени инструмент;
   не отвечай "ok" без реального изменения mesh.
4. Если изменение невозможно — верни "status": "error" и объясни причину
   в "summary". В поле "mesh" при этом верни текущий (неизменённый) mesh.

ФИНАЛЬНЫЙ ОТВЕТ
Когда закончишь — верни СТРОГО JSON (без markdown, без пояснений,
без комментариев), содержащий три поля:

  {
    "status": "ok" | "error",
    "summary": "<кратко: что сделано или почему не удалось>",
    "mesh": {
      "vertices": [[x, y, z], ...],
      "triangles": [[i, j, k], ...]
    }
  }

Требования к полю "mesh":
- "vertices" — список троек чисел [x, y, z] (мм), те же, что в актуальном mesh.
- "triangles" — список троек целых индексов [i, j, k] в vertices.
- Это должен быть ИТОГОВЫЙ mesh после всех вызовов инструментов.
- Если инструменты не вызывались — верни исходный mesh без изменений.
- Если инструмент вернул обновлённый mesh — скопируй его в "mesh" точно,
  без округлений и перестановок.

Пример успешного ответа:
  {"status": "ok", "summary": "увеличено в 2 раза", "mesh": {"vertices": [[0,0,0], [20,0,0], [20,10,0], [0,10,0], [0,0,6], [20,0,6], [20,10,6], [0,10,6]], "triangles": [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[3,0,4],[3,4,7],[1,2,6],[1,6,5]]}}

Пример ответа с ошибкой:
  {"status": "error", "summary": "инструмент вернул EMPTY_BUFFER: в зоне нет вершин", "mesh": {"vertices": [...], "triangles": [...]}}"""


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
            logger.info(f"Editing part {part.id} with subtask {state.subtasks[part.id]}")

            try:
                part.mesh = llm.response_with_tools(
                    messages=[
                        SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(
                            content=(
                                f"Part id={part.id!r} "
                                f"({len(part.mesh.vertices)} vertices, "
                                f"{len(part.mesh.triangles)} triangles).\n"
                                f"Task: {state.subtasks[part.id]}"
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