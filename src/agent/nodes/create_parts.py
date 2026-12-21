import logging

from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field

from agent.llm import LLM
from agent.models import State
from modelator_geometry import Part, Failure, mesh_problems
from modelator_geometry.box import box
from modelator_geometry.find_joints import find_joints

logger = logging.getLogger(__name__)


class PartSpec(BaseModel):
    subtask: str = Field(
        description="Short description of this part (in Russian).",
    )
    vertices: list[list[float]] = Field(
        min_length=8,
        max_length=8,
        description=(
            "Exactly 8 corner points [x, y, z] in millimeters. "
            "They must form the Cartesian product {x0,x1} × {y0,y1} × {z0,z1} "
            "— a rectangular box (axis-aligned parallelepiped)."
        ),
    )


class CreatePartsResponse(BaseModel):
    parts: list[PartSpec] = Field(
        min_length=1,
        description="List of rectangular parts the figure consists of.",
    )


CREATE_SYSTEM_PROMPT = """\
Ты — генератор 3D-деталей. По запросу пользователя разбей фигуру на
прямоугольные параллелепипеды (коробки). Каждая деталь — отдельный
axis-aligned параллелепипед в мировых координатах (мм).

ПРАВИЛА:

1. Каждая деталь задаётся 8 вершинами — ровно 8 точек [x, y, z].
2. Эти 8 точек должны образовывать декартово произведение
   {x0, x1} × {y0, y1} × {z0, z1}, то есть по каждой оси должно быть
   ровно 2 разных значения координат, и все 8 комбинаций должны
   присутствовать. Например, для коробки 10×5×3 с угла (0,0,0):
   [[0,0,0],[10,0,0],[10,5,0],[0,5,0],
    [0,0,3],[10,0,3],[10,5,3],[0,5,3]]
3. subtask — краткое описание детали на русском (1–5 слов):
   «пол», «стенка левая», «крышка», «ножка передняя правая» и т.п.
4. Детали не должны пересекаться (по возможности) — соседние
   соприкасаются гранями.
5. Координаты в миллиметрах. Числа — обычные float, без единиц измерения.
6. Если в запросе явно указаны размеры — используй их. Если нет —
   придумай разумные (например, 100×100×100 для куба, 10–50 мм для
   мелких деталей).

Верни список деталей — не одну, а ВСЕ, из которых состоит фигура.\
"""

def create_parts(llm: LLM):

    def create_parts_node(state: State) -> State:
        structured = llm.client.with_structured_output(CreatePartsResponse)

        try:
            response: CreatePartsResponse = structured.invoke([
                SystemMessage(content=CREATE_SYSTEM_PROMPT),
                HumanMessage(content=f"Query: {state.query}"),
            ])
        except Exception as exc:
            state.parts = []
            state.subtasks = {}
            state.error_message = f"LLM: {type(exc).__name__}: {exc}"
            return state

        new_parts: list[Part] = []
        subtasks: dict[str, str] = {}
        errors: list[str] = []

        logger.info(f"Created {len(response.parts)} parts.")

        for i, spec in enumerate(response.parts):
            part_id = f"part_{i}"

            # 1. Строим Mesh из 8 вершин (box валидирует «параллелепипедность»)
            result = box(spec.vertices)
            if isinstance(result, Failure):
                errors.append(f"{part_id}: {result.code}: {result.message}")
                continue

            # 2. Доп. валидация Mesh (нулевая площадь, индексы)
            problems = mesh_problems(result)
            if problems:
                errors.append(f"{part_id}: " + "; ".join(problems))
                continue

            new_parts.append(Part(part_id, result))
            subtasks[part_id] = spec.subtask.strip() or part_id

        if not new_parts:
            errors.append("ни одной валидной детали не получилось")

        state.parts = new_parts
        state.joints = find_joints(state.parts)
        state.subtasks = subtasks
        state.error_message = "; ".join(errors)
        return state

    return create_parts_node