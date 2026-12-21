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
3. subtask — ПОДРОБНОЕ описание ФОРМЫ детали на русском (2–4 предложения),
   в котором обязательно указаны:
   - назначение детали в фигуре («столешница», «ножка», «полка», «стенка»);
   - геометрическая форма и размеры: длина × ширина × высота (мм),
     пропорции (плоская плита, вытянутый брусок, тонкая стенка, массивный
     блок и т.п.);
   - ориентация в пространстве: вдоль какой оси вытянута, лежит
     горизонтально или стоит вертикально;
   - положение и примыкание: где находится относительно других деталей,
     какой гранью и с какой деталью соприкасается («опирается на ножки
     по углам», «примыкает сбоку к задней стенке»);
   - особенности формы, если они подразумеваются запросом: симметрия,
     скосы/фаски, утонения, выступы, вырезы, скругления (описывай словами,
     даже если коробка их не воспроизводит точно — это ориентир для
     дальнейшей модификации).

   Пример хорошего subtask:
     «Столешница: горизонтальная плита 800×600×30 мм, вытянута по X и Y,
      массивная, плоская. Верхняя часть стола, лежит в плоскости XY.
      Нижней гранью опирается на четыре ножки, установленные по углам.»

   Пример хорошего subtask (с особенностью формы):
     «Ножка передняя правая: вертикальный брусок 50×50×700 мм, вытянут
      по Z. Стоит в правом переднем углу под столешницей. Верхним торцом
      примыкает к нижней грани столешницы, нижним — опирается на пол.»

   Пример плохого subtask (слишком кратко):
     «столешница»

4. Детали не должны пересекаться (по возможности) — соседние
   соприкасаются гранями.
5. Координаты в миллиметрах. Числа — обычные float, без единиц измерения.
6. Если в запросе явно указаны размеры — используй их. Если нет —
   придумай разумные (например, 100×100×100 для куба, 10–50 мм для
   мелких деталей).
7. Описания формы в subtask должны быть согласованными между всеми
   деталями фигуры: единый уровень детализации, геометрически
   совместимые размеры и примыкания. Не придумывай особенностей,
   противоречащих запросу или соседним деталям (не описывай скос,
   если деталь должна плотно примыкать этой гранью к другой).
8. НЕ указывай цвет, материал, текстуру, стиль, бренд, освещение и
   прочие нефомические свойства. Описывай только геометрию и
   пространственное положение.

Верни список деталей — не одну, а ВСЕ, из которых состоит фигура.
Для каждой детали верни subtask (подробное описание формы) и
vertices (8 точек коробки).\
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