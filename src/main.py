from __future__ import annotations

import logging
from typing import Any

import uvicorn
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from agent.graph import Starter
from agent.llm import LLM
from agent.models import State
from agent.utils.mesh_to_mf import to_3mf_xml
from config import Settings

logger = logging.getLogger(__name__)

app = FastAPI(title="Mesh Processor API", version="0.1.0")

# --- Синглтоны: создаются один раз на старте процесса ---
_settings = Settings()
_llm = LLM(
    base_url=_settings.base_url,
    api_key=_settings.api_key,
    model=_settings.model,
)
_starter = Starter(_llm)


class ProcessRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Описание фигуры")


class PartOut(BaseModel):
    id: str
    mesh: dict[str, Any]


class ProcessResponse(BaseModel):
    ok: bool
    error: str | None = None
    parts: list[PartOut] = Field(default_factory=list)
    merged_meshes: list[dict[str, Any]] = Field(default_factory=list)
    subtasks: dict[str, str] = Field(default_factory=dict)
    error_message: str = ""
    xml: list[str] = Field(default_factory=list)

# ---------- Хелперы ----------

def _parse_request(req: ProcessRequest) -> State:
    return State(
        query=req.query,
    )


def _state_to_response(result: Any) -> ProcessResponse:
    """Приводит результат graph.invoke (State или dict) к ProcessResponse."""
    if isinstance(result, dict):
        try:
            result = State(**result)
        except Exception as exc:
            return ProcessResponse(ok=False, error=f"unexpected result: {exc}")

    if not isinstance(result, State):
        return ProcessResponse(
            ok=False, error=f"unexpected result type: {type(result).__name__}"
        )

    return ProcessResponse(
        ok=True,
        parts=[PartOut(id=p.id, mesh=p.mesh.to_dict()) for p in result.parts],
        merged_meshes=[m.to_dict() for m in getattr(result, "merged_meshes", [])],
        xml=[
            to_3mf_xml(m)
            for m in getattr(result, "merged_meshes", [])
        ],
        subtasks=dict(result.subtasks),
        error_message=result.error_message,
    )



@app.post("/process", response_model=ProcessResponse)
async def process(req: ProcessRequest) -> ProcessResponse:
    """Прогоняет запрос через граф: create_parts → edit_parts → join."""
    try:
        state = _parse_request(req)
    except Exception as exc:
        return ProcessResponse(ok=False, error=f"invalid state: {exc}")

    try:
        # graph.invoke синхронный (внутри — LLM-вызовы) →
        # не блокируем event loop, уходим в threadpool
        result = await run_in_threadpool(_starter.invoke, state)
    except Exception as exc:
        logger.exception("graph failed")
        return ProcessResponse(ok=False, error=f"{type(exc).__name__}: {exc}")

    # Starter.invoke сам ловит исключения и возвращает {"error": "..."}
    if isinstance(result, dict) and isinstance(result.get("error"), str):
        return ProcessResponse(ok=False, error=result["error"])

    return _state_to_response(result)



if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000)