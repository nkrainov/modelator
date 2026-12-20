from pydantic import BaseModel

from modelator_geometry import Part, Joint, Mesh


class State(BaseModel):
    query: str
    error_message: str

    parts: list[Part]
    joint: list[Joint]
    subtasks: dict[str, str] = {}
    merged_meshes: list[Mesh] = []

    mfs: list[str] = []
