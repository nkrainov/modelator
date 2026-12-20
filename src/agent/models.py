from pydantic import BaseModel, ConfigDict

from modelator_geometry import Part, Joint, Mesh


class State(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    query: str
    error_message: str = ""

    parts: list[Part] = []
    joints: list[Joint] = []
    subtasks: dict[str, str] = {}
    merged_meshes: list[Mesh] = []

    mfs: list[str] = []
    threemf: str = ""