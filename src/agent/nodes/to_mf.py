from agent.models import State
from agent.utils.mesh_to_mf import to_3mf_string


def to_mf(state: State) -> State:
    mfs = []
    for mesh in state["merged_meshes"]:
        mfs.append(to_3mf_string(mesh))

    state["mfs"] = mfs
    return state
