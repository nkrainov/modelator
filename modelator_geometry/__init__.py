from __future__ import annotations

from .errors import (
    DISCONNECTED,
    EMPTY_BUFFER,
    INCOMPATIBLE_LOOPS,
    INVALID_JOINT,
    INVALID_MESH,
    SEAM_NOT_CLOSED,
)
from .join import join
from .select import select
from .types import Failure, Joint, Mesh, Part
from .validate import mesh_problems

__version__ = "0.1.0"

__all__ = [
    "DISCONNECTED",
    "EMPTY_BUFFER",
    "INCOMPATIBLE_LOOPS",
    "INVALID_JOINT",
    "INVALID_MESH",
    "SEAM_NOT_CLOSED",
    "Failure",
    "Joint",
    "Mesh",
    "Part",
    "join",
    "mesh_problems",
    "select",
]
