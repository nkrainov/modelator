from typing import Annotated, Any

from pydantic import WithJsonSchema

from modelator_geometry import Mesh

_MESH_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "vertices": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
            },
        },
        "triangles": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 3,
                "maxItems": 3,
            },
        },
    },
    "required": ["vertices", "triangles"],
}

MeshInput = Annotated[Mesh | dict[str, Any], WithJsonSchema(_MESH_JSON_SCHEMA)]