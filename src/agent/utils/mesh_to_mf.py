"""Экспорт Mesh в формат 3MF (3D Manufacturing Format)."""
from __future__ import annotations

import base64
import io
import zipfile
from pathlib import Path

from modelator_geometry import Mesh


_NS_CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"

_CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""

_RELS = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Target="/3D/3dmodel.model" Id="rel0"
                Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""


def _model_xml(mesh: Mesh, object_id: str = "1") -> str:
    """Собирает XML-документ 3D/3dmodel.model для одной Mesh."""
    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{_NS_CORE}">',
        "  <resources>",
        f'    <object id="{object_id}" type="model">',
        "      <mesh>",
        "        <vertices>",
    ]
    for x, y, z in mesh.vertices.tolist():
        lines.append(
            f'          <vertex x="{x:.6f}" y="{y:.6f}" z="{z:.6f}" />'
        )
    lines.append("        </vertices>")
    lines.append("        <triangles>")
    for v1, v2, v3 in mesh.triangles.tolist():
        lines.append(
            f'          <triangle v1="{v1}" v2="{v2}" v3="{v3}" />'
        )
    lines.extend([
        "        </triangles>",
        "      </mesh>",
        "    </object>",
        "  </resources>",
        "  <build>",
        f'    <item objectid="{object_id}" />',
        "  </build>",
        "</model>",
        "",
    ])
    return "\n".join(lines)


def to_3mf_bytes(mesh: Mesh, object_id: str = "1") -> bytes:
    """Возвращает содержимое 3MF-файла в виде bytes (удобно для in-memory)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _RELS)
        zf.writestr("3D/3dmodel.model", _model_xml(mesh, object_id))
    return buf.getvalue()


def to_3mf(mesh: Mesh, path: str | Path, object_id: str = "1") -> Path:
    """Сохраняет Mesh в 3MF-файл. Возвращает Path сохранённого файла.

    Пример:
        to_3mf(mesh, "part.3mf")
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(to_3mf_bytes(mesh, object_id))
    return p

def to_3mf_string(mesh: Mesh, object_id: str = "1") -> str:
    """Возвращает 3MF в виде base64-строки (ASCII, безопасна для JSON/HTTP).

    Пример:
        s = to_3mf_string(mesh)
        # 'UEsDBBQAAAAIAA...'
    """
    return base64.b64encode(to_3mf_bytes(mesh, object_id)).decode("utf-8")

def to_3mf_xml_bytes(mesh: Mesh, object_id: str = "1") -> bytes:
    """То же, что `to_3mf_xml`, но в bytes (для записи в файл)."""
    return _model_xml(mesh, object_id).encode("utf-8")

def to_3mf_xml_file(mesh: Mesh, path: str | Path, object_id: str = "1") -> Path:
    """Сохраняет XML 3MF в файл (с расширением .model или .xml)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(to_3mf_xml_bytes(mesh, object_id))
    return p

def to_3mf_xml(mesh: Mesh, object_id: str = "1") -> str:
    """Возвращает только XML-часть 3MF (содержимое 3D/3dmodel.model).

    ⚠️ Это НЕ валидный 3MF-файл: отсутствуют [Content_Types].xml и
    _rels/.rels, без которых ZIP-контейнер не соберётся. Для загрузки
    в слайсер используйте `to_3mf_bytes` / `to_3mf_string` (base64).

    Пригодится для отладки, логов, или если вы сами упакуете XML
    в нужный контейнер.
    """
    return _model_xml(mesh, object_id)