import base64
import io
import zipfile

import xml.etree.ElementTree as ET

from agent.models import State
from agent.utils.mesh_to_mf import _RELS, _CONTENT_TYPES, _NS_CORE, to_3mf_xml
from modelator_geometry import Mesh


def xml_to_3mf_bytes(xml: str) -> bytes:
    """Упаковывает готовый XML модели (3D/3dmodel.model) в 3MF (ZIP).

    ⚠️ Ожидается, что `xml` — валидный <model>...</model>, например из
    `to_3mf_xml(mesh)` или сгенерированный LLM. Никакой проверки
    содержимого не делается — только упаковка в OPC-контейнер.
    """
    if not isinstance(xml, str) or not xml.strip():
        raise ValueError("xml должен быть непустой строкой")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _RELS)
        zf.writestr("3D/3dmodel.model", xml)
    return buf.getvalue()


def xml_to_3mf_string(xml: str) -> str:
    """3MF (base64-строка) из готового XML модели."""
    return base64.b64encode(xml_to_3mf_bytes(xml)).decode("ascii")

def _model_xml_multi(meshes: list[Mesh]) -> str:
    """Собирает XML <model> с несколькими <object> — по одному на Mesh."""
    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<model unit="millimeter" xml:lang="en-US" xmlns="{_NS_CORE}">',
        "  <resources>",
    ]
    for obj_id, mesh in enumerate(meshes, start=1):
        lines.append(f'    <object id="{obj_id}" type="model">')
        lines.append("      <mesh>")
        lines.append("        <vertices>")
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
        lines.append("        </triangles>")
        lines.append("      </mesh>")
        lines.append("    </object>")
    lines.append("  </resources>")
    lines.append("  <build>")
    for obj_id in range(1, len(meshes) + 1):
        lines.append(f'    <item objectid="{obj_id}" />')
    lines.append("  </build>")
    lines.append("</model>")
    lines.append("")
    return "\n".join(lines)


def to_3mf_multi_bytes(meshes: list[Mesh]) -> bytes:
    """Один 3MF-файл с несколькими объектами (мультиобъектный)."""
    if not meshes:
        raise ValueError("meshes пуст")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _RELS)
        zf.writestr("3D/3dmodel.model", _model_xml_multi(meshes))
    return buf.getvalue()


def to_3mf_multi_string(meshes: list[Mesh]) -> str:
    """То же, но base64-строка (для JSON/HTTP)."""
    return base64.b64encode(to_3mf_multi_bytes(meshes)).decode("ascii")

def xmls_to_3mf_bytes(xmls: list[str]) -> bytes:
    """Объединяет несколько XML-документов <model> в один 3MF.

    Каждый xml — это, например, результат `to_3mf_xml(mesh)`.
    Объекты из всех xml перенумеровываются (id 1, 2, 3, ...) и
    попадают в общий <resources>, а в <build> перечисляются все.
    """
    if not xmls:
        raise ValueError("xmls пуст")

    ET.register_namespace("", _NS_CORE)   # чтобы не было ns0: префиксов
    combined = ET.Element(
        f"{{{_NS_CORE}}}model",
        {"unit": "millimeter", "xml:lang": "en-US"},
    )
    resources = ET.SubElement(combined, f"{{{_NS_CORE}}}resources")
    build = ET.SubElement(combined, f"{{{_NS_CORE}}}build")

    next_id = 1
    for i, xml in enumerate(xmls):
        try:
            root = ET.fromstring(xml)
        except ET.ParseError as exc:
            raise ValueError(f"xml[{i}]: не парсится: {exc}") from exc

        res = root.find(f"{{{_NS_CORE}}}resources")
        if res is None:
            raise ValueError(f"xml[{i}]: нет <resources>")

        for obj in res.findall(f"{{{_NS_CORE}}}object"):
            obj.set("id", str(next_id))
            resources.append(obj)
            ET.SubElement(
                build, f"{{{_NS_CORE}}}item", {"objectid": str(next_id)}
            )
            next_id += 1

    model_xml = ET.tostring(
        combined, encoding="utf-8", xml_declaration=True
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", _CONTENT_TYPES)
        zf.writestr("_rels/.rels", _RELS)
        zf.writestr("3D/3dmodel.model", model_xml)
    return buf.getvalue()


def xmls_to_3mf_string(xmls: list[str]) -> str:
    """3MF (base64) из нескольких XML-моделей."""
    return base64.b64encode(xmls_to_3mf_bytes(xmls)).decode("ascii")

def to_mf(state: State) -> State:
    mfs = []
    for mesh in state.merged_meshes:
        mfs.append(to_3mf_xml(mesh))

    state.mfs = mfs

    meshes = getattr(state, "merged_meshes", []) or []
    if not meshes:
        state.threemf = ""
        state.error_message = ""
        return state

    try:
        threemf = to_3mf_multi_string(meshes)
    except Exception as exc:
        state.threemf = ""
        state.error_message = f"3MF: {type(exc).__name__}: {exc}"
        return state

    state.threemf = threemf
    state.error_message = ""
    return state

