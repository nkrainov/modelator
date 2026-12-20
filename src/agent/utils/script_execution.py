from __future__ import annotations

import ast
from typing import Any

import numpy as np

from modelator_geometry import Mesh, Part, Joint, Failure, join, select, INVALID_MESH
from modelator_geometry.box import box


class ScriptValidationError(ValueError):
    """Скрипт не прошёл AST-валидацию."""


_FORBIDDEN_NAMES = frozenset({
    "__import__", "eval", "exec", "compile", "open", "input",
    "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr",
    "hasattr", "breakpoint", "memoryview",
    "__builtins__", "__loader__", "__spec__", "__file__", "__package__",
})

_FORBIDDEN_ATTR_NAMES = frozenset({
    # файловый I/O у numpy / json
    "tofile", "dump", "load", "fromfile", "memmap",
    # фреймы / код / глобальные пространства — для побегов из песочницы
    "gi_frame", "gi_code", "cr_frame", "cr_code",
    "f_globals", "f_locals", "f_back", "f_builtins",
    "tb_frame", "tb_next", "tb_lasti",
    "co_code", "co_consts", "co_names", "co_varnames",
})

_ALLOWED_IMPORTS = frozenset({
    "math", "numpy", "collections", "itertools", "functools",
    "typing", "dataclasses", "json", "re",
})


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Замена __import__: разрешает только модули из белого списка."""
    if level != 0:
        raise ImportError("относительный импорт запрещён")
    root = name.split(".")[0]
    if root not in _ALLOWED_IMPORTS:
        raise ImportError(f"импорт модуля {name!r} запрещён")
    return __import__(name, globals, locals, fromlist, level)


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float,
    "frozenset": frozenset, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "map": map, "max": max, "min": min,
    "range": range, "reversed": reversed, "round": round,
    "set": set, "sorted": sorted, "str": str, "sum": sum, "tuple": tuple,
    "zip": zip, "print": print, "object": object,
    "True": True, "False": False, "None": None,
    "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
    "KeyError": KeyError, "IndexError": IndexError, "RuntimeError": RuntimeError,
    "AssertionError": AssertionError, "StopIteration": StopIteration,
    "__import__": _safe_import,
}


def _validate_ast(tree: ast.AST) -> None:
    """Проходит по всем узлам AST. Бросает ScriptValidationError при нарушении."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    raise ScriptValidationError(f"импорт запрещён: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module is None or node.level != 0:
                raise ScriptValidationError("относительный импорт запрещён")
            root = node.module.split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                raise ScriptValidationError(f"импорт из запрещён: {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in _FORBIDDEN_ATTR_NAMES:
                raise ScriptValidationError(f"доступ к атрибуту запрещён: {node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                raise ScriptValidationError(f"имя запрещено: {node.id}")
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in _FORBIDDEN_NAMES:
                raise ScriptValidationError(f"вызов запрещён: {func.id}")
            if isinstance(func, ast.Attribute) and func.attr in _FORBIDDEN_NAMES:
                raise ScriptValidationError(f"вызов метода запрещён: {func.attr}")
        elif isinstance(node, ast.ClassDef):
            raise ScriptValidationError("определение классов запрещено")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await)):
            raise ScriptValidationError("async-конструкции запрещены")


def _safe_namespace(mesh_copy: Mesh) -> dict[str, Any]:
    return {
        "__builtins__": dict(_SAFE_BUILTINS),
        "np": np,
        "numpy": np,
        "Mesh": Mesh,
        "Part": Part,
        "Joint": Joint,
        "Failure": Failure,
        "join": join,
        "select": select,
        "box": box,
        "mesh": mesh_copy,
        "result": None,
    }


def run_script(script: str, mesh: Mesh) -> Mesh | None | Failure:
    """Выполняет сгенерированный Python-скрипт над копией Mesh.

    Скрипт получает переменную ``mesh`` (копию) и возвращает результат одним из способов:

    1. Определить функцию ``run(mesh) -> Mesh | None`` — она будет вызвана.
    2. Установить переменную ``result`` верхнего уровня в Mesh или None.

    Доступные имена: ``mesh``, ``Mesh``, ``Part``, ``Joint``, ``Failure``,
    ``join``, ``select``, ``box``, ``np``/``numpy``.

    Импорты разрешены для белого списка: math, numpy, collections,
    itertools, functools, typing, dataclasses, json, re.

    Возвращает:
        Mesh    — результат работы скрипта;
        None    — скрипт явно вернул None;
        Failure — ошибка валидации AST или ошибка исполнения.
    """
    if not isinstance(mesh, Mesh):
        return Failure(INVALID_MESH, f"ожидался Mesh, получен {type(mesh).__name__}")

    try:
        tree = ast.parse(script, mode="exec")
    except SyntaxError as exc:
        return Failure(INVALID_MESH, f"синтаксическая ошибка: {exc}")

    try:
        _validate_ast(tree)
    except ScriptValidationError as exc:
        return Failure(INVALID_MESH, f"валидация AST: {exc}")

    mesh_copy = mesh.copy()
    ns = _safe_namespace(mesh_copy)

    try:
        code = compile(tree, "<script>", "exec")
        exec(code, ns, ns)  # noqa: S102 — намеренный exec после AST-валидации
    except Exception as exc:
        return Failure(INVALID_MESH, f"ошибка исполнения: {type(exc).__name__}: {exc}")

    run_fn = ns.get("run")
    if callable(run_fn):
        try:
            result = run_fn(mesh_copy)
        except Exception as exc:
            return Failure(INVALID_MESH, f"ошибка в run(): {type(exc).__name__}: {exc}")
    else:
        result = ns.get("result")

    if result is None:
        return None
    if isinstance(result, Mesh):
        return result
    if isinstance(result, Failure):
        return result
    return Failure(
        INVALID_MESH,
        f"скрипт вернул {type(result).__name__}, ожидалось Mesh, Failure или None",
    )