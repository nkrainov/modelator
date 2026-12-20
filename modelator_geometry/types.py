from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _as_vertices(value) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0:
        arr = arr.reshape(0, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"vertices должен быть списком троек [x, y, z], получена форма {arr.shape}")
    return arr


def _as_triangles(value) -> np.ndarray:
    raw = np.asarray(value)
    if raw.size == 0:
        return np.zeros((0, 3), dtype=np.int64)
    if np.issubdtype(raw.dtype, np.floating):
        if not np.isfinite(raw).all() or not np.all(raw == np.floor(raw)):
            raise ValueError("индексы triangles должны быть целыми числами")
    elif not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("треугольники должны быть тройками целых индексов [i, j, k]")
    arr = raw.astype(np.int64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"triangles должен быть списком троек [i, j, k], получена форма {arr.shape}")
    return arr


def _as_point3(value) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.shape != (3,):
        raise ValueError(f"ожидалась точка [x, y, z], получена форма {arr.shape}")
    return arr


@dataclass(eq=False)
class Mesh:
    """Сетка: вершины в мировых координатах (мм) и треугольники тремя индексами вершин."""

    vertices: np.ndarray
    triangles: np.ndarray

    def __post_init__(self):
        self.vertices = _as_vertices(self.vertices)
        self.triangles = _as_triangles(self.triangles)

    @classmethod
    def from_dict(cls, data: dict) -> Mesh:
        return cls(vertices=data["vertices"], triangles=data["triangles"])

    @classmethod
    def empty(cls) -> Mesh:
        return cls(vertices=np.zeros((0, 3)), triangles=np.zeros((0, 3), dtype=np.int64))

    def to_dict(self) -> dict:
        return {"vertices": self.vertices.tolist(), "triangles": self.triangles.tolist()}

    def copy(self) -> Mesh:
        return Mesh(self.vertices.copy(), self.triangles.copy())

    def translated(self, shift) -> Mesh:
        return Mesh(self.vertices + _as_point3(shift), self.triangles.copy())

    def __len__(self) -> int:
        return len(self.vertices)


@dataclass(eq=False)
class Part:
    """Деталь: идентификатор и сетка."""

    id: str
    mesh: Mesh

    def __post_init__(self):
        self.id = str(self.id)

    @classmethod
    def from_dict(cls, data: dict) -> Part:
        return cls(id=data["id"], mesh=Mesh.from_dict(data["mesh"]))

    def to_dict(self) -> dict:
        return {"id": self.id, "mesh": self.mesh.to_dict()}

    def translated(self, shift) -> Part:
        return Part(self.id, self.mesh.translated(shift))


@dataclass(eq=False)
class Joint:
    """Зона соединения: оси min/max задают параллелепипед в мировых координатах."""

    a: str
    b: str
    min: np.ndarray
    max: np.ndarray

    def __post_init__(self):
        self.a = str(self.a)
        self.b = str(self.b)
        self.min = _as_point3(self.min)
        self.max = _as_point3(self.max)

    @classmethod
    def from_dict(cls, data: dict) -> Joint:
        return cls(a=data["a"], b=data["b"], min=data["min"], max=data["max"])

    @classmethod
    def around(cls, a, b, mesh: Mesh | dict, vertex_ids, thickness) -> Joint:
        """Зона соединения вокруг вершин vertex_ids детали mesh, расширенная на thickness."""
        from .zone import buffer_zone

        lo, hi = buffer_zone(mesh, vertex_ids, thickness)
        return cls(a, b, lo, hi)

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b, "min": self.min.tolist(), "max": self.max.tolist()}

    @property
    def lo(self) -> np.ndarray:
        return np.minimum(self.min, self.max)

    @property
    def hi(self) -> np.ndarray:
        return np.maximum(self.min, self.max)

    @property
    def center(self) -> np.ndarray:
        return (self.lo + self.hi) / 2.0


@dataclass(frozen=True)
class Failure:
    """Результат неудачной операции: машинный код и человекочитаемое пояснение."""

    code: str
    message: str


def as_mesh(value: Mesh | dict) -> Mesh:
    return value if isinstance(value, Mesh) else Mesh.from_dict(value)


def as_part(value: Part | dict) -> Part:
    return value if isinstance(value, Part) else Part.from_dict(value)


def as_joint(value: Joint | dict) -> Joint:
    return value if isinstance(value, Joint) else Joint.from_dict(value)
