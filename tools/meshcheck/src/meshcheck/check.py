# abstract base classes and other things that are used by all checks

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, ClassVar
from vtkmodules.vtkCommonDataModel import vtkDataSet


@dataclass(frozen=True)
class CheckException(Exception):
    """
    Something goes wrong in the Check itself. This could be such as incorrect inputs.
    """

    message: str


class MeshType(StrEnum):
    SURFACE = "surface"
    VOLUME = "volume"


class CheckStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"


@dataclass(frozen=True)
class CheckResult[T: CheckEntityVTK]:
    """
    Represents the results for a single check. If no evidence is needed, then an empty tuple is returned (no evidence)
    """

    check_status: CheckStatus
    evidence: tuple[T, ...]


@dataclass(frozen=True)
class CheckEntityVTK(ABC):
    """
    Represents an atomic entity that is addressable as a violating element in Checks. This is to organize
    that not all elements that should be addressable are 1st class VTK entities.

    For example, edges can be the violating elements


    The following exist:
        1. CellId
        2. Edge
        3. Surface
        4. Point
    """


@dataclass(frozen=True)
class CheckEntityVTKPoint(CheckEntityVTK):
    """
    The check entity id that references a point in a another mesh
    """

    point_id: int


@dataclass(frozen=True)
class CheckEntityVTKCell(CheckEntityVTK):
    """
    The check entitity id that references directly a cell id in another mesh
    """

    cell_id: int


@dataclass(frozen=True)
class CheckEntityVTKEdge(CheckEntityVTK):
    """
    The check entity id that references the edge in a particular cell
    """

    cell_id: int
    edge_id: int


@dataclass(frozen=True)
class CheckEntityVTKFace(CheckEntityVTK):
    """
    The check entity id that references the face in a particular cell
    """

    cell_id: int
    face_id: int


@dataclass(frozen=True)
class CheckDefinition:
    id: str
    mesh_type: MeshType
    param_types: tuple[type, ...] | None


@dataclass(frozen=True)
class Check[T: CheckEntityVTK](ABC):
    """
    Checks are required to declaratively define themselves through an instance of CheckDefinition
    """

    definition: ClassVar[CheckDefinition]

    @classmethod
    @abstractmethod
    def run(
        cls, vtk_dataset: vtkDataSet, params: tuple[Any, ...] | None
    ) -> CheckResult[T]: ...

    @classmethod
    def validate_params(cls, params: tuple[Any, ...] | None) -> None:

        match cls.definition.param_types:
            case None:
                if params is not None:
                    raise CheckException("No parameters allowed in this check")
            case _:
                if params is not None:
                    # check that length is correct
                    if len(params) != len(cls.definition.param_types):
                        raise CheckException(
                            f"params {len(params)} has different number of parameters than expected {cls.definition.param_types} {cls}"
                        )

                    for p, p_type in zip(params, cls.definition.param_types):
                        if not isinstance(p, p_type):
                            raise CheckException(f"{p} is not type: {p_type}")
                else:
                    raise CheckException(f"params cannot be None for check type {cls}")


@dataclass(frozen=True)
class CheckRecord[T: CheckEntityVTK]:
    """
    Record of a ran check, with the inputs + parameters + check_id attached to
    the CheckResult

    """

    input_vtk: vtkDataSet
    params: tuple[Any, ...] | None
    check_id: str
    check_result: CheckResult[T]


@dataclass(frozen=True)
class CheckResultError(CheckResult):
    error_message: str


def run_check(
    check: Check, vtk: vtkDataSet, params: tuple[Any, ...] | None
) -> CheckRecord:
    """
    Simple runner to make sure provenance is correctly attached to the Check + parameters

    """

    try:
        result = check.run(vtk, params)
    except CheckException as e:
        result = CheckResultError(
            CheckStatus.ERROR, evidence=(), error_message=e.message
        )
    return CheckRecord(vtk, params, check.definition.id, result)
