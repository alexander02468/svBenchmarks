"""
Checks that are solver-compatibility specific and less about mesh-quality (but still useful to run
as a "preflight" check)
"""

import math

from .check import (
    Check,
    CheckDefinition,
    CheckEntityVTKCell,
    CheckEntityVTKFace,
    MeshType,
    CheckResult,
    CheckException,
    CheckStatus,
)
from .volume_checks import _tetra_face_incidence

from vtkmodules import vtkCommonDataModel, vtkCommonCore

from dataclasses import dataclass
from typing import Any, Callable
from collections import Counter
from collections.abc import Iterator


@dataclass(frozen=True)
class ElementTypeCheck(Check[CheckEntityVTKCell]):
    """Report cells that are not linear tetrahedra."""

    definition = CheckDefinition(
        id="solver_checks.ElementTypeCheck",
        mesh_type=MeshType.VOLUME,
        param_types=None,
    )

    @classmethod
    def run(
        cls,
        vtk_dataset: vtkCommonDataModel.vtkDataSet,
        params: tuple[Any, ...] | None,
    ) -> CheckResult[CheckEntityVTKCell]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException("Element type check requires a vtkUnstructuredGrid")

        evidence = tuple(
            CheckEntityVTKCell(cell_id=cell_id)
            for cell_id in range(vtk_dataset.GetNumberOfCells())
            if vtk_dataset.GetCellType(cell_id) != vtkCommonDataModel.VTK_TETRA
        )
        status = CheckStatus.FAIL if evidence else CheckStatus.PASS
        return CheckResult(status, evidence)


# Helper containers for VTP/VTU checks
type _FaceKey = tuple[int, int, int]
type _Point = tuple[float, float, float]


def _boundary_index(
    vtu: vtkCommonDataModel.vtkUnstructuredGrid,
) -> tuple[dict[_Point, int], dict[_FaceKey, CheckEntityVTKFace]]:
    points: dict[_Point, int] = {}
    for point_id in range(vtu.GetNumberOfPoints()):
        xyz = vtu.GetPoint(point_id)
        if not all(math.isfinite(value) for value in xyz):
            raise CheckException(f"VTU point {point_id} has non-finite coordinates")
        if xyz in points:
            raise CheckException(f"VTU point {point_id} has duplicate coordinates")
        points[xyz] = point_id

    boundary: dict[_FaceKey, CheckEntityVTKFace] = {}
    for key, incident in _tetra_face_incidence(vtu).items():
        if len(incident) == 1:
            cell_id, face_id, _ = incident[0]
            boundary[key] = CheckEntityVTKFace(cell_id=cell_id, face_id=face_id)

    return points, boundary


def _matched_triangles(
    vtp: vtkCommonDataModel.vtkPolyData,
    points: dict[_Point, int],
    boundary: dict[_FaceKey, CheckEntityVTKFace],
) -> Iterator[tuple[int, _FaceKey]]:
    mapped = [points.get(vtp.GetPoint(i)) for i in range(vtp.GetNumberOfPoints())]
    point_ids = vtkCommonCore.vtkIdList()

    for cell_id in range(vtp.GetNumberOfCells()):
        if vtp.GetCellType(cell_id) != vtkCommonDataModel.VTK_TRIANGLE:
            continue

        vtp.GetCellPoints(cell_id, point_ids)
        if point_ids.GetNumberOfIds() != 3:
            continue
        ids = [point_ids.GetId(i) for i in range(3)]
        if any(not 0 <= i < len(mapped) for i in ids):
            continue

        a, b, c = (mapped[i] for i in ids)
        if a is not None and b is not None and c is not None:
            x, y, z = sorted((a, b, c))
            key = (x, y, z)
            if key in boundary:
                yield cell_id, key


def _check_boundary_assignments(
    vtk_dataset: vtkCommonDataModel.vtkDataSet,
    params: tuple[Any, ...] | None,
    is_violation: Callable[[int], bool],
) -> CheckResult[CheckEntityVTKFace]:
    if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
        raise CheckException("Boundary assignment checks require a vtkUnstructuredGrid")

    assert params is not None  # Guaranteed by the check's parameter validation.
    patches: tuple[object, ...] = params[0]
    points, boundary = _boundary_index(vtk_dataset)
    counts: Counter[_FaceKey] = Counter()

    for i, patch in enumerate(patches):
        if not isinstance(patch, vtkCommonDataModel.vtkPolyData):
            raise CheckException(f"Boundary patch {i} must be vtkPolyData")
        counts.update({key for _, key in _matched_triangles(patch, points, boundary)})

    evidence = tuple(
        face for key, face in boundary.items() if is_violation(counts[key])
    )
    return CheckResult(CheckStatus.FAIL if evidence else CheckStatus.PASS, evidence)


### The three svmultiphysics checks
@dataclass(frozen=True)
class BoundaryVTPCompatibilityCheck(Check[CheckEntityVTKCell]):
    """Check an ordinary svMultiPhysics boundary VTP against a tetrahedral VTU.

    Like vtk_xml_parser.cpp, require Int32 GlobalElementID cell data.
    Like load_msh.cpp, map points by coordinate and match triangles by
    sorted VTU point IDs. Unlike the solver's lookup, report missing
    matches instead of defaulting to node 0. Only exterior faces match.

    This does not require full coverage, replay the missing-GlobalNodeID
    fallback, or validate specialized boundary-condition files.
    """

    definition = CheckDefinition(
        id="solver_checks.BoundaryVTPCompatibilityCheck",
        mesh_type=MeshType.SURFACE,
        param_types=(vtkCommonDataModel.vtkUnstructuredGrid,),
    )

    @classmethod
    def run(
        cls, vtk_dataset: vtkCommonDataModel.vtkDataSet, params: tuple[Any, ...] | None
    ) -> CheckResult[CheckEntityVTKCell]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkPolyData):
            raise CheckException("Boundary VTP check requires vtkPolyData")

        cell_count = vtk_dataset.GetNumberOfCells()
        if cell_count == 0:
            raise CheckException("Boundary VTP must contain at least one triangle")

        element_ids = vtk_dataset.GetCellData().GetArray("GlobalElementID")
        if (
            not isinstance(element_ids, vtkCommonCore.vtkIntArray)
            or element_ids.GetNumberOfComponents() != 1
            or element_ids.GetNumberOfTuples() != cell_count
        ):
            raise CheckException(
                "VTP requires scalar Int32 GlobalElementID data with one value per cell"
            )

        assert params is not None
        points, boundary = _boundary_index(params[0])
        matched = {
            cell_id for cell_id, _ in _matched_triangles(vtk_dataset, points, boundary)
        }
        evidence = tuple(
            CheckEntityVTKCell(cell_id=cell_id)
            for cell_id in range(cell_count)
            if cell_id not in matched
        )
        return CheckResult(CheckStatus.FAIL if evidence else CheckStatus.PASS, evidence)


@dataclass(frozen=True)
class BoundaryCoverageCheck(Check[CheckEntityVTKFace]):
    """Report exterior VTU faces absent from all supplied patches."""

    definition = CheckDefinition(
        id="solver_checks.BoundaryCoverageCheck", mesh_type=MeshType.VOLUME, param_types=(tuple,)
    )

    @classmethod
    def run(
        cls, vtk_dataset: vtkCommonDataModel.vtkDataSet, params: tuple[Any, ...] | None
    ) -> CheckResult[CheckEntityVTKFace]:
        cls.validate_params(params)
        return _check_boundary_assignments(
            vtk_dataset, params, lambda count: count == 0
        )


@dataclass(frozen=True)
class BoundaryOverlapCheck(Check[CheckEntityVTKFace]):
    """Report exterior VTU faces present in more than one supplied patch."""

    definition = CheckDefinition(
        id="solver_checks.BoundaryOverlapCheck", mesh_type=MeshType.VOLUME, param_types=(tuple,)
    )

    @classmethod
    def run(
        cls, vtk_dataset: vtkCommonDataModel.vtkDataSet, params: tuple[Any, ...] | None
    ) -> CheckResult[CheckEntityVTKFace]:
        cls.validate_params(params)
        return _check_boundary_assignments(vtk_dataset, params, lambda count: count > 1)
