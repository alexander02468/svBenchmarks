"""
Checks for volumes, assume vtkunstructuredgrid
"""

import numpy as np
import math

from .check import (
    Check,
    CheckResult,
    CheckStatus,
    CheckDefinition,
    MeshType,
    CheckException,
)
from .check import CheckEntityVTKPoint
from vtkmodules import vtkCommonDataModel, vtkCommonCore
from vtkmodules.util import numpy_support
from typing import Any
from dataclasses import dataclass


@dataclass(frozen=True)
class DuplicateNodesCheck(Check[CheckEntityVTKPoint]):
    """
    This checks for nodes within a prescribed tolerance tolerance. It relies on vtkStaticPointLocator.

    inputs
        tol : float
    """

    definition = CheckDefinition(
        id="Duplicate Nodes Check",
        mesh_type=MeshType.VOLUME,
        param_types=(float,),
    )

    @classmethod
    def run(
        cls, vtk_dataset: vtkCommonDataModel.vtkDataSet, params: tuple[Any] | None
    ) -> CheckResult[CheckEntityVTKPoint]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException(
                f"vtk of type {type(vtk_dataset)} is not of type vtkUnstructuredGrid"
            )

        tolerance: float = params[0]  # type: ignore

        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise CheckException("Tolerance must be finite and non-negative")

        locator = vtkCommonDataModel.vtkStaticPointLocator()
        locator.SetDataSet(vtk_dataset)
        locator.BuildLocator()

        num_points = vtk_dataset.GetNumberOfPoints()
        result = vtkCommonCore.vtkIdList()
        duplicate_ids: list[CheckEntityVTKPoint] = []

        for i in range(num_points):
            pt = vtk_dataset.GetPoint(i)
            locator.FindPointsWithinRadius(tolerance, pt, result)

            if result.GetNumberOfIds() > 1:
                duplicate_ids.append(CheckEntityVTKPoint(i))

        # if there are duplicate nodes, return them with a failed check. Otherwise return pass.
        if len(duplicate_ids) > 0:
            return CheckResult(CheckStatus.FAIL, tuple(duplicate_ids))
        else:
            return CheckResult(CheckStatus.PASS, ())


@dataclass(frozen=True)
class UnreferencedNodeCheck(Check[CheckEntityVTKPoint]):
    """
    This checks for nodes (points) that are not referenced by any cell. It uses the BuildLinks on the vtk, then
    loops through checking for nodes.

    """

    definition = CheckDefinition(
        id="Unreferenced Nodes Check",
        mesh_type=MeshType.VOLUME,
        param_types=None,
    )

    @classmethod
    def run(
        cls, vtk_dataset: vtkCommonDataModel.vtkDataSet, params: tuple[Any] | None
    ) -> CheckResult[CheckEntityVTKPoint]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException(
                f"vtk of type {type(vtk_dataset)} is not of type vtkUnstructuredGrid"
            )

        vtk_dataset.BuildLinks()
        cell_ids = vtkCommonCore.vtkIdList()

        unreferenced_ids: list[CheckEntityVTKPoint] = []

        for point_id in range(vtk_dataset.GetNumberOfPoints()):
            vtk_dataset.GetPointCells(point_id, cell_ids)
            if cell_ids.GetNumberOfIds() == 0:
                unreferenced_ids.append(CheckEntityVTKPoint(point_id))

        match len(unreferenced_ids):
            case 0:
                return CheckResult[CheckEntityVTKPoint](CheckStatus.PASS, ())
            case _:
                return CheckResult[CheckEntityVTKPoint](
                    CheckStatus.FAIL, tuple(unreferenced_ids)
                )


@dataclass(frozen=True)
class NonFinitePointsCheck(Check[CheckEntityVTKPoint]):
    """
    Check for nonfinite values in points.

    TODO Check, this was from Qwen
    """

    definition = CheckDefinition(
        id="non_finite_points",
        mesh_type=MeshType.VOLUME,  # see caveat #3
        param_types=None,
    )

    @classmethod
    def run(
        cls, vtk_dataset: vtkCommonDataModel.vtkDataSet, params: tuple[Any] | None
    ) -> CheckResult[CheckEntityVTKPoint]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException(
                f"vtk of type {type(vtk_dataset)} is not of type vtkUnstructuredGrid"
            )

        points = vtk_dataset.GetPoints()
        if points is None:
            raise CheckException(f"Dataset has no points: {vtk_dataset}")

        coords = numpy_support.vtk_to_numpy(points.GetData())  # (N, 3)
        bad_mask = ~np.isfinite(coords).all(axis=1)  # vectorized, no loop
        bad_ids = np.nonzero(bad_mask)[0]

        if bad_ids.size == 0:
            return CheckResult(check_status=CheckStatus.PASS, evidence=())

        # Only loops over the *violating* points, not all N
        evidence = tuple(CheckEntityVTKPoint(point_id=int(pid)) for pid in bad_ids)
        return CheckResult(check_status=CheckStatus.FAIL, evidence=evidence)
