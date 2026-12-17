"""
Checks that are solver-compatibility specific and less about mesh-quality (but still useful to run
as a "preflight" check)
"""

from .check import (
    Check,
    CheckDefinition,
    CheckEntityVTKCell,
    MeshType,
    CheckResult,
    CheckException,
    CheckStatus,
)
from vtkmodules import vtkCommonDataModel

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ElementTypeCheck(Check[CheckEntityVTKCell]):
    """Report cells that are not linear tetrahedra."""

    definition = CheckDefinition(
        id="element_type",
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
