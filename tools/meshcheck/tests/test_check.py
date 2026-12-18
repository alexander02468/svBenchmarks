"""
Tests for the core abstractions in check.py
"""

import pytest

from meshcheck.check import (
    Check,
    CheckDefinition,
    CheckResultError,
    MeshType,
    CheckResult,
    CheckStatus,
    CheckException,
    run_check,
)
from dataclasses import dataclass
from vtkmodules import vtkCommonDataModel
from typing import Any


@dataclass(frozen=True)
class CheckVolumeWithoutParams(Check):
    """
    TestCheck that needs a Volume
    """

    definition = CheckDefinition(
        id="Test Check No Params",
        mesh_type=MeshType.VOLUME,
        param_types=None,
    )

    @classmethod
    def run(
        cls, vtk_dataset: vtkCommonDataModel.vtkDataSet, params: tuple[Any] | None
    ) -> CheckResult:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException(
                f"vtk of type {type(vtk_dataset)} is not of type vtkUnstructuredGrid"
            )
        return CheckResult(CheckStatus.PASS, ())


@dataclass(frozen=True)
class CheckVolumeWithOneParam(CheckVolumeWithoutParams):
    """
    Not intended to be run, checking only params
    """

    definition = CheckDefinition(
        id="Test Check One Int Param",
        mesh_type=MeshType.VOLUME,
        param_types=(int,),
    )


def test_check_run():
    vtu = vtkCommonDataModel.vtkUnstructuredGrid()
    check_result = CheckVolumeWithoutParams.run(vtu, None)
    assert check_result.check_status == CheckStatus.PASS
    assert check_result.evidence == ()


def test_check_incorrect_params():
    vtu = vtkCommonDataModel.vtkUnstructuredGrid()
    with pytest.raises(CheckException):
        check_result = CheckVolumeWithoutParams.run(vtu, (1, 2))


def test_check_incorrect_param_count():
    vtu = vtkCommonDataModel.vtkUnstructuredGrid()
    with pytest.raises(CheckException):
        check_result = CheckVolumeWithOneParam.run(vtu, (1, 2))


def test_check_incorrect_mesh():
    vtp = vtkCommonDataModel.vtkPolyData()
    with pytest.raises(CheckException, match="vtkUnstructuredGrid"):
        check_result = CheckVolumeWithoutParams.run(vtp, (None))


def test_run_check_records_error() -> None:
    mesh = vtkCommonDataModel.vtkUnstructuredGrid()

    record = run_check(CheckVolumeWithoutParams, mesh, (1,))

    result = record.check_result
    assert isinstance(result, CheckResultError)
    assert result.check_status is CheckStatus.ERROR
    assert result.error_message == "No parameters allowed in this check"
    assert result.evidence == ()
    assert record.input_vtk is mesh
