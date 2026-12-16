import pytest

from meshcheck.check import CheckStatus, CheckException
from meshcheck.volume_checks import (
    DuplicateNodesCheck,
    UnreferencedNodeCheck,
    NonFinitePointsCheck,
)

from vtkmodules import vtkCommonDataModel, vtkCommonCore


@pytest.mark.parametrize(
    ["distance_away", "tolerance", "expected"],
    [(1.0, 0.5, CheckStatus.PASS), (0.5, 1.0, CheckStatus.FAIL)],
)
def test_duplicate_nodes(distance_away: float, tolerance: float, expected: CheckStatus):
    # create unstructuredgrid with points `distance_away` apart
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(distance_away, 0.0, 0.0)
    vtp = vtkCommonDataModel.vtkUnstructuredGrid()
    vtp.SetPoints(points)

    result = DuplicateNodesCheck.run(vtp, (tolerance,))
    assert result.check_status == expected


@pytest.mark.parametrize(
    "tolerance",
    [-0.5, float("nan"), float("inf"), float("-inf")],
)
def test_duplicate_nodes_rejects_invalid_tolerance(tolerance: float) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)

    with pytest.raises(
        CheckException, match="Tolerance must be finite and non-negative"
    ):
        DuplicateNodesCheck.run(mesh, (tolerance,))


def test_unreferenced_nodes() -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 0.0, 1.0)
    points.InsertNextPoint(2.0, 2.0, 2.0)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(1)
    mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, (0, 1, 2, 3))

    result = UnreferencedNodeCheck.run(mesh, None)

    assert result.check_status is CheckStatus.FAIL
    assert tuple(node.point_id for node in result.evidence) == (4,)


@pytest.mark.parametrize("z", [float("inf"), float("-inf")])
def test_infinite_point(z: float) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 0.0, z)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(1)
    mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, (0, 1, 2, 3))

    result = NonFinitePointsCheck.run(mesh, None)

    assert result.check_status is CheckStatus.FAIL
    assert tuple(point.point_id for point in result.evidence) == (3,)
