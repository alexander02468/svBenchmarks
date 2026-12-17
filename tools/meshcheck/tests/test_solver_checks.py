import pytest

from meshcheck.check import CheckStatus
from meshcheck.solver_checks import ElementTypeCheck
from vtkmodules import vtkCommonDataModel, vtkCommonCore


@pytest.mark.parametrize(
    ("cell_types", "expected_cell_ids"),
    [
        ((vtkCommonDataModel.VTK_TETRA,), ()),
        (
            (
                vtkCommonDataModel.VTK_TETRA,
                vtkCommonDataModel.VTK_PYRAMID,
                vtkCommonDataModel.VTK_QUAD,
            ),
            (1, 2),
        ),
    ],
    ids=["tetrahedra-only", "mixed-cell-types"],
)
def test_element_type(
    cell_types: tuple[int, ...], expected_cell_ids: tuple[int, ...]
) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.5, 0.5, 1.0)

    connectivity = {
        vtkCommonDataModel.VTK_TETRA: (0, 1, 3, 4),
        vtkCommonDataModel.VTK_PYRAMID: (0, 1, 2, 3, 4),
        vtkCommonDataModel.VTK_QUAD: (0, 1, 2, 3),
    }
    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(len(cell_types))
    for cell_type in cell_types:
        point_ids = connectivity[cell_type]
        mesh.InsertNextCell(cell_type, len(point_ids), point_ids)

    result = ElementTypeCheck.run(mesh, None)

    expected_status = CheckStatus.FAIL if expected_cell_ids else CheckStatus.PASS
    assert result.check_status is expected_status
    assert tuple(sorted(cell.cell_id for cell in result.evidence)) == expected_cell_ids
