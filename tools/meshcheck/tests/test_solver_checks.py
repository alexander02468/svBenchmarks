import pytest

from meshcheck.check import CheckStatus, CheckException
from meshcheck.solver_checks import (
    ElementTypeCheck,
    BoundaryVTPCompatibilityCheck,
    BoundaryCoverageCheck,
    BoundaryOverlapCheck,
)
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


def _make_boundary_patch(
    vertex_offset: float = 0.0,
) -> tuple[vtkCommonDataModel.vtkUnstructuredGrid, vtkCommonDataModel.vtkPolyData]:
    volume_points = vtkCommonCore.vtkPoints()
    volume_points.InsertNextPoint(0.0, 0.0, 0.0)
    volume_points.InsertNextPoint(1.0, 0.0, 0.0)
    volume_points.InsertNextPoint(0.0, 1.0, 0.0)
    volume_points.InsertNextPoint(0.0, 0.0, 1.0)

    vtu = vtkCommonDataModel.vtkUnstructuredGrid()
    vtu.SetPoints(volume_points)
    vtu.Allocate(1)
    vtu.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, (0, 1, 2, 3))

    # VTP-local points 0, 1, 2 correspond to VTU points 2, 1, 0.
    patch_points = vtkCommonCore.vtkPoints()
    patch_points.InsertNextPoint(0.0, 1.0, 0.0)
    patch_points.InsertNextPoint(1.0, 0.0, vertex_offset)
    patch_points.InsertNextPoint(0.0, 0.0, 0.0)

    triangles = vtkCommonDataModel.vtkCellArray()
    triangles.InsertNextCell(3, (0, 1, 2))

    vtp = vtkCommonDataModel.vtkPolyData()
    vtp.SetPoints(patch_points)
    vtp.SetPolys(triangles)

    node_ids = vtkCommonCore.vtkIntArray()
    node_ids.SetName("GlobalNodeID")
    for node_id in (3, 2, 1):
        node_ids.InsertNextValue(node_id)
    vtp.GetPointData().AddArray(node_ids)

    element_ids = vtkCommonCore.vtkIntArray()
    element_ids.SetName("GlobalElementID")
    element_ids.InsertNextValue(1)
    vtp.GetCellData().AddArray(element_ids)

    return vtu, vtp


@pytest.mark.parametrize(
    ("vertex_offset", "expected_status", "expected_cell_ids"),
    [
        (0.0, CheckStatus.PASS, ()),
        (0.25, CheckStatus.FAIL, (0,)),
    ],
    ids=["reordered-patch", "vertex-not-in-volume"],
)
def test_boundary_vtp_compatibility(
    vertex_offset: float,
    expected_status: CheckStatus,
    expected_cell_ids: tuple[int, ...],
) -> None:
    vtu, vtp = _make_boundary_patch(vertex_offset)

    result = BoundaryVTPCompatibilityCheck.run(vtp, (vtu,))

    assert result.check_status is expected_status
    assert tuple(cell.cell_id for cell in result.evidence) == expected_cell_ids


def test_boundary_vtp_requires_global_element_id() -> None:
    vtu, vtp = _make_boundary_patch()
    vtp.GetCellData().RemoveArray("GlobalElementID")

    with pytest.raises(CheckException, match="GlobalElementID"):
        BoundaryVTPCompatibilityCheck.run(vtp, (vtu,))


def _make_assignment_patch(
    vtu: vtkCommonDataModel.vtkUnstructuredGrid,
    faces: tuple[tuple[int, int, int], ...],
) -> vtkCommonDataModel.vtkPolyData:
    points = vtkCommonCore.vtkPoints()
    local_ids: dict[int, int] = {}

    # Give each patch its own point numbering.
    for point_id in sorted({i for face in faces for i in face}, reverse=True):
        local_ids[point_id] = points.InsertNextPoint(*vtu.GetPoint(point_id))

    triangles = vtkCommonDataModel.vtkCellArray()
    for face in faces:
        triangles.InsertNextCell(3, tuple(local_ids[i] for i in face))

    patch = vtkCommonDataModel.vtkPolyData()
    patch.SetPoints(points)
    patch.SetPolys(triangles)
    return patch


@pytest.mark.parametrize(
    ("patch_face_indices", "expected_uncovered", "expected_overlap"),
    [
        (((0, 1), (2, 3)), (), ()),
        (((0, 1), (2,)), ((1, 2, 3),), ()),
        (((0, 1), (1, 2, 3)), (), ((0, 1, 3),)),
        (((0, 1, 1), (2, 3)), (), ()),
    ],
    ids=["clean-partition", "gap-only", "overlap-only", "repeat-within-patch"],
)
def test_boundary_assignment(
    patch_face_indices: tuple[tuple[int, ...], ...],
    expected_uncovered: tuple[tuple[int, int, int], ...],
    expected_overlap: tuple[tuple[int, int, int], ...],
) -> None:
    vtu, _ = _make_boundary_patch()
    faces = ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3))
    patches = tuple(
        _make_assignment_patch(vtu, tuple(faces[i] for i in indices))
        for indices in patch_face_indices
    )

    for check, expected_faces in (
        (BoundaryCoverageCheck, expected_uncovered),
        (BoundaryOverlapCheck, expected_overlap),
    ):
        result = check.run(vtu, (patches,))

        expected_status = CheckStatus.FAIL if expected_faces else CheckStatus.PASS
        assert result.check_status is expected_status, check.__name__

        reported_faces = []
        for item in result.evidence:
            face = vtu.GetCell(item.cell_id).GetFace(item.face_id)
            reported_faces.append(
                tuple(
                    sorted(face.GetPointId(i) for i in range(face.GetNumberOfPoints()))
                )
            )
        assert tuple(sorted(reported_faces)) == expected_faces, check.__name__
