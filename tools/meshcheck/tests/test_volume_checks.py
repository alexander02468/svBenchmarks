import pytest

from meshcheck.check import CheckStatus, CheckException
from meshcheck.volume_checks import (
    DuplicateNodesCheck,
    UnreferencedNodeCheck,
    NonFinitePointsCheck,
    ConnectivityCheck,
    DuplicateCellCheck,
    DegenerateElementCheck,
    InvertedElementCheck,
    FoldedInteriorFaceCheck,
    NonManifoldFaceCheck,
    InvalidConnectivityCheck,
    NonManifoldVertexCheck,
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


@pytest.mark.parametrize(
    ("isolated_at", "expected_status", "expected_cell_ids"),
    [
        (None, CheckStatus.PASS, ()),
        (2, CheckStatus.FAIL, (2,)),
        (0, CheckStatus.FAIL, (0,)),
    ],
    ids=["connected", "largest-first", "isolated-first"],
)
def test_connectivity(
    isolated_at: int | None,
    expected_status: CheckStatus,
    expected_cell_ids: tuple[int, ...],
) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 0.0, 1.0)
    points.InsertNextPoint(0.0, 0.0, -1.0)

    # These two tetrahedra share the face with point IDs 0, 1, and 2.
    cells = [(0, 1, 2, 3), (0, 2, 1, 4)]
    if isolated_at is not None:
        points.InsertNextPoint(3.0, 0.0, 0.0)
        points.InsertNextPoint(4.0, 0.0, 0.0)
        points.InsertNextPoint(3.0, 1.0, 0.0)
        points.InsertNextPoint(3.0, 0.0, 1.0)
        cells.insert(isolated_at, (5, 6, 7, 8))

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(len(cells))
    for point_ids in cells:
        mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, point_ids)

    result = ConnectivityCheck.run(mesh, None)

    assert result.check_status is expected_status
    assert tuple(cell.cell_id for cell in result.evidence) == expected_cell_ids


@pytest.mark.parametrize(
    ("third_tet", "expected_status", "expected_cell_ids"),
    [
        pytest.param((0, 1, 3, 5), CheckStatus.PASS, (), id="shared-face"),
        pytest.param((0, 1, 6, 5), CheckStatus.FAIL, (2,), id="edge-only"),
        pytest.param((0, 5, 6, 7), CheckStatus.FAIL, (2,), id="vertex-only"),
    ],
)
def test_connectivity_requires_shared_faces(
    third_tet: tuple[int, int, int, int],
    expected_status: CheckStatus,
    expected_cell_ids: tuple[int, ...],
) -> None:
    points = vtkCommonCore.vtkPoints()
    for point in (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (0.0, -1.0, 0.0),
        (0.0, -1.0, 1.0),
        (-1.0, -1.0, 0.0),
    ):
        points.InsertNextPoint(*point)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(3)
    # The first two tetrahedra share the face (0, 1, 2).
    for point_ids in ((0, 1, 2, 3), (0, 2, 1, 4), third_tet):
        mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, point_ids)

    result = ConnectivityCheck.run(mesh, None)

    assert result.check_status is expected_status
    assert tuple(cell.cell_id for cell in result.evidence) == expected_cell_ids


@pytest.mark.parametrize(
    ("duplicate", "expected_status", "expected_cell_ids"),
    [
        (None, CheckStatus.PASS, ()),
        ((0, 1, 2, 3), CheckStatus.FAIL, (0, 2)),
        ((1, 2, 0, 3), CheckStatus.FAIL, (0, 2)),
    ],
    ids=["shared-face-only", "same-order", "different-order"],
)
def test_duplicate_tetrahedra(
    duplicate: tuple[int, int, int, int] | None,
    expected_status: CheckStatus,
    expected_cell_ids: tuple[int, ...],
) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 0.0, 1.0)
    points.InsertNextPoint(0.0, 0.0, -1.0)

    cells = [(0, 1, 2, 3), (0, 2, 1, 4)]
    if duplicate is not None:
        cells.append(duplicate)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(len(cells))
    for point_ids in cells:
        mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, point_ids)

    result = DuplicateCellCheck.run(mesh, None)

    assert result.check_status is expected_status
    assert tuple(sorted(cell.cell_id for cell in result.evidence)) == expected_cell_ids


@pytest.mark.parametrize(
    ("height", "tolerance", "expected_status"),
    [
        (0.0, 0.0, CheckStatus.FAIL),  # Exactly zero volume.
        (0.375, 0.0, CheckStatus.PASS),  # Nonzero volume with zero tolerance.
        (0.375, 0.125, CheckStatus.FAIL),  # Below tolerance.
        (0.75, 0.125, CheckStatus.FAIL),  # Exactly at tolerance.
        (1.5, 0.125, CheckStatus.PASS),  # Above tolerance.
        (-1.5, 0.125, CheckStatus.PASS),  # Inverted, but not degenerate.
    ],
)
def test_degenerate_element(
    height: float, tolerance: float, expected_status: CheckStatus
) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 0.0, height)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(1)
    mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, (0, 1, 2, 3))

    result = DegenerateElementCheck.run(mesh, (tolerance,))

    assert result.check_status is expected_status
    expected_cell_ids = (0,) if expected_status is CheckStatus.FAIL else ()
    assert tuple(cell.cell_id for cell in result.evidence) == expected_cell_ids


@pytest.mark.parametrize(
    ("height", "point_ids", "expected_status"),
    [
        (1.0, (0, 1, 2, 3), CheckStatus.PASS),
        (1.0, (0, 2, 1, 3), CheckStatus.FAIL),
        (0.0, (0, 1, 2, 3), CheckStatus.PASS),
    ],
    ids=["positive", "inverted", "zero-jacobian"],
)
def test_inverted_element(
    height: float,
    point_ids: tuple[int, int, int, int],
    expected_status: CheckStatus,
) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.25, 0.25, height)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(1)
    mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, point_ids)

    result = InvertedElementCheck.run(mesh, None)

    assert result.check_status is expected_status
    expected_cell_ids = (0,) if expected_status is CheckStatus.FAIL else ()
    assert tuple(cell.cell_id for cell in result.evidence) == expected_cell_ids


def test_inverted_element_reports_only_inverted_cell() -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 0.0, 1.0)
    points.InsertNextPoint(0.0, 0.0, -1.0)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(2)
    mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, (0, 1, 2, 3))
    mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, (0, 1, 2, 4))

    result = InvertedElementCheck.run(mesh, None)

    assert result.check_status is CheckStatus.FAIL
    assert tuple(cell.cell_id for cell in result.evidence) == (1,)


@pytest.mark.parametrize(
    ("apex_height", "second_tet", "expected_status"),
    [
        (-1.0, (0, 2, 1, 4), CheckStatus.PASS),
        (1.0, (0, 1, 2, 4), CheckStatus.FAIL),
        (-1.0, (0, 1, 2, 4), CheckStatus.PASS),
        (0.0, (0, 1, 2, 4), CheckStatus.PASS),
    ],
    ids=["opposite-sides", "same-side", "opposite-sides-inverted", "coplanar"],
)
def test_folded_interior_face(
    apex_height: float,
    second_tet: tuple[int, int, int, int],
    expected_status: CheckStatus,
) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 0.0, 1.0)
    points.InsertNextPoint(0.25, 0.25, apex_height)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(2)
    mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, (0, 1, 2, 3))
    mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, second_tet)

    result = FoldedInteriorFaceCheck.run(mesh, None)

    assert result.check_status is expected_status
    if expected_status is CheckStatus.PASS:
        assert result.evidence == ()
    else:
        (evidence,) = result.evidence
        face = mesh.GetCell(evidence.cell_id).GetFace(evidence.face_id)
        assert {face.GetPointId(i) for i in range(face.GetNumberOfPoints())} == {
            0,
            1,
            2,
        }


@pytest.mark.parametrize(
    ("incident_count", "expected_status"),
    [
        (1, CheckStatus.PASS),
        (2, CheckStatus.PASS),
        (3, CheckStatus.FAIL),
    ],
    ids=["boundary", "interior", "non-manifold"],
)
def test_non_manifold_face(incident_count: int, expected_status: CheckStatus) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)

    apexes = [(0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.25, 0.25, 1.0)]
    for apex in apexes[:incident_count]:
        points.InsertNextPoint(*apex)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(incident_count)

    tets = [(0, 1, 2, 3), (0, 2, 1, 4), (0, 1, 2, 5)]
    for point_ids in tets[:incident_count]:
        mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, point_ids)

    result = NonManifoldFaceCheck.run(mesh, None)

    assert result.check_status is expected_status
    if expected_status is CheckStatus.PASS:
        assert result.evidence == ()
    else:
        assert tuple(sorted(item.cell_id for item in result.evidence)) == (0, 1, 2)
        for item in result.evidence:
            face = mesh.GetCell(item.cell_id).GetFace(item.face_id)
            assert {face.GetPointId(i) for i in range(face.GetNumberOfPoints())} == {
                0,
                1,
                2,
            }


@pytest.mark.parametrize(
    "malformed_ids",
    [
        None,
        (0, 1, 2),
        (0, 1, 2, 3, 3),
        (0, 1, 2, 2),
        (-1, 1, 2, 3),
        (0, 1, 2, 4),
    ],
    ids=[
        "valid",
        "too-few-ids",
        "too-many-ids",
        "repeated-id",
        "negative-id",
        "out-of-range-id",
    ],
)
def test_invalid_connectivity(malformed_ids: tuple[int, ...] | None) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 0.0)
    points.InsertNextPoint(0.0, 1.0, 0.0)
    points.InsertNextPoint(0.0, 0.0, 1.0)

    cells = vtkCommonDataModel.vtkCellArray()
    cells.InsertNextCell(4, (0, 1, 2, 3))
    if malformed_ids is not None:
        cells.InsertNextCell(len(malformed_ids), malformed_ids)

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.SetCells(vtkCommonDataModel.VTK_TETRA, cells)

    result = InvalidConnectivityCheck.run(mesh, None)

    expected_status = CheckStatus.PASS if malformed_ids is None else CheckStatus.FAIL
    expected_cell_ids = () if malformed_ids is None else (1,)
    assert result.check_status is expected_status
    assert tuple(cell.cell_id for cell in result.evidence) == expected_cell_ids


@pytest.mark.parametrize(
    ("tet_indices", "expected_point_ids"),
    [
        ((0, 3), (0,)),
        ((0, 1), ()),
        ((0, 1, 2, 3), ()),
    ],
    ids=["point-only-contact", "shared-face", "connected-chain"],
)
def test_non_manifold_vertex(
    tet_indices: tuple[int, ...], expected_point_ids: tuple[int, ...]
) -> None:
    points = vtkCommonCore.vtkPoints()
    points.InsertNextPoint(0.0, 0.0, 0.0)
    points.InsertNextPoint(1.0, 0.0, 1.0)
    points.InsertNextPoint(1.0, 1.0, 1.0)
    points.InsertNextPoint(0.0, -1.0, 1.0)
    points.InsertNextPoint(0.0, 2.0, 1.0)
    points.InsertNextPoint(-1.0, 0.0, 1.0)
    points.InsertNextPoint(-1.0, 1.0, 1.0)

    # Consecutive tetrahedra share a face containing point 0.
    tets = [
        (0, 1, 2, 3),
        (0, 2, 4, 3),
        (0, 3, 4, 5),
        (0, 4, 6, 5),
    ]

    mesh = vtkCommonDataModel.vtkUnstructuredGrid()
    mesh.SetPoints(points)
    mesh.Allocate(len(tet_indices))
    for i in tet_indices:
        mesh.InsertNextCell(vtkCommonDataModel.VTK_TETRA, 4, tets[i])

    result = NonManifoldVertexCheck.run(mesh, None)

    expected_status = CheckStatus.FAIL if expected_point_ids else CheckStatus.PASS
    assert result.check_status is expected_status
    assert (
        tuple(sorted(point.point_id for point in result.evidence)) == expected_point_ids
    )
