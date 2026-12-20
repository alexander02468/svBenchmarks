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
from .check import CheckEntityVTKPoint, CheckEntityVTKCell, CheckEntityVTKFace
from vtkmodules import (
    vtkCommonDataModel,
    vtkCommonCore,
    vtkFiltersCore,
    vtkFiltersVerdict,
)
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
        id="volume_checks.DuplicateNodesCheck",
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
        id="volume_checks.UnreferencedNodeCheck",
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
    """

    definition = CheckDefinition(
        id="volume_checks.NonFinitePointsCheck",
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


@dataclass(frozen=True)
class ConnectivityCheck(Check[CheckEntityVTKCell]):
    """
    Checks for unconnected regions. Cellids for regions that are unconnected and not part of the
    largest region (by cell count), are returned.

    Uses vtkConnectivityFilter
    """

    definition = CheckDefinition(
        id="volume_checks.ConnectivityCheck",
        mesh_type=MeshType.VOLUME,  # see caveat #3
        param_types=None,
    )

    @classmethod
    def run(
        cls, vtk_dataset: vtkCommonDataModel.vtkDataSet, params: tuple[Any, ...] | None
    ) -> CheckResult[CheckEntityVTKCell]:
        """Check face connectivity using a temporary VTK grid.

        vtkConnectivityFilter joins cells that share a point ID. In the
        temporary grid, each point represents a triangular face, identified
        by its three sorted input point IDs. Each tetrahedron becomes a
        VTK_POLY_VERTEX referencing its four faces. The coordinates are
        placeholders, so edge- or vertex-only contact does not join cells.

        Return PASS for one region, or FAIL with the original cell IDs
        outside the largest region by cell count.
        """
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException("Connectivity check requires a vtkUnstructuredGrid")

        cell_count = vtk_dataset.GetNumberOfCells()
        if cell_count == 0:
            raise CheckException("Connectivity check requires at least one cell")
        if (
            not vtk_dataset.IsHomogeneous()
            or vtk_dataset.GetCellType(0) != vtkCommonDataModel.VTK_TETRA
        ):
            raise CheckException("Connectivity check requires linear tetrahedra")

        # 1. Build the face graph from the input tetrahedra.
        cells = vtk_dataset.GetCells()
        offsets = numpy_support.vtk_to_numpy(cells.GetOffsetsArray())
        point_ids = numpy_support.vtk_to_numpy(cells.GetConnectivityArray())
        if (
            offsets.size != cell_count + 1
            or offsets[0] != 0
            or offsets[-1] != point_ids.size
            or np.any(np.diff(offsets) != 4)
        ):
            raise CheckException("Connectivity check found malformed tetrahedra")

        # Sort each tet once so every extracted face is already sorted.
        _sorted_tets = np.sort(point_ids.reshape(cell_count, 4), axis=1)
        if (
            _sorted_tets.min() < 0
            or _sorted_tets.max() >= vtk_dataset.GetNumberOfPoints()
            or np.any(_sorted_tets[:, 1:] == _sorted_tets[:, :-1])
        ):
            raise CheckException("Connectivity check found invalid point IDs")

        face_slots = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
        _unique_faces, face_ids = np.unique(
            _sorted_tets[:, face_slots].reshape(-1, 3),
            axis=0,
            return_inverse=True,
        )
        face_count = len(_unique_faces)

        # Release the temporary NumPy arrays before allocating the VTK grid.
        del _sorted_tets, _unique_faces

        id_dtype = numpy_support.get_numpy_array_type(vtkCommonCore.VTK_ID_TYPE)
        face_cells = vtkCommonDataModel.vtkCellArray()
        face_cells.SetData(
            numpy_support.numpy_to_vtkIdTypeArray(
                4 * np.arange(cell_count + 1, dtype=id_dtype), deep=True
            ),
            numpy_support.numpy_to_vtkIdTypeArray(
                face_ids.ravel().astype(id_dtype, copy=False), deep=True
            ),
        )

        face_points = vtkCommonCore.vtkPoints()
        face_points.SetData(
            numpy_support.numpy_to_vtk(
                np.zeros((face_count, 3), dtype=np.float32), deep=True
            )
        )

        face_graph = vtkCommonDataModel.vtkUnstructuredGrid()
        face_graph.SetPoints(face_points)
        face_graph.SetCells(vtkCommonDataModel.VTK_POLY_VERTEX, face_cells)

        original_ids = numpy_support.numpy_to_vtkIdTypeArray(
            np.arange(cell_count, dtype=id_dtype), deep=True
        )
        original_ids.SetName("OriginalCellID")
        face_graph.GetCellData().AddArray(original_ids)

        # 2. Label regions in face-space.
        connectivity = vtkFiltersCore.vtkConnectivityFilter()
        connectivity.SetInputData(face_graph)
        connectivity.SetExtractionModeToAllRegions()
        connectivity.SetRegionIdAssignmentMode(
            vtkFiltersCore.vtkConnectivityFilter.CELL_COUNT_DESCENDING
        )
        connectivity.ColorRegionsOn()
        connectivity.Update()

        output = connectivity.GetOutput()
        if output.GetNumberOfCells() != cell_count:
            raise CheckException("Connectivity filter returned incomplete results")

        # 3. Remap cells outside region 0 (the largest) to their input IDs.
        data = output.GetCellData()
        regions = data.GetArray("RegionId")
        cell_ids = data.GetArray("OriginalCellID")
        if regions is None or cell_ids is None:
            raise CheckException("Connectivity filter did not preserve cell labels")

        outside = numpy_support.vtk_to_numpy(regions) != 0
        outside_ids = np.sort(numpy_support.vtk_to_numpy(cell_ids)[outside])
        evidence = tuple(CheckEntityVTKCell(cell_id=int(i)) for i in outside_ids)
        return CheckResult(CheckStatus.FAIL if evidence else CheckStatus.PASS, evidence)


@dataclass(frozen=True)
class DuplicateCellCheck(Check[CheckEntityVTKCell]):
    """
    Reports cells of the same VTK type that reference the same point IDs, regardless of order.
    For cell types whose connectivity depends on node order, this can flag topologically distinct cells.

    Different cell types with the exact same nodes are *not* considered duplicate
    (e.g. a quad with a tet sharing the same nodes)
    """

    definition = CheckDefinition(
        id="volume_checks.DuplicateCellCheck",
        mesh_type=MeshType.VOLUME,  # see caveat #3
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
            raise CheckException("Duplicate cell check requires a vtkUnstructuredGrid")

        first_cell_by_key: dict[tuple[int, tuple[int, ...]], int] = {}
        duplicate_ids: set[int] = set()
        point_ids = vtkCommonCore.vtkIdList()

        for cell_id in range(vtk_dataset.GetNumberOfCells()):
            cell_type = vtk_dataset.GetCellType(cell_id)

            vtk_dataset.GetCellPoints(cell_id, point_ids)
            nodes = tuple(
                sorted(point_ids.GetId(i) for i in range(point_ids.GetNumberOfIds()))
            )
            key = (cell_type, nodes)

            first_cell_id = first_cell_by_key.setdefault(key, cell_id)
            if first_cell_id != cell_id:
                duplicate_ids.update((first_cell_id, cell_id))

        evidence = tuple(
            CheckEntityVTKCell(cell_id=cell_id) for cell_id in sorted(duplicate_ids)
        )
        status = CheckStatus.FAIL if evidence else CheckStatus.PASS
        return CheckResult(status, evidence)


@dataclass(frozen=True)
class DegenerateElementCheck(Check[CheckEntityVTKCell]):
    """Report tetrahedra at or below an absolute volume tolerance.

    Pass the tolerance explicitly in coordinate units cubed. For meshes
    with element edge lengths around one coordinate unit, 1e-16 is a
    reasonable starting point. Adjust it for your mesh scale, or pass
    0.0 to flag only computed zero volumes.

    Meshes without cells will return a PASS.

    Non-tetrahedral cells are not supported and will raise an Exception.
    """

    definition = CheckDefinition(
        id="volume_checks.DegenerateElementCheck",
        mesh_type=MeshType.VOLUME,
        param_types=(float,),
    )

    @classmethod
    def run(
        cls,
        vtk_dataset: vtkCommonDataModel.vtkDataSet,
        params: tuple[Any, ...] | None,
    ) -> CheckResult[CheckEntityVTKCell]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException(
                "Degenerate element check requires a vtkUnstructuredGrid"
            )

        assert params is not None  # Guaranteed by validate_params.
        tolerance: float = params[0]
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise CheckException("Volume tolerance must be finite and non-negative")

        evidence: list[CheckEntityVTKCell] = []
        point_ids = vtkCommonCore.vtkIdList()
        point_count = vtk_dataset.GetNumberOfPoints()

        for cell_id in range(vtk_dataset.GetNumberOfCells()):
            if vtk_dataset.GetCellType(cell_id) != vtkCommonDataModel.VTK_TETRA:
                raise CheckException(
                    f"{cell_id} is not a tetrahedral, only tetrahedrals are supported"
                )

            vtk_dataset.GetCellPoints(cell_id, point_ids)
            ids = [point_ids.GetId(i) for i in range(point_ids.GetNumberOfIds())]
            if len(ids) != 4 or any(i < 0 or i >= point_count for i in ids):
                raise CheckException(f"Tetrahedron {cell_id} has invalid connectivity")

            p0, p1, p2, p3 = (list(vtk_dataset.GetPoint(i)) for i in ids)
            volume = abs(vtkCommonDataModel.vtkTetra.ComputeVolume(p0, p1, p2, p3))
            if not math.isfinite(volume):
                raise CheckException(f"Tetrahedron {cell_id} has non-finite volume")
            if volume <= tolerance:
                evidence.append(CheckEntityVTKCell(cell_id=cell_id))

        status = CheckStatus.FAIL if evidence else CheckStatus.PASS
        return CheckResult(status, tuple(evidence))


@dataclass(frozen=True)
class InvertedElementCheck(Check[CheckEntityVTKCell]):
    """Report tetrahedra with negative signed Jacobian determinants."""

    definition = CheckDefinition(
        id="volume_checks.InvertedElementCheck",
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
            raise CheckException(
                "Inverted element check requires a vtkUnstructuredGrid"
            )

        evidence: list[CheckEntityVTKCell] = []
        point_ids = vtkCommonCore.vtkIdList()
        point_count = vtk_dataset.GetNumberOfPoints()

        for cell_id in range(vtk_dataset.GetNumberOfCells()):
            if vtk_dataset.GetCellType(cell_id) != vtkCommonDataModel.VTK_TETRA:
                raise CheckException(f"Cell {cell_id} is not a tetrahedron")

            vtk_dataset.GetCellPoints(cell_id, point_ids)
            if point_ids.GetNumberOfIds() != 4 or any(
                not 0 <= point_ids.GetId(i) < point_count for i in range(4)
            ):
                raise CheckException(f"Tetrahedron {cell_id} has invalid connectivity")

            jacobian = vtkFiltersVerdict.vtkMeshQuality.TetJacobian(
                vtk_dataset.GetCell(cell_id)
            )
            if not math.isfinite(jacobian):
                raise CheckException(f"Tetrahedron {cell_id} has a non-finite Jacobian")
            if jacobian < 0.0:
                evidence.append(CheckEntityVTKCell(cell_id=cell_id))

        status = CheckStatus.FAIL if evidence else CheckStatus.PASS
        return CheckResult(status, tuple(evidence))


def _tetra_face_incidence(
    mesh: vtkCommonDataModel.vtkUnstructuredGrid,
) -> dict[tuple[int, int, int], list[tuple[int, int, int]]]:
    """
    Helper function. Used in FoldedInteriorFaceCheck, and NonManifoldFaceCheck

    Map face point IDs to (cell ID, local face ID, opposing point ID)."""
    local_faces = []
    for face_id in range(4):
        face = vtkCommonDataModel.vtkTetra.GetFaceArray(face_id)
        opposite = next(i for i in range(4) if i not in face)
        local_faces.append((face, opposite))

    # Sorted face point IDs -> (cell ID, local face ID, opposing point ID).
    faces: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    point_ids = vtkCommonCore.vtkIdList()
    point_count = mesh.GetNumberOfPoints()

    for cell_id in range(mesh.GetNumberOfCells()):
        if mesh.GetCellType(cell_id) != vtkCommonDataModel.VTK_TETRA:
            raise CheckException(f"Cell {cell_id} is not a tetrahedron")

        mesh.GetCellPoints(cell_id, point_ids)
        ids = [point_ids.GetId(i) for i in range(point_ids.GetNumberOfIds())]
        if (
            len(ids) != 4
            or len(set(ids)) != 4
            or any(not 0 <= i < point_count for i in ids)
        ):
            raise CheckException(f"Tetrahedron {cell_id} has invalid connectivity")

        for face_id, ((i, j, k), opposite) in enumerate(local_faces):
            a, b, c = sorted((ids[i], ids[j], ids[k]))
            faces.setdefault((a, b, c), []).append((cell_id, face_id, ids[opposite]))
    return faces


@dataclass(frozen=True)
class FoldedInteriorFaceCheck(Check[CheckEntityVTKFace]):
    """Report shared faces whose opposing vertices lie on the same side."""

    definition = CheckDefinition(
        id="volume_checks.FoldedInteriorFaceCheck",
        mesh_type=MeshType.VOLUME,
        param_types=None,
    )

    @classmethod
    def run(
        cls,
        vtk_dataset: vtkCommonDataModel.vtkDataSet,
        params: tuple[Any, ...] | None,
    ) -> CheckResult[CheckEntityVTKFace]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException("Folded face check requires a vtkUnstructuredGrid")

        # first group tetrahedron faces by their three sorted point IDs, then compare the two
        # opposing vertices for each face with exactly two incident tetrahedra. Use the same
        # point order for both signed determinant calculations so the result doesn’t depend on
        # either tetrahedron’s orientation.

        # Runtime and extra memory grow linearly with the number of tetrahedra.
        # On large meshes, the Python face map can use significant memory. If
        # profiling shows a bottleneck, reuse VTK cell links to avoid a separate
        # Python face map, or move face traversal and side tests into compiled C++.

        # VTK's local face numbering is also used in the returned evidence.

        # Sorted face point IDs -> (cell ID, local face ID, opposing point ID).
        faces: dict[tuple[int, int, int], list[tuple[int, int, int]]] = (
            _tetra_face_incidence(vtk_dataset)
        )

        evidence: list[CheckEntityVTKFace] = []
        for face_ids, incident in faces.items():
            if len(incident) != 2:
                continue  # Boundary and non-manifold faces are out of scope.

            a, b, c = (vtk_dataset.GetPoint(i) for i in face_ids)
            ab = tuple(y - x for x, y in zip(a, b, strict=True))
            ac = tuple(y - x for x, y in zip(a, c, strict=True))

            sides = []
            for _, _, opposite_id in incident:
                p = vtk_dataset.GetPoint(opposite_id)
                ap = tuple(y - x for x, y in zip(a, p, strict=True))
                sides.append(vtkCommonCore.vtkMath.Determinant3x3(ab, ac, ap))

            first, second = sides
            if not math.isfinite(first) or not math.isfinite(second):
                raise CheckException(f"Non-finite side calculation for face {face_ids}")

            if (first > 0.0 and second > 0.0) or (first < 0.0 and second < 0.0):
                cell_id, face_id, _ = incident[0]
                evidence.append(CheckEntityVTKFace(cell_id=cell_id, face_id=face_id))

        status = CheckStatus.FAIL if evidence else CheckStatus.PASS
        return CheckResult(status, tuple(evidence))


@dataclass(frozen=True)
class NonManifoldFaceCheck(Check[CheckEntityVTKFace]):
    """Report every cell-face reference for faces shared by more than two tetrahedra."""

    definition = CheckDefinition(
        id="volume_checks.NonManifoldFaceCheck",
        mesh_type=MeshType.VOLUME,
        param_types=None,
    )

    @classmethod
    def run(
        cls,
        vtk_dataset: vtkCommonDataModel.vtkDataSet,
        params: tuple[Any, ...] | None,
    ) -> CheckResult[CheckEntityVTKFace]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException(
                "Non-manifold face check requires a vtkUnstructuredGrid"
            )

        faces = _tetra_face_incidence(vtk_dataset)
        evidence = tuple(
            CheckEntityVTKFace(cell_id=cell_id, face_id=face_id)
            for incident in faces.values()
            if len(incident) > 2
            for cell_id, face_id, _ in incident
        )
        status = CheckStatus.FAIL if evidence else CheckStatus.PASS
        return CheckResult(status, evidence)


@dataclass(frozen=True)
class InvalidConnectivityCheck(Check[CheckEntityVTKCell]):
    """Report linear tetrahedra without exactly four distinct, in-range point IDs."""

    definition = CheckDefinition(
        id="volume_checks.InvalidConnectivityCheck",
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
            raise CheckException(
                "Invalid connectivity check requires a vtkUnstructuredGrid"
            )

        evidence: list[CheckEntityVTKCell] = []
        point_ids = vtkCommonCore.vtkIdList()
        point_count = vtk_dataset.GetNumberOfPoints()

        for cell_id in range(vtk_dataset.GetNumberOfCells()):
            if vtk_dataset.GetCellType(cell_id) != vtkCommonDataModel.VTK_TETRA:
                continue  # Unsupported types are reported by ElementTypeCheck.

            vtk_dataset.GetCellPoints(cell_id, point_ids)
            if point_ids.GetNumberOfIds() != 4:
                evidence.append(CheckEntityVTKCell(cell_id=cell_id))
                continue

            ids = [point_ids.GetId(i) for i in range(4)]
            if len(set(ids)) != 4 or any(not 0 <= i < point_count for i in ids):
                evidence.append(CheckEntityVTKCell(cell_id=cell_id))

        status = CheckStatus.FAIL if evidence else CheckStatus.PASS
        return CheckResult(status, tuple(evidence))


@dataclass(frozen=True)
class NonManifoldVertexCheck(Check[CheckEntityVTKPoint]):
    """Report vertices with disconnected groups of incident tetrahedra.

    This checks connectivity through faces containing the vertex. It is
    not a complete test of whether the vertex neighborhood is manifold.
    """

    definition = CheckDefinition(
        id="volume_checks.NonManifoldVertexCheck",
        mesh_type=MeshType.VOLUME,
        param_types=None,
    )

    @classmethod
    def run(
        cls,
        vtk_dataset: vtkCommonDataModel.vtkDataSet,
        params: tuple[Any, ...] | None,
    ) -> CheckResult[CheckEntityVTKPoint]:
        cls.validate_params(params)
        if not isinstance(vtk_dataset, vtkCommonDataModel.vtkUnstructuredGrid):
            raise CheckException(
                "Non-manifold vertex check requires a vtkUnstructuredGrid"
            )

        # Point ID -> cell ID -> neighboring cells around that point.
        links_by_point: dict[int, dict[int, list[int]]] = {}
        for face_ids, incident in _tetra_face_incidence(vtk_dataset).items():
            first_cell, *other_cells = (cell_id for cell_id, _, _ in incident)
            for point_id in face_ids:
                links = links_by_point.setdefault(point_id, {})
                links.setdefault(first_cell, []).extend(other_cells)
                for cell_id in other_cells:
                    links.setdefault(cell_id, []).append(first_cell)

        evidence: list[CheckEntityVTKPoint] = []
        for point_id, links in links_by_point.items():
            remaining = set(links)
            stack = [remaining.pop()]

            while stack:
                for neighbor in links[stack.pop()]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)

            if remaining:
                evidence.append(CheckEntityVTKPoint(point_id=point_id))

        status = CheckStatus.FAIL if evidence else CheckStatus.PASS
        return CheckResult(status, tuple(evidence))
