"""
Run the fixed mesh checks for one svMultiPhysics representative case.

Supply one volume mesh with --vtu, one or more boundary patches with
repeated --vtp options, and a JSON report path with --out. The runner
checks the volume mesh and checks each VTP against the VTU separately.
It does not audit boundary assignment coverage or overlap.

Input-integrity checks run first. Their findings are advisory: the runner
attempts subsequent checks even if a prerequisite fails. A later PASS
does not override that failure. CheckException is recorded as ERROR;
a native VTK failure can still abort the run before the report is written.

The report records each check's parameters, result, and evidence, along
with input paths, SHA-256 hashes, and Git provenance. Mesh IDs link
evidence to inputs within the report; hashes identify files across runs.

"""

from dataclasses import dataclass, fields, is_dataclass
from importlib.metadata import version
import hashlib
import argparse
import json
from os.path import relpath
from typing import Self
from meshcheck.check import CheckRecord, run_check
from meshcheck.volume_checks import (
    UnreferencedNodeCheck,
    DuplicateNodesCheck,
    NonFinitePointsCheck,
    DuplicateCellCheck,
    InvalidConnectivityCheck,
    ConnectivityCheck,
    NonManifoldFaceCheck,
    NonManifoldVertexCheck,
    DegenerateElementCheck,
    InvertedElementCheck,
    FoldedInteriorFaceCheck,
)
from meshcheck.solver_checks import (
    ElementTypeCheck,
    BoundaryVTPCompatibilityCheck,
)

# from meshcheck.solver_checks import
from pathlib import Path
from vtkmodules import vtkCommonDataModel
from vtkmodules import vtkIOXML

# TOLERANCES

DEGENERATE_ELEMENT_VOLUME = 1e-16  # absolute volume for degenerate elements
DUPLICATE_NODE_DISTANCE = 1e-16  # distance to be considered a duplicate node

from subprocess import check_output

script_dir = Path(__file__).resolve().parent


def git(*args: str) -> str:
    return check_output(["git", "-C", str(script_dir), *args], text=True).strip()


@dataclass(frozen=True)
class VTUFile:
    vtu: vtkCommonDataModel.vtkUnstructuredGrid
    filepath: Path
    digest: str

    @classmethod
    def from_path(cls, path: Path) -> Self:
        reader = vtkIOXML.vtkXMLUnstructuredGridReader()
        reader.SetFileName(path.as_posix())
        reader.Update()
        vtu = reader.GetOutput()
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        return cls(vtu, path.resolve(), digest)

    def to_report_entry(self, report_dir: Path) -> dict[str, object]:
        return {
            "vtu": self.vtu,
            "path": Path(relpath(self.filepath, start=report_dir)).as_posix(),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class VTPFile:
    vtp: vtkCommonDataModel.vtkPolyData
    filepath: Path
    digest: str

    @classmethod
    def from_path(cls, path: Path) -> Self:
        reader = vtkIOXML.vtkXMLPolyDataReader()
        reader.SetFileName(path.as_posix())
        reader.Update()
        vtu = reader.GetOutput()
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        return cls(vtu, path.resolve(), digest)

    def to_report_entry(self, report_dir: Path) -> dict[str, object]:
        return {
            "vtp": self.vtp,
            "path": Path(relpath(self.filepath, start=report_dir)).as_posix(),
            "digest": self.digest,
        }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the mesh quality checks.")
    parser.add_argument("--vtu", type=Path, help="VTU Filepath", required=True)
    parser.add_argument(
        "--vtp", type=Path, help="VTP Filepath", required=True, action="append"
    )  # as many VTPs as needed, at least 1
    parser.add_argument("--out", type=Path, help="Output JSON Filepath", required=True)
    args = parser.parse_args(argv)

    # Provenance of the file/package
    provenance = {
        "meshcheck_version": version("meshcheck"),
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
    }

    # load in the VTU, VTPs
    vtu_handle = VTUFile.from_path(args.vtu)
    vtu = vtu_handle.vtu
    vtp_handle_list = [VTPFile.from_path(vtp_file) for vtp_file in args.vtp]
    vtp_list = [vtp_handle.vtp for vtp_handle in vtp_handle_list]

    # record the inputs
    inputs: list[VTPFile | VTUFile] = []
    inputs.append(vtu_handle)
    for vtp_handle in vtp_handle_list:
        inputs.append(vtp_handle)

    print(inputs)

    # run the checks
    results: list[CheckRecord] = []

    # Advisory preflight: record these results first, but do not skip checks.
    #
    # ElementTypeCheck: InvalidConnectivityCheck only inspects linear tets.
    # The degenerate, inverted, folded-face, non-manifold face/vertex, and
    # boundary checks assume a tetrahedral VTU and reject other cell types.
    #
    # InvalidConnectivityCheck: UnreferencedNodeCheck (BuildLinks) and
    # ConnectivityCheck (vtkConnectivityFilter) assume valid point references.
    # Their results are not reliable if that prerequisite fails.
    #
    # NonFinitePointsCheck: DuplicateNodesCheck depends on finite coordinates
    # for its point locator. Geometry and boundary matching also depend on
    # finite coordinates; several of those checks explicitly raise on bad data.
    #
    # A downstream PASS does not override a failed prerequisite. Python check
    # exceptions are recorded as ERROR; native VTK failures may instead log
    # an error, return incomplete output, or abort the process.

    # volume checks
    results.append(run_check(NonFinitePointsCheck, vtu, None))
    results.append(run_check(ElementTypeCheck, vtu, None))
    results.append(run_check(InvalidConnectivityCheck, vtu, None))

    results.append(run_check(DuplicateNodesCheck, vtu, (DUPLICATE_NODE_DISTANCE,)))
    results.append(run_check(UnreferencedNodeCheck, vtu, None))
    results.append(run_check(DuplicateCellCheck, vtu, None))
    results.append(run_check(ConnectivityCheck, vtu, None))
    results.append(run_check(NonManifoldFaceCheck, vtu, None))
    results.append(run_check(NonManifoldVertexCheck, vtu, None))
    results.append(run_check(DegenerateElementCheck, vtu, (DEGENERATE_ELEMENT_VOLUME,)))
    results.append(run_check(InvertedElementCheck, vtu, None))
    results.append(run_check(FoldedInteriorFaceCheck, vtu, None))
    # check every vtp into the vtu
    for vtp in vtp_list:
        results.append(run_check(BoundaryVTPCompatibilityCheck, vtp, (vtu,)))

    # assemble report
    def encode_for_json(obj: object) -> object:
        """
        Helper function to encode vtk objects for JSON report. These use id(vtk_dataset),
        so it represents the object id to this run, not a true serialization of the underlying
        data
        """
        if isinstance(obj, vtkCommonDataModel.vtkDataSet):
            return f"vtkid_{id(obj)}"

        if is_dataclass(obj) and not isinstance(obj, type):
            return {field.name: getattr(obj, field.name) for field in fields(obj)}

        if isinstance(obj, Path):
            return str(obj)

        raise TypeError(f"Cannot serialize {type(obj).__name__}")

    report_dir = args.out.parent.resolve()
    report = {
        "provenance": provenance,
        "inputs": [entry.to_report_entry(report_dir) for entry in inputs],
        "checks": results,
    }

    payload = json.dumps(report, default=encode_for_json, allow_nan=False, indent=2)

    try:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(payload + "\n")
    except FileExistsError:
        parser.error(f"--out already exists: {args.out}; choose a new path")


if __name__ == "__main__":
    main()
