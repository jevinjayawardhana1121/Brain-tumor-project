"""Worker 3: Deterministic full-space mask un-cropping, CC filtering, and STL reconstruction.

Coordinate-space contract
-------------------------
1. Cropped 3D masks are padded back into full original NIfTI volume space using
   ``CaseData`` via ``pad_mask_for_case()``, preserving exact 4x4 ``affine`` and
   ``voxel_spacing``.
2. Marching Cubes runs strictly in voxel index space with ``spacing=(1.0, 1.0, 1.0)``
   (after symmetric 1-voxel zero padding to keep boundary lesions closed), subtracts
   the padding offset, and transforms vertices into world coordinates (mm) via the
   full 4x4 affine:
       v_world = v_vox @ affine[:3, :3].T + affine[:3, 3]
   This avoids double-scaling and handles anisotropic, oblique, and reflected affines.
3. If ``det(affine[:3, :3]) < 0`` (reflection/axis flip), triangle winding is reversed
   so surface normals remain outward-pointing and divergence-theorem signed volume is
   positive.
"""

from __future__ import annotations

import hashlib
import json
import struct
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage, sparse

from src.contracts.case_data import (
    CaseData,
    pad_mask_for_case,
    spacing_from_affine,
    validate_affine,
)

SmoothingMethod = Literal["none", "laplacian", "taubin"]
ComponentMode = Literal["largest", "min_voxels", "all"]

DEFAULT_MESH_CONFIG_PATH = Path("configs/mesh_smoothing.json")
STL_HEADER_SIZE = 80
STL_RECORD_SIZE = 50


@dataclass(frozen=True, slots=True)
class ConnectedComponentConfig:
    """Configuration for 3D connected-component filtering prior to meshing."""

    mode: ComponentMode = "largest"
    connectivity: int = 26
    min_voxels: int = 1
    min_fraction_of_total: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in ("largest", "min_voxels", "all"):
            raise ValueError(f"Unsupported connected-component mode: {self.mode!r}")
        if self.connectivity not in (6, 18, 26):
            raise ValueError(
                f"3D connectivity must be one of (6, 18, 26), got {self.connectivity}"
            )
        if isinstance(self.min_voxels, bool) or self.min_voxels < 1:
            raise ValueError(f"min_voxels must be an integer >= 1, got {self.min_voxels!r}")
        if not (0.0 <= float(self.min_fraction_of_total) <= 1.0):
            raise ValueError(
                f"min_fraction_of_total must be in [0, 1], got {self.min_fraction_of_total}"
            )


@dataclass(frozen=True, slots=True)
class SmoothingLevelConfig:
    """Explicit deterministic smoothing level specification."""

    name: str
    method: SmoothingMethod
    iterations: int = 0
    lambd: float = 0.0
    mu: float = 0.0

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Smoothing level name must be non-empty")
        if any(sep in self.name for sep in ("/", "\\", " ")):
            raise ValueError(f"Smoothing level name must be filename-safe, got {self.name!r}")
        if self.method not in ("none", "laplacian", "taubin"):
            raise ValueError(f"Unsupported smoothing method: {self.method!r}")
        if isinstance(self.iterations, bool) or self.iterations < 0:
            raise ValueError(f"iterations must be int >= 0, got {self.iterations!r}")
        if self.method == "none" and self.iterations != 0:
            raise ValueError("method='none' requires iterations=0")
        if self.method in ("laplacian", "taubin"):
            if self.iterations < 1:
                raise ValueError(f"method={self.method!r} requires iterations >= 1")
            if not (0.0 < float(self.lambd) < 1.0):
                raise ValueError(f"lambd must be in (0, 1), got {self.lambd}")
        if self.method == "taubin":
            if float(self.mu) >= -float(self.lambd):
                raise ValueError(
                    f"Taubin smoothing requires mu < -lambd < 0; got lambd={self.lambd}, mu={self.mu}"
                )
            passband = (1.0 / float(self.lambd)) + (1.0 / float(self.mu))
            if passband <= 0.0:
                raise ValueError(
                    f"Taubin passband (1/lambd + 1/mu) must be > 0, got {passband:.4f}"
                )


@dataclass(frozen=True, slots=True)
class MeshPipelineConfig:
    """Complete Worker 3 reconstruction configuration loaded from JSON."""

    connected_components: ConnectedComponentConfig
    smoothing_levels: tuple[SmoothingLevelConfig, ...]
    mc_level: float = 0.5
    binary_threshold: float = 0.5
    pad_voxels: int = 1
    allow_degenerate: bool = False

    def __post_init__(self) -> None:
        if len(self.smoothing_levels) != 3:
            raise ValueError(
                f"Expected exactly 3 explicit smoothing levels, got {len(self.smoothing_levels)}"
            )
        names = [lvl.name for lvl in self.smoothing_levels]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate smoothing level names: {names}")
        if isinstance(self.pad_voxels, bool) or self.pad_voxels < 0:
            raise ValueError(f"pad_voxels must be int >= 0, got {self.pad_voxels!r}")
        if not (0.0 < float(self.mc_level) < 1.0):
            raise ValueError(f"mc_level must be in (0, 1), got {self.mc_level}")


@dataclass(frozen=True, slots=True)
class ComponentFilterResult:
    """Result and audit stats of 3D connected-component filtering."""

    mask: NDArray[np.uint8]
    total_components: int
    kept_components: int
    raw_voxels: int
    kept_voxels: int
    removed_voxels: int


@dataclass(frozen=True, slots=True)
class MeshGeometry:
    """In-memory triangle mesh in world coordinates (mm)."""

    vertices: NDArray[np.float64]
    faces: NDArray[np.int64]
    normals: NDArray[np.float64]
    orientation_flipped: bool


@dataclass(frozen=True, slots=True)
class MeshLevelStats:
    """Quantitative geometry and volume validation metrics for one smoothing level."""

    case_id: str
    smoothing_level: str
    method: str
    iterations: int
    stl_path: str
    stl_sha256: str
    vertex_count: int
    face_count: int
    degenerate_faces: int
    boundary_edges: int
    nonmanifold_edges: int
    is_watertight: bool
    orientation_flipped: bool
    bbox_min_mm: list[float]
    bbox_max_mm: list[float]
    bbox_extent_mm: list[float]
    surface_area_mm2: float
    mesh_volume_mm3: float
    signed_volume_mm3: float
    filtered_voxel_volume_mm3: float
    unfiltered_voxel_volume_mm3: float
    volume_error_vs_filtered_mm3: float
    volume_error_vs_filtered_pct: float
    volume_error_vs_unfiltered_pct: float
    voxel_spacing_mm: list[float]
    total_components: int
    kept_components: int
    raw_voxels: int
    kept_voxels: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def load_mesh_config(config_path: Path = DEFAULT_MESH_CONFIG_PATH) -> MeshPipelineConfig:
    """Load and validate Worker 3 mesh configuration from a JSON file."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Mesh config file not found: {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Mesh config root must be a JSON object: {config_path}")

    cc_raw = raw.get("connected_components", {})
    mc_raw = raw.get("marching_cubes", {})
    levels_raw = raw.get("smoothing_levels")
    if not isinstance(levels_raw, list):
        raise ValueError("Mesh config 'smoothing_levels' must be a list")

    cc_cfg = ConnectedComponentConfig(
        mode=cc_raw.get("mode", "largest"),
        connectivity=int(cc_raw.get("connectivity", 26)),
        min_voxels=int(cc_raw.get("min_voxels", 1)),
        min_fraction_of_total=float(cc_raw.get("min_fraction_of_total", 0.0)),
    )
    levels = tuple(
        SmoothingLevelConfig(
            name=str(item["name"]),
            method=item["method"],
            iterations=int(item.get("iterations", 0)),
            lambd=float(item.get("lambd", 0.0)),
            mu=float(item.get("mu", 0.0)),
        )
        for item in levels_raw
    )
    return MeshPipelineConfig(
        connected_components=cc_cfg,
        smoothing_levels=levels,
        mc_level=float(mc_raw.get("level", 0.5)),
        binary_threshold=float(mc_raw.get("binary_threshold", 0.5)),
        pad_voxels=int(mc_raw.get("pad_voxels", 1)),
        allow_degenerate=bool(mc_raw.get("allow_degenerate", False)),
    )


def _connectivity_structure(connectivity: int) -> NDArray[np.int8]:
    """Return a 3x3x3 structuring element for 6-, 18-, or 26-connectivity."""
    order = {6: 1, 18: 2, 26: 3}[connectivity]
    return ndimage.generate_binary_structure(rank=3, connectivity=order).astype(np.int8)


def binarize_mask(mask: np.ndarray, threshold: float = 0.5) -> NDArray[np.uint8]:
    """Convert a 3D label or probability mask into a strict binary ``uint8`` array."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 3:
        raise ValueError(f"Expected 3D numpy array mask, got shape {getattr(mask, 'shape', None)}")
    if not np.all(np.isfinite(mask)):
        raise ValueError("Mask contains non-finite values (NaN/Inf)")
    if np.issubdtype(mask.dtype, np.bool_):
        return mask.astype(np.uint8)
    if np.issubdtype(mask.dtype, np.integer):
        return (mask > 0).astype(np.uint8)
    return (mask >= threshold).astype(np.uint8)


def filter_connected_components(
    binary_mask: np.ndarray,
    config: ConnectedComponentConfig,
) -> ComponentFilterResult:
    """Filter 3D connected components deterministically according to ``config``."""
    mask_u8 = binarize_mask(binary_mask)
    raw_voxels = int(np.count_nonzero(mask_u8))
    if raw_voxels == 0:
        raise ValueError("Cannot filter connected components: mask contains zero foreground voxels")

    structure = _connectivity_structure(config.connectivity)
    labeled, num_features = ndimage.label(mask_u8, structure=structure)
    if num_features == 0:
        raise ValueError("Connected-component labeling found zero components despite non-empty mask")

    counts = np.bincount(labeled.ravel())  # index 0 is background
    component_sizes = counts[1:]
    min_frac_voxels = int(np.ceil(config.min_fraction_of_total * raw_voxels))
    effective_min = max(config.min_voxels, min_frac_voxels)

    if config.mode == "largest":
        largest_label = int(np.argmax(component_sizes)) + 1
        keep_labels = np.array([largest_label], dtype=labeled.dtype)
    elif config.mode == "all":
        keep_labels = np.arange(1, num_features + 1, dtype=labeled.dtype)
    else:  # "min_voxels"
        keep_labels = np.flatnonzero(component_sizes >= effective_min) + 1
        if keep_labels.size == 0:
            raise ValueError(
                f"No connected components satisfied effective_min={effective_min} voxels "
                f"(largest component={int(component_sizes.max())})"
            )

    filtered = np.isin(labeled, keep_labels).astype(np.uint8)
    kept_voxels = int(np.count_nonzero(filtered))
    return ComponentFilterResult(
        mask=filtered,
        total_components=int(num_features),
        kept_components=int(keep_labels.size),
        raw_voxels=raw_voxels,
        kept_voxels=kept_voxels,
        removed_voxels=raw_voxels - kept_voxels,
    )


def _build_uniform_umbrella_laplacian(
    num_vertices: int,
    faces: NDArray[np.int64],
) -> sparse.csr_matrix:
    """Build deterministic row-normalized umbrella operator ``L = W - I``."""
    if num_vertices < 1:
        raise ValueError("num_vertices must be >= 1")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] < 1:
        raise ValueError(f"faces must have shape (F, 3) with F >= 1, got {faces.shape}")

    edges = np.vstack(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ]
    )
    a = np.minimum(edges[:, 0], edges[:, 1])
    b = np.maximum(edges[:, 0], edges[:, 1])
    non_self = a != b
    undirected = np.unique(np.stack([a[non_self], b[non_self]], axis=1), axis=0)

    if undirected.shape[0] == 0:
        return sparse.csr_matrix((num_vertices, num_vertices), dtype=np.float64)

    rows = np.concatenate([undirected[:, 0], undirected[:, 1]])
    cols = np.concatenate([undirected[:, 1], undirected[:, 0]])
    data = np.ones(rows.shape[0], dtype=np.float64)
    adj = sparse.csr_matrix((data, (rows, cols)), shape=(num_vertices, num_vertices))

    degrees = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.zeros_like(degrees)
    nonzero = degrees > 0.0
    inv_deg[nonzero] = 1.0 / degrees[nonzero]
    diag_inv = sparse.diags(inv_deg, format="csr")
    w = diag_inv @ adj
    # Isolated vertices (degree == 0) have zero displacement under (W - I).
    diag_mask = sparse.diags(nonzero.astype(np.float64), format="csr")
    return (w - diag_mask).tocsr()


def smooth_vertices(
    vertices: ArrayLike,
    faces: ArrayLike,
    config: SmoothingLevelConfig,
) -> NDArray[np.float64]:
    """Apply deterministic ``none``, ``laplacian``, or ``taubin`` smoothing to vertices."""
    verts = np.asarray(vertices, dtype=np.float64).copy()
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 1:
        raise ValueError(f"vertices must have shape (V, 3) with V >= 1, got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError(f"faces must have shape (F, 3) with F >= 1, got {tris.shape}")
    if not np.all(np.isfinite(verts)):
        raise ValueError("vertices contain non-finite values")
    if config.method == "none" or config.iterations == 0:
        return verts

    lap = _build_uniform_umbrella_laplacian(verts.shape[0], tris)
    lambd = float(config.lambd)
    mu = float(config.mu)

    if config.method == "laplacian":
        for _ in range(config.iterations):
            verts = verts + lambd * (lap @ verts)
    elif config.method == "taubin":
        for _ in range(config.iterations):
            verts = verts + lambd * (lap @ verts)
            verts = verts + mu * (lap @ verts)

    if not np.all(np.isfinite(verts)):
        raise ValueError(f"Smoothing level {config.name!r} produced non-finite vertices")
    return verts


def compute_face_normals(
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """Compute unit face normals, triangle areas, and count of degenerate faces."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    double_area = np.linalg.norm(cross, axis=1)
    degenerate_mask = double_area <= 1e-12
    normals = np.zeros_like(cross, dtype=np.float64)
    valid = ~degenerate_mask
    normals[valid] = cross[valid] / double_area[valid, None]
    areas = 0.5 * double_area
    return normals, areas, int(np.count_nonzero(degenerate_mask))


def compute_signed_volume(
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
) -> float:
    """Compute closed-mesh signed volume via the divergence theorem."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def count_edge_manifold_stats(faces: NDArray[np.int64]) -> tuple[int, int]:
    """Count boundary edges (count==1) and non-manifold edges (count>2)."""
    edge_counts: Counter[tuple[int, int]] = Counter()
    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            edge = (u, v) if u < v else (v, u)
            edge_counts[edge] += 1
    boundary = sum(1 for c in edge_counts.values() if c == 1)
    nonmanifold = sum(1 for c in edge_counts.values() if c > 2)
    return boundary, nonmanifold


def transform_vertices_to_world(
    vertices_vox: ArrayLike,
    affine: ArrayLike,
) -> NDArray[np.float64]:
    """Map voxel-index vertices ``(V, 3)`` into world coordinates (mm) via 4x4 affine."""
    verts = np.asarray(vertices_vox, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices_vox must have shape (V, 3), got {verts.shape}")
    aff = validate_affine(affine, "affine")
    return verts @ aff[:3, :3].T + aff[:3, 3]


def build_mesh_geometry(
    vertices_world: ArrayLike,
    faces: ArrayLike,
    *,
    ensure_outward: bool = True,
) -> MeshGeometry:
    """Package world-space vertices/faces with unit normals and optional outward winding."""
    verts = np.asarray(vertices_world, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64).copy()
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise ValueError(f"Invalid vertices shape: {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError(f"Invalid faces shape: {tris.shape}")

    flipped = False
    if ensure_outward:
        signed_vol = compute_signed_volume(verts, tris)
        if signed_vol < 0.0:
            tris = tris[:, [0, 2, 1]].copy()
            flipped = True

    normals, _areas, _deg = compute_face_normals(verts, tris)
    return MeshGeometry(
        vertices=verts,
        faces=tris,
        normals=normals,
        orientation_flipped=flipped,
    )


def run_marching_cubes_world(
    binary_mask: np.ndarray,
    affine: ArrayLike,
    *,
    level: float = 0.5,
    pad_voxels: int = 1,
    allow_degenerate: bool = False,
) -> MeshGeometry:
    """Run deterministic Lewiner Marching Cubes and transform output to world space (mm)."""
    try:
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise ImportError(
            "scikit-image is required for Marching Cubes surface reconstruction. "
            "Install it with: pip install scikit-image"
        ) from exc

    aff = validate_affine(affine, "affine")
    mask_u8 = binarize_mask(binary_mask)
    if int(np.count_nonzero(mask_u8)) == 0:
        raise ValueError("Cannot run Marching Cubes on an empty binary mask")

    if pad_voxels > 0:
        padded = np.pad(mask_u8, pad_width=pad_voxels, mode="constant", constant_values=0)
    else:
        padded = mask_u8

    verts_vox, faces, _normals_vox, _values = marching_cubes(
        padded.astype(np.float32),
        level=float(level),
        spacing=(1.0, 1.0, 1.0),
        method="lewiner",
        allow_degenerate=allow_degenerate,
    )
    if verts_vox.shape[0] == 0 or faces.shape[0] == 0:
        raise ValueError("Marching Cubes produced an empty mesh")

    if pad_voxels > 0:
        verts_vox = verts_vox - float(pad_voxels)

    verts_world = transform_vertices_to_world(verts_vox, aff)
    faces_i64 = np.asarray(faces, dtype=np.int64)
    # Reverse winding immediately if the affine includes a reflection (det < 0).
    if float(np.linalg.det(aff[:3, :3])) < 0.0:
        faces_i64 = faces_i64[:, [0, 2, 1]].copy()

    return build_mesh_geometry(verts_world, faces_i64, ensure_outward=True)


def write_binary_stl(
    stl_path: Path,
    mesh: MeshGeometry,
    *,
    header_text: str = "FYP Deterministic Marching Cubes STL",
) -> str:
    """Write a deterministic little-endian IEEE 754 binary STL and return its SHA-256."""
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = header_text.encode("ascii", errors="replace")[:STL_HEADER_SIZE]
    header_bytes = header_bytes.ljust(STL_HEADER_SIZE, b"\x00")

    num_faces = int(mesh.faces.shape[0])
    dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    records = np.empty(num_faces, dtype=dtype)
    records["normal"] = mesh.normals.astype("<f4")
    records["v0"] = mesh.vertices[mesh.faces[:, 0]].astype("<f4")
    records["v1"] = mesh.vertices[mesh.faces[:, 1]].astype("<f4")
    records["v2"] = mesh.vertices[mesh.faces[:, 2]].astype("<f4")
    records["attr"] = 0

    payload = header_bytes + struct.pack("<I", num_faces) + records.tobytes()
    stl_path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def read_binary_stl_info(stl_path: Path) -> dict[str, object]:
    """Validate and inspect a binary STL file on disk without external dependencies."""
    raw = stl_path.read_bytes()
    if len(raw) < STL_HEADER_SIZE + 4:
        raise ValueError(f"STL file is too small ({len(raw)} bytes): {stl_path}")
    num_faces = int(struct.unpack("<I", raw[STL_HEADER_SIZE : STL_HEADER_SIZE + 4])[0])
    expected_size = STL_HEADER_SIZE + 4 + num_faces * STL_RECORD_SIZE
    if len(raw) != expected_size:
        raise ValueError(
            f"Binary STL size mismatch for {stl_path}: got {len(raw)} bytes, "
            f"expected {expected_size} for {num_faces} faces"
        )
    dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    records = np.frombuffer(raw, dtype=dtype, offset=STL_HEADER_SIZE + 4, count=num_faces)
    verts = np.stack([records["v0"], records["v1"], records["v2"]], axis=1)
    if not np.all(np.isfinite(verts)):
        raise ValueError(f"STL contains non-finite vertices: {stl_path}")
    bbox_min = verts.reshape(-1, 3).min(axis=0).astype(float).tolist()
    bbox_max = verts.reshape(-1, 3).max(axis=0).astype(float).tolist()
    return {
        "file_size_bytes": len(raw),
        "face_count": num_faces,
        "bbox_min_mm": bbox_min,
        "bbox_max_mm": bbox_max,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _compute_level_stats(
    *,
    case_id: str,
    level_cfg: SmoothingLevelConfig,
    mesh: MeshGeometry,
    stl_path: Path,
    stl_sha256: str,
    cc_result: ComponentFilterResult,
    affine: NDArray[np.float64],
    voxel_spacing: tuple[float, float, float],
) -> MeshLevelStats:
    voxel_vol_mm3 = abs(float(np.linalg.det(affine[:3, :3])))
    filtered_vol = cc_result.kept_voxels * voxel_vol_mm3
    unfiltered_vol = cc_result.raw_voxels * voxel_vol_mm3

    _normals, areas, deg_faces = compute_face_normals(mesh.vertices, mesh.faces)
    signed_vol = compute_signed_volume(mesh.vertices, mesh.faces)
    mesh_vol = abs(signed_vol)
    boundary_edges, nonmanifold_edges = count_edge_manifold_stats(mesh.faces)

    bbox_min = mesh.vertices.min(axis=0)
    bbox_max = mesh.vertices.max(axis=0)
    bbox_extent = bbox_max - bbox_min

    err_filt = mesh_vol - filtered_vol
    err_filt_pct = (100.0 * err_filt / filtered_vol) if filtered_vol > 0 else 0.0
    err_unfilt_pct = (100.0 * (mesh_vol - unfiltered_vol) / unfiltered_vol) if unfiltered_vol > 0 else 0.0

    return MeshLevelStats(
        case_id=case_id,
        smoothing_level=level_cfg.name,
        method=level_cfg.method,
        iterations=level_cfg.iterations,
        stl_path=stl_path.as_posix(),
        stl_sha256=stl_sha256,
        vertex_count=int(mesh.vertices.shape[0]),
        face_count=int(mesh.faces.shape[0]),
        degenerate_faces=deg_faces,
        boundary_edges=boundary_edges,
        nonmanifold_edges=nonmanifold_edges,
        is_watertight=(boundary_edges == 0 and nonmanifold_edges == 0),
        orientation_flipped=mesh.orientation_flipped,
        bbox_min_mm=[float(x) for x in bbox_min],
        bbox_max_mm=[float(x) for x in bbox_max],
        bbox_extent_mm=[float(x) for x in bbox_extent],
        surface_area_mm2=float(np.sum(areas)),
        mesh_volume_mm3=float(mesh_vol),
        signed_volume_mm3=float(signed_vol),
        filtered_voxel_volume_mm3=float(filtered_vol),
        unfiltered_voxel_volume_mm3=float(unfiltered_vol),
        volume_error_vs_filtered_mm3=float(err_filt),
        volume_error_vs_filtered_pct=float(err_filt_pct),
        volume_error_vs_unfiltered_pct=float(err_unfilt_pct),
        voxel_spacing_mm=[float(s) for s in voxel_spacing],
        total_components=cc_result.total_components,
        kept_components=cc_result.kept_components,
        raw_voxels=cc_result.raw_voxels,
        kept_voxels=cc_result.kept_voxels,
    )


def reconstruct_case_meshes(
    mask: np.ndarray,
    case: CaseData,
    output_dir: Path,
    *,
    config: MeshPipelineConfig | None = None,
    mask_is_cropped: bool = True,
    crop_affine: ArrayLike | None = None,
    summary_filename: str | None = None,
) -> tuple[list[MeshLevelStats], Path]:
    """Un-crop mask via ``CaseData``, filter CCs, and export 3-level deterministic STLs.

    Parameters
    ----------
    mask:
        3D segmentation mask (binary, label integer, or float probability map).
    case:
        Immutable ``CaseData`` contract supplying ``affine``, ``voxel_spacing``,
        ``full_shape``, ``crop_offset``, and ``crop_shape``.
    output_dir:
        Destination directory for ``.stl`` meshes and JSON summary (must not be ``data/raw/``).
    config:
        Optional pre-loaded ``MeshPipelineConfig``; defaults to ``configs/mesh_smoothing.json``.
    mask_is_cropped:
        If ``True``, pads ``mask`` back to full NIfTI volume space using ``pad_mask_for_case()``.
    crop_affine:
        Optional cropped affine to verify against ``case.crop_affine_array``.
    """
    cfg = load_mesh_config() if config is None else config
    if not isinstance(mask, np.ndarray) or mask.ndim != 3:
        raise ValueError(f"Expected 3D mask array, got shape {getattr(mask, 'shape', None)}")

    if mask_is_cropped:
        padded = pad_mask_for_case(
            mask,
            case,
            crop_affine=crop_affine,
            pad_value=0,
        )
        full_mask = padded.mask
        full_affine = padded.affine
    else:
        if case.full_shape is not None and tuple(int(s) for s in mask.shape) != case.full_shape:
            raise ValueError(
                f"Full-space mask shape {mask.shape} does not match CaseData.full_shape {case.full_shape}"
            )
        full_mask = mask
        full_affine = case.affine_array

    derived_spacing = spacing_from_affine(full_affine)
    if not np.allclose(derived_spacing, case.voxel_spacing, rtol=0.0, atol=case.affine_spacing_atol):
        raise ValueError(
            f"Affine spacing {derived_spacing} inconsistent with CaseData.voxel_spacing {case.voxel_spacing}"
        )

    binary = binarize_mask(full_mask, threshold=cfg.binary_threshold)
    cc_result = filter_connected_components(binary, cfg.connected_components)

    base_mesh = run_marching_cubes_world(
        cc_result.mask,
        full_affine,
        level=cfg.mc_level,
        pad_voxels=cfg.pad_voxels,
        allow_degenerate=cfg.allow_degenerate,
    )

    output_dir_resolved = output_dir.resolve()
    raw_dir_resolved = Path("data/raw").resolve()
    if output_dir_resolved == raw_dir_resolved or raw_dir_resolved in output_dir_resolved.parents:
        raise ValueError(
            f"Refusing to write mesh outputs inside read-only data/raw/: {output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    stats_list: list[MeshLevelStats] = []
    for level_cfg in cfg.smoothing_levels:
        smoothed_verts = smooth_vertices(base_mesh.vertices, base_mesh.faces, level_cfg)
        level_mesh = build_mesh_geometry(
            smoothed_verts, base_mesh.faces, ensure_outward=True
        )
        stl_path = output_dir / f"{case.case_id}_{level_cfg.name}.stl"
        header = (
            f"FYP {case.case_id} level={level_cfg.name} "
            f"method={level_cfg.method} iter={level_cfg.iterations}"
        )
        sha256 = write_binary_stl(stl_path, level_mesh, header_text=header)
        stats_list.append(
            _compute_level_stats(
                case_id=case.case_id,
                level_cfg=level_cfg,
                mesh=level_mesh,
                stl_path=stl_path,
                stl_sha256=sha256,
                cc_result=cc_result,
                affine=full_affine,
                voxel_spacing=case.voxel_spacing,
            )
        )

    summary_name = summary_filename or f"{case.case_id}_mesh_summary.json"
    summary_path = output_dir / summary_name
    summary_payload: Mapping[str, object] = {
        "case_id": case.case_id,
        "split": case.split,
        "mask_is_cropped": mask_is_cropped,
        "full_shape": list(full_mask.shape),
        "crop_offset": list(case.crop_offset) if case.crop_offset is not None else None,
        "crop_shape": list(case.crop_shape) if case.crop_shape is not None else None,
        "voxel_spacing_mm": list(case.voxel_spacing),
        "affine": [list(row) for row in case.affine],
        "connected_components": asdict(cfg.connected_components),
        "marching_cubes": {
            "level": cfg.mc_level,
            "binary_threshold": cfg.binary_threshold,
            "pad_voxels": cfg.pad_voxels,
            "allow_degenerate": cfg.allow_degenerate,
        },
        "levels": [s.to_dict() for s in stats_list],
    }
    summary_path.write_text(
        json.dumps(summary_payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return stats_list, summary_path
