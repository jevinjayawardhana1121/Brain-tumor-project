"""Phase 2 unit tests: Worker 3 STL mesh reconstruction, I3D inflation, and ResUNet3D.

Uses synthetic 3D masks and dummy PyTorch tensors only; never touches ``data/raw/``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.contracts.case_data import (
    BranchEligibility,
    CaseData,
    ModalityPaths,
    ReportMetadata,
    crop_volume,
    spacing_from_affine,
)
from src.mesh.reconstruct import (
    ConnectedComponentConfig,
    MeshPipelineConfig,
    SmoothingLevelConfig,
    build_mesh_geometry,
    compute_signed_volume,
    filter_connected_components,
    load_mesh_config,
    read_binary_stl_info,
    reconstruct_case_meshes,
    smooth_vertices,
    transform_vertices_to_world,
    write_binary_stl,
)


def _require_skimage() -> None:
    pytest.importorskip("skimage")


def _require_torch():
    return pytest.importorskip("torch")


def _make_oblique_affine(*, reflect_x: bool = False) -> np.ndarray:
    theta = np.deg2rad(18.0)
    rz = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    sx = -1.2 if reflect_x else 1.2
    spacing = np.diag([sx, 1.0, 1.5])
    aff = np.eye(4, dtype=np.float64)
    aff[:3, :3] = rz @ spacing
    aff[:3, 3] = np.array([-40.0, -35.0, -25.0], dtype=np.float64)
    return aff


def _make_sphere_case_and_cropped_mask(
    *,
    reflect_x: bool = False,
    add_satellite_noise: bool = True,
) -> tuple[CaseData, np.ndarray, int]:
    full_shape = (40, 44, 36)
    affine = _make_oblique_affine(reflect_x=reflect_x)
    spacing = spacing_from_affine(affine)

    grid_i, grid_j, grid_k = np.indices(full_shape)
    center = (20.0, 22.0, 18.0)
    radius_vox = 7.5
    sphere = (
        (grid_i - center[0]) ** 2
        + (grid_j - center[1]) ** 2
        + (grid_k - center[2]) ** 2
    ) <= radius_vox ** 2

    full_mask = np.zeros(full_shape, dtype=np.uint8)
    full_mask[sphere] = 1
    primary_voxels = int(np.count_nonzero(full_mask))

    if add_satellite_noise:
        # Small isolated 2x2x2 artifact inside the crop box that CC filtering must drop.
        full_mask[10:12, 12:14, 10:12] = 4

    crop_offset = (8, 10, 6)
    crop_shape = (24, 24, 24)
    cropped = crop_volume(full_mask, affine, crop_offset, crop_shape)

    case = CaseData(
        case_id="SYNTH_001",
        split="val",
        affine=affine,  # type: ignore[arg-type]
        voxel_spacing=spacing,
        modalities=ModalityPaths(),
        report=ReportMetadata(available=False, parseable=False, parse_error="synthetic"),
        eligibility=BranchEligibility(branch_a=False, branch_b=False, branch_c=False),
        full_shape=full_shape,
        crop_offset=crop_offset,
        crop_shape=crop_shape,
    )
    return case, cropped.volume, primary_voxels


# ---------------------------------------------------------------------------
# 1. Worker 3 mesh config, un-crop, CC filter, and 3-level Marching Cubes STL
# ---------------------------------------------------------------------------


def test_mesh_config_loads_three_explicit_smoothing_levels() -> None:
    cfg = load_mesh_config()
    assert len(cfg.smoothing_levels) == 3
    names = [lvl.name for lvl in cfg.smoothing_levels]
    assert names == ["raw", "light", "moderate"]
    assert cfg.smoothing_levels[0].method == "none"
    assert cfg.smoothing_levels[0].iterations == 0
    assert cfg.smoothing_levels[1].iterations < cfg.smoothing_levels[2].iterations


def test_reconstruct_case_meshes_three_levels_taubin_and_determinism(tmp_path: Path) -> None:
    _require_skimage()
    case, cropped_mask, primary_voxels = _make_sphere_case_and_cropped_mask(
        reflect_x=True, add_satellite_noise=True
    )
    cfg = load_mesh_config()

    out_1 = tmp_path / "run1"
    out_2 = tmp_path / "run2"
    stats_1, summary_1 = reconstruct_case_meshes(cropped_mask, case, out_1, config=cfg)
    stats_2, _summary_2 = reconstruct_case_meshes(cropped_mask, case, out_2, config=cfg)

    assert summary_1.is_file()
    summary_data = json.loads(summary_1.read_text(encoding="utf-8"))
    assert len(summary_data["levels"]) == 3
    assert len(stats_1) == 3

    voxel_vol_mm3 = abs(float(np.linalg.det(case.affine_array[:3, :3])))
    expected_filtered_vol = primary_voxels * voxel_vol_mm3

    for s1, s2 in zip(stats_1, stats_2):
        stl_path = Path(s1.stl_path)
        assert stl_path.is_file()
        stl_info = read_binary_stl_info(stl_path)
        assert stl_info["face_count"] == s1.face_count
        assert stl_info["sha256"] == s1.stl_sha256
        # Bit-for-bit determinism across runs.
        assert s1.stl_sha256 == s2.stl_sha256
        assert s1.vertex_count > 100
        assert s1.face_count > 100
        assert s1.is_watertight is True
        assert s1.signed_volume_mm3 > 0.0
        assert s1.kept_components == 1
        assert s1.total_components == 2
        assert s1.kept_voxels == primary_voxels
        assert math.isclose(s1.filtered_voxel_volume_mm3, expected_filtered_vol, rel_tol=1e-9)
        # Taubin smoothing should keep volume close to the filtered GT voxel volume.
        assert abs(s1.volume_error_vs_filtered_pct) < 5.0

    # Smoothing should monotonically reduce staircase surface area.
    raw_s, light_s, mod_s = stats_1
    assert raw_s.surface_area_mm2 >= light_s.surface_area_mm2 >= mod_s.surface_area_mm2


def test_laplacian_smoothing_monotonically_shrinks_volume(tmp_path: Path) -> None:
    _require_skimage()
    case, cropped_mask, _primary_voxels = _make_sphere_case_and_cropped_mask(
        reflect_x=False, add_satellite_noise=False
    )
    lap_cfg = MeshPipelineConfig(
        connected_components=ConnectedComponentConfig(mode="largest", connectivity=26),
        smoothing_levels=(
            SmoothingLevelConfig(name="raw", method="none", iterations=0),
            SmoothingLevelConfig(name="light", method="laplacian", iterations=5, lambd=0.5),
            SmoothingLevelConfig(name="moderate", method="laplacian", iterations=20, lambd=0.5),
        ),
    )
    stats, _summary = reconstruct_case_meshes(cropped_mask, case, tmp_path / "lap", config=lap_cfg)
    raw_s, light_s, mod_s = stats
    assert raw_s.mesh_volume_mm3 > light_s.mesh_volume_mm3 > mod_s.mesh_volume_mm3
    assert raw_s.surface_area_mm2 > light_s.surface_area_mm2 > mod_s.surface_area_mm2


def test_connected_component_filter_and_affine_transform() -> None:
    case, cropped_mask, primary_voxels = _make_sphere_case_and_cropped_mask(
        reflect_x=True, add_satellite_noise=True
    )
    cc_res = filter_connected_components(
        cropped_mask, ConnectedComponentConfig(mode="largest", connectivity=26)
    )
    assert cc_res.total_components == 2
    assert cc_res.kept_components == 1
    assert cc_res.kept_voxels == primary_voxels
    assert cc_res.removed_voxels == 8

    vox = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)
    world = transform_vertices_to_world(vox, case.affine_array)
    expected = (case.affine_array[:3, :3] @ vox.T).T + case.affine_array[:3, 3]
    np.testing.assert_allclose(world, expected, rtol=0.0, atol=1e-12)


def test_reconstruct_rejects_empty_mask(tmp_path: Path) -> None:
    case, cropped_mask, _ = _make_sphere_case_and_cropped_mask()
    empty = np.zeros_like(cropped_mask)
    with pytest.raises(ValueError, match="zero foreground voxels"):
        reconstruct_case_meshes(empty, case, tmp_path / "empty")


def test_synthetic_cube_smoothing_and_stl_roundtrip(tmp_path: Path) -> None:
    # Pure analytical unit cube (2x2x2 mm centered at origin) verifying signed volume = 8.0.
    verts = np.array(
        [
            [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
            [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    mesh = build_mesh_geometry(verts, faces, ensure_outward=True)
    assert math.isclose(abs(compute_signed_volume(mesh.vertices, mesh.faces)), 8.0, rel_tol=1e-12)
    stl_path = tmp_path / "cube.stl"
    digest = write_binary_stl(stl_path, mesh)
    info = read_binary_stl_info(stl_path)
    assert info["face_count"] == 12
    assert info["sha256"] == digest

    shrunk = smooth_vertices(
        mesh.vertices,
        mesh.faces,
        SmoothingLevelConfig(name="lap", method="laplacian", iterations=3, lambd=0.4),
    )
    assert abs(compute_signed_volume(shrunk, mesh.faces)) < 8.0


# ---------------------------------------------------------------------------
# 2. I3D weight inflation (2D ResNet-18 -> 3D U-Net encoder)
# ---------------------------------------------------------------------------


def test_inflate_conv2d_to_conv3d_scaling_and_channel_adaptation() -> None:
    torch = _require_torch()
    from src.models.i3d_inflation import inflate_conv2d_to_conv3d

    torch.manual_seed(0)
    w2d = torch.randn((16, 3, 7, 7), dtype=torch.float32)

    # Mean inflation: constant-along-depth input preserves exact activation magnitude.
    w3d_mean = inflate_conv2d_to_conv3d(w2d, depth_kernel_size=3, scaling="mean")
    assert tuple(w3d_mean.shape) == (16, 3, 3, 7, 7)
    torch.testing.assert_close(w3d_mean.sum(dim=2), w2d, atol=1e-5, rtol=1e-5)

    # Sqrt inflation: sum of squared weights preserved across depth.
    w3d_sqrt = inflate_conv2d_to_conv3d(w2d, depth_kernel_size=3, scaling="sqrt")
    torch.testing.assert_close(
        (w3d_sqrt ** 2).sum(dim=2), (w2d ** 2), atol=1e-5, rtol=1e-5
    )

    # Center inflation: only middle depth slice holds weights.
    w3d_center = inflate_conv2d_to_conv3d(w2d, depth_kernel_size=3, scaling="center")
    assert torch.count_nonzero(w3d_center[:, :, 0]) == 0
    assert torch.count_nonzero(w3d_center[:, :, 2]) == 0
    torch.testing.assert_close(w3d_center[:, :, 1], w2d)

    # Input channel adaptation for Branches A (1), C (4), B (5).
    for c_in in (1, 4, 5):
        w3d_c = inflate_conv2d_to_conv3d(
            w2d, depth_kernel_size=7, target_in_channels=c_in, scaling="mean"
        )
        assert tuple(w3d_c.shape) == (16, c_in, 7, 7, 7)
        torch.testing.assert_close(
            w3d_c.sum(dim=(1, 2)), w2d.sum(dim=1), atol=1e-4, rtol=1e-4
        )

    with pytest.raises(ValueError, match="odd depth_kernel_size"):
        inflate_conv2d_to_conv3d(w2d, depth_kernel_size=4, scaling="center")


@pytest.mark.parametrize("in_channels", [1, 4, 5])
def test_inflate_full_resnet18_into_unet3d(in_channels: int) -> None:
    _require_torch()
    from src.models.i3d_inflation import (
        inflate_resnet18_encoder_into_unet3d,
        make_synthetic_resnet18_state_dict,
    )
    from src.models.unet3d import ResUNet3D

    sd = make_synthetic_resnet18_state_dict(seed=123)
    model = ResUNet3D(in_channels=in_channels, out_channels=1, norm_type="batch", dropout_p=0.2)
    report = inflate_resnet18_encoder_into_unet3d(model, sd, scaling="mean")

    # ResNet-18 has 1 stem + 4*4 block convs + 3 downsample convs = 20 conv layers.
    assert len(report.inflated_layers) == 20
    assert len(report.missing_encoder_keys) == 0
    assert report.target_in_channels == in_channels
    assert "fc.weight" in report.skipped_source_keys
    assert "fc.bias" in report.skipped_source_keys


# ---------------------------------------------------------------------------
# 3. 3D U-Net forward passes, CIN flag, MC Dropout uncertainty, and profiler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("in_channels", [1, 4, 5])
def test_unet3d_forward_and_mc_dropout_shapes_and_variance(in_channels: int) -> None:
    torch = _require_torch()
    from src.models.unet3d import ResUNet3D

    torch.manual_seed(0)
    model = ResUNet3D(in_channels=in_channels, out_channels=1, dropout_p=0.3)
    model.eval()

    x = torch.randn((1, in_channels, 64, 64, 64), dtype=torch.float32)
    with torch.no_grad():
        logits = model(x)
    assert tuple(logits.shape) == (1, 1, 64, 64, 64)
    assert torch.isfinite(logits).all()

    mc_1 = model.mc_dropout_predict(x, n_samples=5, activation="sigmoid", seed=42)
    mc_2 = model.mc_dropout_predict(x, n_samples=5, activation="sigmoid", seed=42)

    assert tuple(mc_1.mean_prob.shape) == (1, 1, 64, 64, 64)
    assert tuple(mc_1.variance.shape) == (1, 1, 64, 64, 64)
    assert tuple(mc_1.predictive_entropy.shape) == (1, 1, 64, 64, 64)
    assert mc_1.n_samples == 5
    assert bool((mc_1.mean_prob >= 0.0).all() and (mc_1.mean_prob <= 1.0).all())
    assert float(mc_1.variance.max().item()) > 0.0
    assert bool((mc_1.predictive_entropy >= 0.0).all())
    # Reproducible with explicit seed, and model stays in eval mode afterward.
    torch.testing.assert_close(mc_1.mean_prob, mc_2.mean_prob)
    torch.testing.assert_close(mc_1.variance, mc_2.variance)
    assert model.training is False
    assert all(not m.training for m in model.modules())


def test_unet3d_cin_flag_and_validation_errors() -> None:
    torch = _require_torch()
    from src.models.unet3d import ResUNet3D

    with pytest.raises(ValueError, match="in_channels must be one of"):
        ResUNet3D(in_channels=3)

    model = ResUNet3D(in_channels=5, out_channels=1, dropout_p=0.0)
    with pytest.raises(ValueError, match="divisible by 32"):
        model(torch.randn((1, 5, 30, 64, 64)))
    with pytest.raises(ValueError, match=">= 64"):
        model(torch.randn((1, 5, 32, 32, 32)))
    with pytest.raises(ValueError, match="dropout_p > 0.0"):
        model.mc_dropout_predict(torch.randn((1, 5, 64, 64, 64)), n_samples=4)

    cin_model = ResUNet3D(in_channels=5, out_channels=1, dropout_p=0.1, use_cin=True, cond_dim=8)
    cin_model.eval()
    x = torch.randn((1, 5, 64, 64, 64))
    with pytest.raises(ValueError, match="requires a 'cond' tensor"):
        cin_model(x)
    # Verify identity at init, then perturb CIN projection weights so conditioning modulates output.
    with torch.no_grad():
        cin_model.dec4.norm1.to_gamma.weight.fill_(0.5)  # type: ignore[union-attr]
        out_a = cin_model(x, cond=torch.zeros((1, 8)))
        out_b = cin_model(x, cond=torch.ones((1, 8)))
    assert not torch.allclose(out_a, out_b)


def test_profile_vram_cpu_fallback_smoke() -> None:
    _require_torch()
    from scripts.profile_vram import profile_single_case

    report = profile_single_case(
        in_channels=5,
        out_channels=1,
        batch_size=1,
        spatial_shape=(64, 64, 64),
        device_pref="cpu",
    )
    assert report["status"] == "ok_cpu_fallback"
    assert report["output_shape"] == [1, 1, 64, 64, 64]
    assert "fallback_note" in report
