"""Unit tests for IGMH Hirshfeld partitioning, fragment parsing, and 3D/2D fields."""

import os

import numpy as np
import pytest

from igmh_analyzer import igmh, promolecular, settings
from igmh_analyzer.wavefunction import read_wfn

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


def load(name):
    return read_wfn(os.path.join(FOLDER, name))


def test_hirshfeld_weights_sum_to_one_and_match_finite_differences():
    wfn = load("water_dimer.wfn")
    o_coords = [c for s, c in zip(wfn.symbols, wfn.coords) if s == "O"]
    pt = 0.5 * (o_coords[0] + o_coords[1]) + np.array([0.2, -0.1, 0.15])
    w, gw = promolecular.hirshfeld_weights(wfn, pt[None])
    assert w.sum() == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(gw.sum(axis=1), 0.0, atol=1e-12)

    h = 1e-6
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = h
        wp, _ = promolecular.hirshfeld_weights(wfn, (pt + step)[None])
        wm, _ = promolecular.hirshfeld_weights(wfn, (pt - step)[None])
        fd = (wp[0] - wm[0]) / (2 * h)
        assert gw[0, :, axis] == pytest.approx(fd, abs=1e-7)


def test_auto_fragments_and_parser():
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    assert len(groups) == 2
    assert sorted(len(g) for g in groups) == [3, 3]
    text = igmh.format_fragments(groups)
    assert igmh.parse_fragments(text, len(wfn.symbols)) == groups

    with pytest.raises(ValueError):
        igmh.parse_fragments("1-3; 3-6", 6)  # overlapping atom 3
    with pytest.raises(ValueError):
        igmh.parse_fragments("1-7", 6)  # out of range
    with pytest.raises(ValueError, match="Invalid atom"):
        igmh.parse_fragments("a; 4-6", 6)
    with pytest.raises(ValueError, match="Invalid atom"):
        igmh.parse_fragments("1-x; 4-6", 6)


def test_water_dimer_igmh_grid_and_isosurface():
    pytest.importorskip("pyvista")
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    seen = []
    grid = igmh.compute_grid(
        wfn, groups, spacing=0.30, margin=1.5, progress=lambda m, f: seen.append(f)
    )
    assert grid is not None and seen[-1] == pytest.approx(1.0)
    assert grid.dg_inter.max() > 0.01
    assert np.all(grid.dg_total + 1e-12 >= grid.dg_inter)
    assert grid.atom_dg_percent.sum() == pytest.approx(100.0, abs=1e-6)

    x, y = igmh.scatter_data(grid, "dg_inter", (-0.05, 0.05), y_max=0.20)
    assert len(x) > 0 and ((x < -0.01) & (y > 0.005)).any()

    mesh = igmh.isosurface_mesh(grid, "dg_inter", isovalue=0.005, smooth=True)
    assert mesh is not None and mesh.n_points > 0
    assert "sign_lambda2_rho" in mesh.point_data


def test_settings_sanitize(tmp_path):
    clean = settings.sanitize({"quantity": "bad", "isovalue": -1.0, "opacity": 0.6})
    assert clean["quantity"] == settings.DEFAULTS["quantity"]
    assert clean["isovalue"] == settings.DEFAULTS["isovalue"]
    assert clean["opacity"] == 0.6
    p = tmp_path / "settings.json"
    settings.save_settings(clean, path=str(p))
    assert settings.load_settings(path=str(p)) == clean


def test_settings_sanitize_nan_inf_and_inverted_ranges():
    clean = settings.sanitize(
        {
            "scatter_dpi": float("nan"),
            "isovalue": float("inf"),
            "color_min": 0.05,
            "color_max": 0.05,
            "scatter_x_min": 0.02,
            "scatter_x_max": -0.02,
        }
    )
    assert clean["scatter_dpi"] == settings.DEFAULTS["scatter_dpi"]
    assert clean["isovalue"] == settings.DEFAULTS["isovalue"]
    assert clean["color_min"] == settings.DEFAULTS["color_min"]
    assert clean["color_max"] == settings.DEFAULTS["color_max"]
    assert clean["scatter_x_min"] == settings.DEFAULTS["scatter_x_min"]
    assert clean["scatter_x_max"] == settings.DEFAULTS["scatter_x_max"]


def test_hirshfeld_weights_at_nucleus_ghost_and_heavy_atoms():
    wfn = load("water_dimer.wfn")
    # At exact nuclear positions (r = 0): finite, sum to 1, grad_weights finite & sum to 0
    w, gw = promolecular.hirshfeld_weights(wfn, wfn.coords)
    assert np.all(np.isfinite(w))
    assert np.all(np.isfinite(gw))
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(gw.sum(axis=1), 0.0, atol=1e-12)

    # Ghost atom (Z = 0) gets zero weight; heavy atom (Z = 26 > 18) works and matches FD
    class DummyWfn:
        symbols = ("Bq", "Fe", "O")
        charges = np.array([0.0, 26.0, 8.0])
        coords = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [-1.5, 0.0, 0.0]])

    pt = np.array([0.25, 0.4, -0.3])
    w2, gw2 = promolecular.hirshfeld_weights(DummyWfn(), pt[None])
    assert w2[0, 0] == 0.0
    assert np.allclose(gw2[0, 0], 0.0)
    assert w2.sum() == pytest.approx(1.0, abs=1e-12)
    assert w2[0, 1] > 0.0 and w2[0, 2] > 0.0

    h = 1e-6
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = h
        wp, _ = promolecular.hirshfeld_weights(DummyWfn(), (pt + step)[None])
        wm, _ = promolecular.hirshfeld_weights(DummyWfn(), (pt - step)[None])
        fd = (wp[0] - wm[0]) / (2 * h)
        assert gw2[0, :, axis] == pytest.approx(fd, abs=1e-7)


def test_single_fragment_and_empty_isosurface():
    pytest.importorskip("pyvista")
    wfn = load("water_dimer.wfn")
    single = [list(range(len(wfn.symbols)))]
    grid = igmh.compute_grid(wfn, single, spacing=0.50, margin=1.0)
    assert grid is not None
    assert np.all(grid.dg_inter == 0.0)
    assert np.all(grid.atom_dg_inter == 0.0)
    assert np.all(grid.atom_dg_percent == 0.0)
    assert np.allclose(grid.dg_intra, grid.dg_total)
    assert igmh.isosurface_mesh(grid, "dg_inter", isovalue=0.005) is None


def test_partial_fragment_coverage_dg_inter_matches_subset_definition():
    wfn = load("water_dimer.wfn")
    o_indices = [i for i, s in enumerate(wfn.symbols) if s == "O"]
    h_indices = [i for i, s in enumerate(wfn.symbols) if s == "H"]
    assert len(o_indices) == 2 and len(h_indices) == 4
    fragments = [[o_indices[0]], [o_indices[1]]]

    # Include a point near an H atom (strong spectator gradient) and a far point (rho <= _MIN_RHO)
    pts = np.array(
        [
            0.5 * (wfn.coords[o_indices[0]] + wfn.coords[o_indices[1]]),
            wfn.coords[h_indices[0]] + np.array([0.2, 0.0, 0.0]),
            np.array([50.0, 50.0, 50.0]),
        ]
    )
    _rho, dgi, _dgia, _dgt, _sl2, asum = igmh.evaluate_points(wfn, pts, fragments)

    # Independently compute the Lu & Chen subset form
    # dg_inter = |grad_F1| + |grad_F2| - |grad_F1 + grad_F2| (scalar magnitudes)
    rho_ref, grad_ref, _, _ = wfn.derivatives(pts)
    w, gw = promolecular.hirshfeld_weights(wfn, pts)
    grad_h = w[:, :, None] * grad_ref[:, None, :] - rho_ref[:, None, None] * gw
    g1 = grad_h[:, o_indices[0], :]
    g2 = grad_h[:, o_indices[1], :]
    expected = np.maximum(
        np.linalg.norm(g1, axis=1)
        + np.linalg.norm(g2, axis=1)
        - np.linalg.norm(g1 + g2, axis=1),
        0.0,
    )
    expected = np.where(rho_ref > igmh._MIN_RHO, expected, 0.0)
    assert np.allclose(dgi, expected, atol=1e-12)
    assert dgi[2] == 0.0
    # Unassigned H atoms must have zero contribution; sum matches dgi.sum()
    assert np.all(asum[h_indices] == 0.0)
    assert asum.sum() == pytest.approx(dgi.sum(), rel=1e-12, abs=1e-15)


def test_compute_grid_cancellation_and_grid_axes_validation():
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    assert (
        igmh.compute_grid(wfn, groups, spacing=0.5, margin=1.0, cancelled=lambda: True)
        is None
    )

    calls = [0]

    def cancel_after_one():
        calls[0] += 1
        return calls[0] > 1

    assert (
        igmh.evaluate_points(
            wfn, np.zeros((10, 3)), groups, chunk=2, cancelled=cancel_after_one
        )
        is None
    )

    with pytest.raises(ValueError):
        igmh.grid_axes(wfn, spacing=0.0)
    with pytest.raises(ValueError):
        igmh.grid_axes(wfn, margin=-1.0)
    with pytest.raises(ValueError):
        igmh.grid_axes(wfn, spacing=float("nan"))
    with pytest.raises(ValueError):
        igmh.grid_axes(wfn, margin=float("inf"))
    with pytest.raises(ValueError, match="more than one fragment"):
        igmh.evaluate_points(wfn, np.zeros((1, 3)), [[0, 1], [1, 2]])
    with pytest.raises(ValueError, match="outside"):
        igmh.evaluate_points(wfn, np.zeros((1, 3)), [[0], [99]])

    class EmptyWfn:
        coords = np.zeros((0, 3))

    with pytest.raises(ValueError):
        igmh.grid_axes(EmptyWfn())


def test_write_cube_format(tmp_path):
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    grid = igmh.compute_grid(wfn, groups, spacing=0.60, margin=1.0)
    assert grid is not None

    for qty in ("dg_inter", "dg_intra", "dg_total", "sign_lambda2_rho"):
        cube_path = tmp_path / f"{qty}.cube"
        igmh.write_cube(str(cube_path), wfn, grid, quantity=qty)
        lines = cube_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) > 6 + len(wfn.symbols)

        header_atoms = lines[2].split()
        assert int(header_atoms[0]) == len(wfn.symbols)
        origin = [float(v) for v in header_atoms[1:4]]
        assert origin == pytest.approx(grid.origin.tolist(), abs=1e-5)

        nx, ny, nz = grid.shape
        assert int(lines[3].split()[0]) == nx
        assert float(lines[3].split()[1]) == pytest.approx(grid.spacing, abs=1e-5)
        assert int(lines[4].split()[0]) == ny
        assert float(lines[4].split()[2]) == pytest.approx(grid.spacing, abs=1e-5)
        assert int(lines[5].split()[0]) == nz
        assert float(lines[5].split()[3]) == pytest.approx(grid.spacing, abs=1e-5)

        # Verify atom lines
        for idx, atom_line in enumerate(lines[6 : 6 + len(wfn.symbols)]):
            parts = atom_line.split()
            assert int(parts[0]) == promolecular.atomic_number(
                wfn.symbols[idx], wfn.charges[idx]
            )
            assert [float(v) for v in parts[2:5]] == pytest.approx(
                wfn.coords[idx].tolist(), abs=1e-5
            )

        # Verify data lines: <= 6 values/line and exact values in (X, Y, Z) order
        data_lines = lines[6 + len(wfn.symbols) :]
        values = []
        for dl in data_lines:
            toks = dl.split()
            assert 1 <= len(toks) <= 6
            values.extend(float(t) for t in toks)
        expected = igmh.field_array(grid, qty).ravel(order="C")
        assert len(values) == len(expected)
        assert np.allclose(values, expected, rtol=1e-4, atol=1e-8)


def test_free_atom_densities_integrate_to_z():
    for z in range(1, 104):
        assert z in promolecular._FREE_ATOM_TERMS, z
        assert promolecular.free_atom_integral(z) == pytest.approx(z, rel=1e-9), z
    assert promolecular._atom_params(0) == ()


def test_dg_definitions_are_scalar_magnitude_sums():
    # Lu & Chen (2022) + erratum (ChemRxiv 2022,
    # doi:10.26434/chemrxiv-2022-g1m34): grad rho_i^H :=
    # w_i grad rho - rho grad w_i (minus sign, not the product rule);
    # dg_total = sum_i |grad rho_i^H| - |grad rho| and
    # dg_inter = sum_A |grad rho_A| - |grad rho| for full coverage.
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.3, -0.2], [-2.0, 1.0, 0.5]])
    _rho, dgi, dgia, dgt, _sl2, _asum = igmh.evaluate_points(wfn, pts, groups)
    rho, grad, _hess, _ = wfn.derivatives(pts)
    w, gw = promolecular.hirshfeld_weights(wfn, pts)
    grad_h = w[:, :, None] * grad[:, None, :] - rho[:, None, None] * gw
    grad_norm = np.linalg.norm(grad, axis=1)
    expected_total = np.maximum(
        np.linalg.norm(grad_h, axis=2).sum(axis=1) - grad_norm, 0.0
    )
    frag_grads = np.stack([grad_h[:, g, :].sum(axis=1) for g in groups], axis=1)
    expected_inter = np.maximum(
        np.linalg.norm(frag_grads, axis=2).sum(axis=1) - grad_norm, 0.0
    )
    assert dgt == pytest.approx(expected_total, rel=1e-12)
    assert dgi == pytest.approx(expected_inter, rel=1e-12)
    assert dgia == pytest.approx(
        np.maximum(expected_total - expected_inter, 0.0), rel=1e-12
    )
    # Sum rule holds for the minus-sign form too: sum_i w_i == 1 and
    # sum_i grad(w_i) == 0, so sum_i grad rho_i^H == grad rho.
    assert w.sum(axis=1) == pytest.approx(np.ones(len(pts)), abs=1e-12)
    assert np.abs(gw.sum(axis=1)).max() < 1e-12
    assert grad_h.sum(axis=1) == pytest.approx(grad, abs=1e-12)


def test_chunk_and_bool_index_validation():
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    for bad_chunk in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="Chunk"):
            igmh.evaluate_points(wfn, np.zeros((1, 3)), groups, chunk=bad_chunk)
    with pytest.raises(ValueError, match="outside"):
        igmh.evaluate_points(wfn, np.zeros((1, 3)), [[True], [1]])


def test_grid_point_cap_and_wavefunction_validation():
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    with pytest.raises(ValueError, match="limit"):
        igmh.compute_grid(wfn, groups, spacing=0.05, margin=10.0)
    # 20M points x 5 float64 arrays = 800 MB retained
    assert igmh.MAX_GRID_POINTS * 5 * 8 <= 800_000_000

    assert igmh.validate_wavefunction(wfn) is wfn
    orig = wfn.exponents.copy()
    try:
        wfn.exponents[0] = -1.0
        with pytest.raises(Exception, match="exponent"):
            igmh.validate_wavefunction(wfn)
        wfn.exponents[:] = orig
        wfn.core_exponents = np.array([-1.0])
        wfn.core_coefficients = np.array([1.0])
        with pytest.raises(Exception, match="core-density exponent"):
            igmh.validate_wavefunction(wfn)
    finally:
        wfn.exponents[:] = orig
        wfn.core_exponents = np.zeros(0)
        wfn.core_coefficients = np.zeros(0)


def test_numerical_regression_points_and_full_grid():
    """Pinned point-wise and full-3D-grid IGMH regression values on water dimer."""
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.2, -0.1], [-1.0, 0.0, 0.0]], dtype=float)
    _rho, dgi, dgia, dgt, sl2, _asum = igmh.evaluate_points(wfn, pts, groups)
    assert np.allclose(
        dgi, [0.0003752136, 0.0009151021, 0.0000178546], rtol=1e-6, atol=1e-9
    )
    assert np.allclose(
        dgia, [0.0006399087, 0.0007889061, 0.0112110818], rtol=1e-6, atol=1e-9
    )
    assert np.allclose(
        dgt, [0.0010151223, 0.0017040083, 0.0112289364], rtol=1e-6, atol=1e-9
    )
    assert np.allclose(
        sl2, [-0.0232900136, -0.0325223269, -0.2906309155], rtol=1e-6, atol=1e-9
    )

    # Full 3D grid regression (spacing 0.35 bohr, margin 1.5 bohr)
    grid = igmh.compute_grid(wfn, groups, spacing=0.35, margin=1.5)
    assert grid is not None
    assert grid.shape == (30, 16, 18)
    dv = grid.spacing**3
    assert float(grid.dg_inter.sum() * dv) == pytest.approx(0.08210239, rel=1e-6)
    assert float(grid.dg_inter.max()) == pytest.approx(0.02400180, rel=1e-6)
    assert float(grid.dg_intra.sum() * dv) == pytest.approx(1.63019975, rel=1e-6)
    assert float(grid.dg_total.sum() * dv) == pytest.approx(1.71230214, rel=1e-6)
    assert float(grid.sign_lambda2_rho.sum() * dv) == pytest.approx(
        -16.75038270, rel=1e-6
    )
    assert np.allclose(
        grid.atom_dg_percent,
        [6.4213, 1.1246, 48.3797, 33.7800, 5.1373, 5.1572],
        atol=1e-3,
    )

    # Additional full 3D grid regressions: aromatic benzene and heavy-atom ECP+EDF HI
    extra_cases = [
        (
            "benzene.wfn",
            0.45,
            [[0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11]],
            (29, 26, 8),
            4.08784054,
            0.44630026,
            8.27460247,
            -10.47228639,
        ),
        (
            "gaussian_hi_lanl2dz.wfx",
            0.35,
            [[0], [1]],
            (10, 10, 19),
            0.33058704,
            0.20391684,
            0.33058704,
            -45.54712876,
        ),
    ]
    for (
        fname,
        sp,
        grps,
        exp_shape,
        exp_dgi,
        exp_dgi_max,
        exp_dgt,
        exp_sl2,
    ) in extra_cases:
        g = igmh.compute_grid(load(fname), grps, spacing=sp, margin=1.5)
        assert g is not None
        assert g.shape == exp_shape, fname
        dv_g = g.spacing**3
        assert float(g.dg_inter.sum() * dv_g) == pytest.approx(exp_dgi, rel=1e-6), fname
        assert float(g.dg_inter.max()) == pytest.approx(exp_dgi_max, rel=1e-6), fname
        assert float(g.dg_total.sum() * dv_g) == pytest.approx(exp_dgt, rel=1e-6), fname
        assert float(g.sign_lambda2_rho.sum() * dv_g) == pytest.approx(
            exp_sl2, rel=1e-6
        ), fname
