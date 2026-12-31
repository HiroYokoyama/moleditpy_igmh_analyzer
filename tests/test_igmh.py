"""Unit tests for IGMH Hirshfeld partitioning, fragment parsing, and 3D/2D fields."""

import os
import re

import numpy as np
import pytest

from igmh_analyzer import igmh, promolecular, settings
from igmh_analyzer.wavefunction import BOHR_TO_ANGSTROM, parse_wfn, parse_wfx, read_wfn

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")


def load(name):
    return read_wfn(os.path.join(FOLDER, name))


def test_capital_label_of_an_ecp_atom_from_gamess():
    """GAMESS, BiH3, RHF/SBKJC: "BI" with charge 5 is bismuth, not boron."""
    wfn = load("gamess_bih3_sbkjc.wfn")
    assert wfn.symbols == ["Bi", "H", "H", "H"]
    assert wfn.missing_cores() == [0]
    assert promolecular.atomic_number(wfn.symbols[0], wfn.charges[0]) == 83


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
    for text in ("1_3; 4", "1-1_0; 12"):  # int() reads 1_3 as 13
        with pytest.raises(ValueError, match="Invalid atom"):
            igmh.parse_fragments(text, 20)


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
    r = np.concatenate([[0.0], np.geomspace(1e-7, 40.0, 20000)])
    for z in range(1, 119):
        rho, _ = promolecular.free_atom_density(z, r)
        shell = 4 * np.pi * r**2 * rho
        count = float(((shell[1:] + shell[:-1]) / 2 * np.diff(r)).sum())
        assert count == pytest.approx(z, rel=0.003), z
    assert not np.any(promolecular.free_atom_density(0, r))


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


def test_slightly_negative_natural_occupations_are_used_unchanged():
    wfn = load("h2o_mp2.wfn")  # relaxed MP2 density
    before = wfn.occupations.copy()
    assert before.min() == pytest.approx(-0.0004511)
    grid = igmh.compute_grid(wfn, [[0], [1, 2]], spacing=0.5, margin=2.0)
    assert np.array_equal(wfn.occupations, before)
    corner = grid.origin + grid.spacing * np.arange(3)
    phi = wfn._orbitals(corner[None], 0)[0][0]
    assert grid.rho[0, 1, 2] == pytest.approx(float(phi**2 @ before), rel=1e-12)
    assert grid.atom_dg_percent.sum() == pytest.approx(100.0)

    # Where the density itself is negative, no field may be left over.
    wfn.occupations[:] = 0.0
    wfn.occupations[-1] = -0.05
    grid = igmh.compute_grid(wfn, [[0], [1, 2]], spacing=0.5, margin=2.0)
    assert grid.rho.min() < 0.0
    for name in ("dg_inter", "dg_intra", "dg_total", "sign_lambda2_rho"):
        assert not getattr(grid, name).any()
    assert not grid.atom_dg_inter.any()

    wfn.occupations[-1] = -0.51
    with pytest.raises(ValueError, match="negative orbital occupation"):
        igmh.validate_wavefunction(wfn)


def test_occupations_of_a_spin_contaminated_density_are_accepted_with_a_note():
    # UMP2 of the pyridine cation reaches -0.25 with a whole number of electrons.
    wfn = load("h2o_mp2.wfn")
    assert igmh.missing_electrons_note(wfn) == ""
    wfn.occupations[[0, -1]] += (0.25, -0.25)
    assert igmh.validate_wavefunction(wfn) is wfn
    assert "occupation of -0.25" in igmh.missing_electrons_note(wfn)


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
        dgi, [0.0003685276, 0.0009432548, 0.0000161975], rtol=1e-6, atol=1e-9
    )
    assert np.allclose(
        dgia, [0.0005767232, 0.0008158733, 0.0112141603], rtol=1e-6, atol=1e-9
    )
    assert np.allclose(
        dgt, [0.0009452508, 0.0017591281, 0.0112303578], rtol=1e-6, atol=1e-9
    )
    assert np.allclose(
        sl2, [-0.0232900136, -0.0325223269, -0.2906309155], rtol=1e-6, atol=1e-9
    )

    # Full 3D grid regression (spacing 0.35 bohr, margin 1.5 bohr)
    grid = igmh.compute_grid(wfn, groups, spacing=0.35, margin=1.5)
    assert grid is not None
    assert grid.shape == (30, 16, 18)
    dv = grid.spacing**3
    assert float(grid.dg_inter.sum() * dv) == pytest.approx(0.08233564, rel=1e-6)
    assert float(grid.dg_inter.max()) == pytest.approx(0.02400358, rel=1e-6)
    assert float(grid.dg_intra.sum() * dv) == pytest.approx(1.63169607, rel=1e-6)
    assert float(grid.dg_total.sum() * dv) == pytest.approx(1.71403171, rel=1e-6)
    assert float(grid.sign_lambda2_rho.sum() * dv) == pytest.approx(
        -16.75038270, rel=1e-6
    )
    assert np.allclose(
        grid.atom_dg_percent,
        [12.1305, 2.4258, 35.4437, 34.4332, 7.7760, 7.7907],
        atol=1e-3,
    )

    # Additional full 3D grid regressions: aromatic benzene and heavy-atom ECP+EDF HI
    extra_cases = [
        (
            "benzene.wfn",
            0.45,
            [[0, 1, 2, 6, 7, 8], [3, 4, 5, 9, 10, 11]],
            (29, 26, 8),
            4.10458812,
            0.44887066,
            8.30193930,
            -10.47228639,
        ),
        (
            "gaussian_hi_lanl2dz.wfx",
            0.35,
            [[0], [1]],
            (10, 10, 19),
            0.33732485,
            0.20048680,
            0.33732485,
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


def test_free_atom_densities_are_positive_and_decrease():
    r = np.concatenate([[0.0], np.geomspace(1e-7, 40.0, 5000)])
    for z in range(1, 119):
        rho, slope = promolecular.free_atom_density(z, r)
        assert (rho > 0).all(), z
        assert (slope < 0).all(), z


def test_free_atom_densities_are_the_calculated_ones_with_their_gradient():
    with np.load(promolecular._DENSITIES) as table:
        stored = {name: table[name] for name in table.files}
    knots = stored["r"]
    between = (knots[1:] + knots[:-1]) / 2
    r = np.concatenate([between, knots[1:], [knots[-1] + 1.0, 25.0]])
    h = 1e-6 * r
    for z in range(1, 104):
        rho, _ = promolecular.free_atom_density(z, knots)
        assert rho == pytest.approx(stored[f"rho_Z{z}"], rel=1e-12), z
        _, slope = promolecular.free_atom_density(z, r)
        above, _ = promolecular.free_atom_density(z, r + h)
        below, _ = promolecular.free_atom_density(z, r - h)
        assert slope == pytest.approx((above - below) / (2 * h), rel=1e-4), z


def test_metal_densities_are_those_of_the_ground_states():
    # Electrons beyond 4 bohr of d^k s^2 atoms (Ce: f^1 d^1 s^2, Np: f^4 d^1 s^2),
    # from SCF calculations with these occupations. An excited d^(k+1) s^1 state has
    # 17-32 % fewer, the s^2 p^1 state of Y 27 % more, and the mixed states of Ce, Hf
    # and W 1-5 % fewer.
    outer = {
        25: 0.5494,
        26: 0.4840,
        27: 0.4307,
        28: 0.3850,
        39: 1.1123,
        43: 0.7010,
        58: 1.2969,
        72: 0.8812,
        74: 0.6912,
        75: 0.6206,
        76: 0.5384,
        77: 0.4688,
        93: 1.2886,
    }
    fine = np.linspace(4.0, 40.0, 7201)
    for z, expected in outer.items():
        shell = 4 * np.pi * fine**2 * promolecular.free_atom_density(z, fine)[0]
        count = float(((shell[1:] + shell[:-1]) / 2 * np.diff(fine)).sum())
        assert count == pytest.approx(expected, rel=0.005), z


def test_generator_fixes_the_occupations_of_the_ground_states():
    import importlib.util

    path = os.path.join(
        os.path.dirname(__file__), "..", "scripts", "generate_free_atom_densities.py"
    )
    spec = importlib.util.spec_from_file_location("free_atom_generator", path)
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    assert set(generator.GROUND_STATES) == {
        *(25, 26, 27, 28, 39, 43, 58, 72, 74, 75, 76, 77, 93)
    }
    for z in generator.GROUND_STATES:
        occupations = generator.ground_state_occupations(z)
        assert sum(a + b for a, b in occupations.values()) == z
        spin = sum(a - b for a, b in occupations.values())
        assert spin == generator.SPINS[z - 1]

    class Iron:
        """One basis function for each electron pair, s, p and d shells apart."""

        nbas = 3

        def bas_angular(self, shell):
            return shell

        def bas_nctr(self, _shell):
            return 1

        def intor(self, _name):
            return np.eye(9)

    def density(s, p, d):
        return np.diag([s] + [p / 3] * 3 + [d / 5] * 5)

    generator.check_populations(26, Iron(), density(8, 12, 6))
    with pytest.raises(RuntimeError, match="expected"):
        generator.check_populations(26, Iron(), density(7, 12, 7))


def test_hi_lanl2dz_no_nuclear_dg_explosion():
    pytest.importorskip("pyvista")
    wfn = load("gaussian_hi_lanl2dz.wfx")
    grid = igmh.compute_grid(wfn, [[0], [1]], spacing=0.16, margin=1.6)
    assert grid is not None
    assert grid.dg_inter.max() < 1.0
    assert grid.dg_inter.max() == pytest.approx(0.21527, rel=1e-3)
    assert np.allclose(grid.atom_dg_percent, [50.0, 50.0], atol=1e-9)

    mesh = igmh.isosurface_mesh(grid, "dg_inter", isovalue=0.005, smooth=False)
    assert mesh is not None and mesh.n_points > 0
    i_idx = next(i for i, s in enumerate(wfn.symbols) if s == "I")
    i_pos_ang = wfn.coords[i_idx] * igmh.BOHR_TO_ANGSTROM
    dists_bohr = np.linalg.norm(mesh.points - i_pos_ang, axis=1) / igmh.BOHR_TO_ANGSTROM
    assert int(np.sum(dists_bohr < 0.25)) == 0


def test_atomic_dg_inter_two_fragment_symmetry_and_spectator_zero():
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    grid = igmh.compute_grid(wfn, groups, spacing=0.45, margin=1.2)
    assert grid is not None
    f1_pct = float(grid.atom_dg_percent[groups[0]].sum())
    f2_pct = float(grid.atom_dg_percent[groups[1]].sum())
    assert f1_pct == pytest.approx(50.0, abs=1e-10)
    assert f2_pct == pytest.approx(50.0, abs=1e-10)

    # Spectator fragment with negligible gradient at a point between two
    # interacting fragments gets ~0 contribution while A & B split 50/50.
    class ThreeAtomWfn:
        symbols = ("H", "H", "O")
        charges = np.array([1.0, 1.0, 8.0])
        coords = np.array([[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0], [50.0, 0.0, 0.0]])

        def derivatives(self, pts):
            n = len(pts)
            rho = np.full(n, 0.1)
            grad = np.zeros((n, 3))
            hess = np.zeros((n, 3, 3))
            return rho, grad, hess, np.zeros(n)

    _rho, dgi, _dgia, _dgt, _sl2, asum = igmh.evaluate_points(
        ThreeAtomWfn(), np.array([[0.0, 0.0, 0.0]]), [[0], [1], [2]]
    )
    assert dgi[0] > 0.0
    assert asum[2] == pytest.approx(0.0, abs=1e-15)
    assert asum[0] == pytest.approx(asum[1], rel=1e-12)
    assert asum.sum() == pytest.approx(dgi.sum(), rel=1e-12)


def test_auto_fragments_heavy_metal_bonds():
    class CeClWfn:
        symbols = ("Ce", "Cl", "Ce", "Cl")
        charges = np.array([58.0, 17.0, 58.0, 17.0])
        # Two Ce-Cl pairs at 5.1 bohr (2.70 A), separated by 12 bohr
        coords = np.array(
            [
                [0.0, 0.0, 0.0],
                [5.1, 0.0, 0.0],
                [0.0, 12.0, 0.0],
                [5.1, 12.0, 0.0],
            ]
        )

    assert igmh.auto_fragments(CeClWfn()) == [[0, 1], [2, 3]]


def test_write_cube_negative_three_digit_exponent_separation(tmp_path):
    wfn = load("gaussian_hi_lanl2dz.wfx")
    grid = igmh.compute_grid(wfn, [[0], [1]], spacing=0.80, margin=0.8)
    assert grid is not None
    grid.sign_lambda2_rho.fill(-1.0e-120)
    cube_path = tmp_path / "tiny_neg.cube"
    igmh.write_cube(str(cube_path), wfn, grid, quantity="sign_lambda2_rho")
    lines = cube_path.read_text(encoding="utf-8").splitlines()
    data_lines = lines[6 + len(wfn.symbols) :]
    values = []
    for dl in data_lines:
        toks = dl.split()
        assert 1 <= len(toks) <= 6
        values.extend(float(t) for t in toks)
    assert len(values) == grid.n_points
    assert np.allclose(values, -1.0e-120, rtol=1e-5, atol=0.0)


def test_isosurface_taubin_smoothing_preserves_volume_and_isovalue():
    pytest.importorskip("pyvista")
    wfn = load("water_dimer.wfn")
    groups = igmh.auto_fragments(wfn)
    grid = igmh.compute_grid(wfn, groups, spacing=0.25, margin=1.5)
    assert grid is not None

    raw = igmh.isosurface_mesh(grid, "dg_inter", isovalue=0.005, smooth=False)
    smoothed = igmh.isosurface_mesh(grid, "dg_inter", isovalue=0.005, smooth=True)
    assert raw is not None and smoothed is not None
    assert raw.volume > 0.0
    # Taubin smoothing preserves volume within ~0.2% (Laplacian shrinks by ~14%)
    assert smoothed.volume == pytest.approx(raw.volume, rel=0.02)

    _, raw_dg, _, _, _, _ = igmh.evaluate_points(
        wfn, raw.points / igmh.BOHR_TO_ANGSTROM, groups
    )
    _, sm_dg, _, _, _, _ = igmh.evaluate_points(
        wfn, smoothed.points / igmh.BOHR_TO_ANGSTROM, groups
    )
    assert float(np.median(sm_dg)) == pytest.approx(float(np.median(raw_dg)), rel=0.05)


def test_element_labeled_ghost_atoms_wfx_wfn_cube_and_isotopes(tmp_path):
    assert promolecular.atomic_number("I", 0.0) == 0
    assert promolecular.atomic_number("O", 0.0) == 0
    assert promolecular.atomic_number("O", -1.0) == 0
    assert promolecular.atomic_number("O", float("nan")) == 0
    # ECP atom with reduced positive nuclear charge still resolves via symbol
    assert promolecular.atomic_number("I", 7.0) == 53
    assert promolecular.atomic_number("O") == 8
    # Hydrogen isotopes D and T map to Z = 1 unless zero-charge ghost
    assert promolecular.atomic_number("D") == 1
    assert promolecular.atomic_number("T") == 1
    assert promolecular.atomic_number("D", 1.0) == 1
    assert promolecular.atomic_number("D", 0.0) == 0

    # 1. .wfx BSSE ghost atom (I converted to Z=0, charge=0.0, EDF removed)
    with open(
        os.path.join(FOLDER, "gaussian_hi_lanl2dz.wfx"), encoding="utf-8"
    ) as handle:
        raw_wfx = handle.read()
    ghost_wfx = re.sub(
        r"<Atomic Numbers>.*?</Atomic Numbers>",
        "<Atomic Numbers>\n 1\n 0\n</Atomic Numbers>",
        raw_wfx,
        flags=re.DOTALL,
    )
    ghost_wfx = re.sub(
        r"<Nuclear Charges>.*?</Nuclear Charges>",
        "<Nuclear Charges>\n 1.000000000000E+00\n 0.000000000000E+00\n</Nuclear Charges>",
        ghost_wfx,
        flags=re.DOTALL,
    )
    ghost_wfx = re.sub(
        r"<Additional Electron Density Function \(EDF\)>.*?"
        r"</Additional Electron Density Function \(EDF\)>",
        "",
        ghost_wfx,
        flags=re.DOTALL,
    )
    wfn_ghost_hi = parse_wfx(ghost_wfx)
    assert list(wfn_ghost_hi.symbols) == ["H", "I"]
    assert list(wfn_ghost_hi.charges) == [1.0, 0.0]
    grid_hi = igmh.compute_grid(wfn_ghost_hi, [[0], [1]], spacing=0.35, margin=1.5)
    assert grid_hi is not None
    assert float(grid_hi.dg_inter.max()) == 0.0
    assert np.all(grid_hi.atom_dg_inter == 0.0)

    cube_path = tmp_path / "ghost_hi.cube"
    igmh.write_cube(str(cube_path), wfn_ghost_hi, grid_hi)
    cube_lines = cube_path.read_text(encoding="utf-8").splitlines()
    assert int(cube_lines[6].split()[0]) == 1
    assert int(cube_lines[7].split()[0]) == 0

    # 2. .wfn BSSE counterpoise monomer (monomer 2 charges set to 0.0)
    with open(os.path.join(FOLDER, "water_dimer.wfn"), encoding="utf-8") as handle:
        raw_lines = handle.read().splitlines()
    out_lines = []
    atom_idx = 0
    for line in raw_lines:
        if "CENTRE" in line and "CHARGE" in line:
            atom_idx += 1
            if atom_idx >= 4:
                line = re.sub(r"CHARGE\s*=\s*[0-9.]+", "CHARGE =  0.0", line)
        out_lines.append(line)
    wfn_bsse = parse_wfn("\n".join(out_lines) + "\n")
    assert [
        promolecular.atomic_number(s, c)
        for s, c in zip(wfn_bsse.symbols, wfn_bsse.charges)
    ] == [8, 1, 1, 0, 0, 0]
    mid = 0.5 * (wfn_bsse.coords[2] + wfn_bsse.coords[3])
    w, gw = promolecular.hirshfeld_weights(wfn_bsse, mid[None])
    assert np.all(w[0, 3:] == 0.0)
    assert np.all(gw[0, 3:] == 0.0)
    assert float(w[0, :3].sum()) == pytest.approx(1.0, abs=1e-12)
    assert igmh.auto_fragments(wfn_bsse) == [[0, 1, 2]]


def test_auto_fragments_excludes_ghost_atoms_and_midbond_bq():
    wfn = load("water_dimer.wfn")
    mid = 0.5 * (wfn.coords[2] + wfn.coords[3])

    for ghost_sym in ("Bq", "O"):

        class WaterWithGhost:
            symbols = tuple(wfn.symbols) + (ghost_sym,)
            charges = np.append(wfn.charges, 0.0)
            coords = np.vstack([wfn.coords, mid])

        assert igmh.auto_fragments(WaterWithGhost()) == [[0, 1, 2], [3, 4, 5]]


def test_three_fragment_spectator_and_multifragment_allocation():
    # Issue #19: F1 has internally cancelling atomic gradients (g_F1 == 0)
    # while F2 and F3 oppose each other along x. F1 must receive strictly 0%.
    class Spectator3FragWfn:
        symbols = ("H", "H", "H", "H")
        charges = np.array([1.0, 1.0, 1.0, 1.0])
        coords = np.array(
            [
                [0.0, 0.7, 0.0],
                [0.0, -0.7, 0.0],
                [-2.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
            ]
        )

        def derivatives(self, pts):
            r2 = np.sum(pts**2, axis=1)
            rho = 0.2 * np.exp(-0.2 * r2)
            grad = -0.4 * rho[:, None] * pts
            hess = np.zeros((len(pts), 3, 3))
            return rho, grad, hess, np.zeros(len(pts))

    _rho, dgi, _dgia, _dgt, _sl2, asum = igmh.evaluate_points(
        Spectator3FragWfn(), np.array([[0.0, 0.0, 0.0]]), [[0, 1], [2], [3]]
    )
    assert dgi[0] > 0.0
    assert asum[0] == 0.0 and asum[1] == 0.0
    assert asum[2] == pytest.approx(0.5 * dgi[0], rel=1e-12)
    assert asum[3] == pytest.approx(0.5 * dgi[0], rel=1e-12)
    assert asum.sum() == pytest.approx(dgi[0], rel=1e-12)

    # Parallel F1 & F2 opposing F3: F1 and F2 don't cancel each other,
    # each cancels F3 equally -> F1 = 25%, F2 = 25%, F3 = 50%.
    class Parallel3FragWfn:
        symbols = ("H", "H", "H")
        charges = np.array([1.0, 1.0, 1.0])
        coords = np.array([[-2.0, 0.5, 0.0], [-2.0, -0.5, 0.0], [2.0, 0.0, 0.0]])

        def derivatives(self, pts):
            n = len(pts)
            rho = np.full(n, 0.1)
            grad = np.zeros((n, 3))
            hess = np.zeros((n, 3, 3))
            return rho, grad, hess, np.zeros(n)

    _rho2, dgi2, _, _, _, asum2 = igmh.evaluate_points(
        Parallel3FragWfn(), np.array([[0.0, 0.0, 0.0]]), [[0], [1], [2]]
    )
    assert dgi2[0] > 0.0
    assert asum2.sum() == pytest.approx(dgi2[0], rel=1e-12)
    assert asum2[0] == pytest.approx(asum2[1], rel=1e-12)
    assert asum2[2] > asum2[0]


def test_isosurface_mesh_rejects_nonfinite_isovalue():
    pytest.importorskip("pyvista")
    wfn = load("water_dimer.wfn")
    grid = igmh.compute_grid(wfn, igmh.auto_fragments(wfn), spacing=0.60, margin=1.0)
    assert grid is not None
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            igmh.isosurface_mesh(grid, "dg_inter", isovalue=bad)


def test_missing_orbitals_are_reported():
    """orca_2aim leaves out occupied natural orbitals of a CASSCF singlet."""
    for name in sorted(os.listdir(FOLDER)):
        if name.endswith((".wfn", ".wfx")):
            wfn = read_wfn(os.path.join(FOLDER, name))
            assert igmh.missing_electrons_note(wfn) == "", name

    wfn = read_wfn(os.path.join(FOLDER, "h2o_631gd.wfn"))
    wfn.occupations[-1] = 1.63  # the correlating orbital with 0.37 is missing
    assert "9.63 electrons, not a whole number" in igmh.missing_electrons_note(wfn)
    wfn.alpha_electrons = wfn.beta_electrons = 5.0  # as in a .wfx
    assert "9.63 electrons, but the file states 10" in igmh.missing_electrons_note(wfn)
    wfn.occupations[-1] = 1.0  # a whole number, but not the stated one
    assert "9.00 electrons, but the file states 10" in igmh.missing_electrons_note(wfn)


class _Atoms:
    """Symbols and positions (angstrom) only."""

    def __init__(self, *atoms):
        self.symbols = [atom[0] for atom in atoms]
        numbers = {"H": 1, "Li": 3, "C": 6, "N": 7, "O": 8, "Na": 11, "Mg": 12}
        numbers.update({"K": 19, "Ca": 20, "Fe": 26, "Ni": 28, "Br": 35})
        self.charges = np.array([float(numbers[s]) for s in self.symbols])
        self.coords = np.array([atom[1:] for atom in atoms]) / BOHR_TO_ANGSTROM


def _hydrated(metal, distance):
    """An octahedral hexaaqua ion, oxygen towards the metal."""
    atoms = [(metal, 0.0, 0.0, 0.0)]
    for axis in range(3):
        for sign in (1.0, -1.0):
            out, side = np.eye(3)[axis] * sign, np.eye(3)[(axis + 1) % 3]
            atoms.append(("O", *(distance * out)))
            for turn in (1, -1):
                atoms.append(("H", *((distance + 0.59) * out + 0.76 * turn * side)))
    return _Atoms(*atoms)


def _ring(size, radius, height, ch=1.09):
    atoms = []
    for symbol, r in (("C", radius), ("H", radius + ch)):
        for k in range(size):
            angle = 2 * np.pi * k / size
            atoms.append((symbol, r * np.cos(angle), r * np.sin(angle), height))
    return atoms


def test_auto_fragments_separates_ions_from_their_ligands():
    waters = [[k, k + 1, k + 2] for k in range(1, 19, 3)]
    for metal, distance in (("Na", 2.40), ("K", 2.78), ("Mg", 2.08), ("Ca", 2.40)):
        wfn = _hydrated(metal, distance)
        groups = igmh.auto_fragments(wfn)
        assert groups == [[0], *waters]
        assert igmh.lone_metals(wfn, groups) == [0]
    benzene_k = _Atoms(("K", 0.0, 0.0, 2.80), *_ring(6, 1.40, 0.0))
    assert igmh.auto_fragments(benzene_k) == [[0], list(range(1, 13))]


def test_auto_fragments_keeps_bonded_complexes_whole():
    ferrocene = _Atoms(
        ("Fe", 0.0, 0.0, 0.0), *_ring(5, 1.21, 1.65), *_ring(5, 1.21, -1.65)
    )
    axes = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    nickel = _Atoms(
        ("Ni", 0.0, 0.0, 0.0),
        *(("C", *(1.83 * a)) for a in axes),
        *(("O", *(2.97 * a)) for a in axes),
    )
    for wfn in (ferrocene, nickel, _hydrated("Fe", 2.1)):
        groups = igmh.auto_fragments(wfn)
        assert groups == [list(range(len(wfn.symbols)))]
        assert igmh.lone_metals(wfn, groups) == []


def test_metal_of_covalent_compounds_is_named():
    """Distances cannot tell Li-C from a contact, so the window gives a hint."""
    methyl = [("C", 0.0, 0.0, 0.0), ("H", 1.03, 0.0, -0.36)]
    methyl += [("H", -0.51, 0.89, -0.36), ("H", -0.51, -0.89, -0.36)]
    lithium = _Atoms(*methyl, ("Li", 0.0, 0.0, 1.96))
    grignard = _Atoms(*methyl, ("Mg", 0.0, 0.0, 2.10), ("Br", 0.0, 0.0, 4.45))
    for wfn in (lithium, grignard):
        groups = igmh.auto_fragments(wfn)
        assert igmh.lone_metals(wfn, groups) == [4]
    assert igmh.lone_metals(lithium, [[0, 1, 2, 3, 4]]) == []


def test_cancel_is_looked_at_between_fragment_pairs():
    """One block with many fragments may take many seconds."""
    wfn = read_wfn(os.path.join(FOLDER, "benzene.wfn"))
    points = wfn.coords[:, None, :] + np.linspace(0.3, 1.5, 5)[None, :, None]
    fragments = [[k] for k in range(12)]
    asked = []
    igmh.evaluate_points(
        wfn, points, fragments, cancelled=lambda: bool(asked.append(1))
    )
    total = len(asked)
    assert total > 60  # at the start, in the loop over fragments and over the pairs
    for stop in (5, total):
        answers = iter([False] * (stop - 1) + [True])
        assert (
            igmh.evaluate_points(
                wfn, points, fragments, cancelled=lambda it=answers: next(it)
            )
            is None
        )
        assert next(answers, None) is None  # it stopped at the first "yes"


def test_default_colormap_keeps_weak_interactions_green():
    """The default is the blue-green-red scale of the literature, not a rainbow."""
    pytest.importorskip("matplotlib")
    assert settings.DEFAULTS["colormap"] == "bgr"
    cmap = settings.colormap("bgr")
    assert cmap(0.0)[:3] == (0.0, 0.0, 1.0)
    assert cmap(1.0)[:3] == (1.0, 0.0, 0.0)
    lo, hi = settings.DEFAULTS["color_min"], settings.DEFAULTS["color_max"]
    assert (lo, hi) == (-0.05, 0.05)
    for value in (-0.005, 0.0, 0.005):
        red, green, blue = cmap((value - lo) / (hi - lo))[:3]
        assert green > red and green > blue


def test_every_colormap_choice_is_usable():
    matplotlib = pytest.importorskip("matplotlib")
    for name in settings.COLORMAPS:
        cmap = settings.colormap(name)
        if isinstance(cmap, str):
            cmap = matplotlib.colormaps[cmap]
        assert len(cmap(0.5)) == 4


def test_saved_jet_setting_is_kept():
    assert settings.sanitize({"colormap": "jet"})["colormap"] == "jet"
