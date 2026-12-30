"""Quantities on every third point of the grids of Multiwfn 3.8(dev), 8 December 2024.

The deviations come from the analytic fit of the free-atom densities, see tests/README.md.
"""

import os

import numpy as np
import pytest

from igmh_analyzer import igmh
from igmh_analyzer.wavefunction import read_wfn

FOLDER = os.path.join(os.path.dirname(__file__), "sample_outputs")
_DIMER = ("water_dimer.wfn", (-5.65522, -2.706268, -3.433473), 0.154074, (24, 14, 16))

# file, origin, spacing of Multiwfn, points; fragments; integrals of delta-g_inter,
# delta-g_intra and of sign(lambda2)rho where the density is below 0.2 a.u.
CASES = {
    "water dimer": (*_DIMER, "1-3; 4-6", 0.08278, 1.65951, -4.77124),
    "three fragments": (*_DIMER, "1,2; 3; 4-6", 0.50214, 1.24016, -4.77124),
    "benzene": (
        "benzene.wfn", (-6.693324, -6.064538, -2.0), 0.173201, (26, 24, 8),
        "1-3,7-9; 4-6,10-12", 4.19659, 4.28871, 4.36888,
    ),
    "MP2": (
        "h2o_mp2.wfn", (-2.0, -3.430901, -2.886659), 0.103902, (13, 23, 17),
        "1; 2-3", 0.71673, 0.08410, -2.15057,
    ),
    "ECP with core density": (
        "gaussian_hi_lanl2dz.wfx", (-2.0, -2.0, -2.0), 0.096592, (14, 14, 25),
        "1; 2", 0.35503, 0.0, -4.26619,
    ),
    "ECP without core density": (
        "gamess_bih3_sbkjc.wfn", (-3.370051, -4.372999, -2.0), 0.149831, (19, 20, 14),
        "1; 2-4", 1.05986, 0.08411, -4.08485,
    ),
}  # fmt: skip


def _evaluate(file, origin, spacing, counts, fragments):
    wfn = read_wfn(os.path.join(FOLDER, file))
    step = 3 * spacing
    axes = [o + step * np.arange(n) for o, n in zip(origin, counts)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    groups = igmh.parse_fragments(fragments, len(wfn.symbols))
    return igmh.evaluate_points(wfn, points, groups), step**3


@pytest.mark.parametrize("name", CASES)
def test_inter_intra_and_sign_agree_with_multiwfn(name):
    *grid, fragments, inter, intra, sign = CASES[name]
    (rho, dg_inter, dg_intra, _, sl2, _), volume = _evaluate(*grid, fragments)
    assert dg_inter.sum() * volume == pytest.approx(inter, rel=0.015)
    assert dg_intra.sum() * volume == pytest.approx(intra, rel=0.015, abs=1e-6)
    outer = (rho < 0.2) & (rho > 1e-4)
    assert sl2[outer].sum() * volume == pytest.approx(sign, abs=1e-4)


def test_partial_coverage_agrees_with_multiwfn():
    """Atoms 1, 3 / 4, 5 of the dimer; Multiwfn leaves the other two out of delta-g."""
    (_, inter, *_), volume = _evaluate(*_DIMER, "1,3; 4,5")
    assert inter.sum() * volume == pytest.approx(0.07679, rel=0.015)
    (_, total, *_), volume = _evaluate(*_DIMER, "1; 3; 4; 5")
    assert total.sum() * volume == pytest.approx(0.07679 + 0.81040, rel=0.015)


@pytest.mark.parametrize("pair, reference", [("3; 4", 0.067349), ("1; 4", 0.029520)])
def test_two_atoms_as_fragments_give_the_atom_pair_index(pair, reference):
    """The integral of delta-g_inter is the atom-pair index, half of it for each atom."""
    wfn = read_wfn(os.path.join(FOLDER, "water_dimer.wfn"))
    axes = igmh.grid_axes(wfn, 0.25, 4.0)
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    groups = igmh.parse_fragments(pair, 6)
    result = igmh.evaluate_points(wfn, points, groups)
    atoms = result[5] * 0.25**3
    assert result[1].sum() * 0.25**3 == pytest.approx(reference, rel=0.02)
    assert atoms[[g[0] for g in groups]] == pytest.approx([atoms.sum() / 2] * 2)
