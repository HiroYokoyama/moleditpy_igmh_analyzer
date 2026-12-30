"""Delta-g of metal complexes against sums over the same grid points from Multiwfn."""

import gzip
import json
import os

import numpy as np
import pytest

from igmh_analyzer import igmh
from igmh_analyzer.wavefunction import parse_wfn

FOLDER = os.path.join(os.path.dirname(__file__), "metal_complexes")
with open(os.path.join(FOLDER, "reference.json"), encoding="utf-8") as handle:
    REFERENCE = json.load(handle)


def test_the_complexes_cover_the_elements_with_ground_state_occupations():
    assert {case["metal"] for case in REFERENCE.values()} == {
        "Mn", "Fe", "Co", "Ni", "Y", "Tc", "Ce", "Hf", "W", "Re", "Os", "Ir", "Np"
    }  # fmt: skip


@pytest.mark.parametrize("name", sorted(REFERENCE))
def test_metal_and_ligands_agree_with_multiwfn(name):
    """Within 0.5 %. With densities of excited atoms, up to 7 %."""
    case = REFERENCE[name]
    with gzip.open(os.path.join(FOLDER, name + ".wfn.gz"), "rt") as handle:
        wfn = parse_wfn(handle.read())
    metal = wfn.symbols.index(case["metal"])
    ligands = [i for i in range(len(wfn.symbols)) if i != metal]
    axes = [
        start + step * np.arange(count)
        for start, step, count in zip(case["origin"], case["spacing"], case["points"])
    ]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    result = igmh.evaluate_points(wfn, points, [[metal], ligands])
    volume = np.prod(case["spacing"])
    assert result[1].sum() * volume == pytest.approx(case["dg_inter"], rel=0.005)
    assert result[3].sum() * volume == pytest.approx(case["dg_total"], rel=0.005)
