"""Free-atom spherically averaged densities for Hirshfeld partitioning.

For Z = 1..103 (H through Lr) free_atom_densities.npz holds the radial
density at 261 distances from 0 to 14.1 bohr. ln(rho) is interpolated
between them with a natural cubic spline and continued as a straight
line, so that density and gradient are continuous everywhere.

The densities were computed independently for this plugin with PySCF,
following the computational recipe published in the Multiwfn manual,
section 6.3 (main group Z <= 18: UB3LYP/cc-pVQZ; main group Z > 18:
UB3LYP/ANO-RCC; transition metals: UHF/ANO-RCC in place of the
unavailable UGBS; lanthanides 57-71 and actinides 89-103:
UB3LYP/SARC-DKH except U and Np at ROHF/SARC-DKH; scalar relativistic
SFX2C-1e for Z > 18 in place of DKH2; unrestricted open shells,
spherical averaging afterwards; Mn, Fe, Co, Ni, Y, Tc, Ce, Hf, W, Re,
Os, Ir and Np with the occupations of their ground states, and La in the
lowest SCF solution found). Only that
published recipe was followed: no Multiwfn source code or atomic density
table was read or copied. scripts/generate_free_atom_densities.py
calculates them again.

For superheavy elements (Z > 103, Rf and above) a smooth two-shell
Slater-type fallback (core + valence exponential, integrating to
exactly Z) is used; it is a documented approximation, not a computed
atomic density. See scripts/FREE_ATOM_DENSITIES.md for details.
"""

from __future__ import annotations

import functools
import math
import os

import numpy as np

from .wavefunction import _ELEMENTS

_SYMBOL_TO_Z = {sym: z for z, sym in enumerate(_ELEMENTS) if sym}
_SYMBOL_TO_Z.update({"D": 1, "T": 1})
_DENSITIES = os.path.join(os.path.dirname(__file__), "free_atom_densities.npz")
_LAST_ELEMENT = 103


def atomic_number(symbol, charge=None):
    if charge is not None:
        q = float(charge)
        if not math.isfinite(q) or q <= 0.0:
            return 0
    z = _SYMBOL_TO_Z.get(symbol, 0)
    if z > 0:
        return z
    if charge is None:
        return 0
    return max(0, round(q))


@functools.cache
def _spline(z):
    """Distances, and the cubic polynomials of ln(rho) from each of them on."""
    with np.load(_DENSITIES) as table:
        r, rho = table["r"], table[f"rho_Z{z}"]
    y = np.log(rho)
    h = np.diff(r)
    slope = np.diff(y) / h
    # Second derivatives of the natural spline
    system = np.diag(np.r_[1.0, 2.0 * (h[:-1] + h[1:]), 1.0])
    inner = np.arange(1, len(r) - 1)
    system[inner, inner - 1] = h[:-1]
    system[inner, inner + 1] = h[1:]
    second = np.linalg.solve(system, np.r_[0.0, 6.0 * np.diff(slope), 0.0])
    first = slope - h * (2.0 * second[:-1] + second[1:]) / 6.0
    end = slope[-1] + h[-1] * (second[-2] + 2.0 * second[-1]) / 6.0
    return r, np.array(
        [
            y,
            np.r_[first, end],
            second / 2.0,
            np.r_[np.diff(second) / (6.0 * h), 0.0],
        ]
    )


def free_atom_density(z, r):
    """Density of the free atom *z* at the distances *r* (bohr), and its derivative."""
    r = np.asarray(r, dtype=float)
    if z <= 0:
        return np.zeros_like(r), np.zeros_like(r)
    if z > _LAST_ELEMENT:  # two shells, core and valence
        core, valence = 0.5 / z, 0.75
        inner = (z - 2.0) / (8.0 * np.pi * core**3) * np.exp(-r / core)
        outer = 2.0 / (8.0 * np.pi * valence**3) * np.exp(-r / valence)
        return inner + outer, -inner / core - outer / valence
    knots, terms = _spline(z)
    k = np.searchsorted(knots, r, side="right") - 1
    a, b, c, d = terms[:, k]
    t = r - knots[k]
    rho = np.exp(a + t * (b + t * (c + t * d)))
    return rho, rho * (b + t * (2.0 * c + t * 3.0 * d))


def hirshfeld_weights(wfn, points):
    """Return (weights, grad_weights) for all atoms at *points* (bohr, shape (N, 3)).

    weights: shape (N, n_atoms), sum_i weights[:, i] == 1 where promolecular density > 0.
    grad_weights: shape (N, n_atoms, 3), exact analytical gradient of weights.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n_pts = len(pts)
    n_atoms = len(wfn.symbols)
    rho_free = np.zeros((n_pts, n_atoms), dtype=float)
    grad_free = np.zeros((n_pts, n_atoms, 3), dtype=float)

    elements = {}
    for i in range(n_atoms):
        z = atomic_number(wfn.symbols[i], wfn.charges[i])
        if z > 0:
            elements.setdefault(z, []).append(i)
    for z, atoms in elements.items():
        diff = pts[:, None, :] - wfn.coords[atoms]  # (N, atoms of z, 3)
        r = np.linalg.norm(diff, axis=2)
        inv_r = np.where(r > 1e-12, 1.0 / np.maximum(r, 1e-12), 0.0)
        val, dval_dr = free_atom_density(z, r)
        rho_free[:, atoms] = val
        grad_free[:, atoms, :] = (dval_dr * inv_r)[:, :, None] * diff

    total = rho_free.sum(axis=1)  # (N,)
    total_grad = grad_free.sum(axis=1)  # (N, 3)
    safe = total > 1e-30
    inv_total = np.where(safe, 1.0 / np.where(safe, total, 1.0), 0.0)
    weights = rho_free * inv_total[:, None]
    grad_weights = (
        grad_free * inv_total[:, None, None]
        - weights[:, :, None] * (total_grad * inv_total[:, None])[:, None, :]
    )
    return weights, grad_weights
