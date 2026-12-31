"""Independent Gradient Model based on Hirshfeld partition (IGMH).

No Qt here. Atomic units throughout; lengths become angstrom only when building
a 3D mesh for the viewer.

Definitions follow the original paper: with Hirshfeld atomic densities
rho_i^H = w_i * rho and fragment densities rho_A = sum_{i in A} rho_i^H,

    dg_total = sum_i |grad rho_i^H| - |grad rho|
    dg_inter = sum_A |grad rho_A| - |grad rho|
    dg_intra = dg_total - dg_inter

(scalar gradient magnitudes).  The atomic gradient itself uses the
special minus-sign form of the published method (erratum, ChemRxiv
2022, doi:10.26434/chemrxiv-2022-g1m34; Multiwfn manual sec. 3.23.6),

    grad rho_i^H := w_i * grad rho - rho * grad w_i,

which is a defined descriptor, not the product-rule gradient of
w_i * rho; the sum rule sum_i grad rho_i^H == grad rho still holds.
When the fragments do not cover every
atom, |grad rho| in dg_inter is replaced by |sum_A grad rho_A| so the
subset quantity stays non-negative; the two coincide for full coverage,
and dg_intra is then only a remainder (see evaluate_points).

Reference:
    T. Lu, Q. Chen, "Independent gradient model based on Hirshfeld
    partition: A new method for visual study of interactions in
    chemical systems", J. Comput. Chem. 43, 539-555 (2022).
    doi:10.1002/jcc.26812
    Erratum: ChemRxiv (2022), doi:10.26434/chemrxiv-2022-g1m34.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import PLUGIN_VERSION
from .promolecular import atomic_number, hirshfeld_weights
from .results import Results
from .wavefunction import (
    BOHR_TO_ANGSTROM,
    WfnError,
    block_points,
    evaluate_blocks,
)

_MIN_RHO = 1e-12
#: Upper bound on grid points. The grid retains five float64 arrays
#: (rho, dg_inter, dg_intra, dg_total, sign_lambda2_rho) = 40 bytes/point,
#: so 20M points retain ~800 MB; slab buffers and isosurface/PyVista
#: copies add transient memory on top.  This still prevents the multi-GB
#: allocation an unchecked fine grid would request (water dimer at the
#: GUI extremes spacing=0.05/margin=10 is ~110M points, ~4.4 GB retained).
MAX_GRID_POINTS = 20_000_000


#: Natural orbitals of relaxed MP2 or CC densities can have slightly negative
#: occupations. They are part of the density, so they are used unchanged.
#: Spin-contaminated UMP2 densities reach about -0.25; far below, the file is wrong.
_MIN_OCCUPATION = -0.5
#: A lower occupation than this one gets a note; it is still used unchanged.
_UNUSUAL_OCCUPATION = -0.1


def validate_wavefunction(wfn):
    """Reject unphysical values in a loaded wavefunction.

    Kept outside the canonical wavefunction.py, which is shared verbatim
    across plugins; call right after loading.
    """
    for name, values in (
        ("coordinates", wfn.coords),
        ("charges", wfn.charges),
        ("exponents", wfn.exponents),
        ("coefficients", wfn.coefficients),
        ("occupations", wfn.occupations),
        ("core exponents", wfn.core_exponents),
        ("core coefficients", wfn.core_coefficients),
    ):
        if not np.isfinite(values).all():
            raise WfnError(f"The {name} of the file are not finite numbers.")
    if (wfn.exponents <= 0).any():
        raise WfnError("The file has a Gaussian exponent that is not positive.")
    if (wfn.occupations < _MIN_OCCUPATION).any():
        raise WfnError("The file has a negative orbital occupation.")
    if (wfn.core_exponents <= 0).any():
        raise WfnError("The file has a core-density exponent that is not positive.")
    return wfn


#: Largest deviation of the number of electrons from the expected one.
_ELECTRON_TOLERANCE = 0.05


def _occupation_note(wfn):
    """Say that the file holds an unusually negative occupation, or return ""."""
    lowest = float(wfn.occupations.min(initial=0.0))
    if lowest >= _UNUSUAL_OCCUPATION:
        return ""
    return (
        f"The file has a natural occupation of {lowest:.2f}. That is typical of a relaxed "
        "density of a spin-contaminated reference such as UHF, so the density "
        "may be poor."
    )


def missing_electrons_note(wfn):
    """Say why the density of the file is doubtful, or return "".

    orca_2aim leaves out occupied natural orbitals of a CASSCF singlet, for example.
    """
    held = wfn.electrons
    if wfn.alpha_electrons is not None and wfn.beta_electrons is not None:
        stated = wfn.alpha_electrons + wfn.beta_electrons
        # With an ECP, the stated number can include the replaced core electrons.
        if min(abs(stated - held), abs(stated - wfn.all_electrons)) > (
            _ELECTRON_TOLERANCE
        ):
            return (
                f"The orbitals hold {held:.2f} electrons, but the file states "
                f"{stated:g}: occupied orbitals may be missing, so the density and "
                "delta-g may be wrong."
            )
    if abs(held - round(held)) > _ELECTRON_TOLERANCE:
        return (
            f"The orbitals hold {held:.2f} electrons, not a whole number: occupied "
            "orbitals may be missing, so the density and delta-g may be wrong."
        )
    return _occupation_note(wfn)


_CHUNK = 2048
#: Points times pairs of atoms evaluated at once in _pair_weights().
_PAIR_VALUES = 100_000
#: Covalent radii in bohr for automatic fragment splitting (Cordero et al.,
#: Dalton Trans. 2008, 2832-2838 for Z = 1..96; Pyykko & Atsumi,
#: Chem. Eur. J. 2009, 15, 186-197 for Z = 97..118; converted via / BOHR_TO_ANGSTROM).
_COVALENT_BOHR = {
    1: 0.59, 2: 0.53, 3: 2.42, 4: 1.81, 5: 1.59, 6: 1.44, 7: 1.34, 8: 1.25,
    9: 1.08, 10: 1.10, 11: 3.14, 12: 2.66, 13: 2.29, 14: 2.10, 15: 2.02, 16: 1.98,
    17: 1.93, 18: 2.00, 19: 3.84, 20: 3.33, 21: 3.21, 22: 3.02, 23: 2.89, 24: 2.63,
    25: 2.83, 26: 2.68, 27: 2.61, 28: 2.34, 29: 2.49, 30: 2.31, 31: 2.31, 32: 2.27,
    33: 2.25, 34: 2.27, 35: 2.27, 36: 2.19, 37: 4.16, 38: 3.69, 39: 3.59, 40: 3.31,
    41: 3.10, 42: 2.91, 43: 2.78, 44: 2.76, 45: 2.68, 46: 2.63, 47: 2.74, 48: 2.72,
    49: 2.68, 50: 2.63, 51: 2.63, 52: 2.61, 53: 2.63, 54: 2.65, 55: 4.61, 56: 4.06,
    57: 3.91, 58: 3.86, 59: 3.84, 60: 3.80, 61: 3.76, 62: 3.74, 63: 3.74, 64: 3.70,
    65: 3.67, 66: 3.63, 67: 3.63, 68: 3.57, 69: 3.59, 70: 3.53, 71: 3.53, 72: 3.31,
    73: 3.21, 74: 3.06, 75: 2.85, 76: 2.72, 77: 2.66, 78: 2.57, 79: 2.57, 80: 2.49,
    81: 2.74, 82: 2.76, 83: 2.80, 84: 2.65, 85: 2.83, 86: 2.83, 87: 4.91, 88: 4.18,
    89: 4.06, 90: 3.89, 91: 3.78, 92: 3.70, 93: 3.59, 94: 3.53, 95: 3.40, 96: 3.19,
    97: 3.18, 98: 3.18, 99: 3.12, 100: 3.16, 101: 3.27, 102: 3.33, 103: 3.04,
    104: 2.97, 105: 2.82, 106: 2.70, 107: 2.66, 108: 2.53, 109: 2.44, 110: 2.42,
    111: 2.29, 112: 2.31, 113: 2.57, 114: 2.70, 115: 3.06, 116: 3.31, 117: 3.12,
    118: 2.97,
}  # fmt: skip


@dataclass
class IgmhGrid:
    """IGMH delta-g fields and atomic contributions on a 3D Cartesian grid."""

    origin: np.ndarray  # bohr, shape (3,)
    spacing: float | np.ndarray  # bohr; an array if a cube file has three
    fragments: list[list[int]]  # zero-based atom indices per fragment
    rho: np.ndarray  # (nx, ny, nz)
    dg_inter: np.ndarray  # (nx, ny, nz)
    dg_intra: np.ndarray  # (nx, ny, nz)
    dg_total: np.ndarray  # (nx, ny, nz)
    sign_lambda2_rho: np.ndarray  # (nx, ny, nz)
    #: (n_atoms,) integrated atomic delta-g_inter; None if it is from a cube file
    atom_dg_inter: np.ndarray | None
    version: str = PLUGIN_VERSION

    @property
    def shape(self):
        return self.rho.shape

    @property
    def n_points(self):
        return int(self.rho.size)

    @property
    def atom_dg_percent(self):
        total = float(self.atom_dg_inter.sum())
        if total <= 0.0:
            return np.zeros_like(self.atom_dg_inter)
        return 100.0 * self.atom_dg_inter / total


#: Li, Na, K, Rb, Cs, Fr and Mg, Ca, Sr, Ba, Ra: usually ions. Their covalent radii
#: reach beyond the contacts with their ligands, so distances cannot tell the two apart.
IONIC_METALS = frozenset({3, 11, 19, 37, 55, 87, 12, 20, 38, 56, 88})


def lone_metals(wfn, fragments):
    """Atoms of IONIC_METALS that are a fragment of their own beside others."""
    if len(fragments) < 2:
        return []
    return [
        group[0]
        for group in fragments
        if len(group) == 1
        and atomic_number(wfn.symbols[group[0]], wfn.charges[group[0]]) in IONIC_METALS
    ]


def auto_fragments(wfn):
    """Split *wfn* into connected components using covalent radii (0-based indices).

    Each atom of IONIC_METALS is a fragment of its own.

    Ghost/dummy centers (atomic number 0) are non-bonding and omitted from
    detected fragments so mid-bond basis functions cannot bridge monomers.
    """
    n = len(wfn.symbols)
    if n == 0:
        return []
    atomic_nums = [atomic_number(s, c) for s, c in zip(wfn.symbols, wfn.charges)]
    radii = np.array(
        [0.0 if z == 0 else _COVALENT_BOHR.get(z, 1.6) for z in atomic_nums]
    )
    adj = [[] for _ in range(n)]
    for i in range(n):
        if atomic_nums[i] == 0 or atomic_nums[i] in IONIC_METALS:
            continue
        for j in range(i + 1, n):
            if atomic_nums[j] == 0 or atomic_nums[j] in IONIC_METALS:
                continue
            dist = float(np.linalg.norm(wfn.coords[i] - wfn.coords[j]))
            if dist <= 1.3 * (radii[i] + radii[j]):
                adj[i].append(j)
                adj[j].append(i)
    seen = [z == 0 for z in atomic_nums]
    groups = []
    for start in range(n):
        if seen[start]:
            continue
        comp = []
        stack = [start]
        seen[start] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        groups.append(sorted(comp))
    return groups


def format_fragments(fragments):
    """Format zero-based fragment lists as a compact 1-based string, e.g. '1-3; 4-6'."""
    parts = []
    for group in fragments:
        if not group:
            continue
        nums = sorted(set(group))
        ranges = []
        start = prev = nums[0]
        for idx in nums[1:]:
            if idx == prev + 1:
                prev = idx
            else:
                ranges.append(
                    f"{start + 1}-{prev + 1}" if prev > start else f"{start + 1}"
                )
                start = prev = idx
        ranges.append(f"{start + 1}-{prev + 1}" if prev > start else f"{start + 1}")
        parts.append(",".join(ranges))
    return "; ".join(parts)


def parse_fragments(text, n_atoms):
    """Parse a 1-based fragment specification like '1-3; 4-6' into 0-based lists."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Fragment specification is empty.")
    groups = []
    used = set()
    for raw_part in text.split(";"):
        part = raw_part.strip()
        if not part:
            continue
        group = []
        for token in part.split(","):
            tok = token.strip()
            if not tok:
                continue
            if "_" in tok:  # int() would read 1_3 as 13
                raise ValueError(f"Invalid atom index '{tok}'.")
            if "-" in tok:
                pieces = tok.split("-")
                if len(pieces) != 2:
                    raise ValueError(f"Invalid atom range '{tok}'.")
                try:
                    a, b = int(pieces[0]), int(pieces[1])
                except ValueError:
                    raise ValueError(f"Invalid atom range '{tok}'.") from None
                if a < 1 or b < a or b > n_atoms:
                    raise ValueError(f"Atom range '{tok}' is outside 1..{n_atoms}.")
                indices = list(range(a - 1, b))
            else:
                try:
                    a = int(tok)
                except ValueError:
                    raise ValueError(f"Invalid atom index '{tok}'.") from None
                if a < 1 or a > n_atoms:
                    raise ValueError(f"Atom index {a} is outside 1..{n_atoms}.")
                indices = [a - 1]
            for idx in indices:
                if idx in used:
                    raise ValueError(
                        f"Atom {idx + 1} appears in more than one fragment."
                    )
                used.add(idx)
                group.append(idx)
        if group:
            groups.append(sorted(group))
    if not groups:
        raise ValueError("At least one fragment is required.")
    return groups


def _pair_weights(gi, ni, gj, nj):
    """Sums of |g_i| + |g_j| - |g_i + g_j| over the atoms j, and over the atoms i.

    *gi* and *gj* are the atomic gradients (point, atom, 3), *ni* and *nj* their norms.
    """
    w_i = np.empty(ni.shape)
    w_j = np.zeros(nj.shape)
    # Several atoms at once, as many as fit into a moderate amount of memory.
    step = max(1, _PAIR_VALUES // max(1, nj.size))
    for start in range(0, ni.shape[1], step):
        part = slice(start, start + step)
        square = np.zeros((len(ni), len(ni[0, part]), nj.shape[1]))
        for axis in range(3):
            both = gi[:, part, None, axis] + gj[:, None, :, axis]
            both *= both
            square += both
        pair = ni[:, part, None] + nj[:, None, :] - np.sqrt(square)
        np.maximum(pair, 0.0, out=pair)
        w_i[:, part] = pair.sum(axis=2)
        w_j += pair.sum(axis=1)
    return w_i, w_j


def evaluate_points(wfn, points, fragments, chunk=_CHUNK, cancelled=None, axes=None):
    """Evaluate (rho, dg_inter, dg_intra, dg_total, sign_lambda2_rho, atom_inter_sum).

    *fragments* is a list of lists of 0-based atom indices.
    atom_inter_sum has shape (n_atoms,) and sums each atom's contribution to
    dg_inter over *points* (multiply by dV to get the integrated atomic contribution).
    The atomic split first partitions dg_inter across fragment pairs (A, B)
    in proportion to fragment-level net gradient cancellation
    dg_frag(A, B) = |grad_A| + |grad_B| - |grad_A + grad_B|, then distributes
    each pair's share 50/50 across atoms of A and B using the symmetric
    atom-pair weights dg_pair(i, j) = |grad_h_i| + |grad_h_j| - |grad_h_i + grad_h_j|
    (Lu & Chen 2022, integrand of Eq. 10, with Eq. 11).  The scaling to dg_inter
    at each point is not part of the paper: its atomic index (Eq. 14) is the plain
    sum of the integrated pair terms and does not add up to dg_inter.  In
    3+ fragment systems any spectator fragment with zero or non-opposing net
    gradient contributes strictly zero, unassigned atoms contribute zero, and
    atomic contributions sum to the integrated dg_inter.  With partial
    fragment coverage dg_intra = max(dg_total - dg_inter, 0) is only a
    remainder, not a within-fragment delta-g.
    Returns None if *cancelled* returns True during evaluation.
    *points* that form a small grid are evaluated faster with its *axes* (x, y, z).
    """
    if (
        isinstance(chunk, bool)
        or not isinstance(chunk, (int, np.integer))
        or chunk <= 0
    ):
        raise ValueError("Chunk size must be a positive integer.")
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
    if axes is not None:
        chunk = max(1, n)
    n_atoms = len(wfn.symbols)
    seen = set()
    for group in fragments:
        for idx in group:
            if (
                isinstance(idx, bool)
                or not isinstance(idx, (int, np.integer))
                or not 0 <= idx < n_atoms
            ):
                raise ValueError(
                    f"Fragment atom index {idx!r} is outside 0..{n_atoms - 1}."
                )
            if idx in seen:
                raise ValueError(f"Atom {idx + 1} appears in more than one fragment.")
            seen.add(idx)
    rho_out = np.empty(n, dtype=float)
    dgi_out = np.empty(n, dtype=float)
    dgia_out = np.empty(n, dtype=float)
    dgt_out = np.empty(n, dtype=float)
    sl2_out = np.empty(n, dtype=float)
    atom_sum = np.zeros(n_atoms, dtype=float)

    for start in range(0, n, chunk):
        if cancelled is not None and cancelled():
            return None
        end = min(start + chunk, n)
        sub = pts[start:end]
        if axes is None:
            rho, grad, hessian, _ = wfn.derivatives(sub)
        else:
            rho, grad, hessian, _ = wfn.block_derivatives(*axes)
        weights, grad_weights = hirshfeld_weights(wfn, sub)
        # IGMH as published (Lu & Chen 2022) and corrected in the erratum
        # (ChemRxiv 2022, doi:10.26434/chemrxiv-2022-g1m34; Multiwfn manual
        # sec. 3.23.6) defines the Hirshfeld atomic gradient with a minus
        # sign, grad rho_i^H := w_i * grad(rho) - rho * grad(w_i).  This is
        # a defined descriptor, not the product-rule gradient of w_i * rho.
        # The sum rule still holds: sum_i grad rho_i^H == grad(rho), because
        # sum_i w_i == 1 and sum_i grad(w_i) == 0.
        grad_h = (
            weights[:, :, None] * grad[:, None, :] - rho[:, None, None] * grad_weights
        )  # (M, n_atoms, 3)

        grad_norm = np.linalg.norm(grad, axis=1)
        # Lu & Chen (2022): g_IGM is the scalar sum of atomic gradient
        # magnitudes, not the norm of a componentwise-absolute sum.
        g_igm = np.linalg.norm(grad_h, axis=2).sum(axis=1)
        dg_total = np.maximum(g_igm - grad_norm, 0.0)

        valid = rho > _MIN_RHO
        if len(fragments) >= 2:
            frag_grads = np.stack(
                [grad_h[:, grp, :].sum(axis=1) for grp in fragments], axis=1
            )  # (M, n_frag, 3)
            g_inter = np.linalg.norm(frag_grads, axis=2).sum(axis=1)
            # For full fragment coverage sum_A grad rho_A == grad rho, so
            # this is dg_inter = sum_A |grad rho_A| - |grad rho| as in the
            # paper; for partial coverage it keeps the subset form >= 0.
            frag_sum_norm = np.linalg.norm(frag_grads.sum(axis=1), axis=1)
            dg_inter = np.maximum(g_inter - frag_sum_norm, 0.0)
            dg_inter_valid = np.where(valid, dg_inter, 0.0)
            # Atomic contribution to dg_inter: partition dg_inter across
            # fragment pairs (A, B) via fragment-level cancellation
            # dg_frag(A, B) = |g_A| + |g_B| - |g_A + g_B| (so net-zero or
            # non-opposing spectator fragments get 0), then distribute each
            # pair's share 50/50 using symmetric atom-pair weights
            # dg_pair(i, j) = |g_i| + |g_j| - |g_i + g_j| (Lu & Chen 2022).
            nz = np.flatnonzero(dg_inter_valid > 0.0)
            if len(nz) > 0:
                fg_nz = frag_grads[nz]  # (K, n_frag, 3)
                fn_nz = np.linalg.norm(fg_nz, axis=2)  # (K, n_frag)
                frag_pairs = []
                fg_pair_tot = np.zeros(len(nz), dtype=float)
                for fi in range(len(fragments)):
                    g_fi = fg_nz[:, fi, :]
                    n_fi = fn_nz[:, fi]
                    if cancelled is not None and cancelled():
                        return None
                    for fj in range(fi + 1, len(fragments)):
                        dg_f = np.maximum(
                            n_fi
                            + fn_nz[:, fj]
                            - np.linalg.norm(g_fi + fg_nz[:, fj, :], axis=1),
                            0.0,
                        )
                        if np.any(dg_f > 0.0):
                            frag_pairs.append((fi, fj, dg_f))
                            fg_pair_tot += dg_f
                safe_fgtot = np.where(fg_pair_tot > 1e-30, fg_pair_tot, 1.0)
                norm_fg = np.where(
                    fg_pair_tot > 1e-30, dg_inter_valid[nz] / safe_fgtot, 0.0
                )
                gh_nz = grad_h[nz]  # (K, n_atoms, 3)
                an_nz = np.linalg.norm(gh_nz, axis=2)  # (K, n_atoms)
                for fi, fj, dg_f in frag_pairs:
                    if cancelled is not None and cancelled():
                        return None
                    share_ab = norm_fg * dg_f
                    act = np.flatnonzero(share_ab > 0.0)
                    if len(act) == 0:
                        continue
                    grp_i = fragments[fi]
                    grp_j = fragments[fj]
                    if len(act) == len(nz):
                        gi = gh_nz[:, grp_i, :]
                        ni = an_nz[:, grp_i]
                        gj = gh_nz[:, grp_j, :]
                        nj = an_nz[:, grp_j]
                    else:
                        gi = gh_nz[np.ix_(act, grp_i)]
                        ni = an_nz[np.ix_(act, grp_i)]
                        gj = gh_nz[np.ix_(act, grp_j)]
                        nj = an_nz[np.ix_(act, grp_j)]
                    w_i, w_j = _pair_weights(gi, ni, gj, nj)
                    # w_i.sum(axis=1) == w_j.sum(axis=1), so dividing by
                    # 2 * pair_ab_tot splits share_ab 50/50 between fi and fj.
                    pair_ab_tot = w_i.sum(axis=1)
                    safe_ptot = np.where(pair_ab_tot > 1e-30, 2.0 * pair_ab_tot, 1.0)
                    scale = np.where(
                        pair_ab_tot > 1e-30, share_ab[act] / safe_ptot, 0.0
                    )
                    atom_sum[grp_i] += (scale[:, None] * w_i).sum(axis=0)
                    atom_sum[grp_j] += (scale[:, None] * w_j).sum(axis=0)
        else:
            dg_inter = np.zeros(len(rho), dtype=float)
            dg_inter_valid = dg_inter

        dg_intra = np.maximum(dg_total - dg_inter, 0.0)
        eigvals = np.linalg.eigvalsh(hessian)
        lam2 = eigvals[:, 1]
        sign = np.where(lam2 < 0.0, -1.0, np.where(lam2 > 0.0, 1.0, 0.0))
        sl2 = np.where(valid, sign * rho, 0.0)

        rho_out[start:end] = rho
        dgi_out[start:end] = dg_inter_valid
        dgia_out[start:end] = np.where(valid, dg_intra, 0.0)
        dgt_out[start:end] = np.where(valid, dg_total, 0.0)
        sl2_out[start:end] = sl2

    return rho_out, dgi_out, dgia_out, dgt_out, sl2_out, atom_sum


def grid_axes(wfn, spacing=0.20, margin=3.0):
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Grid spacing must be positive.")
    if not np.isfinite(margin) or margin < 0:
        raise ValueError("Grid margin must be non-negative.")
    if len(wfn.coords) == 0:
        raise ValueError("Wavefunction has no atoms.")
    lo = wfn.coords.min(axis=0) - margin
    hi = wfn.coords.max(axis=0) + margin
    counts = np.maximum(np.ceil((hi - lo) / spacing).astype(int) + 1, 2)
    return [lo[i] + spacing * np.arange(counts[i]) for i in range(3)]


def compute_grid(
    wfn, fragments, spacing=0.20, margin=3.0, progress=None, cancelled=None
):
    """Evaluate IGMH fields on a regular 3D Cartesian grid covering *wfn*."""
    validate_wavefunction(wfn)
    xs, ys, zs = grid_axes(wfn, spacing=spacing, margin=margin)
    nx, ny, nz = len(xs), len(ys), len(zs)
    if nx * ny * nz > MAX_GRID_POINTS:
        raise ValueError(
            f"Grid would hold {nx * ny * nz:,} points; increase the spacing "
            f"or reduce the margin (limit {MAX_GRID_POINTS:,})."
        )
    shape = (nx, ny, nz)
    fields = [np.empty(shape, dtype=float) for _ in range(5)]
    atom_parts = {}

    def eval_block(block):
        axes = [axis[part] for axis, part in zip((xs, ys, zs), block)]
        size = [len(axis) for axis in axes]
        result = evaluate_points(
            wfn, block_points(*axes), fragments, cancelled=cancelled, axes=axes
        )
        if result is None:
            return False
        for grid, field in zip(fields, result[:5]):
            grid[block] = field.reshape(size)
        atom_parts[tuple(part.start for part in block)] = result[5]
        return True

    def report(fraction):
        if progress is not None:
            progress("Evaluating IGMH grid...", fraction)

    report(0.0)
    if not evaluate_blocks(shape, eval_block, report, cancelled):
        return None
    # In a fixed order, so that the rounding does not depend on the threads.
    atom_total = np.sum([atom_parts[key] for key in sorted(atom_parts)], axis=0)
    rho_grid, dgi_grid, dgia_grid, dgt_grid, sl2_grid = fields

    dv = float(spacing) ** 3
    origin = np.array([xs[0], ys[0], zs[0]], dtype=float)
    return IgmhGrid(
        origin=origin,
        spacing=float(spacing),
        fragments=[list(g) for g in fragments],
        rho=rho_grid,
        dg_inter=dgi_grid,
        dg_intra=dgia_grid,
        dg_total=dgt_grid,
        sign_lambda2_rho=sl2_grid,
        atom_dg_inter=atom_total * dv,
    )


_FIELDS = ("rho", "dg_inter", "dg_intra", "dg_total", "sign_lambda2_rho")


def field_array(grid, quantity="dg_inter"):
    if quantity not in _FIELDS[1:]:
        raise ValueError(f"Unknown IGMH quantity: {quantity}")
    values = getattr(grid, quantity)
    if values is None:
        raise ValueError(f"The cube files do not hold {quantity}.")
    return values


def write_cube(path, wfn, grid, quantity="dg_inter"):
    """Write a 3D IGMH field from *grid* in standard Gaussian .cube format (Bohr)."""
    arr = field_array(grid, quantity)
    nx, ny, nz = arr.shape
    ox, oy, oz = (float(v) for v in grid.origin)
    dx, dy, dz = (float(v) for v in np.broadcast_to(grid.spacing, 3))
    n_atoms = len(wfn.symbols)

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"IGMH Analyzer v{PLUGIN_VERSION} ({quantity})\n")
        handle.write("Outer loop: X, middle loop: Y, inner loop: Z (bohr)\n")
        handle.write(f"{n_atoms:5d}{ox:12.6f}{oy:12.6f}{oz:12.6f}\n")
        handle.write(f"{nx:5d}{dx:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        handle.write(f"{ny:5d}{0.0:12.6f}{dy:12.6f}{0.0:12.6f}\n")
        handle.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{dz:12.6f}\n")
        for sym, charge, coord in zip(wfn.symbols, wfn.charges, wfn.coords):
            z = atomic_number(sym, charge)
            x, y, zc = (float(c) for c in coord)
            handle.write(f"{z:5d}{float(charge):12.6f}{x:12.6f}{y:12.6f}{zc:12.6f}\n")
        for ix in range(nx):
            for iy in range(ny):
                row = arr[ix, iy]
                for start in range(0, nz, 6):
                    chunk = row[start : start + 6]
                    handle.write("".join(f"{float(val):14.5E}" for val in chunk) + "\n")


def scatter_data(grid, quantity="dg_inter", x_range=(-0.05, 0.05), y_max=0.10):
    x_lo, x_hi = sorted((float(x_range[0]), float(x_range[1])))
    x = grid.sign_lambda2_rho.ravel()
    y = field_array(grid, quantity).ravel()
    mask = (x >= x_lo) & (x <= x_hi) & (y > 0.0) & (y <= float(y_max))
    return x[mask], y[mask]


def isosurface_mesh(grid, quantity="dg_inter", isovalue=0.005, smooth=True):
    """Build a PyVista PolyData delta-g isosurface colored by sign(lambda2)*rho (Angstrom)."""
    import pyvista as pv

    iso = float(isovalue)
    if not math.isfinite(iso):
        raise ValueError("Isovalue must be finite.")
    arr = field_array(grid, quantity)
    vol = pv.ImageData(
        dimensions=grid.shape,
        spacing=tuple(np.broadcast_to(grid.spacing, 3) * BOHR_TO_ANGSTROM),
        origin=tuple(grid.origin * BOHR_TO_ANGSTROM),
    )
    vol.point_data["dg"] = arr.ravel(order="F")
    vol.point_data["sign_lambda2_rho"] = grid.sign_lambda2_rho.ravel(order="F")
    surf = vol.contour([iso], scalars="dg")
    if surf.n_points == 0 or surf.n_cells == 0:
        return None
    if smooth:
        surf = surf.smooth_taubin(n_iter=15, pass_band=0.1)
    return surf


def to_results(wfn, grid, data):
    """The Results that hold *grid* and what JSON knows of the window, *data*."""
    data = {**data, "fragments": [[int(k) for k in group] for group in grid.fragments]}
    results = Results({"wfn": wfn}, data=data, version=grid.version)
    results.set_box(grid.origin, grid.spacing)
    for name in (*_FIELDS, "atom_dg_inter"):
        if getattr(grid, name) is not None:
            results.arrays[name] = getattr(grid, name)
    return results


def from_results(results):
    """The IgmhGrid of a result file; WfnError if it is damaged."""
    origin, spacing = results.box()
    rho = results.array("rho", None, None, None)
    fields = {
        name: results.array(name, *rho.shape)
        for name in _FIELDS[1:]
        if name in results.arrays
    }
    atoms = len(results.wfn.symbols)
    fragments = results.data.get("fragments")
    if (
        "sign_lambda2_rho" not in fields
        or len(fields) < 2
        or not isinstance(fragments, list)
        or not all(
            isinstance(group, list)
            and all(type(k) is int and 0 <= k < atoms for k in group)
            for group in fragments
        )
    ):
        raise WfnError("The result file is damaged.")
    return IgmhGrid(
        origin=origin,
        spacing=spacing,
        fragments=fragments,
        rho=rho,
        **{name: fields.get(name) for name in _FIELDS[1:]},
        atom_dg_inter=(
            results.array("atom_dg_inter", atoms)
            if "atom_dg_inter" in results.arrays
            else None
        ),
        version=results.version,
    )


def cube_quantity(text):
    """Which delta-g a cube file holds according to its name and comment."""
    text = text.lower()
    for word, quantity in (("inter", "dg_inter"), ("intra", "dg_intra")):
        if word in text:
            return quantity
    return "dg_total" if "dg_total" in text else "dg_inter"


def cube_results(delta_g, sign_lambda2_rho, quantity):
    """Results from the cubes of the delta-g *quantity* and of sign(lambda2)*rho."""
    fields = {"dg_inter": None, "dg_intra": None, "dg_total": None}
    fields[quantity] = delta_g.values
    grid = IgmhGrid(
        origin=delta_g.origin,
        spacing=delta_g.spacing,
        fragments=auto_fragments(delta_g.atoms),
        rho=np.abs(sign_lambda2_rho.values),
        **fields,
        sign_lambda2_rho=sign_lambda2_rho.values,
        atom_dg_inter=None,
        version=f"{PLUGIN_VERSION}, from cube files",
    )
    return to_results(delta_g.atoms, grid, {"settings": {"quantity": quantity}})
