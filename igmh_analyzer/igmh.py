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

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import PLUGIN_VERSION
from .promolecular import atomic_number, hirshfeld_weights
from .wavefunction import BOHR_TO_ANGSTROM, WfnError

_MIN_RHO = 1e-12
#: Upper bound on grid points. The grid retains five float64 arrays
#: (rho, dg_inter, dg_intra, dg_total, sign_lambda2_rho) = 40 bytes/point,
#: so 20M points retain ~800 MB; slab buffers and isosurface/PyVista
#: copies add transient memory on top.  This still prevents the multi-GB
#: allocation an unchecked fine grid would request (water dimer at the
#: GUI extremes spacing=0.05/margin=10 is ~110M points, ~4.4 GB retained).
MAX_GRID_POINTS = 20_000_000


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
    if (wfn.occupations < 0).any():
        raise WfnError("The file has a negative orbital occupation.")
    if (wfn.core_exponents <= 0).any():
        raise WfnError("The file has a core-density exponent that is not positive.")
    return wfn


_CHUNK = 2048
_THREADS = min(4, max(1, os.cpu_count() or 1))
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
    spacing: float  # bohr
    fragments: list[list[int]]  # zero-based atom indices per fragment
    rho: np.ndarray  # (nx, ny, nz)
    dg_inter: np.ndarray  # (nx, ny, nz)
    dg_intra: np.ndarray  # (nx, ny, nz)
    dg_total: np.ndarray  # (nx, ny, nz)
    sign_lambda2_rho: np.ndarray  # (nx, ny, nz)
    atom_dg_inter: np.ndarray  # (n_atoms,) integrated atomic delta-g_inter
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


def auto_fragments(wfn):
    """Split *wfn* into connected components using covalent radii (0-based indices)."""
    n = len(wfn.symbols)
    if n == 0:
        return []
    radii = np.array(
        [
            _COVALENT_BOHR.get(atomic_number(s, c), 1.6)
            for s, c in zip(wfn.symbols, wfn.charges)
        ]
    )
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.linalg.norm(wfn.coords[i] - wfn.coords[j]))
            if dist <= 1.3 * (radii[i] + radii[j]):
                adj[i].append(j)
                adj[j].append(i)
    seen = [False] * n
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


def evaluate_points(wfn, points, fragments, chunk=_CHUNK, cancelled=None):
    """Evaluate (rho, dg_inter, dg_intra, dg_total, sign_lambda2_rho, atom_inter_sum).

    *fragments* is a list of lists of 0-based atom indices.
    atom_inter_sum has shape (n_atoms,) and sums each atom's contribution to
    dg_inter over *points* (multiply by dV to get the integrated atomic contribution).
    The atomic split uses the symmetric pairwise inter-fragment gradient
    cancellation dg_pair(i, j) = |grad_h_i| + |grad_h_j| - |grad_h_i + grad_h_j|
    (Lu & Chen 2022, Eq. 10) summed over all inter-fragment pairs (i in A,
    j in B, A != B) and normalized at each active point to sum to dg_inter.
    Any two-fragment system splits 50/50 between the two fragments, spectator
    atoms/fragments whose gradients do not oppose other fragments contribute
    zero, unassigned atoms contribute zero, and atomic contributions sum to
    the integrated dg_inter.  With partial fragment coverage
    dg_intra = max(dg_total - dg_inter, 0) is only a remainder, not a
    within-fragment delta-g.
    Returns None if *cancelled* returns True during evaluation.
    """
    if (
        isinstance(chunk, bool)
        or not isinstance(chunk, (int, np.integer))
        or chunk <= 0
    ):
        raise ValueError("Chunk size must be a positive integer.")
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    n = len(pts)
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
        rho, grad, hessian, _ = wfn.derivatives(sub)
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
            # Atomic contribution to dg_inter via symmetric inter-fragment
            # atom-pair weights dg_pair(i, j) = |g_i| + |g_j| - |g_i + g_j|
            # (Lu & Chen 2022), normalized at each active point to dg_inter.
            nz = np.flatnonzero(dg_inter_valid > 0.0)
            if len(nz) > 0:
                gh_nz = grad_h[nz]  # (K, n_atoms, 3)
                an_nz = np.linalg.norm(gh_nz, axis=2)  # (K, n_atoms)
                pair_w = np.zeros((len(nz), n_atoms), dtype=float)
                for fi in range(len(fragments)):
                    grp_i = fragments[fi]
                    gi = gh_nz[:, grp_i, :]  # (K, ni, 3)
                    ni = an_nz[:, grp_i]  # (K, ni)
                    for fj in range(fi + 1, len(fragments)):
                        grp_j = fragments[fj]
                        gj = gh_nz[:, grp_j, :]  # (K, nj, 3)
                        nj = an_nz[:, grp_j]  # (K, nj)
                        if len(grp_i) <= len(grp_j):
                            for a_pos, a_idx in enumerate(grp_i):
                                g_a = gi[:, a_pos : a_pos + 1, :]
                                n_a = ni[:, a_pos : a_pos + 1]
                                dg_pair = np.maximum(
                                    n_a + nj - np.linalg.norm(g_a + gj, axis=2), 0.0
                                )
                                pair_w[:, a_idx] += dg_pair.sum(axis=1)
                                pair_w[:, grp_j] += dg_pair
                        else:
                            for b_pos, b_idx in enumerate(grp_j):
                                g_b = gj[:, b_pos : b_pos + 1, :]
                                n_b = nj[:, b_pos : b_pos + 1]
                                dg_pair = np.maximum(
                                    ni + n_b - np.linalg.norm(gi + g_b, axis=2), 0.0
                                )
                                pair_w[:, grp_i] += dg_pair
                                pair_w[:, b_idx] += dg_pair.sum(axis=1)
                pair_tot = pair_w.sum(axis=1)
                safe_ptot = np.where(pair_tot > 1e-30, pair_tot, 1.0)
                scale = np.where(pair_tot > 1e-30, dg_inter_valid[nz] / safe_ptot, 0.0)
                atom_sum += (scale[:, None] * pair_w).sum(axis=0)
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
    yy, zz = np.meshgrid(ys, zs, indexing="ij")
    yz = np.column_stack([yy.ravel(), zz.ravel()])
    plane_n = len(yz)

    def eval_slab(ix):
        if cancelled is not None and cancelled():
            return None
        pts = np.empty((plane_n, 3), dtype=float)
        pts[:, 0] = xs[ix]
        pts[:, 1:] = yz
        result = evaluate_points(wfn, pts, fragments, cancelled=cancelled)
        if result is None:
            return None
        rho, dgi, dgia, dgt, sl2, asum = result
        return (
            ix,
            rho.reshape(ny, nz),
            dgi.reshape(ny, nz),
            dgia.reshape(ny, nz),
            dgt.reshape(ny, nz),
            sl2.reshape(ny, nz),
            asum,
        )

    rho_grid = np.empty((nx, ny, nz), dtype=float)
    dgi_grid = np.empty((nx, ny, nz), dtype=float)
    dgia_grid = np.empty((nx, ny, nz), dtype=float)
    dgt_grid = np.empty((nx, ny, nz), dtype=float)
    sl2_grid = np.empty((nx, ny, nz), dtype=float)
    atom_total = np.zeros(len(wfn.symbols), dtype=float)

    if progress is not None:
        progress("Evaluating IGMH grid...", 0.0)

    done = 0
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        futures = [pool.submit(eval_slab, ix) for ix in range(nx)]
        for fut in futures:
            if cancelled is not None and cancelled():
                for pending in futures:
                    pending.cancel()
                return None
            res = fut.result()
            if res is None:
                for pending in futures:
                    pending.cancel()
                return None
            ix, r_s, i_s, ia_s, t_s, s_s, asum = res
            rho_grid[ix] = r_s
            dgi_grid[ix] = i_s
            dgia_grid[ix] = ia_s
            dgt_grid[ix] = t_s
            sl2_grid[ix] = s_s
            atom_total += asum
            done += 1
            if progress is not None:
                progress("Evaluating IGMH grid...", done / nx)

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


def field_array(grid, quantity="dg_inter"):
    if quantity == "dg_inter":
        return grid.dg_inter
    if quantity == "dg_intra":
        return grid.dg_intra
    if quantity == "dg_total":
        return grid.dg_total
    if quantity == "sign_lambda2_rho":
        return grid.sign_lambda2_rho
    raise ValueError(f"Unknown IGMH quantity: {quantity}")


def write_cube(path, wfn, grid, quantity="dg_inter"):
    """Write a 3D IGMH field from *grid* in standard Gaussian .cube format (Bohr)."""
    arr = field_array(grid, quantity)
    nx, ny, nz = arr.shape
    ox, oy, oz = (float(v) for v in grid.origin)
    step = float(grid.spacing)
    n_atoms = len(wfn.symbols)

    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"IGMH Analyzer v{PLUGIN_VERSION} ({quantity})\n")
        handle.write("Outer loop: X, middle loop: Y, inner loop: Z (bohr)\n")
        handle.write(f"{n_atoms:5d}{ox:12.6f}{oy:12.6f}{oz:12.6f}\n")
        handle.write(f"{nx:5d}{step:12.6f}{0.0:12.6f}{0.0:12.6f}\n")
        handle.write(f"{ny:5d}{0.0:12.6f}{step:12.6f}{0.0:12.6f}\n")
        handle.write(f"{nz:5d}{0.0:12.6f}{0.0:12.6f}{step:12.6f}\n")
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

    arr = field_array(grid, quantity)
    vol = pv.ImageData(
        dimensions=grid.shape,
        spacing=(grid.spacing * BOHR_TO_ANGSTROM,) * 3,
        origin=tuple(grid.origin * BOHR_TO_ANGSTROM),
    )
    vol.point_data["dg"] = arr.ravel(order="F")
    vol.point_data["sign_lambda2_rho"] = grid.sign_lambda2_rho.ravel(order="F")
    surf = vol.contour([float(isovalue)], scalars="dg")
    if surf.n_points == 0 or surf.n_cells == 0:
        return None
    if smooth:
        surf = surf.smooth(n_iter=15, relaxation_factor=0.1)
    return surf
