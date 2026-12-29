"""Regenerate the free-atom density coefficients in promolecular.py.

Provenance: the coefficients are computed here, not copied from any
published table.  The computational recipe follows the one published
in the Multiwfn manual, section 6.3 ("Detail of built-in atomic
densities"), for its built-in spherically averaged free-atom
densities; only that published recipe is followed -- no Multiwfn
code, density table, or other data is read or reproduced, and every
density below is calculated from scratch with PySCF:

- main-group elements Z <= 18: unrestricted B3LYP/cc-pVQZ;
- main-group elements Z > 18: unrestricted B3LYP/ANO-RCC
  (the manual's Ca exception, UGBS, is not available in PySCF, so Ca
  also uses ANO-RCC);
- transition metals (21-30, 39-48, 72-80): unrestricted
  HF/ANO-RCC (the manual's UGBS basis is not available in PySCF;
  ANO-RCC is the closest all-electron basis in its library);
- lanthanides (57-71) and actinides (89-103): unrestricted
  B3LYP/SARC-DKH, except U and Np at ROHF/SARC-DKH, as in the
  manual; Fr and Ra have no SARC-DKH basis in PySCF and use
  B3LYP/ANO-RCC;
- scalar relativistic effects for Z > 18: spin-free exact
  two-component one-electron (SFX2C-1e) Hamiltonian, PySCF's
  counterpart of the manual's DKH2 treatment;
- open shells: unrestricted formalism at the ground-state spin (and, for
  the atoms in GROUND_STATES, with the occupations of the ground state),
  density spherically averaged afterwards (302-point Lebedev
  angular quadrature).

Each radial density is fitted by non-negative least squares to
rho(r) = sum_k c_k r**p_k exp(-r/zeta_k), p_k in {0, 2}, with
relative-error weighting across the full 0 <= r <= 14.1 bohr grid
(including the r = 0 nuclear cusp, emphasized valence accuracy over
1.0 <= r <= 6.5 bohr, and tail control beyond 8 bohr; p = 2 shell
terms are restricted to zeta >= 0.05 bohr so every element has
rho(0) > 0 and drho/dr <= 0 everywhere), and renormalized so each
element integrates to exactly Z electrons.

Requires PySCF and SciPy (development only; neither is a runtime
dependency of the plugin).  PySCF is Apache-2.0 licensed:
Sun et al., J. Chem. Phys. 153, 024109 (2020);
WIREs Comput. Mol. Sci. 8, e1340 (2018).
Method/basis references: B3LYP, Becke, J. Chem. Phys. 98, 5648
(1993); Lee, Yang & Parr, Phys. Rev. B 37, 785 (1988);
cc-pVQZ, Dunning, J. Chem. Phys. 90, 1007-1023 (1989);
SARC-DKH, Pantazis, Chen, Craciun, Garcia & Neese, J. Chem. Theory Comput. 8, 1033-1045 (2012); ANO-RCC, Roos, Lindh, Malmqvist, Veryazov & Widmark, J. Phys.
Chem. A 109, 6575-6579 (2005) and J. Phys. Chem. A 112,
11431-11435 (2008); SFX2C-1e, Liu & Peng, J. Chem. Phys. 131,
031104 (2009).  Recipe source: Multiwfn manual section 6.3,
http://sobereva.com/multiwfn/manual/sec-6-3-detail-of-built-in-atomic-densities/

Usage: python scripts/generate_free_atom_densities.py [Z ...] > table.py
then paste the output into _FREE_ATOM_TERMS in promolecular.py.
Set FREE_ATOM_RAW_DIR to also store per-element raw radial densities
(r in bohr, rho in e/bohr^3); the combined raw data shipped in
scripts/free_atom_radial_densities.npz can be refitted without PySCF:
python scripts/generate_free_atom_densities.py --refit [Z ...]
With no arguments all Z = 1..103 are generated; per-element method
and convergence are reported on stderr.
"""

import os
import sys

import numpy as np
from scipy.optimize import nnls

SYMBOLS = [
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
]
# Ground-state 2S values.
SPINS = [
    1,
    0,
    1,
    0,
    1,
    2,
    3,
    2,
    1,
    0,
    1,
    0,
    1,
    2,
    3,
    2,
    1,
    0,
    1,
    0,
    1,
    2,
    3,
    6,
    5,
    4,
    3,
    2,
    1,
    0,
    1,
    2,
    3,
    2,
    1,
    0,
    1,
    0,
    1,
    2,
    5,
    6,
    5,
    4,
    3,
    0,
    1,
    0,
    1,
    2,
    3,
    2,
    1,
    0,
    1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    5,
    4,
    3,
    2,
    1,
    0,
    1,
    2,
    3,
    4,
    5,
    4,
    3,
    2,
    1,
    0,
    1,
    2,
    3,
    2,
    1,
    0,
    1,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    5,
    4,
    3,
    2,
    1,
    0,
    1,
]
#: (d, f) electrons, beside s^2, of ground states that an SCF without control of
#: the occupations misses: with the same 2S it ends in an excited state, d^(k+1)
#: s^1 or, for Y, a mixture with s^2 p^1. These atoms are calculated in SO(3)
#: symmetry with fixed occupations.
GROUND_STATES = {
    25: (5, 0),
    26: (6, 0),
    27: (7, 0),
    28: (8, 0),
    39: (1, 0),
    43: (5, 0),
    75: (5, 0),
    76: (6, 0),
    77: (7, 0),
    93: (1, 4),
}
#: Real d orbitals for n electrons of one spin. d^2 (e_g) and d^3 (t_2g) are pure
#: F terms this way.
D_ORBITALS = {
    0: (),
    1: ("d+0",),
    2: ("d+0", "d+2"),
    3: ("d-2", "d-1", "d+1"),
    5: ("d-2", "d-1", "d+0", "d+1", "d+2"),
}
#: Decay lengths (bohr) for p=0 cusp terms (down to Z=103 1s core) and
#: p=2 shell terms (zeta >= 0.05 bohr to keep drho/dr <= 0 near the nucleus).
ZETAS_P0 = np.geomspace(0.002, 1.5, 48)
ZETAS_P2 = np.geomspace(0.05, 1.2, 30)
TRANSITION_METALS = set(range(21, 31)) | set(range(39, 49)) | set(range(72, 81))
LANTHANIDES_ACTINIDES = set(range(57, 72)) | set(range(89, 104))


def recipe(z):
    """(method label, basis, xc or None for HF, relativistic) for element z."""
    if z <= 18:
        return "UB3LYP/cc-pVQZ", "cc-pvqz", "b3lyp", False
    if z in (92, 93):  # U, Np: ROHF in the manual
        return "ROHF/SARC-DKH+SFX2C-1e", "sarc-dkh", "rohf", True
    if z in LANTHANIDES_ACTINIDES:
        return "UB3LYP/SARC-DKH+SFX2C-1e", "sarc-dkh", "b3lyp", True
    if z in TRANSITION_METALS:
        return "UHF/ANO-RCC+SFX2C-1e", "ano-rcc", None, True
    return "UB3LYP/ANO-RCC+SFX2C-1e", "ano-rcc", "b3lyp", True


def ground_state_occupations(z):
    """{irrep: (alpha, beta)} of the ground state of an atom in GROUND_STATES."""
    # doubly occupied s, p, d, f shells below the valence s shell
    if z < 37:
        s, p, d, f = 3, 2, 0, 0
    elif z < 55:
        s, p, d, f = 4, 3, 1, 0
    elif z < 87:
        s, p, d, f = 5, 4, 2, 1
    else:
        s, p, d, f = 6, 5, 3, 1
    n_d, n_f = GROUND_STATES[z]
    alpha = D_ORBITALS[min(n_d, 5)]
    beta = D_ORBITALS[max(n_d - 5, 0)]
    occupations = {"s+0": (s + 1, s + 1)}
    occupations.update({f"p{m:+d}": (p, p) for m in range(-1, 2)})
    for m in range(-2, 3):
        name = f"d{m:+d}"
        occupations[name] = (d + (name in alpha), d + (name in beta))
    occupations.update({f"f{m:+d}": (f + (m < n_f - 3), f) for m in range(-3, 4)})
    return {name: pair for name, pair in occupations.items() if sum(pair)}


def check_populations(z, mol, dm):
    """Refuse a density that does not have the s, p, d, f electrons of GROUND_STATES."""
    wanted = dict.fromkeys("spdf", 0)
    for name, pair in ground_state_occupations(z).items():
        wanted[name[0]] += sum(pair)
    population = np.einsum("ij,ji->i", dm, mol.intor("int1e_ovlp"))
    found = dict.fromkeys("spdf", 0.0)
    first = 0
    for shell in range(mol.nbas):
        angular = mol.bas_angular(shell)
        last = first + mol.bas_nctr(shell) * (2 * angular + 1)
        if angular < 4:
            found["spdf"[angular]] += float(population[first:last].sum())
        first = last
    if any(abs(found[k] - wanted[k]) > 0.05 for k in wanted):
        raise RuntimeError(f"Z={z}: s, p, d, f electrons {found}, expected {wanted}")


def radial_density(z, sym, spin):
    from pyscf import dft, gto, scf
    from pyscf.dft.LebedevGrid import MakeAngularGrid_302
    from pyscf.x2c.sfx2c1e import sfx2c1e

    label, basis, xc, relativistic = recipe(z)
    mol = gto.M(
        atom=f"{sym} 0 0 0",
        basis=basis,
        spin=spin,
        verbose=0,
        symmetry="SO3" if z in GROUND_STATES else False,
    )
    if xc == "rohf":
        mf = scf.ROHF(mol)
    elif xc:
        mf = dft.UKS(mol)
        mf.xc = xc
        mf.grids.level = 3
    else:
        mf = scf.UHF(mol)
    if relativistic:
        mf = sfx2c1e(mf)
    if z in GROUND_STATES:
        mf.irrep_nelec = ground_state_occupations(z)
    mf.max_cycle = 300
    mf.conv_tol = 1e-8
    mf.kernel()
    if not mf.converged:  # retry stubborn open shells with level shifting
        mf.level_shift = 0.5
        mf.kernel(mf.make_rdm1())
    if not mf.converged:  # second-order SCF (Newton-Raphson)
        mf = mf.newton()
        mf.max_cycle = 100
        mf.kernel(mf.make_rdm1())
    if (
        not mf.converged
    ):  # fractional-occupation Fermi smearing for near-degenerate f shells
        mf = scf.addons.smearing_(mf, sigma=0.01, method="fermi")
        mf.max_cycle = 200
        mf.kernel(mf.make_rdm1())
    if not mf.converged:
        raise RuntimeError(f"Atomic SCF did not converge for {sym} ({label})")
    dm = mf.make_rdm1()
    if isinstance(dm, np.ndarray) and dm.ndim == 3:
        dm = dm[0] + dm[1]
    if z in GROUND_STATES:
        check_populations(z, mol, np.asarray(dm))
    rs = np.concatenate([[0.0], np.logspace(-2.5, 1.15, 260)])
    ang = MakeAngularGrid_302()  # xyz + weights summing to 1 (angular average)
    rho = np.empty_like(rs)
    rho[0] = 0.0
    for i, r in enumerate(rs[1:], start=1):
        pts = r * ang[:, :3]
        ao = mol.eval_gto("GTOval_sph", pts)
        rho[i] = np.sum(ang[:, 3] * np.einsum("pi,ij,pj->p", ao, dm, ao))
    ao0 = mol.eval_gto("GTOval_sph", np.zeros((1, 3)))
    rho[0] = float(np.einsum("pi,ij,pj->p", ao0, dm, ao0)[0])
    print(
        f"# {sym} Z={z} {label} spin={spin} E={mf.e_tot:.10f} converged",
        file=sys.stderr,
    )
    raw_dir = os.environ.get("FREE_ATOM_RAW_DIR")
    if raw_dir:
        os.makedirs(raw_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(raw_dir, f"{z:03d}_{sym}.npz"),
            r=rs,
            rho=rho,
            method=label,
            spin=spin,
            energy=mf.e_tot,
        )
    return rs, rho


def fit_terms(z, rs, rho):
    design = np.hstack(
        [
            np.exp(-rs[:, None] / ZETAS_P0[None, :]),
            (rs**2)[:, None] * np.exp(-rs[:, None] / ZETAS_P2[None, :]),
        ]
    )
    base = 1.0 / (rho + 1e-6)
    mult = np.where((rs >= 1.0) & (rs <= 6.5), 4.0, 1.0)
    weight = np.where(rs > 8.0, 0.5 / (rho + 1e-8), base * mult)
    coef, _ = nnls(design * weight[:, None], rho * weight, maxiter=20000)
    n0 = len(ZETAS_P0)
    terms = []
    for i, c in enumerate(coef):
        if c <= 0:
            continue
        if i < n0:
            terms.append((0, float(c), float(ZETAS_P0[i])))
        else:
            terms.append((2, float(c), float(ZETAS_P2[i - n0])))
    integral = sum(
        4.0 * np.pi * c * (2.0 * zeta**3 if p == 0 else 24.0 * zeta**5)
        for p, c, zeta in terms
    )
    scale = z / integral
    return [(p, c * scale, zeta) for p, c, zeta in terms]


def main(argv):
    # --refit [raw.npz] [Z ...]: refit from stored raw radial densities
    # (scripts/free_atom_radial_densities.npz: shared r grid in bohr,
    # rho_Z<z> in e/bohr^3, method_Z<z> label) without rerunning PySCF.
    refit = None
    if argv and argv[0] == "--refit":
        argv = argv[1:]
        path = "scripts/free_atom_radial_densities.npz"
        if argv and not argv[0].isdigit():
            path, argv = argv[0], argv[1:]
        refit = np.load(path)
    wanted = [int(a) for a in argv] or list(range(1, 104))
    for z in wanted:
        sym, spin = SYMBOLS[z - 1], SPINS[z - 1]
        if refit is not None:
            rs, rho = refit["r"], refit[f"rho_Z{z}"]
        else:
            rs, rho = radial_density(z, sym, spin)
        terms = fit_terms(z, rs, rho)
        print(f"    {z}: (  # {sym}")
        for power, c, zeta in terms:
            print(f"        ({power}, {c:.11g}, {zeta:.11g}),")
        print("    ),")


if __name__ == "__main__":
    main(sys.argv[1:])
