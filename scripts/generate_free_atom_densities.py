"""Regenerate igmh_analyzer/free_atom_densities.npz, the radial free-atom densities.

Provenance: the densities are computed here, not copied from any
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

Requires PySCF (development only, not a runtime dependency of the
plugin).  PySCF is Apache-2.0 licensed:
Sun et al., J. Chem. Phys. 153, 024109 (2020);
WIREs Comput. Mol. Sci. 8, e1340 (2018).
Method/basis references: B3LYP, Becke, J. Chem. Phys. 98, 5648
(1993); Lee, Yang & Parr, Phys. Rev. B 37, 785 (1988);
cc-pVQZ, Dunning, J. Chem. Phys. 90, 1007-1023 (1989);
SARC-DKH, Pantazis & Neese, J. Chem. Theory Comput. 5, 2229-2238
(2009) (lanthanides) and 7, 677-684 (2011) (actinides); ANO-RCC,
Roos, Veryazov & Widmark, Theor. Chem. Acc. 111, 345-351 (2004)
(groups 1 and 2), Roos, Lindh, Malmqvist, Veryazov & Widmark,
J. Phys. Chem. A 108, 2851-2858 (2004) (other main-group elements)
and 109, 6575-6579 (2005) (transition metals); SFX2C-1e, Liu & Peng, J. Chem. Phys. 131,
031104 (2009).  Recipe source: Multiwfn manual section 6.3,
http://sobereva.com/multiwfn/manual/sec-6-3-detail-of-built-in-atomic-densities/

Usage, one element independent of the others:
python scripts/generate_free_atom_densities.py raw_parts [Z ...]
python scripts/generate_free_atom_densities.py --merge raw_parts
The first command calculates the elements (without numbers all of
Z = 1..103) and writes one file each to the folder raw_parts; method and
energy are reported on stderr. The second one puts them into
igmh_analyzer/free_atom_densities.npz (r in bohr, rho in e/bohr^3).
"""

import os
import sys

import numpy as np

DENSITIES = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "igmh_analyzer",
    "free_atom_densities.npz",
)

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
#: s^1 or, for Y, a mixture with s^2 p^1. For Ce, Hf and W it ends in a mixture of
#: configurations, for example 4f^1.4 5d^0.6 for Ce. These atoms are calculated in
#: SO(3) symmetry with fixed occupations.
GROUND_STATES = {
    25: (5, 0),
    26: (6, 0),
    27: (7, 0),
    28: (8, 0),
    39: (1, 0),
    43: (5, 0),
    58: (1, 1),
    72: (2, 0),
    74: (4, 0),
    75: (5, 0),
    76: (6, 0),
    77: (7, 0),
    93: (1, 4),
}
#: Number of further SCF runs from mixed orbitals, of which the lowest solution is
#: used. The first SCF of La ends in a state (6s 1.95, 5d 1.05) 0.0041 Eh above
#: the lowest one (6s 1.69, 5d 1.31).
FURTHER_STARTS = {57: 4}
#: Real d orbitals for n electrons of one spin. d^2 (e_g) and d^3 (t_2g) are pure
#: F terms this way.
D_ORBITALS = {
    0: (),
    1: ("d+0",),
    2: ("d+0", "d+2"),
    3: ("d-2", "d-1", "d+1"),
    4: ("d-2", "d-1", "d+1", "d+2"),
    5: ("d-2", "d-1", "d+0", "d+1", "d+2"),
}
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
    elif z < 72:
        s, p, d, f = 5, 4, 2, 0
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


def lowest_solution(mf, starts):
    """Density of the lowest of the converged *mf* and *starts* further SCF runs.

    Each of them starts with the three outermost occupied orbitals of both spins
    mixed with the nine next ones. *mf* gets the energy of the lowest solution.
    """
    dm, energy = mf.make_rdm1(), mf.e_tot
    orbitals, occupations = np.array(mf.mo_coeff), np.array(mf.mo_occ)
    for seed in range(1, starts + 1):
        rng = np.random.default_rng(seed)
        start = []
        for coefficients, occupied in zip(orbitals, occupations):
            count = int(occupied.sum())
            block = slice(count - 3, count + 9)
            angles = rng.normal(scale=0.4, size=(12, 12))
            angles -= angles.T
            unit = np.eye(12)
            mixed = coefficients.copy()
            mixed[:, block] = mixed[:, block] @ np.linalg.solve(
                unit + angles, unit - angles
            )
            start.append(mixed[:, :count] @ mixed[:, :count].T)
        mf.kernel(np.array(start))
        print(f"#   start {seed}: E={mf.e_tot:.10f}", mf.converged, file=sys.stderr)
        if mf.converged and mf.e_tot < energy - 1e-6:
            dm, energy = mf.make_rdm1(), mf.e_tot
    mf.e_tot = energy
    return dm


def radial_density(z, sym, spin, folder):
    """Calculate one atom and write its density to *folder*."""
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
    dm = lowest_solution(mf, FURTHER_STARTS.get(z, 0))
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
    os.makedirs(folder, exist_ok=True)
    np.savez_compressed(
        os.path.join(folder, f"{z:03d}_{sym}.npz"),
        r=rs,
        rho=rho,
        method=label,
        spin=spin,
        energy=mf.e_tot,
    )


def merge(folder):
    """Replace the elements of DENSITIES that *folder* holds."""
    with np.load(DENSITIES) as stored:
        table = {name: stored[name] for name in stored.files}
    for name in sorted(os.listdir(folder)):
        z = int(name.split("_")[0])
        with np.load(os.path.join(folder, name)) as part:
            if not np.array_equal(part["r"], table["r"]):
                raise ValueError(f"{name}: another radial grid")
            for key in ("rho", "method", "spin", "energy"):
                table[f"{key}_Z{z}"] = part[key]
    np.savez_compressed(DENSITIES, **table)


def main(argv):
    if len(argv) == 2 and argv[0] == "--merge":
        merge(argv[1])
        return
    if not argv or argv[0].startswith("-") or argv[0].isdigit():
        sys.exit(
            "usage: generate_free_atom_densities.py FOLDER [Z ...] | --merge FOLDER"
        )
    for z in [int(a) for a in argv[1:]] or range(1, 104):
        radial_density(z, SYMBOLS[z - 1], SPINS[z - 1], argv[0])


if __name__ == "__main__":
    main(sys.argv[1:])
