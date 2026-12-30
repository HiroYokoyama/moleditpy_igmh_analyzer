# Free-atom densities: state and how to resume

Computed independently with PySCF following the recipe published in
the Multiwfn manual, section 6.3 (definition/recipe only; no
Multiwfn source code or atomic density table was read or copied).
See `generate_free_atom_densities.py` for the exact recipe,
substitutions (ANO-RCC for UGBS, SFX2C-1e for DKH2), and citations.

## Done

Z = 1–103 (H through Lr, all 103 elements including the full lanthanide
and actinide series). The radial densities (shared `r` grid in bohr,
`rho_Z<z>` in e/bohr^3, plus method/spin/energy per element) are in
`igmh_analyzer/free_atom_densities.npz`. The plugin uses them as they
are, with a cubic spline of ln(rho). Up to version 0.1.8 it used an
analytic fit to them.

Mn, Fe, Co, Ni, Y, Tc, Ce, Hf, W, Re, Os, Ir and Np are calculated with the
occupations of their ground states (`GROUND_STATES` in the script). The
total spin alone let the SCF stop in an excited state, for example
3d7 4s1 instead of 3d6 4s2 for Fe, 0.124 Eh higher, or, for Ce, Hf and
W, in a mixture of configurations.

La is not fixed. The script starts its SCF from several densities and
takes the lowest solution (6s 1.69, 5d 1.31). The first one (6s 1.95,
5d 1.05), used up to version 0.1.9, is 0.0041 Eh higher.
See "La, Ce and Th" in `tests/README.md`.

## Superheavy elements (Z > 103)

Elements Z = 104–118 (Rf–Og) do not have bundled `ANO-RCC` or `SARC-DKH`
basis sets in PySCF and use the documented two-shell Slater fallback in
`promolecular.py`.

## Regenerate from scratch

Requires PySCF. Per element (parallelize freely; each element is
independent):

    OMP_NUM_THREADS=2 \
      python scripts/generate_free_atom_densities.py raw_parts [Z ...]

Then put them into `igmh_analyzer/free_atom_densities.npz`:

    python scripts/generate_free_atom_densities.py --merge raw_parts

## Validation so far

Water dimer fixture vs Multiwfn 3.8(dev), update of 8 December 2024,
identical grid (origin (-6,-3,-3) bohr, spacing 0.25 bohr, 49x25x25,
fragments 1-3 / 4-6): delta-g_inter integral 0.0812 vs 0.0812,
max 0.0349 vs 0.0349; delta-g_total integral 1.7198 vs 1.7198, both
with correlation 1.00000; sign(lambda2)rho the same to the
digits of the cube file. More molecules are in `tests/README.md`.
