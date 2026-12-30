# Free-atom densities: state and how to resume

Computed independently with PySCF following the recipe published in
the Multiwfn manual, section 6.3 (definition/recipe only; no
Multiwfn source code or atomic density table was read or copied).
See `generate_free_atom_densities.py` for the exact recipe,
substitutions (ANO-RCC for UGBS, SFX2C-1e for DKH2), and citations.

## Done

Z = 1–103 (H through Lr, all 103 elements including the full lanthanide
and actinide series). Fitted coefficients are in
`igmh_analyzer/promolecular.py`; raw radial densities (shared `r`
grid in bohr, `rho_Z<z>` in e/bohr^3, plus method/spin/energy per
element) are in `free_atom_radial_densities.npz` beside this file
and can be refitted without PySCF:

    python scripts/generate_free_atom_densities.py --refit [Z ...]

Mn, Fe, Co, Ni, Y, Tc, Re, Os, Ir and Np are calculated with the
occupations of their ground states (`GROUND_STATES` in the script). The
total spin alone let the SCF stop in an excited state, for example
3d7 4s1 instead of 3d6 4s2 for Fe, 0.124 Eh higher.

## Superheavy elements (Z > 103)

Elements Z = 104–118 (Rf–Og) do not have bundled `ANO-RCC` or `SARC-DKH`
basis sets in PySCF and use the documented two-shell Slater fallback in
`promolecular.py`.

## Regenerate from scratch

Requires PySCF and SciPy. Per element (parallelize freely; each
element is independent):

    FREE_ATOM_RAW_DIR=raw_parts OMP_NUM_THREADS=2 \
      python scripts/generate_free_atom_densities.py [Z ...]

Then merge `raw_parts/*.npz` into `free_atom_radial_densities.npz` and
run `--refit` to regenerate `_FREE_ATOM_TERMS` in
`igmh_analyzer/promolecular.py`.

## Validation so far

Water dimer fixture vs Multiwfn 3.8(dev), update of 8 December 2024,
identical grid (origin (-6,-3,-3) bohr, spacing 0.25 bohr, 49x25x25,
fragments 1-3 / 4-6): delta-g_inter integral 0.0811 vs 0.0812,
max 0.0346 vs 0.0349, correlation 0.99966; delta-g_total integral
1.708 vs 1.720, correlation 0.99992; sign(lambda2)rho the same to the
digits of the cube file. More molecules are in `tests/README.md`.
