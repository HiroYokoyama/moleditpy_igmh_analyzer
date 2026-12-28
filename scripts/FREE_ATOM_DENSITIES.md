# Free-atom densities: state and how to resume

Computed independently with PySCF following the recipe published in
the Multiwfn manual, section 6.3 (definition/recipe only; no
Multiwfn source code or atomic density table was read or copied).
See `generate_free_atom_densities.py` for the exact recipe,
substitutions (ANO-RCC for UGBS, SFX2C-1e for DKH2), and citations.

## Done

Z = 1–57, 60–66, 81, 87 and 88 (67 elements). Fitted coefficients are in
`igmh_analyzer/promolecular.py`; raw radial densities (shared `r`
grid in bohr, `rho_Z<z>` in e/bohr^3, plus method/spin/energy per
element) are in `free_atom_radial_densities.npz` beside this file
and can be refitted without PySCF:

    python scripts/generate_free_atom_densities.py --refit [Z ...]

## Remaining

Z = 58, 59 (Ce, Pr — SCF very slow), 67–80 (Ho–Hg), 82–86
(Pb–Rn) and 89–94 (Ac–Pu). Note: a 300 s per-element timeout was
hit for Er (68) and Os (76); heavy-element SCFs take roughly
3–5+ min each on this machine, so budget accordingly.
These currently use the documented two-shell Slater fallback in
`promolecular.py`.

## Resume

Requires PySCF and SciPy. Per element (parallelize freely; each
element is independent, roughly 1–5 min, lanthanides/actinides
slower):

    FREE_ATOM_RAW_DIR=raw_parts OMP_NUM_THREADS=1 \
      python scripts/generate_free_atom_densities.py 58 59 67 68 69 70 71 \
        72 73 74 75 76 77 78 79 80 82 83 84 85 86 89 90 91 92 93 94

Then merge the new `raw_parts/*.npz` into
`free_atom_radial_densities.npz`, paste the printed coefficient
blocks into `_FREE_ATOM_TERMS` in `igmh_analyzer/promolecular.py`,
and update the element ranges in that file, `README.md`, and
`tests/README.md`.

## Validation so far

Water dimer fixture vs Multiwfn 2026.12.26 binary output, identical
grid (origin (-6,-3,-3) bohr, spacing 0.25 bohr, 49x25x25,
fragments 1-3 / 4-6): delta-g_inter integral 0.0809 vs 0.0812,
max 0.0345 vs 0.0349, correlation 0.99991; delta-g_total integral
1.718 vs 1.720, correlation 0.99999; sign(lambda2)rho exact.
