# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules (water,
its dimer, and benzene) made with ORCA 6.1.1:

| Files | Origin |
|---|---|
| `*.wfn` | written by `orca_2aim` from the converged orbitals |
| `water_dimer.out` | output of the same job, passed through `sanitize_orca_output.py` |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests verify Hirshfeld weights (Σ w_i = 1) and their analytical
gradients against finite differences, automatic fragment partitioning, δg_total ≥ δg_inter,
and atomic contribution sum rules (Σ % = 100%). None of them needs or contains
output of Multiwfn.

## Notice: comparison with Multiwfn

The underlying electron density, gradient, and sign(λ₂)ρ evaluated from
`water_dimer.wfn` (RHF/6-311++G(d,p)) match Multiwfn 3.8(dev), update of 8 December 2024,
within 5 × 10⁻¹² a.u. No code, data table, or other material of Multiwfn is included in
or distributed with this plugin, and its author has not reviewed or endorsed it.
Multiwfn output was used only as a validation reference, never as a source of
parameters.

The δg definitions follow Lu & Chen (2022) scalar gradient-magnitude sums,
with the atomic gradient in the published special minus-sign form
∇ρᵢᴴ := wᵢ∇ρ − ρ∇wᵢ (erratum, ChemRxiv 2022,
doi:10.26434/chemrxiv-2022-g1m34; Multiwfn manual sec. 3.23.6). This is a
defined descriptor, not the product-rule gradient of wᵢρ, and the sum
rule Σᵢ∇ρᵢᴴ = ∇ρ still holds.
Hirshfeld weights use spherically averaged free-atom densities for
H–Lr (Z = 1–103, all 103 elements through the full actinide series)
computed independently for this plugin with PySCF, following the recipe
published in the Multiwfn manual, section 6.3 (main group Z ≤ 18:
UB3LYP/cc-pVQZ; main group Z > 18: UB3LYP/ANO-RCC; transition
metals: UHF/ANO-RCC in place of the unavailable UGBS; lanthanides 57–71
and actinides 89–103: UB3LYP/SARC-DKH, with U and Np at ROHF/SARC-DKH;
scalar relativistic SFX2C-1e for Z > 18 in place of DKH2). Only that
published recipe was followed: no Multiwfn source code or atomic
density table was read or copied. The raw radial densities are in
`scripts/free_atom_radial_densities.npz` (shared r grid in bohr,
rho_Z<z> in e/bohr^3, with method/spin/energy per element) and can
be refitted without PySCF via
`scripts/generate_free_atom_densities.py --refit`. A documented
two-shell fallback is used for superheavy elements Z > 103
(see `scripts/FREE_ATOM_DENSITIES.md`).

Quantitative check against Multiwfn binary output on identical cube grids across nine molecules spanning main-group, open-shell, ECP+EDF, 5d transition-metal, 4f lanthanide, and 5f actinide systems:

| Molecule / fragments | Grid (spacing, bohr) | δg_inter integral (plugin / Multiwfn) | Rel. diff | δg_inter corr | δg_total corr |
|---|---|---:|---:|---:|---:|
| `water_dimer.wfn` (`1-3` / `4-6`, RHF/6-311++G(d,p)) | 49×25×25 (0.250) | 0.0809 / 0.0812 | 0.37% | 0.99991 | 0.99999 |
| `benzene.wfn` (`1-3,7-9` / `4-6,10-12`, C, H) | 78×71×24 (0.173) | 4.1582 / 4.1741 | 0.38% | 0.99996 | 0.99996 |
| `cubane.wfn` (`1-4,9-12` / `5-8,13-16`, C, H) | 51×51×51 (0.187) | 2.8699 / 2.8804 | 0.36% | 0.99996 | 0.99995 |
| `hcl.wfn` (`1` / `2`, H, Cl Z=17) | 44×44×69 (0.094) | 0.4752 / 0.4813 | 1.28% | 0.99895 | 0.99895 |
| `ch2_triplet.wfn` (`1` / `2-3`, open-shell triplet) | 39×74×46 (0.106) | 0.8873 / 0.8883 | 0.11% | 0.99821 | 0.99823 |
| `gaussian_hi_lanl2dz.wfx` (`1` / `2`, I Z=53, ECP+EDF) | 42×42×74 (0.097) | 0.3504 / 0.3567 | 1.76% | 0.99925 | 0.99925 |
| `AuCl···NH3` (`1-2` / `3-6`, Au Z=79, PBE/SARC-DKH+def2-SVP) | 40×43×78 (0.170) | 0.4281 / 0.4252 | 0.68% | 0.99989 | 0.99992 |
| `CeF4···H2O` (`1-5` / `6-8`, Ce Z=58, PBE/SARC-DKH+def2-SVP) | 53×44×57 (0.196) | 0.1465 / 0.1478 | 0.86% | 0.99908 | 0.99933 |
| `UO2F2···H2O` (`1-5` / `6-8`, U Z=92, PBE/SARC-DKH+def2-SVP) | 53×50×50 (0.219) | 0.1923 / 0.1934 | 0.55% | 0.99854 | 0.99972 |

Across all nine test systems — including 5d transition-metal (Au), 4f lanthanide (Ce), 5f actinide (U), open-shell (CH₂), and ECP+EDF (HI) wavefunctions — δg_inter agrees with Multiwfn within 0.1–1.8% in integral (0.37% for water dimer; 0.55–0.86% for the Au, Ce, and U complexes) with correlations 0.9982–0.99996, and sign(λ₂)ρ integrals agree to 5–6 significant figures (e.g. -18.562879 vs -18.562874 for water dimer). No parameters were fitted to Multiwfn output, which was used only as a validation reference. (Earlier spherically averaged RHF densities gave a δg_inter integral about 12% low, and the product-rule plus sign instead of the erratum minus sign gave 0.184 / 0.0238 / 0.649 on the same water-dimer grid.)

Multiwfn and the IGMH method ask to be cited wherever they are used:

- T. Lu, Q. Chen, *J. Comput. Chem.* **43**, 539–555 (2022),
  [doi:10.1002/jcc.26812](https://doi.org/10.1002/jcc.26812);
  erratum, ChemRxiv (2022),
  [doi:10.26434/chemrxiv-2022-g1m34](https://doi.org/10.26434/chemrxiv-2022-g1m34)
- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
