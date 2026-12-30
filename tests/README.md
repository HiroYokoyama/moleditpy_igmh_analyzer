# Test data and notices

## Sample outputs

The files in `sample_outputs/` come from calculations of small textbook molecules:

| Files | Origin |
|---|---|
| `benzene.wfn`, `h2o_631gd.wfn`, `water_dimer.wfn` | ORCA 6.1.1, written by `orca_2aim` from the converged orbitals |
| `h2o_mp2.wfn`, `gaussian_hi_lanl2dz.wfx` | Gaussian 16 |
| `gamess_bih3_sbkjc.wfn` | GAMESS |
| `water_dimer.out` | output of the ORCA job, passed through `sanitize_orca_output.py` |

`test_fixture_privacy.py` checks that they name no user, machine or path.

The automated tests verify Hirshfeld weights (Σ w_i = 1) and their analytical
gradients against finite differences, automatic fragment partitioning, δg_total ≥ δg_inter,
and atomic contribution sum rules (Σ % = 100%). `test_metal_complexes.py` and
`test_multiwfn_reference.py` hold single numbers printed by, or summed from the output of, Multiwfn;
no test needs Multiwfn itself.

## Metal complexes

`metal_complexes/` holds compressed `.wfn` files of ten common complexes in idealized
geometries, one for each element whose free-atom density is calculated with the occupations of its
ground state. They were made with ORCA 6.1.1 and `orca_2aim`: PBE0/def2-SVP for the Mn, Fe
and Ni complexes, and PBE with DKH and DKH-def2-SVP for the others, with SARC-DKH-TZVP on Y, Tc, Re,
Os, Ir and Np. `reference.json` holds, for every third point of the grid that Multiwfn chose, the sums
of its δg_inter and δg_total times the volume per point.

## Notice: comparison with Multiwfn

No code, data table, or other material of Multiwfn is included in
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

### Settings

Multiwfn 3.8(dev), update of 8 December 2024, main function 20, option 11, with its low-quality grid. The
plugin was evaluated on the same points. Integrals are sums times the volume per point, in a.u., without points
within 0.05 bohr of a nucleus. "Diff." is the relative difference of the plugin in %, and "corr." the correlation of
δg_inter over the grid. These are the numbers of the present densities; earlier versions of this file held some from an older fit.

### Fields and fragments

| Molecule | Level | Fragments | Grid | δg_inter (plugin / Multiwfn) | Diff. | Corr. | δg_intra (plugin / Multiwfn) | Diff. |
|---|---|---|---|---:|---:|---:|---:|---:|
| Water dimer | RHF/6-311++G(d,p) | 1-3; 4-6 | 71×41×46 | 0.0827 / 0.0828 | −0.14 | 0.99955 | 1.6233 / 1.6353 | −0.74 |
| Benzene | RHF/6-31G(d) | 1-3,7-9; 4-6,10-12 | 78×71×24 | 4.1700 / 4.1741 | −0.10 | 0.99985 | 4.2735 / 4.2769 | −0.08 |
| Cubane | RHF/6-31G(d) | 1-4,9-12; 5-8,13-16 | 51×51×51 | 2.8611 / 2.8804 | −0.67 | 0.99994 | 9.6848 / 9.7116 | −0.28 |
| HCl | RHF/def2-TZVP | 1; 2 | 44×44×69 | 0.4759 / 0.4813 | −1.13 | 0.99906 | 0 / 0 | – |
| Li₂ | RHF/6-311G(d) | 1; 2 | 39×39×87 | 0.1132 / 0.1102 | +2.70 | 0.99533 | 0 / 0 | – |
| CH₂, triplet | UHF/6-31G(d) | 1; 2-3 | 39×74×46 | 0.8891 / 0.8879 | +0.13 | 0.99981 | 0.0657 / 0.0665 | −1.28 |
| CH₃, doublet | UB3LYP/6-31G(d) | 1; 2-4 | 60×64×35 | 1.2102 / 1.2085 | +0.14 | 0.99980 | 0.2087 / 0.2107 | −0.93 |
| Water | MP2/6-311++G(d,p) | 1; 2-3 | 39×67×50 | 0.7127 / 0.7189 | −0.87 | 0.99991 | 0.0839 / 0.0839 | −0.02 |
| Ozone | MP2/6-311++G(d,p) | 1; 2; 3 | 37×74×48 | 1.6483 / 1.6610 | −0.76 | 0.99996 | 0 / 0 | – |
| HI, ECP with core density | B3LYP/def2-SVP | 1; 2 | 42×42×74 | 0.4179 / 0.4194 | −0.36 | 0.99977 | 0 / 0 | – |
| HI, ECP with core density | B3LYP/LANL2DZ | 1; 2 | 42×42×74 | 0.3549 / 0.3566 | −0.49 | 0.99977 | 0 / 0 | – |
| CH₂O⁺, doublet | UB3LYP/6-31+G(d) | 1,3,4; 2 | 34×63×62 | 0.9968 / 0.9956 | +0.12 | 0.99964 | 0.9030 / 0.9042 | −0.13 |
| Water dimer | RHF/6-311++G(d,p) | 1,2; 3; 4-6 | 71×41×46 | 0.4943 / 0.4973 | −0.61 | 0.99988 | 1.2117 / 1.2208 | −0.75 |
| Cubane | RHF/6-31G(d) | 1-4; 5-8; 9-16 | 51×51×51 | 4.3348 / 4.3615 | −0.61 | 0.99994 | 8.2111 / 8.2304 | −0.24 |
| Ferrocene | PBE0/def2-SVP | 1; 2-6,12-16; 7-11,17-21 | 53×55×46 | 6.6349 / 6.6459 | −0.16 | 0.99983 | 9.6588 / 9.6887 | −0.31 |
| [Co(CN)₆]³⁻ | PBE/DKH-def2-SVP | Co and each CN | 51×51×51 | 3.1587 / 3.1820 | −0.73 | 0.99984 | 7.6768 / 7.6230 | +0.71 |
| Water dimer | RHF/6-311++G(d,p) | 1,3; 4,5 | 71×41×46 | 0.0767 / 0.0766 | +0.07 | 0.99952 | other definition | – |
| [Mn(H₂O)₆]²⁺, sextet | PBE0/def2-SVP | 1; 2-4; 5-7 | 51×51×51 | 0.3612 / 0.3643 | −0.85 | 0.99980 | other definition | – |
| HI, ECP, no core density | B3LYP/LANL2DZ | 1; 2 | 42×42×74 | 0.4114 / 0.4144 | −0.73 | 0.99970 | 0 / 0 | – |
| BiH₃, ECP, no core density | RHF/SBKJC | 1; 2-4 | 55×59×41 | 1.0511 / 1.0580 | −0.66 | 0.99982 | 0.0833 / 0.0837 | −0.42 |

- **sign(λ₂)ρ** agrees within a relative 6 × 10⁻⁴ (the rounding of the values and coordinates in the cube
  files) wherever ρ > 10⁻⁴ a.u. For the compounds in the next two
  tables it is 1.2 × 10⁻³. The sign differs at ten points of all grids; there |λ₂| is below 3 × 10⁻⁶ a.u.,
  which is zero within that rounding.
- **Atoms in no fragment:** Multiwfn leaves them out of δg and δg_intra. This plugin gives δg_total for all atoms,
  and δg_intra is then only a remainder, so only δg_inter can be compared.
- **ECP without core density:** the option of Multiwfn that adds a core density from its library was switched off
  (`isupplyEDF= 0`). With its default, its values are for another density; for HI/LANL2DZ, δg_inter is then
  0.353 instead of 0.414. The plugin shows a warning for such files.
- **README example:** the water dimer on 49×25×25 points with 0.25 bohr spacing gives 0.0811 (plugin) and 0.0812
  (Multiwfn) for δg_inter, 1.708 and 1.720 for δg_total, and a correlation of 0.99966 for δg_inter.

### Metal complexes: metal and ligands

| Complex | Metal | Grid (spacing, bohr) | δg_inter (plugin / Multiwfn) | Diff. | Corr. | δg_intra (plugin / Multiwfn) | Diff. | Corr. of δg_total |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [Mn(H₂O)₆]²⁺ | Mn | 51×51×51 (0.289) | 0.8493 / 0.8569 | −0.88 | 0.99986 | 4.9337 / 4.9660 | −0.65 | 0.99993 |
| Ferrocene | Fe | 53×55×46 (0.229) | 1.6846 / 1.6934 | −0.52 | 0.99992 | 14.6091 / 14.6411 | −0.22 | 0.99985 |
| [Co(CN)₆]³⁻ | Co | 51×51×51 (0.311) | 1.8908 / 1.9030 | −0.64 | 0.99985 | 8.9447 / 8.9020 | +0.48 | 0.99939 |
| Ni(CO)₄ | Ni | 51×51×51 (0.210) | 1.6151 / 1.6266 | −0.71 | 0.99979 | 4.5696 / 4.5481 | +0.47 | 0.99916 |
| YCl₃ | Y | 69×75×26 (0.161) | 0.8321 / 0.8365 | −0.53 | 0.99925 | 0.0357 / 0.0358 | −0.43 | 0.99926 |
| TcO₄⁻ | Tc | 51×51×51 (0.155) | 2.5224 / 2.5302 | −0.31 | 0.99921 | 0.2968 / 0.2946 | +0.75 | 0.99923 |
| ReO₄⁻ | Re | 51×51×51 (0.155) | 2.7663 / 2.7726 | −0.23 | 0.99931 | 0.2800 / 0.2786 | +0.52 | 0.99932 |
| OsO₄ | Os | 51×51×51 (0.155) | 2.8558 / 2.8663 | −0.37 | 0.99947 | 0.2688 / 0.2673 | +0.55 | 0.99948 |
| [IrCl₆]³⁻ | Ir | 51×51×51 (0.258) | 2.1598 / 2.2026 | −1.94 | 0.99996 | 0.9678 / 0.9554 | +1.30 | 0.99993 |
| NpF₆ | Np | 51×51×51 (0.230) | 2.3983 / 2.4330 | −1.42 | 0.99993 | 0.4016 / 0.4003 | +0.33 | 0.99989 |

Up to version 0.1.6 the free-atom densities of these ten metals were those of excited states, and the
difference was up to 8.7%.

### Common compounds from potassium to uranium

35 compounds across the periodic table, with typical bond lengths in idealized geometries; PBE with DKH and
DKH-def2-SVP (SARC-DKH-TZVP on the central atom beyond Kr), ORCA 6.1.1. The fragments are the first-named atom and all
others. The charge is the Hirshfeld charge of that atom, from Multiwfn with its built-in atomic densities, after
its normalization. The last column repeats it with the calculated radial densities of
`scripts/free_atom_radial_densities.npz` instead of the fit that the plugin uses.

| Compound | δg_inter (plugin / Multiwfn) | Diff. | Corr. | δg_intra (plugin / Multiwfn) | Charge (plugin / Multiwfn) | Diff. | Diff. without the fit |
|---|---:|---:|---:|---:|---:|---:|---:|
| KCl | 0.1489 / 0.1495 | −0.44 | 0.99980 | 0 / 0 | +0.612 / +0.606 | +0.005 | −0.002 |
| CaCl₂ | 0.3686 / 0.3703 | −0.47 | 0.99979 | 0.0018 / 0.0018 | +0.808 / +0.783 | +0.025 | −0.001 |
| TiCl₄ | 1.3039 / 1.3188 | −1.13 | 0.99984 | 0.3093 / 0.3020 | +0.469 / +0.435 | +0.035 | −0.002 |
| Cr(CO)₆ | 2.1687 / 2.1745 | −0.26 | 0.99994 | 7.6731 / 7.6366 | +0.318 / +0.330 | −0.012 | 0.000 |
| CuCl | 0.3953 / 0.4017 | −1.59 | 0.99992 | 0 / 0 | +0.323 / +0.326 | −0.003 | 0.000 |
| ZnCl₂ | 0.7423 / 0.7557 | −1.77 | 0.99990 | 0.0088 / 0.0088 | +0.465 / +0.476 | −0.011 | 0.000 |
| GeCl₄ | 1.7227 / 1.7568 | −1.94 | 0.99979 | 0.3287 / 0.3247 | +0.352 / +0.377 | −0.025 | 0.000 |
| SeF₆ | 2.4825 / 2.5236 | −1.63 | 0.99980 | 0.8970 / 0.8860 | +0.722 / +0.775 | −0.053 | 0.000 |
| KBr | 0.1336 / 0.1339 | −0.18 | 0.99981 | 0 / 0 | +0.614 / +0.604 | +0.009 | −0.001 |
| KrF₂ | 0.7771 / 0.7895 | −1.57 | 0.99993 | 0.0026 / 0.0033 | +0.486 / +0.507 | −0.021 | 0.000 |
| SrCl₂ | 0.3787 / 0.3806 | −0.50 | 0.99921 | 0.0011 / 0.0011 | +0.852 / +0.858 | −0.006 | 0.000 |
| ZrCl₄ | 1.3938 / 1.4017 | −0.57 | 0.99921 | 0.1847 / 0.1825 | +0.540 / +0.546 | −0.006 | +0.003 |
| Mo(CO)₆ | 2.5185 / 2.5188 | −0.01 | 0.99879 | 7.1796 / 7.1640 | +0.188 / +0.227 | −0.039 | +0.002 |
| RuO₄ | 2.5723 / 2.5731 | −0.03 | 0.99921 | 0.2763 / 0.2725 | +0.863 / +0.880 | −0.017 | +0.003 |
| [PdCl₄]²⁻ | 1.4475 / 1.4739 | −1.79 | 0.99970 | 0.3462 / 0.3417 | +0.290 / +0.282 | +0.007 | −0.002 |
| AgCl | 0.3728 / 0.3751 | −0.62 | 0.99986 | 0 / 0 | +0.322 / +0.318 | +0.004 | −0.001 |
| CdCl₂ | 0.7231 / 0.7347 | −1.57 | 0.99982 | 0.0038 / 0.0038 | +0.503 / +0.498 | +0.005 | 0.000 |
| SnCl₄ | 1.6668 / 1.6991 | −1.90 | 0.99986 | 0.1974 / 0.1925 | +0.513 / +0.505 | +0.008 | 0.000 |
| TeF₆ | 2.4896 / 2.5175 | −1.11 | 0.99988 | 0.6340 / 0.6233 | +0.874 / +0.894 | −0.020 | 0.000 |
| XeF₄ | 1.7079 / 1.7321 | −1.40 | 0.99981 | 0.1394 / 0.1392 | +0.824 / +0.847 | −0.023 | 0.000 |
| CsCl | 0.1733 / 0.1772 | −2.16 | 0.99980 | 0 / 0 | +0.569 / +0.573 | −0.004 | −0.001 |
| BaCl₂ | 0.4004 / 0.4104 | −2.43 | 0.99963 | 0.0007 / 0.0007 | +0.869 / +0.888 | −0.019 | −0.001 |
| LaCl₃ | 0.8880 / 0.9080 | −2.21 | 0.99955 | 0.0199 / 0.0204 | +0.771 / +0.836 | −0.065 | −0.026 |
| CeF₄ | 1.4572 / 1.4718 | −0.99 | 0.99971 | 0.0487 / 0.0534 | +0.981 / +0.996 | −0.014 | +0.049 |
| GdCl₃ | 0.8942 / 0.8979 | −0.41 | 0.99914 | 0.0279 / 0.0283 | +0.730 / +0.757 | −0.027 | −0.001 |
| LuCl₃ | 0.9083 / 0.9142 | −0.65 | 0.99989 | 0.0367 / 0.0367 | +0.740 / +0.750 | −0.009 | 0.000 |
| HfCl₄ | 1.4919 / 1.5015 | −0.64 | 0.99966 | 0.1850 / 0.1837 | +0.545 / +0.550 | −0.005 | +0.008 |
| W(CO)₆ | 2.6570 / 2.6567 | +0.01 | 0.99899 | 7.1456 / 7.1335 | +0.006 / +0.049 | −0.043 | +0.019 |
| WF₆ | 2.3642 / 2.3813 | −0.72 | 0.99941 | 0.6339 / 0.6266 | +0.908 / +0.933 | −0.025 | +0.012 |
| [PtCl₄]²⁻ | 1.6212 / 1.6472 | −1.58 | 0.99995 | 0.3502 / 0.3464 | −0.075 / −0.078 | +0.003 | +0.001 |
| [AuCl₄]⁻ | 1.7038 / 1.7306 | −1.55 | 0.99990 | 0.3581 / 0.3549 | +0.307 / +0.310 | −0.003 | −0.004 |
| HgCl₂ | 0.9151 / 0.9275 | −1.34 | 0.99990 | 0.0042 / 0.0041 | +0.398 / +0.398 | 0.000 | −0.001 |
| PbCl₄ | 1.6128 / 1.6347 | −1.34 | 0.99989 | 0.1464 / 0.1430 | +0.502 / +0.493 | +0.009 | +0.001 |
| ThCl₄ | 1.4472 / 1.4665 | −1.31 | 0.99986 | 0.0766 / 0.0760 | +0.693 / +0.707 | −0.014 | −0.012 |
| UF₆ | 2.4086 / 2.4419 | −1.37 | 0.99992 | 0.3839 / 0.3845 | +0.985 / +1.021 | −0.036 | −0.002 |

### Where the deviations come from

- **The analytic fit.** With the calculated radial densities instead of the fit, δg_inter and δg_total of the water dimer, HCl, Li₂
  and HI agree with Multiwfn within 0.003 % in the integral and 10⁻⁴ a.u. at every point. With the fit the differences are
  0.1 to 2.8 %. The formulas and the recipe of the densities are therefore the same, and the fit causes the rest.
- **Mixed atomic configurations.** The calculated densities of Ce, Hf and W are not of one pure configuration. With
  those of 4f¹5d¹6s², 5d²6s² and 5d⁴6s² the charges in CeF₄, HfCl₄ and WF₆ differ by 0.009, 0.001 and 0.001 e
  instead of 0.050, 0.008 and 0.012 e.
- **La** (0.026 e without the fit) and Th (0.012 e) are not explained.
- Relative differences of δg_intra are large only where it is almost zero, as in KrF₂.

### Atom-pair and atomic terms

Integrals of |∇ρᵢᴴ| + |∇ρⱼᴴ| − |∇ρᵢᴴ + ∇ρⱼᴴ| over all pairs between two fragments, from atom-centred grids, with the
"ultrafine" grid of Multiwfn:

| Molecule | Fragments | Sum of all pairs (plugin / Multiwfn) | Diff. | Largest difference of one pair | Atomic shares, largest difference (points) |
|---|---|---:|---:|---:|---:|
| Water dimer | 1-3 with 4-6 | 0.16642 / 0.16740 | −0.58 | 0.00067 | 6.4 |
| Benzene | 1-3,7-9 with 4-6,10-12 | 6.46293 / 6.47850 | −0.24 | 0.00205 | 1.8 |
| Cubane | 1-4,9-12 with 5-8,13-16 | 6.76470 / 6.76050 | +0.06 | 0.00562 | 0.4 |
| Water | 1 with 2-3 | 0.79383 / 0.80039 | −0.82 | 0.00328 | 0.0 |
| HI, ECP with core density | 1 with 2 | 0.38073 / 0.38289 | −0.57 | 0.00217 | 0.0 |
| CH₂O⁺, doublet | 1,3,4 with 2 | 1.25921 / 1.25934 | −0.01 | 0.00083 | 8.1 |
| Water dimer | 1,2 with 3 | 0.48597 / 0.48894 | −0.61 | 0.00288 | – |
| Cubane | 1-4 with 5-8 | 2.46590 / 2.47371 | −0.32 | 0.00562 | – |
| Ferrocene | 1 with 2-6,12-16 | 3.88652 / 3.87208 | +0.37 | 0.00176 | – |
| Water dimer | 1,3 with 4,5 | 0.12548 / 0.12606 | −0.46 | 0.00067 | 4.9 |
| [Mn(H₂O)₆]²⁺, sextet | 1 with 2-4 | 0.24136 / 0.23976 | +0.66 | 0.00060 | – |

The window does not list the pairs. Two single atoms as the only fragments, such as `3; 4`, give the index of that
pair as the integral of δg_inter; each atom gets half of it in the table.

The last column compares the atomic table, as a share of each fragment, with the percentages of Multiwfn (not
available for three fragments). They are different quantities: Multiwfn integrates the pair terms, whose sum is larger than
δg_inter, while the table divides δg_inter itself at each point. Atoms close to the other fragment therefore get
a larger share here. For the water dimer, H3 and O4 have 70.3 and 68.7 % of their fragments, and 65.1 and 62.4 % in Multiwfn.

### Not compared

- Rf and heavier elements, and those lighter ones that are not in the tables.
- IBSIW indices, screening by ranges of sign(λ₂)ρ, and the promolecular variants (IGM, mIGM); the plugin has none of them.
- Isosurfaces and scatter plots as pictures; they use the fields compared above.
- Multiwfn's finer grids.

Multiwfn and the IGMH method ask to be cited wherever they are used:

- T. Lu, Q. Chen, *J. Comput. Chem.* **43**, 539–555 (2022),
  [doi:10.1002/jcc.26812](https://doi.org/10.1002/jcc.26812);
  erratum, ChemRxiv (2022),
  [doi:10.26434/chemrxiv-2022-g1m34](https://doi.org/10.26434/chemrxiv-2022-g1m34)
- T. Lu, F. Chen, *J. Comput. Chem.* **33**, 580–592 (2012),
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, *J. Chem. Phys.* **161**, 082503 (2024),
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
