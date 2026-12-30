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

`metal_complexes/` holds compressed `.wfn` files of 14 common complexes in idealized
geometries, one for each element whose free-atom density is calculated with the occupations of its
ground state, and one for La. They were made with ORCA 6.1.1 and `orca_2aim`: PBE0/def2-SVP for the Mn, Fe
and Ni complexes, and PBE with DKH and DKH-def2-SVP for the others, with SARC-DKH-TZVP on Y, Tc, La, Ce,
Hf, W, Re, Os, Ir and Np. `reference.json` holds, for every third point of the grid that Multiwfn chose, the sums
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
density table was read or copied. The densities are in
`igmh_analyzer/free_atom_densities.npz` (shared r grid in bohr,
rho_Z<z> in e/bohr^3, with method/spin/energy per element) and are
used as calculated: ln ρ is interpolated with a cubic spline. A documented
two-shell fallback is used for superheavy elements Z > 103
(see `scripts/FREE_ATOM_DENSITIES.md`).

### Settings

Multiwfn 3.8(dev), update of 8 December 2024, main function 20, option 11, with its low-quality grid. The
plugin was evaluated on the same points. Integrals are sums times the volume per point, in a.u., without points
within 0.05 bohr of a nucleus. "Diff." is the relative difference of the plugin in %, and "corr." the correlation of
δg_inter over the grid. Up to version 0.1.8 the plugin used an
analytic fit of the densities, with differences up to 2.7 %.

### Fields and fragments

| Molecule | Level | Fragments | Grid | δg_inter (plugin / Multiwfn) | Diff. | Corr. | δg_intra (plugin / Multiwfn) | Diff. |
|---|---|---|---|---:|---:|---:|---:|---:|
| Water dimer | RHF/6-311++G(d,p) | 1-3; 4-6 | 71×41×46 | 0.0828 / 0.0828 | 0.00 | 1.00000 | 1.6353 / 1.6353 | 0.00 |
| Benzene | RHF/6-31G(d) | 1-3,7-9; 4-6,10-12 | 78×71×24 | 4.1740 / 4.1741 | 0.00 | 1.00000 | 4.2768 / 4.2769 | 0.00 |
| Cubane | RHF/6-31G(d) | 1-4,9-12; 5-8,13-16 | 51×51×51 | 2.8803 / 2.8804 | 0.00 | 1.00000 | 9.7115 / 9.7116 | 0.00 |
| HCl | RHF/def2-TZVP | 1; 2 | 44×44×69 | 0.4813 / 0.4813 | 0.00 | 1.00000 | 0 / 0 | – |
| Li₂ | RHF/6-311G(d) | 1; 2 | 39×39×87 | 0.1102 / 0.1102 | 0.00 | 1.00000 | 0 / 0 | – |
| CH₂, triplet | UHF/6-31G(d) | 1; 2-3 | 39×74×46 | 0.8879 / 0.8879 | 0.00 | 1.00000 | 0.0665 / 0.0665 | 0.00 |
| CH₃, doublet | UB3LYP/6-31G(d) | 1; 2-4 | 60×64×35 | 1.2085 / 1.2085 | 0.00 | 1.00000 | 0.2107 / 0.2107 | 0.00 |
| Water | MP2/6-311++G(d,p) | 1; 2-3 | 39×67×50 | 0.7189 / 0.7189 | 0.00 | 1.00000 | 0.0839 / 0.0839 | 0.00 |
| Ozone | MP2/6-311++G(d,p) | 1; 2; 3 | 37×74×48 | 1.6610 / 1.6610 | 0.00 | 1.00000 | 0 / 0 | – |
| HI, ECP with core density | B3LYP/def2-SVP | 1; 2 | 42×42×74 | 0.4194 / 0.4194 | 0.00 | 1.00000 | 0 / 0 | – |
| HI, ECP with core density | B3LYP/LANL2DZ | 1; 2 | 42×42×74 | 0.3566 / 0.3566 | 0.00 | 1.00000 | 0 / 0 | – |
| CH₂O⁺, doublet | UB3LYP/6-31+G(d) | 1,3,4; 2 | 34×63×62 | 0.9956 / 0.9956 | 0.00 | 1.00000 | 0.9042 / 0.9042 | 0.00 |
| Water dimer | RHF/6-311++G(d,p) | 1,2; 3; 4-6 | 71×41×46 | 0.4973 / 0.4973 | 0.00 | 1.00000 | 1.2208 / 1.2208 | 0.00 |
| Cubane | RHF/6-31G(d) | 1-4; 5-8; 9-16 | 51×51×51 | 4.3615 / 4.3615 | 0.00 | 1.00000 | 8.2303 / 8.2304 | 0.00 |
| Ferrocene | PBE0/def2-SVP | 1; 2-6,12-16; 7-11,17-21 | 53×55×46 | 6.6465 / 6.6459 | +0.01 | 1.00000 | 9.6883 / 9.6887 | 0.00 |
| [Co(CN)₆]³⁻ | PBE/DKH-def2-SVP | Co and each CN | 51×51×51 | 3.1826 / 3.1820 | +0.02 | 1.00000 | 7.6228 / 7.6230 | 0.00 |
| Water dimer | RHF/6-311++G(d,p) | 1,3; 4,5 | 71×41×46 | 0.0766 / 0.0766 | 0.00 | 1.00000 | other definition | – |
| [Mn(H₂O)₆]²⁺, sextet | PBE0/def2-SVP | 1; 2-4; 5-7 | 51×51×51 | 0.3644 / 0.3643 | +0.01 | 1.00000 | other definition | – |
| HI, ECP, no core density | B3LYP/LANL2DZ | 1; 2 | 42×42×74 | 0.4144 / 0.4144 | 0.00 | 1.00000 | 0 / 0 | – |
| BiH₃, ECP, no core density | RHF/SBKJC | 1; 2-4 | 55×59×41 | 1.0582 / 1.0580 | +0.02 | 1.00000 | 0.0837 / 0.0837 | +0.04 |

- **sign(λ₂)ρ** agrees within a relative 6 × 10⁻⁴ (the rounding of the values and coordinates in the cube
  files) wherever ρ > 10⁻⁴ a.u. For the compounds in the next two
  tables it is 1.2 × 10⁻³. The sign differs at ten points of all grids; there |λ₂| is below 3 × 10⁻⁶ a.u.,
  which is zero within that rounding.
- **Atoms in no fragment:** Multiwfn leaves them out of δg and δg_intra. This plugin gives δg_total for all atoms,
  and δg_intra is then only a remainder, so only δg_inter can be compared.
- **ECP without core density:** the option of Multiwfn that adds a core density from its library was switched off
  (`isupplyEDF= 0`). With its default, its values are for another density; for HI/LANL2DZ, δg_inter is then
  0.353 instead of 0.414. The plugin shows a warning for such files.
- **README example:** the water dimer on 49×25×25 points with 0.25 bohr spacing gives 0.0812 (plugin) and 0.0812
  (Multiwfn) for δg_inter, 1.7198 and 1.7198 for δg_total, and correlations of 1.00000.

### Metal complexes: metal and ligands

| Complex | Metal | Grid (spacing, bohr) | δg_inter (plugin / Multiwfn) | Diff. | Corr. | δg_intra (plugin / Multiwfn) | Diff. | Corr. of δg_total |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [Mn(H₂O)₆]²⁺ | Mn | 51×51×51 (0.289) | 0.8569 / 0.8569 | 0.00 | 1.00000 | 4.9659 / 4.9660 | 0.00 | 1.00000 |
| Ferrocene | Fe | 53×55×46 (0.229) | 1.6941 / 1.6934 | +0.04 | 1.00000 | 14.6407 / 14.6411 | 0.00 | 1.00000 |
| [Co(CN)₆]³⁻ | Co | 51×51×51 (0.311) | 1.9037 / 1.9030 | +0.04 | 1.00000 | 8.9017 / 8.9020 | 0.00 | 1.00000 |
| Ni(CO)₄ | Ni | 51×51×51 (0.210) | 1.6265 / 1.6266 | 0.00 | 0.99999 | 4.5486 / 4.5481 | +0.01 | 1.00000 |
| YCl₃ | Y | 69×75×26 (0.161) | 0.8369 / 0.8365 | +0.05 | 0.99997 | 0.0359 / 0.0358 | +0.26 | 0.99997 |
| TcO₄⁻ | Tc | 51×51×51 (0.155) | 2.5311 / 2.5302 | +0.03 | 1.00000 | 0.2943 / 0.2946 | −0.09 | 1.00000 |
| ReO₄⁻ | Re | 51×51×51 (0.155) | 2.7760 / 2.7726 | +0.12 | 0.99999 | 0.2788 / 0.2786 | +0.08 | 0.99999 |
| OsO₄ | Os | 51×51×51 (0.155) | 2.8672 / 2.8663 | +0.03 | 0.99998 | 0.2672 / 0.2673 | −0.06 | 0.99998 |
| [IrCl₆]³⁻ | Ir | 51×51×51 (0.258) | 2.2020 / 2.2026 | −0.03 | 0.99995 | 0.9548 / 0.9554 | −0.06 | 0.99995 |
| NpF₆ | Np | 51×51×51 (0.230) | 2.4299 / 2.4330 | −0.13 | 0.99999 | 0.4009 / 0.4003 | +0.15 | 0.99999 |

Up to version 0.1.6 the free-atom densities of these ten metals were those of excited states, and the
difference was up to 8.7%.

### Common compounds from potassium to uranium

35 compounds across the periodic table, with typical bond lengths in idealized geometries; PBE with DKH and
DKH-def2-SVP (SARC-DKH-TZVP on the central atom beyond Kr), ORCA 6.1.1. The fragments are the first-named atom and all
others. The charge is the Hirshfeld charge of that atom, from Multiwfn with its built-in atomic densities, after
its normalization.

| Compound | δg_inter (plugin / Multiwfn) | Diff. | Corr. | δg_intra (plugin / Multiwfn) | Charge (plugin / Multiwfn) | Diff. |
|---|---:|---:|---:|---:|---:|---:|
| KCl | 0.1495 / 0.1495 | 0.00 | 1.00000 | 0 / 0 | +0.605 / +0.606 | −0.002 |
| CaCl₂ | 0.3703 / 0.3703 | +0.01 | 0.99999 | 0.0018 / 0.0018 | +0.782 / +0.783 | −0.001 |
| TiCl₄ | 1.3184 / 1.3188 | −0.03 | 1.00000 | 0.3018 / 0.3020 | +0.433 / +0.435 | −0.002 |
| Cr(CO)₆ | 2.1736 / 2.1745 | −0.04 | 1.00000 | 7.6361 / 7.6366 | +0.330 / +0.330 | 0.000 |
| CuCl | 0.4017 / 0.4017 | 0.00 | 0.99999 | 0 / 0 | +0.326 / +0.326 | 0.000 |
| ZnCl₂ | 0.7555 / 0.7557 | −0.03 | 0.99999 | 0.0088 / 0.0088 | +0.476 / +0.476 | 0.000 |
| GeCl₄ | 1.7568 / 1.7568 | 0.00 | 1.00000 | 0.3247 / 0.3247 | +0.377 / +0.377 | 0.000 |
| SeF₆ | 2.5235 / 2.5236 | 0.00 | 1.00000 | 0.8861 / 0.8860 | +0.775 / +0.775 | 0.000 |
| KBr | 0.1338 / 0.1339 | 0.00 | 1.00000 | 0 / 0 | +0.603 / +0.604 | −0.001 |
| KrF₂ | 0.7895 / 0.7895 | 0.00 | 1.00000 | 0.0033 / 0.0033 | +0.507 / +0.507 | 0.000 |
| SrCl₂ | 0.3806 / 0.3806 | −0.01 | 1.00000 | 0.0011 / 0.0011 | +0.858 / +0.858 | 0.000 |
| ZrCl₄ | 1.4058 / 1.4017 | +0.29 | 0.99995 | 0.1825 / 0.1825 | +0.549 / +0.546 | +0.003 |
| Mo(CO)₆ | 2.5217 / 2.5188 | +0.12 | 0.99998 | 7.1641 / 7.1640 | +0.229 / +0.227 | +0.002 |
| RuO₄ | 2.5742 / 2.5731 | +0.04 | 0.99999 | 0.2729 / 0.2725 | +0.884 / +0.880 | +0.004 |
| [PdCl₄]²⁻ | 1.4748 / 1.4739 | +0.06 | 0.99995 | 0.3419 / 0.3417 | +0.280 / +0.282 | −0.002 |
| AgCl | 0.3762 / 0.3751 | +0.29 | 0.99993 | 0 / 0 | +0.318 / +0.318 | −0.001 |
| CdCl₂ | 0.7355 / 0.7347 | +0.11 | 0.99996 | 0.0038 / 0.0038 | +0.498 / +0.498 | 0.000 |
| SnCl₄ | 1.6991 / 1.6991 | 0.00 | 1.00000 | 0.1925 / 0.1925 | +0.505 / +0.505 | 0.000 |
| TeF₆ | 2.5175 / 2.5175 | 0.00 | 1.00000 | 0.6233 / 0.6233 | +0.894 / +0.894 | 0.000 |
| XeF₄ | 1.7320 / 1.7321 | 0.00 | 1.00000 | 0.1392 / 0.1392 | +0.847 / +0.847 | 0.000 |
| CsCl | 0.1771 / 0.1772 | −0.01 | 1.00000 | 0 / 0 | +0.572 / +0.573 | −0.001 |
| BaCl₂ | 0.4104 / 0.4104 | −0.01 | 1.00000 | 0.0007 / 0.0007 | +0.887 / +0.888 | −0.001 |
| LaCl₃ | 0.9079 / 0.9080 | −0.01 | 1.00000 | 0.0205 / 0.0204 | +0.835 / +0.836 | −0.002 |
| CeF₄ | 1.4680 / 1.4718 | −0.26 | 0.99992 | 0.0540 / 0.0534 | +0.987 / +0.996 | −0.009 |
| GdCl₃ | 0.8980 / 0.8979 | 0.00 | 1.00000 | 0.0283 / 0.0283 | +0.756 / +0.757 | −0.001 |
| LuCl₃ | 0.9146 / 0.9142 | +0.05 | 1.00000 | 0.0367 / 0.0367 | +0.749 / +0.750 | 0.000 |
| HfCl₄ | 1.5038 / 1.5015 | +0.15 | 0.99998 | 0.1840 / 0.1837 | +0.551 / +0.550 | +0.001 |
| W(CO)₆ | 2.6550 / 2.6567 | −0.06 | 0.99996 | 7.1340 / 7.1335 | +0.049 / +0.049 | 0.000 |
| WF₆ | 2.3852 / 2.3813 | +0.16 | 0.99997 | 0.6271 / 0.6266 | +0.934 / +0.933 | +0.001 |
| [PtCl₄]²⁻ | 1.6482 / 1.6472 | +0.06 | 0.99994 | 0.3461 / 0.3464 | −0.077 / −0.078 | +0.001 |
| [AuCl₄]⁻ | 1.7331 / 1.7306 | +0.15 | 0.99986 | 0.3545 / 0.3549 | +0.306 / +0.310 | −0.004 |
| HgCl₂ | 0.9297 / 0.9275 | +0.24 | 0.99992 | 0.0041 / 0.0041 | +0.397 / +0.398 | −0.001 |
| PbCl₄ | 1.6350 / 1.6347 | +0.02 | 1.00000 | 0.1430 / 0.1430 | +0.494 / +0.493 | +0.001 |
| ThCl₄ | 1.4612 / 1.4665 | −0.36 | 0.99998 | 0.0761 / 0.0760 | +0.695 / +0.707 | −0.012 |
| UF₆ | 2.4404 / 2.4419 | −0.06 | 1.00000 | 0.3842 / 0.3845 | +1.019 / +1.021 | −0.002 |

Four of these compounds were calculated again with core potentials (PBE/def2-TZVP). Without the core density that
Multiwfn adds (`isupplyEDF = 0`), δg_inter differs by −0.01 % (LaCl₃), 0.00 % (GdCl₃), −0.24 % (CeF₄) and −0.06 % (UF₆).
For the benzene dimer (B3LYP-D3/def2-SVP, one molecule with the other) it is 0.1621 in both programs, and δg_intra differs by 0.001 %.

### Hirshfeld charges of the fluorides

To test the free-atom densities of nearly all elements, the Hirshfeld charge of the element in its monofluoride was
compared. The difference from Multiwfn is at most 0.0034 from Li to Xe (Sr; 0.0009 for the
transition metals except Y, 0.0029). In the sixth and seventh rows it is up to 0.009 (Ba −0.0090, Ra −0.0089,
Ce −0.0082, Tb −0.0079, Dy −0.0074, Er −0.0065), and −0.0142 for Gd.

For 28 of the heavy atoms (Ba, Pr to Lu, and Ra to Md without U and Np, No, Lr), the SCF was repeated from eight further starting densities.
For some there is a lower solution, by at most 6 mEh (Tm, Nd). It moves 0.002 electrons or fewer in the
spherical density of most atoms, up to 0.02 (Pr) and 0.05 (Th), and the charges of GdF, PrF, NdF, TmF, CmF and ThF by at most 0.0015. So this is
not the reason for the differences, and the densities were not changed.

### Where the deviations come from

- **Hydrogen to krypton:** δg_inter differs by 0.04 % at most, and for most molecules in no digit of the tables. The
  formulas and the recipe of the densities are therefore the same.
- **Heavier elements:** up to 0.4 %. For Ce and Th the cause is the electron configuration of the
  free atom, see below. For the others a probable reason is that the atoms were not calculated in exactly the same
  way: ANO-RCC replaces UGBS, and SFX2C-1e replaces DKH2.
- **Ce, Hf and W:** up to version 0.1.8 the densities were those of mixed configurations. They are now those of
  4f¹5d¹6s², 5d²6s² and 5d⁴6s².

### La, Ce and Th: the configuration of the free atom

The s and d shells of these atoms are so close in energy that an SCF without fixed occupations can mix them. The atoms
were calculated again with PySCF in other states, and LaCl₃, CeF₄ and ThCl₄ were compared with the same output of
Multiwfn, on every second point of its grid in each direction:

| Free atom (UB3LYP/SARC-DKH) | Valence electrons | Charge of the metal, diff. | δg_inter, diff. (%) | Corr. |
|---|---|---:|---:|---:|
| La, used up to version 0.1.9 | 6s 1.95, 5d 1.05 | −0.026 | −0.97 | 0.99984 |
| La, 5d¹6s² fixed | 6s 2, 5d 1 | −0.030 | −1.11 | 0.99978 |
| La, lowest SCF solution found, used by the plugin | 6s 1.69, 5d 1.31 | −0.002 | −0.02 | 1.00000 |
| Th, used by the plugin | 7s 2.00, 6d 2.00 | −0.012 | −0.33 | 0.99998 |
| Th, another SCF solution | 7s 1.83, 6d 2.17 | 0.000 | +0.03 | 1.00000 |
| Ce, used by the plugin (4f¹5d¹6s² fixed) | 6s 2, 5d 1, 4f 1 | −0.009 | −0.22 | 0.99993 |
| Ce, 0.2 electrons moved from 6s to 5d (a model, not an SCF) | 6s 1.8, 5d 1.2, 4f 1 | 0.000 | −0.01 | 1.00000 |

- Multiwfn therefore seems to use atoms with mixed s and d shells. This is inferred from its output; its atomic
  densities were not looked at.
- **La:** the mixed state is the lower one, by 0.0041 Eh (2.6 kcal/mol). It came out of 10 of 12 starting densities, and the
  state used up to version 0.1.9 out of the other two. The plugin uses the lower one since 0.2.0, because it is the
  better solution of the recipe. It is farther from 5d¹6s², the ground state known from spectroscopy, which the
  plugin keeps for Ce.
- **Th:** the mixed state is the higher one, by 0.0074 Eh. The plugin's state is that of the ground state 6d²7s².
- **Ce:** the lowest SCF solution found mixes 4f and 5d instead (4f 1.42, 5d 0.63) and does not agree with
  Multiwfn (+0.050 e).
- La in other basis sets and methods (ANO-RCC, Hartree–Fock, without relativity) and in other pure configurations
  (5d²6s¹, 5d³, 6s²6p¹, 4f¹6s²) agrees less well with the output of Multiwfn than the mixed state does.

### Atom-pair and atomic terms

Integrals of |∇ρᵢᴴ| + |∇ρⱼᴴ| − |∇ρᵢᴴ + ∇ρⱼᴴ| over all pairs between two fragments, from atom-centred grids, with the
"ultrafine" grid of Multiwfn:

| Molecule | Fragments | Sum of all pairs (plugin / Multiwfn) | Diff. | Largest difference of one pair | Atomic shares, largest difference (points) |
|---|---|---:|---:|---:|---:|
| Water dimer | 1-3 with 4-6 | 0.16677 / 0.16740 | −0.38 | 0.00055 | 6.2 |
| Benzene | 1-3,7-9 with 4-6,10-12 | 6.47356 / 6.47850 | −0.08 | 0.00115 | 1.8 |
| Cubane | 1-4,9-12 with 5-8,13-16 | 6.76449 / 6.76050 | +0.06 | 0.00314 | 0.4 |
| Water | 1 with 2-3 | 0.80024 / 0.80039 | −0.02 | 0.00007 | 0.0 |
| HI, ECP with core density | 1 with 2 | 0.38293 / 0.38289 | +0.01 | 0.00003 | 0.0 |
| CH₂O⁺, doublet | 1,3,4 with 2 | 1.26016 / 1.25934 | +0.07 | 0.00031 | 8.1 |
| Water dimer | 1,2 with 3 | 0.48894 / 0.48894 | 0.00 | 0.00000 | – |
| Cubane | 1-4 with 5-8 | 2.47028 / 2.47371 | −0.14 | 0.00314 | – |
| Ferrocene | 1 with 2-6,12-16 | 3.87314 / 3.87208 | +0.03 | 0.00049 | – |
| Water dimer | 1,3 with 4,5 | 0.12545 / 0.12606 | −0.49 | 0.00055 | 5.2 |
| [Mn(H₂O)₆]²⁺, sextet | 1 with 2-4 | 0.24263 / 0.23976 | +1.20 | 0.00203 | – |

The window does not list the pairs. Two single atoms as the only fragments, such as `3; 4`, give the index of that
pair as the integral of δg_inter; each atom gets half of it in the table.

The last column compares the atomic table, as a share of each fragment, with the percentages of Multiwfn (not
available for three fragments). They are different quantities: Multiwfn integrates the pair terms, whose sum is larger than
δg_inter, while the table divides δg_inter itself at each point. Atoms close to the other fragment therefore get
a larger share here. For the water dimer, H3 and O4 have 70.8 and 68.5 % of their fragments, and 65.1 and 62.4 % in Multiwfn.

### Not compared

- Rf and heavier elements.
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
