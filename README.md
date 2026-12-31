# IGMH Analyzer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25703795.svg)](https://doi.org/10.5281/zenodo.25703795)
[![MoleditPy](https://img.shields.io/badge/MoleditPy->=5.0.0-3577F7)](https://github.com/HiroYokoyama/python_molecular_editor)
[![CI](https://github.com/HiroYokoyama/moleditpy_igmh_analyzer/actions/workflows/test.yml/badge.svg)](https://github.com/HiroYokoyama/moleditpy_igmh_analyzer/actions/workflows/test.yml)
[![GitHub Release](https://img.shields.io/github/v/release/HiroYokoyama/moleditpy_igmh_analyzer)](https://github.com/HiroYokoyama/moleditpy_igmh_analyzer/releases)
[![GitHub Downloads](https://img.shields.io/github/downloads/HiroYokoyama/moleditpy_igmh_analyzer/total)](https://github.com/HiroYokoyama/moleditpy_igmh_analyzer/releases)
[![Python](https://img.shields.io/badge/python->=3.9-blue)](https://www.python.org/)
![License](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue)

Independent Gradient Model based on Hirshfeld partition (IGMH) analysis plugin for [MoleditPy](https://github.com/HiroYokoyama/python_molecular_editor).

Reads wavefunction files (`.wfn` / `.wfx` from ORCA, Gaussian, etc.), partitions the
electron density into Hirshfeld atomic densities, computes inter-fragment (δg_inter),
intra-fragment (δg_intra), and total (δg) grids, renders
color-mapped 3D isosurfaces colored by sign(λ₂)ρ, plots interactive
2D δg vs. sign(λ₂)ρ scatter diagrams, and reports atomic
δg_inter contributions.

![IGMH 3D isosurface of two stacked adenine–thymine pairs](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_igmh_analyzer/main/img/igmh_3d.png)

![IGMH 2D scatter plot of two stacked adenine–thymine pairs](https://raw.githubusercontent.com/HiroYokoyama/moleditpy_igmh_analyzer/main/img/igmh_scatter.png)

The pictures show [`examples/adenine_thymine_stack.wfn`](examples/adenine_thymine_stack.wfn): two stacked
adenine–thymine pairs (methylated, 72 atoms), B3LYP-D3(BJ)/def2-SVP on an r2SCAN-3c geometry, calculated with ORCA. Enter `1-36; 37-72` as fragments to see only the stacking between the two pairs.

## Usage

1. Generate a `.wfn` or `.wfx` file (e.g. `orca_2aim name` for ORCA, `Output=WFN`/`Output=WFX` for Gaussian).
2. Choose **Analysis ▸ Wavefunction ▸ IGMH Analyzer...** in MoleditPy.
3. Click **Open WFN/WFX File...** — fragments are auto-detected from the bonds between the atoms (e.g. `1-3; 4-6`) and can be edited freely.
4. Click **Calculate IGMH Grid**, then switch between δg_inter, δg_intra, and δg_total, adjust isovalue/colors/opacity interactively, or open **2D Scatter Plot...**.

## Notes

- δg definitions follow Lu & Chen (2022): δg_total = Σᵢ|∇ρᵢᴴ| − |∇ρ|,
  δg_inter = Σ_A|∇ρ_A| − |∇ρ| (scalar gradient magnitudes), and
  δg_intra = δg_total − δg_inter. The atomic gradient uses the
  form ∇ρᵢᴴ := wᵢ∇ρ − ρ∇wᵢ. Eqs. 7 and 9 of the paper print the
  product rule, with a plus sign. According to the erratum (Eq. 2,
  ChemRxiv 2022, doi:10.26434/chemrxiv-2022-g1m34) the results of the
  paper were calculated with the minus sign. It is not the gradient of
  wᵢρ, but shows interactions better, and the authors keep it as the
  definition of IGMH. The sum rule Σᵢ∇ρᵢᴴ = ∇ρ still holds.
- Hirshfeld weights use spherically averaged free-atom densities for
  H–Lr (Z = 1–103, all 103 elements through the full actinide series)
  computed independently for this plugin with PySCF, following the recipe
  published in the Multiwfn manual, section 6.3 (main group
  Z ≤ 18: UB3LYP/cc-pVQZ; main group Z > 18: UB3LYP/ANO-RCC;
  transition metals: UHF/ANO-RCC in place of the unavailable UGBS;
  lanthanides 57–71 and actinides 89–103: UB3LYP/SARC-DKH, with U and Np
  at ROHF/SARC-DKH; scalar relativistic SFX2C-1e for Z > 18 in place of
  DKH2), with Mn, Fe, Co, Ni, Y, Tc, Ce, Hf, W, Re, Os, Ir and Np in the
  occupations of their ground states, and La in the lowest SCF solution
  found. The calculated densities are in
  `igmh_analyzer/free_atom_densities.npz` and are interpolated, without a
  fit; see `scripts/generate_free_atom_densities.py`.
  For superheavy elements (Z > 103) a documented two-shell Slater-type
  fallback is used.
- Validation: δg_inter, δg_intra, δg_total and sign(λ₂)ρ were compared with Multiwfn 3.8(dev),
  update of 8 December 2024, on its own grids: 17 wavefunctions of ORCA, Gaussian, GAMESS and PySCF
  (water dimer, benzene, radicals, MP2, ECP with and without core density, up to seven fragments),
  ten metal complexes, 35 common compounds from KCl to UF₆ and four f-block compounds with core potentials. The integrals of δg_inter differ by
  less than 0.4 %, with correlations of 0.9998 or better; the atom-pair
  terms and Hirshfeld charges were compared too, the latter with differences up to 0.012 e (ThCl₄).
  For Ce and Th the difference comes from the electron configuration of the free atom.
  See [tests/README.md](tests/README.md).
- Atomic δg_inter contributions are split at each grid point in two steps.
  δg_inter is first shared among the pairs of fragments in proportion to
  |∇ρ_A| + |∇ρ_B| − |∇ρ_A + ∇ρ_B|. The share of each pair is then divided
  equally between its two fragments, and among the atoms of each in proportion
  to the atom-pair terms |∇ρᵢᴴ| + |∇ρⱼᴴ| − |∇ρᵢᴴ + ∇ρⱼᴴ| of Lu & Chen (Eqs. 10
  and 11), summed over the atoms j of the other fragment. The contributions
  sum to the integrated δg_inter. They are not the index δG_atom of the paper
  (Eq. 14), which adds the integrated pair terms without this scaling and does
  not sum to δg_inter. In the water dimer the percentages of the atoms differ
  by up to 3 points between the two.
- Atoms left out of every fragment contribute nothing, and with such partial
  coverage δg_intra is only the remainder max(δg_total − δg_inter, 0), not a
  within-fragment δg. A single fragment gives δg_inter = 0 by definition.
- For ECP wavefunctions without core density, a warning is shown and δg /
  sign(λ₂)ρ use the valence density only.

## Provenance

This is an independent implementation. It follows the definitions
in Lu & Chen, *J. Comput. Chem.* **43**, 539–555 (2022), its
erratum (ChemRxiv 2022, doi:10.26434/chemrxiv-2022-g1m34), and the
definition/recipe sections of the Multiwfn manual (sections 3.23
and 6.3). No Multiwfn source code and no Multiwfn atomic density
table or other data was read or copied. The free-atom densities
were computed independently with PySCF following the published
recipe; the generation script and the raw radial density data are
included in `scripts/`. Multiwfn (binary) output was used only as a
validation reference, never as a source of parameters.

## Reference

- T. Lu, Q. Chen, "Independent gradient model based on Hirshfeld
  partition: A new method for visual study of interactions in chemical
  systems", *J. Comput. Chem.* **43**, 539–555 (2022).
  [doi:10.1002/jcc.26812](https://doi.org/10.1002/jcc.26812);
  erratum, ChemRxiv (2022),
  [doi:10.26434/chemrxiv-2022-g1m34](https://doi.org/10.26434/chemrxiv-2022-g1m34)
- T. Lu, F. Chen, "Multiwfn: A multifunctional wavefunction
  analyzer", *J. Comput. Chem.* **33**, 580–592 (2012).
  [doi:10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885)
- T. Lu, "A comprehensive electron wavefunction analysis toolbox
  for chemists, Multiwfn", *J. Chem. Phys.* **161**, 082503 (2024).
  [doi:10.1063/5.0216272](https://doi.org/10.1063/5.0216272)
- Free-atom densities: computed with PySCF (Apache-2.0) following the
  recipe in Multiwfn manual section 6.3; see
  `scripts/generate_free_atom_densities.py`.
  - PySCF: Sun et al., *J. Chem. Phys.* **153**, 024109 (2020).
    [doi:10.1063/5.0006074](https://doi.org/10.1063/5.0006074)
  - cc-pVQZ: Dunning, *J. Chem. Phys.* **90**, 1007–1023 (1989).
    [doi:10.1063/1.456153](https://doi.org/10.1063/1.456153)
  - ANO-RCC, groups 1 and 2: Roos et al., *Theor. Chem. Acc.* **111**,
    345–351 (2004). [doi:10.1007/s00214-003-0537-0](https://doi.org/10.1007/s00214-003-0537-0)
  - ANO-RCC, other main-group elements: Roos et al., *J. Phys. Chem. A*
    **108**, 2851–2858 (2004). [doi:10.1021/jp031064+](https://doi.org/10.1021/jp031064%2B)
  - ANO-RCC, transition metals: Roos et al., *J. Phys. Chem. A* **109**,
    6575–6579 (2005). [doi:10.1021/jp0581126](https://doi.org/10.1021/jp0581126)
  - SARC-DKH, lanthanides: Pantazis and Neese, *J. Chem. Theory Comput.*
    **5**, 2229–2238 (2009). [doi:10.1021/ct900090f](https://doi.org/10.1021/ct900090f)
  - SARC-DKH, actinides: Pantazis and Neese, *J. Chem. Theory Comput.*
    **7**, 677–684 (2011). [doi:10.1021/ct100736b](https://doi.org/10.1021/ct100736b)

## License

LGPL-3.0-or-later. See [LICENSE](LICENSE) and [LICENSING.md](LICENSING.md).

## Verification

See [tests/README.md](tests/README.md) for test data and independent numerical verification against Multiwfn.
