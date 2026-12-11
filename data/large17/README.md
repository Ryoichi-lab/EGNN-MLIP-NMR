# Geometries and shielding constants of the 17 large molecules

DFT-optimized geometries and isotropic shielding constants of the 17 molecules with 25–136 heavy atoms listed in Table 2 of the paper and used to evaluate extrapolation. All calculations were performed with Gaussian 16 Revision A.03 in the gas phase for neutral singlets.

| File | Contents |
|---|---|
| `structures/<molecule>_opt_final.xyz` | Geometry optimized at the B3LYP-D3(BJ)/6-31G(2df,p) level (Å). Each molecule was first optimized at the B3LYP-D3(BJ)/6-31G* level and then reoptimized at this level |
| `shielding_large17.csv` | Isotropic shielding constants calculated for the above geometries (mPW1PW91/6-311+G(2d,p), GIAO, ppm). Columns: molecule, atom_index, element, sigma_iso_ppm |

- `molecule` is the molecule name in Table 2. In the file names, spaces are replaced by `_`, β and γ by `beta` and `gamma`, and Cucurbit[7]uril is written as `Cucurbit7uril`.
- `atom_index` starts at 1 and follows the atom order in the xyz file of the same molecule.
- The 17 molecules contain 904 ¹³C atoms and 1,298 ¹H atoms in total.
