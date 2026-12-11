# EGNN-MLIP-NMR

Code for training and evaluating EGNN-MLIP, a model that predicts the isotropic ¹³C and ¹H NMR shielding constant of each atom. Atomic descriptors from a pretrained machine learning interatomic potential (MLIP) are used in the node and edge features of an E(n)-equivariant graph neural network (EGNN).

## Data and Software Availability

The code for training and evaluating EGNN-MLIP is available in this repository (https://github.com/cheminfo-waseda/EGNN-MLIP-NMR). The repository includes scripts for extracting descriptors from the publicly available pretrained eSEN, UMA, and MACE-OFF models. PFP is provided through Matlantis and requires a license, so the PFP descriptor extraction script is not included. The optimized geometries and isotropic shielding constants of the 17 large molecules calculated in this study are in [`data/large17`](./data/large17). QM9NMR and the external data sets are distributed by the original authors at https://moldis-group.github.io/qm9nmr/. NMRNet was trained with the code published by its authors.

- QM9NMR, 40drugs, GDB, 12drugs: Gupta, A.; Chakraborty, S.; Ramakrishnan, R. *Mach. Learn.: Sci. Technol.* **2021**, *2*, 035010.
- pyrimidinone: Das, S.; Ramakrishnan, R. *J. Chem. Phys.* **2026**, *164*, 044106.
- NMRNet: https://github.com/Colin-Jay/NMRNet; pretrained weights `mol_pre_all_h_220816.pt` (https://github.com/deepmodeling/Uni-Mol/releases/download/v0.1/mol_pre_all_h_220816.pt)

## Workflow and scripts

The scripts are listed in the order of the methods in the paper. Steps 1–5 use the same scripts for ¹³C and ¹H; the nucleus is selected with options such as `--nucleus 13C|1H`.

| Step | Description in the paper | Scripts |
|---|---|---|
| 1. Data split | For each nucleus, exclude molecules with no target atoms and split the molecules into five folds (KFold, seed 42). Also build the graphs for the descriptor-free baseline (5-dimensional one-hot element + 4 geometric features; the edge feature is the distance) | `graphs/make_graph_13C_baseline.py`, `graphs/make_graph_1H_baseline.py` |
| 2. Descriptor extraction | Compute atomic descriptors for all QM9NMR molecules: eSEN (`esen_md_direct_all.pt` trained on OMol25, l = 0 components of the final layer, 128 dimensions), UMA (`uma-s-1p2p1`, l = 0, 128 dimensions), MACE-OFF23 small (192 dimensions), SOAP, and ACSF. PFP descriptors were computed separately with Matlantis | `descriptors/extract_esen_all_L.py`, `descriptors/extract_uma_qm9nmr.py`, `descriptors/build_maceoff_desc.py`, `descriptors/compute_local_desc.py` |
| 3. Graphs with descriptors | Using the split from step 1, add the descriptors to the node features and quantities calculated from the descriptors to the edge features. For eSEN, build the molecule mapping first | `graphs/build_esen_mapping_v2.py` → `graphs/make_graph_esen.py`, `graphs/make_graph_uma12.py`, `graphs/make_graph_maceoff.py`, `graphs/make_graph_{13C,1H}_soap.py`, `graphs/make_graph_{13C,1H}_acsf.py`, `graphs/make_graph_{13C,1H}_pfpv8.py` (reads a precomputed PFP descriptor file) |
| 4. Local baselines | Build graphs whose edges connect only atom pairs within 5 Å. cut5 uses all four geometric features; local5 uses only the distance to the nearest atom and the number of neighbors within 3 Å | `graphs/make_baseline_cut5_graphs.py` |
| 5. Training | Folds 0–2 for training, fold 3 for validation, and fold 4 for testing. Molecules meeting the threshold (−50 ppm for ¹³C, 0 ppm for ¹H) are excluded from each set after the split. Two runs with seeds 42 and 43 | `train/EGNN_holdout.py --nucleus 13C --variant <variant> --seed 42` (variants include `baseline`, `esen_v2`, `uma12`, `maceoff`, `pfpv8`, `soap`, `acsf`, `baseline_cut5`, and `baseline_local5`) |
| 6. Determining r_max | Find the largest intramolecular interatomic distance r_max in the training set for each nucleus | `eval/step1_rmax.py`, `eval/step1b_rmax_esen.py` |
| 7. Descriptors and graphs for the external sets and the 17 molecules | Compute descriptors with the same models as in step 2 and build graphs for the four external sets and the 17 molecules | `graphs/make_graph_case_studies.py`, `case_studies/13_esen_ood.py` (eSEN), `case_studies/11_maceoff_ood.py` (MACE-OFF), `descriptors/extract_uma_sets.py` (UMA), `descriptors/compute_local_ood.py` (SOAP and ACSF for the external sets), `descriptors/compute_local_mol.py` (SOAP and ACSF for the 17 molecules), `case_studies/eval_molecule.py` (eSEN and MACE-OFF for the 17 molecules) |
| 8. Evaluation | Run inference with edges only between atom pairs within r_max, and compute the MAE and R² for the QM9NMR test set, the external sets, and the 17 molecules. Molecules also present in QM9 are excluded from the external sets | `eval/step2_eval_qm9.py`, `eval/step2_eval_mol.py`, `eval/step31_eval_geo24.py`, `case_studies/15_qm9_overlap.py` (overlap with QM9) |
| 9. Comparison with 100,000 training atoms | Evaluate models trained on about 100,000 carbon atoms | `eval/step10_rmax_100k.py`, `eval/step11_eval_100k.py`, `eval/step11b_r2_100k.py` |
| 10. NMRNet | Build LMDB files with the split from step 1 and the exclusion from step 5, then fine-tune and run inference with the authors' code | `nmrnet/extract_sets.py` → `nmrnet/write_lmdb.py` → `nmrnet/finetune.sh` → `nmrnet/infer.sh` → `nmrnet/collect_nmrnet.py` → `nmrnet/make_nmrnet_tables.py` |
| 11. Summary | Tabulate the numbers of molecules in each split and after exclusion, and the values in the tables of the paper | `eval/step23_excluded_and_splits.py`, `eval/make_results_final.py` |

`case_studies/6_per_molecule_ood.py`, `case_studies/12_impg2_external.py`, and `case_studies/16_ood_seeds.py` contain shared functions loaded by the scripts in steps 7–9. Paths in the scripts reflect the directory layout of the machine on which they were written; change them to suit your environment.

## Environment

- EGNN training and inference, eSEN and MACE-OFF descriptors: PyTorch, PyTorch Geometric, fairchem-core, mace-torch
- UMA descriptors: fairchem-core (version with UMA support)
- SOAP and ACSF: DScribe
