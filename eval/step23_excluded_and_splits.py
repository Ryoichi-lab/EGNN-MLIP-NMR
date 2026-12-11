#!/usr/bin/env python3
"""Write QM9NMR molecules excluded by thresholds and per-fold molecule IDs (CPU, only reads graphs).
Exclusion follows load_split in EGNN_holdout.py: molecules with no target atoms, or with at least one target atom whose shielding constant is below the threshold (13C −50 ppm, 1H 0 ppm).
Graphs: graphs/<nucleus>_baseline/fold_<k>_graphs.pt (splits are the same for all variants; for esen_v2, per-fold mol_id sets are checked for agreement).
Output: tables/excluded_qm9nmr_{13C,1H}.csv, tables/split_qm9nmr_mol_ids.csv (mol_id, nucleus, fold, role, excluded), and summary for notes tables/excluded_qm9nmr_summary.json
    ~/miniconda3/envs/fairchem_env/bin/python step23_excluded_and_splits.py
"""
import csv, json, os, sys
import torch
H = os.path.expanduser("~"); W = os.path.dirname(os.path.abspath(__file__)); O = f"{W}/results_nmrnet_1121/tables"; G = f"{H}/qm9nmr/EGNN_PFP/graphs"
CFG = {"13C": ("c_mask", -50.0, "C"), "1H": ("h_mask", 0.0, "H")}
ROLE = {0: "train", 1: "train", 2: "train", 3: "val", 4: "test"}
summ = {}; split_rows = []
for nuc, (ma, thr, el) in CFG.items():
    ex_rows = []; summ[nuc] = {"threshold_ppm": thr, "per_fold": {}}
    for k in range(5):
        gs = torch.load(f"{G}/{nuc}_baseline/fold_{k}_graphs.pt", weights_only=False); ids = []
        nex = nempty = 0
        for g in gs:
            m = getattr(g, ma).bool(); y = g.y[m]; ids.append(str(g.mol_id))
            empty = int(m.sum()) == 0; bad = bool((y < thr).any()) if not empty else False
            if empty or bad:
                nex += 1; nempty += empty
                ex_rows.append([str(g.mol_id), k, ROLE[k], "no_target_atom" if empty else "below_threshold",
                                int(m.sum()), int((y < thr).sum()), float(y.min()) if not empty else ""])
            split_rows.append([str(g.mol_id), nuc, k, ROLE[k], int(empty or bad)])
        summ[nuc]["per_fold"][k] = {"n_mol": len(gs), "n_excluded": nex, "n_excluded_no_target": nempty, "n_kept": len(gs) - nex}
        ids_set = set(ids)
        p = f"{G}/{nuc}_esen_v2/fold_{k}_graphs.pt"
        ge = torch.load(p, weights_only=False); summ[nuc]["per_fold"][k]["same_mol_ids_as_esen_v2"] = ({str(g.mol_id) for g in ge} == ids_set); del ge
        del gs; print(nuc, k, summ[nuc]["per_fold"][k], flush=True)
    summ[nuc]["n_excluded_total"] = len(ex_rows)
    with open(f"{O}/excluded_qm9nmr_{nuc}.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["mol_id", "fold", "role", "reason", "n_target_atoms", f"n_atoms_below_{thr:g}ppm", "min_target_shielding_ppm"]); w.writerows(ex_rows)
with open(f"{O}/split_qm9nmr_mol_ids.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["mol_id", "nucleus", "fold", "role_holdout_60_20_20", "excluded_by_threshold"]); w.writerows(split_rows)
json.dump(summ, open(f"{O}/excluded_qm9nmr_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
