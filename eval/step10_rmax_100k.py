#!/usr/bin/env python3
"""Compute r_max for each training set of the 100k-atom version (13C) (2026-11-18).
Training molecules are reselected as in EGNN_holdout.py (read folds 0-2, remove outliers, subsample_by_atoms(seed)),
and r_max is the maximum of the intramolecular max interatomic distances. Also checks that baseline and esen_v2 select the same molecules.
    python step10_rmax_100k.py  ->  rmax_100k.json
"""
import json, os, sys
import numpy as np, torch
H = os.path.expanduser("~"); E = f"{H}/qm9nmr/EGNN_PFP"; sys.path.insert(0, E)
import importlib.util
s = importlib.util.spec_from_file_location("eh", f"{E}/EGNN_holdout.py"); eh = importlib.util.module_from_spec(s); sys.argv = ["x"]; s.loader.exec_module(eh)
def dmax(g): p = g.pos.double(); return float(torch.cdist(p, p).max())
def name(g):
    for k in ("mol_name", "name", "mol_id", "idx"):
        if hasattr(g, k): return str(getattr(g, k))
    return None
out = {}
for v, gd in (("baseline", "13C_baseline"), ("esen_v2", "13C_esen_v2")):
    cfg = eh.NUCLEUS_CFG["13C"]
    tr, _ = eh.load_split(f"{E}/graphs/{gd}", [0, 1, 2], cfg["mask_attr"], cfg["outlier_thr"])
    for seed in (42, 43):
        sub, n = eh.subsample_by_atoms(tr, cfg["mask_attr"], 100000, seed=seed)
        ds = [dmax(g) for g in sub]; i = int(np.argmax(ds))
        out[f"{v}_s{seed}"] = {"n_mol": len(sub), "n_atoms": n, "rmax": max(ds), "argmax": name(sub[i]), "names": [name(g) for g in sub]}
        print(v, seed, len(sub), n, max(ds), name(sub[i]), flush=True)
for seed in (42, 43):
    a, b = out[f"baseline_s{seed}"]["names"], out[f"esen_v2_s{seed}"]["names"]
    out[f"same_mols_s{seed}"] = (a == b) if a[0] is not None else None
    print("same molecules s", seed, out[f"same_mols_s{seed}"])
for k in list(out):
    if isinstance(out[k], dict): out[k].pop("names")
json.dump(out, open(f"{H}/qm9nmr/rmax/rmax_100k.json", "w"), indent=1)
