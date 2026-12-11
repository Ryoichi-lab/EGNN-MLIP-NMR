#!/usr/bin/env python3
"""Task 2 (2026-11-14): evaluate the QM9 common test set for all 9 variants x seeds 42/43 under two rules, "complete graph" and "r_max" (inference only).
The common test set and procedure follow eval_common_test_seeds.py (intersection of the test folds of 13 variants; *_nogeo drops columns). The r_max rule removes edges with edge_attr[:,0] (distance) > r_max.
    python step2_eval_qm9.py --nucleus 13C  ->  results_qm9_13C.json
"""
import argparse, json, os, sys
import torch, torch.nn as nn
from sklearn.metrics import r2_score
H = os.path.expanduser("~"); sys.path.insert(0, f"{H}/qm9nmr/EGNN_PFP"); OUT = os.path.dirname(os.path.abspath(__file__))
os.chdir(f"{H}/qm9nmr/EGNN_PFP")
from torch_geometric.loader import DataLoader
from EGNN_holdout import BASE_DIR, NUCLEUS_CFG, VARIANT_CFG, EGNN_NMR, evaluate
from eval_common_test import load_test_fold
ap = argparse.ArgumentParser(); ap.add_argument("--nucleus", required=True); a = ap.parse_args(); nuc = a.nucleus
RM = json.load(open(f"{OUT}/rmax.json")); r = RM[f"rmax_{nuc}"]
# 2026-11-17: eSEN variants use v2 with aligned splits (esen_v2, esen_nogeo_v2). The common set is rebuilt as the intersection of the 9 variants' test folds
VDIR = {"esen": "esen_v2", "esen_nogeo": "esen_nogeo_v2"}
mattr, thr = NUCLEUS_CFG[nuc]["mask_attr"], NUCLEUS_CFG[nuc]["outlier_thr"]
VARS = ["baseline", "baseline_v2", "esen", "esen_nogeo", "uma12", "maceoff", "pfpv8", "soap", "acsf"]
dev = torch.device("cpu"); res = {"nucleus": nuc, "rmax": r, "results": {}, "esen_models": "v2"}
common = None
for v in VARS:
    ids = {g.mol_id for g in load_test_fold(nuc, VDIR.get(v, v), mattr, thr)}; common = ids if common is None else common & ids
res["n_common_mol"] = len(common); print("common test molecules", len(common), flush=True)
for v in VARS:
    vd = VDIR.get(v, v); vc = VARIANT_CFG[vd]; gs = sorted((g for g in load_test_fold(nuc, vd, mattr, thr) if g.mol_id in common), key=lambda g: g.mol_id)
    assert len(gs) == len(common), (v, len(gs))
    if "node_keep" in vc:
        for g in gs: g.x = g.x[:, :vc["node_keep"]].contiguous(); g.edge_attr = g.edge_attr[:, :vc["edge_keep"]].contiguous()
    n_cut = 0; gr = []
    for g in gs:
        k = g.edge_attr[:, 0] <= r; n_cut += int((~k).sum()); h = g.clone(); h.edge_index = g.edge_index[:, k]; h.edge_attr = g.edge_attr[k]; gr.append(h)
    n_atoms = int(sum(int(getattr(g, mattr).bool().sum()) for g in gs))
    for suf, sk in (("", "s42"), ("_s43", "s43")):
        ck = os.path.join(BASE_DIR, f"training_{nuc}_{vd}_holdout{suf}/best_model.pth")
        m = EGNN_NMR(in_node_nf=vc["in_node_nf"], in_edge_nf=vc["in_edge_nf"], hidden_nf=128, device=dev, act_fn=nn.SiLU(),
                     n_layers=7, coords_weight=1.0, attention=True, node_attr=True).to(dev)
        m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["model_state_dict"]); m.eval()
        for rule, data in (("full", gs), ("rmax", gr)):
            mae, p, t = evaluate(m, DataLoader(data, batch_size=64, shuffle=False, num_workers=0), dev, mattr)
            res["results"][f"{v}_{sk}_{rule}"] = {"mae": float(mae), "r2": float(r2_score(t, p)), "n_atoms_eval": int(len(t)), "n_atoms": n_atoms, "n_edges_cut": n_cut}
            print(f"{nuc} {v}_{sk}_{rule}: MAE={mae:.6f}  evaluated atoms {len(t)}/{n_atoms}  removed edges {n_cut}", flush=True)
    json.dump(res, open(f"{OUT}/results_qm9_{nuc}.json", "w"), indent=1)
