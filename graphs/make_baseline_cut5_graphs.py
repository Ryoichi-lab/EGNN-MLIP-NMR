#!/usr/bin/env python3
"""Build two 5 Å cutoff versions from the QM9NMR baseline graphs (2026-11-14, anticipated reviewer point 1: isolating the effect of the complete graph).
  baseline_cut5  : edges limited to interatomic distance within 5 Å. Node features are the same 9 dims as baseline (one-hot 5 + geometric 4).
  baseline_local5: edges as above. From the node geometric features, drop distance to centroid (index 0) and mean distance to all atoms (index 2),
                   keeping only nearest-neighbor distance and number of atoms within 3 Å → 7 dims. All inputs are local (same slicing as exp_esen_cut5).
Input: graphs/{nuc}_baseline/fold_{0..4}_graphs.pt   Output: graphs/{nuc}_baseline_cut5/, graphs/{nuc}_baseline_local5/
"""
import json, os, sys, torch
G = os.path.expanduser("~/qm9nmr/EGNN_PFP/graphs"); RC = 5.0
def cut(g, local):
    k = g.edge_attr[:, 0] <= RC; g = g.clone()
    g.edge_index = g.edge_index[:, k]; g.edge_attr = g.edge_attr[k]
    if local: g.x = g.x[:, [0, 1, 2, 3, 4, 6, 8]].contiguous()
    return g
for nuc in sys.argv[1:] or ("13C", "1H"):
    for name, local in (("baseline_cut5", False), ("baseline_local5", True)):
        dst = f"{G}/{nuc}_{name}"; os.makedirs(dst, exist_ok=True)
        for f in range(5):
            gs = [cut(g, local) for g in torch.load(f"{G}/{nuc}_baseline/fold_{f}_graphs.pt", weights_only=False)]
            iso = sum(int((torch.bincount(g.edge_index[0], minlength=g.num_nodes) == 0).sum()) for g in gs)
            torch.save(gs, f"{dst}/fold_{f}_graphs.pt")
            print(nuc, name, f, len(gs), "molecules  node", gs[0].x.size(1), "dims  mean edges", round(sum(g.edge_index.size(1) for g in gs) / len(gs), 1), " isolated atoms", iso, flush=True)
        S = json.load(open(f"{G}/{nuc}_baseline/dataset_stats.json"))
        S.update({"graph_type": f"radius_{RC}A", "node_feature_dim": 7 if local else 9, "derived_from": f"{nuc}_baseline (make_baseline_cut5_graphs.py)"})
        json.dump(S, open(f"{dst}/dataset_stats.json", "w"), ensure_ascii=False, indent=2)
