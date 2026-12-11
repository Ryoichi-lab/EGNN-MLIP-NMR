#!/usr/bin/env python3
"""Same evaluation as step11_eval_100k.py (r_max rule only), keeping per-atom predictions, to compute R² over all molecules of 40drugs and 12drugs (2026-11-23).
R² is computed over pooled atoms per set. MAE is checked against results_100k.json. Output: results_100k_r2.json.
Original description: evaluate the 100k-atom models (13C, baseline and eSEN v2, seeds 42/43) on all molecules of 40drugs and 12drugs (2026-11-18, Section 4.2 and Table 5).
Molecules identical to QM9 are included (same sets as Shiota et al.). Graphs and descriptors as in 17_shiota_drugs.py. Rules: complete graph and r_max
(r_max from each seed's 100k-atom training set, rmax_100k.json). As a check, the full-data eSEN v2 is evaluated the same way.
    python step11b_r2_100k.py  ->  results_100k_r2.json
"""
import json, os
import numpy as np, torch
from torch_geometric.data import Data
H = os.path.expanduser("~"); SC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "case_studies"); W = os.path.dirname(os.path.abspath(__file__))
ns = {"__file__": f"{SC}/16_ood_seeds.py"}; exec(compile(open(f"{SC}/16_ood_seeds.py").read().split("dev = torch.device")[0], "16", "exec"), ns)
ood, swap, DESC, NUC, GRAPHS = (ns[k] for k in ("ood", "swap", "DESC", "NUC", "GRAPHS"))
R100 = json.load(open(f"{W}/rmax_100k.json")); RM = json.load(open(f"{W}/rmax.json"))
def cut(g, r): k = g.edge_attr[:, 0] <= r; return Data(x=g.x, pos=g.pos, edge_index=g.edge_index[:, k], edge_attr=g.edge_attr[k])
RUNS = [("baseline", "baseline", "_100k_s42", R100["baseline_s42"]["rmax"]), ("baseline", "baseline", "_100k_s43", R100["baseline_s43"]["rmax"]),
        ("esen", "esen_v2", "_100k_s42", R100["esen_v2_s42"]["rmax"]), ("esen", "esen_v2", "_100k_s43", R100["esen_v2_s43"]["rmax"]),
        ("esen", "esen_v2", "", RM["rmax_13C"]), ("esen", "esen_v2", "_s43", RM["rmax_13C"])]
CATS = ["40drugs", "12drugs"]; mattr, thr = NUC["13C"]; dev = torch.device("cpu")
G = {c: torch.load(f"{GRAPHS}/{c}_graphs.pt", weights_only=False) for c in CATS}; res = {}; OLD = json.load(open(f"{W}/results_100k.json"))
for v, d, s, r in RUNS:
    mod = ood.load_model(f"{H}/qm9nmr/EGNN_PFP/training_13C_{d}_holdout{s}/best_model.pth", v, dev)
    key = f"{d}{s or '_s42'}_rmax"; res[key] = {"rmax": r}
    for c in CATS:
        P, T = [], []
        for g in G[c]:
            m = getattr(g, mattr).bool()
            if m.sum() == 0 or (g.y[m] < thr).any(): continue
            gg = swap(g, DESC[v][f"{c}/{g.mol_name}.xyz"]) if v in DESC else g
            gg = cut(gg, r)
            with torch.no_grad(): p = ood.predict_one(mod, gg, v, dev).ravel()[m.numpy()]
            P.append(np.asarray(p, float)); T.append(g.y[m].numpy().astype(float))
        p, t = np.concatenate(P), np.concatenate(T); e = p - t
        mae = float(np.abs(e).mean()); r2 = float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum())
        assert abs(mae - OLD[key][c]["mae"]) < 1e-5 and len(t) == OLD[key][c]["n_atoms"], (key, c, mae, OLD[key][c]["mae"])
        res[key][c] = {"mae": mae, "r2": r2, "n_atoms": int(len(t)), "pred": p.tolist(), "true": t.tolist()}
    print(f"{key:28s}", " ".join(f"{c}: MAE {res[key][c]['mae']:.4f} R2 {res[key][c]['r2']:.6f} ({res[key][c]['n_atoms']} atoms)" for c in CATS), flush=True)
json.dump(res, open(f"{W}/results_100k_r2.json", "w"))
