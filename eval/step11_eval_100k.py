#!/usr/bin/env python3
"""10 万原子版（13C、baseline と eSEN v2、seed 42・43）を 40drugs と 12drugs の全分子で評価する（2026-11-18、4.2 節と Table 5）。
QM9 と同一の分子も含める（Shiota らと同じ集合）。グラフ・記述子は 17_shiota_drugs.py と同じ。ルールは完全グラフと r_max
（r_max は seed ごとの 10 万原子の訓練集合の値、rmax_100k.json）。確認のため、全データ版の eSEN v2 も同じ手順で評価する。
    python step11_eval_100k.py  ->  results_100k.json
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
G = {c: torch.load(f"{GRAPHS}/{c}_graphs.pt", weights_only=False) for c in CATS}; res = {}
for v, d, s, r in RUNS:
    mod = ood.load_model(f"{H}/qm9nmr/EGNN_PFP/training_13C_{d}_holdout{s}/best_model.pth", v, dev)
    for rule in ("full", "rmax"):
        key = f"{d}{s or '_s42'}_{rule}"; res[key] = {"rmax": r if rule == "rmax" else None}
        for c in CATS:
            rows = []
            for g in G[c]:
                m = getattr(g, mattr).bool()
                if m.sum() == 0 or (g.y[m] < thr).any(): continue
                gg = swap(g, DESC[v][f"{c}/{g.mol_name}.xyz"]) if v in DESC else g
                if rule == "rmax": gg = cut(gg, r)
                with torch.no_grad(): p = ood.predict_one(mod, gg, v, dev).ravel()[m.numpy()]
                rows.append([g.mol_name, int(m.sum()), float(np.abs(p - g.y[m].numpy()).mean())])
            w = np.array([x[1] for x in rows], float)
            res[key][c] = {"mae": float(np.average([x[2] for x in rows], weights=w)), "n_mol": len(rows), "n_atoms": int(w.sum()), "per_mol": rows}
        print(f"{key:28s}", " ".join(f"{c}={res[key][c]['mae']:.4f} ({res[key][c]['n_mol']} mol, {res[key][c]['n_atoms']} atoms)" for c in CATS), flush=True)
json.dump(res, open(f"{W}/results_100k.json", "w"), indent=1)
