#!/usr/bin/env python3
"""step11_eval_100k.py と同じ評価（r_max ルールのみ）で原子ごとの予測を残し、40drugs と 12drugs の全分子の R² を出す（2026-11-23）。
R² は集合ごとに原子をまとめて計算する。MAE が results_100k.json と一致することを確かめる。出力は results_100k_r2.json。
以下は元の説明：10 万原子版（13C、baseline と eSEN v2、seed 42・43）を 40drugs と 12drugs の全分子で評価する（2026-11-18、4.2 節と Table 5）。
QM9 と同一の分子も含める（Shiota らと同じ集合）。グラフ・記述子は 17_shiota_drugs.py と同じ。ルールは完全グラフと r_max
（r_max は seed ごとの 10 万原子の訓練集合の値、rmax_100k.json）。確認のため、全データ版の eSEN v2 も同じ手順で評価する。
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
