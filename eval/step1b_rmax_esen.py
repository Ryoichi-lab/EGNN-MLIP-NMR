#!/usr/bin/env python3
"""eSEN 系（esen、esen_nogeo）は分子の分割がほかの変種と違うので、eSEN 自身の訓練 fold（0〜2）から r_max を求める（2026-11-14）。
条件は step1_rmax.py と同じ（座標から float64、学習と同じ外れ値の除外）。出力: rmax.json に rmax_esen_13C、rmax_esen_1H を追記。"""
import json, os, numpy as np, torch
H = os.path.expanduser("~"); G = f"{H}/qm9nmr/EGNN_PFP/graphs"; OUT = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{OUT}/rmax.json"))
for nuc, (mattr, thr) in {"13C": ("c_mask", -50.0), "1H": ("h_mask", 0.0)}.items():
    best = (0.0, None); n = 0
    for f in (0, 1, 2):
        for g in torch.load(f"{G}/{nuc}_esen/fold_{f}_graphs.pt", weights_only=False):
            m = getattr(g, mattr).bool()
            if not m.sum() or (g.y[m] < thr).any(): continue
            p = g.pos.double().numpy(); d = float(np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)).max()); n += 1
            if d > best[0]: best = (d, g.mol_id)
    R[f"rmax_esen_{nuc}"] = best[0]; R[f"rmax_esen_{nuc}_argmax"] = best[1]; R[f"n_train_esen_{nuc}"] = n
    print(nuc, "eSEN の訓練", n, "分子  r_max", best[0], best[1], "  （ほかの変種の r_max", R[f"rmax_{nuc}"], "）", flush=True)
json.dump(R, open(f"{OUT}/rmax.json", "w"), indent=1)
