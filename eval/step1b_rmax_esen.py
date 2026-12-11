#!/usr/bin/env python3
"""eSEN variants (esen, esen_nogeo) have a different molecule split from other variants, so r_max is computed from eSEN's own training folds (0-2) (2026-11-14).
Conditions as in step1_rmax.py (float64 from coordinates, same outlier exclusion as training). Output: appends rmax_esen_13C and rmax_esen_1H to rmax.json."""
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
    print(nuc, "eSEN training", n, "molecules  r_max", best[0], best[1], "  (r_max of other variants", R[f"rmax_{nuc}"], ")", flush=True)
json.dump(R, open(f"{OUT}/rmax.json", "w"), indent=1)
