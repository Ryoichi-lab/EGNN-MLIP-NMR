#!/usr/bin/env python3
"""Evaluate the 5 external test sets (pyrimidinone, 40drugs, GDB, 12drugs, PAH) with holdout models for seeds 42/43/44.
Setup: baseline, baseline_v2, esen, esen_nogeo (3 seeds) and maceoff, maceoff_nogeo (seed 42 only).
Graphs are fully connected (as in training). Molecules identical to QM9 (15_qm9_overlap.py) are excluded from aggregates.
    python 16_ood_seeds.py  ->  ../results/ood_seeds.json(per-molecule MAE and per-set atom-weighted MAE)
"""
import importlib.util, json, os
import numpy as np, torch
from torch_geometric.data import Data
HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.expanduser("~/qm9nmr")
GRAPHS = f"{BASE}/EGNN_PFP/graphs/case_studies"
OUT = os.path.join(HERE, "..", "results", "ood_seeds.json")
CATS = ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]
NUC = {"13C": ("c_mask", -50.0), "1H": ("h_mask", 0.0)}
spec = importlib.util.spec_from_file_location("ood", f"{HERE}/6_per_molecule_ood.py"); ood = importlib.util.module_from_spec(spec); spec.loader.exec_module(ood)
ood.VAR_CFG.update({"esen": (137, 4, slice(0, 137), slice(0, 4)), "esen_nogeo": (133, 1, slice(0, 133), slice(0, 1)),
                    "maceoff": (201, 4, slice(0, 201), slice(0, 4)), "maceoff_nogeo": (197, 1, slice(0, 197), slice(0, 1))})
DESC = {"esen": dict(np.load(f"{BASE}/case_studies/case_studies_ESEN_descriptor.npz", allow_pickle=True)),
        "maceoff": dict(np.load(f"{BASE}/case_studies/case_studies_MACEOFF_descriptor.npz", allow_pickle=True))}
OVL = json.load(open(os.path.join(HERE, "..", "results", "qm9_overlap.json")))
RUNS = [(v, s) for v in ("baseline", "baseline_v2", "esen", "esen_nogeo") for s in ("", "_s43", "_s44")] + [("maceoff", ""), ("maceoff_nogeo", "")]


def swap(g, desc):
    src, dst = g.edge_index[0].numpy(), g.edge_index[1].numpy(); nrm = np.linalg.norm(desc, axis=1)
    cos = (desc[src] * desc[dst]).sum(1) / (nrm[src] * nrm[dst] + 1e-8); l2 = np.linalg.norm(desc[src] - desc[dst], axis=1)
    dist = g.edge_attr[:, 0].numpy()
    return Data(x=torch.cat([torch.tensor(desc, dtype=torch.float32), g.x[:, 256:265]], 1), pos=g.pos, edge_index=g.edge_index,
                edge_attr=torch.tensor(np.stack([dist, cos, l2, dist * cos], 1).astype(np.float32)))


dev = torch.device("cpu"); res = {}
G = {c: torch.load(f"{GRAPHS}/{c}_graphs.pt", weights_only=False) for c in CATS}
for nuc, (mattr, thr) in NUC.items():
    res[nuc] = {}
    for v, s in RUNS:
        mod = ood.load_model(f"{BASE}/EGNN_PFP/training_{nuc}_{v}_holdout{s}/best_model.pth", v, dev)
        key = f"{v}{s or '_s42'}"; res[nuc][key] = {}
        for c in CATS:
            rows = []
            for g in G[c]:
                m = getattr(g, mattr).bool()
                if m.sum() == 0 or (g.y[m] < thr).any() or g.mol_name in OVL[c]["in_qm9"]:
                    continue
                dk = v.split("_nogeo")[0]
                gg = swap(g, DESC[dk][f"{c}/{g.mol_name}.xyz"]) if dk in DESC else g
                with torch.no_grad():
                    p = ood.predict_one(mod, gg, v, dev).ravel()[m.numpy()]
                rows.append([g.mol_name, int(m.sum()), float(np.abs(p - g.y[m].numpy()).mean())])
            w = np.array([r[1] for r in rows], float)
            res[nuc][key][c] = {"mae": float(np.average([r[2] for r in rows], weights=w)), "n_mol": len(rows), "n_atoms": int(w.sum()), "per_mol": rows}
        allw = sum(res[nuc][key][c]["n_atoms"] for c in CATS)
        res[nuc][key]["all"] = sum(res[nuc][key][c]["mae"] * res[nuc][key][c]["n_atoms"] for c in CATS) / allw
        print(nuc, f"{key:20s}", " ".join(f"{c}={res[nuc][key][c]['mae']:.3f}" for c in CATS), f"all={res[nuc][key]['all']:.3f}", flush=True)
json.dump(res, open(OUT, "w"))
