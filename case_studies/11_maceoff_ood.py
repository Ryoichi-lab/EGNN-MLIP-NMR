#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the OOD case studies with **MACE-OFF23-small descriptors** as well.

Check that the claim "pretrained descriptors buy extrapolation" is not specific to PFP.
MACE-OFF23-small outperformed PFP on the common test set,
and its descriptors can be computed locally (PFP only on Matlantis).

Based on the existing case_studies graphs (PFP version), only the descriptor part is replaced:
  x         = [MACEOFF(192), one-hot(5), geometry(4)]   <- one-hot and geometry copied from the original graph
  edge_attr = [distance, cos similarity, L2 distance, distance×cos]   <- distance from the original graph, the rest recomputed from MACE-OFF
This keeps y / c_mask / h_mask / atom order / edge order identical to the original graphs,
so per-molecule values can be matched directly with the PFP and baseline versions.

    python 11_maceoff_ood.py --device cpu     # -> ../results/per_molecule_ood_maceoff.json
"""
import argparse
import importlib.util
import json
import os
from datetime import datetime

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser("~/qm9nmr")
GRAPHS = os.path.join(BASE, "EGNN_PFP/graphs/case_studies")
XYZ = os.path.join(BASE, "case_studies", "split_xyz")
DESC_NPZ = os.path.join(BASE, "case_studies", "case_studies_MACEOFF_descriptor.npz")
OUT = os.path.normpath(os.path.join(HERE, "..", "results", "per_molecule_ood_maceoff.json"))

CATEGORIES = ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]
NUC_CFG = {"13C": ("c_mask", -50.0), "1H": ("h_mask", 0.0)}
MACEOFF_DIM = 192

_spec = importlib.util.spec_from_file_location(
    "ood_eval", os.path.join(HERE, "6_per_molecule_ood.py"))
ood = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ood)


def read_xyz(path):
    with open(path) as f:
        L = f.read().split("\n")
    n = int(L[0].strip())
    sym, pos = [], []
    for ln in L[2:2 + n]:
        q = ln.split()
        sym.append(q[0])
        pos.append([float(v.replace("*^", "e")) for v in q[1:4]])
    return sym, np.array(pos, dtype=np.float64)


def build_descriptors(device):
    """Compute MACE-OFF23-small invariant descriptors for all case-study molecules."""
    if os.path.exists(DESC_NPZ):
        print(f"Using existing descriptors: {DESC_NPZ}")
        return dict(np.load(DESC_NPZ, allow_pickle=True))
    from ase import Atoms
    from mace.calculators import mace_off
    calc = mace_off(model="small", device=device, default_dtype="float32")
    out = {}
    for cat in CATEGORIES:
        files = sorted(f for f in os.listdir(os.path.join(XYZ, cat)) if f.endswith(".xyz"))
        for i, f in enumerate(files):
            sym, pos = read_xyz(os.path.join(XYZ, cat, f))
            d = calc.get_descriptors(Atoms(symbols=sym, positions=pos),
                                     invariants_only=True)
            out[f"{cat}/{f}"] = np.asarray(d, dtype=np.float32)
        print(f"  {cat}: {len(files)} molecules", flush=True)
    np.savez_compressed(DESC_NPZ, **out)
    print(f"Saved: {DESC_NPZ}")
    return out


def swap_descriptor(g, desc):
    """Replace only the descriptor part of the PFP graph with MACE-OFF."""
    from torch_geometric.data import Data
    n = g.x.shape[0]
    assert desc.shape == (n, MACEOFF_DIM), (desc.shape, n)
    x = torch.cat([torch.tensor(desc), g.x[:, 256:265]], dim=1)   # 192 + 5 + 4

    nrm = np.linalg.norm(desc, axis=1)
    src, dst = g.edge_index[0].numpy(), g.edge_index[1].numpy()
    cos = (desc[src] * desc[dst]).sum(1) / (nrm[src] * nrm[dst] + 1e-8)
    l2 = np.linalg.norm(desc[src] - desc[dst], axis=1)
    dist = g.edge_attr[:, 0].numpy()
    ea = torch.tensor(np.stack([dist, cos, l2, dist * cos], axis=1).astype(np.float32))

    out = Data(x=x, pos=g.pos, edge_index=g.edge_index, edge_attr=ea, y=g.y)
    out.c_mask, out.h_mask, out.mol_name = g.c_mask, g.h_mask, g.mol_name
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    desc_all = build_descriptors(args.device)

    # maceoff has in_node_nf=201 / in_edge_nf=4. Not in 6_'s VAR_CFG, so add it.
    ood.VAR_CFG["maceoff"] = (201, 4, slice(0, 201), slice(0, 4))

    res = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "note": "OOD evaluation with MACE-OFF23-small (192-dim) descriptors. "
                   "Graphs are the PFP ones with only the descriptor part replaced; "
                   "y, masks and atom order are identical to 6_per_molecule_ood.py."}
    for nucleus, (mask_attr, thr) in NUC_CFG.items():
        model = ood.load_model(
            os.path.join(BASE, "EGNN_PFP", f"training_{nucleus}_maceoff_holdout/best_model.pth"),
            "maceoff", device)
        res[nucleus] = {}
        for cat in CATEGORIES:
            gs = torch.load(os.path.join(GRAPHS, f"{cat}_graphs.pt"), weights_only=False)
            rows, n_skip = [], 0
            for g in gs:
                m = getattr(g, mask_attr).bool()
                if m.sum() == 0 or (g.y[m] < thr).any():
                    continue
                key = f"{cat}/{g.mol_name}.xyz"
                if key not in desc_all:
                    key = f"{cat}/{g.mol_name}"
                if key not in desc_all:
                    n_skip += 1
                    continue
                gg = swap_descriptor(g, desc_all[key])
                p = ood.predict_one(model, gg, "maceoff", device).ravel()[m.numpy()]
                t = g.y[m].numpy()
                rows.append({"name": g.mol_name, "n_atoms": int(m.sum()),
                             "n_heavy": int((g.x[:, 256] < 0.5).sum()),
                             "mae_maceoff": float(np.abs(p - t).mean())})
            res[nucleus][cat] = rows
            w = np.array([r["n_atoms"] for r in rows], dtype=float)
            agg = float(np.average([r["mae_maceoff"] for r in rows], weights=w)) if len(rows) else float("nan")
            print(f"{nucleus} {cat:14s} {len(rows):4d} molecules  atom-weighted MAE = {agg:.4f}"
                  + (f"  (skipped, no descriptor: {n_skip})" if n_skip else ""), flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"\nOutput: {OUT}")


if __name__ == "__main__":
    main()
