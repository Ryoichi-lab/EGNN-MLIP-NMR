#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build graphs using eSEN (OMol25) L=0 scalar features (128 dims) as node descriptors.

The design matches make_graph_13C.py / make_graph_1H.py exactly;
The goal is a control that **only swaps the 256-dim PFP descriptor for the 128-dim eSEN one**.

  Node features: eSEN(128) + one-hot element (5) + geometric (4) = 137 dims
  Edge features: [distance, cosine similarity, L2 distance, distance×cos] = 4 dims (also built from the descriptor)
  Split     : same KFold(n_splits=5, shuffle=True, random_state=42)

Since eSEN descriptors are stored under mol_XXXXXX.xyz molecule IDs,
they are mapped to dsgdb9 IDs via esen_mol_mapping.npz (output of build_esen_mapping.py).

Added 2026-11-15 (v2): --mapping esen_mol_mapping_v2.npz (table re-matching the 2,103 molecules lost to rounding) and
--folds-from <nucleus>_baseline (reuses that variant's per-fold molecule IDs so the split matches the other variants exactly), --out <output name>.
    python3 make_graph_esen.py --nucleus 13C --mapping esen_mol_mapping_v2.npz --folds-from 13C_baseline --out 13C_esen_v2

Usage:
    python3 make_graph_esen.py --nucleus 13C
    python3 make_graph_esen.py --nucleus 1H
"""

import argparse
import json
import os

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch_geometric.data import Data
from tqdm import tqdm

BASE_DIR = os.path.expanduser("~/qm9nmr")
NMR_FILE = os.path.join(BASE_DIR, "main/SI_DFT_NMR.txt")
XYZ_DIR = os.path.join(BASE_DIR, "split")
MAPPING = os.path.join(BASE_DIR, "EGNN_PFP/esen_mol_mapping.npz")
ESEN_DIR = os.path.expanduser("~/QM9_dipole_vector_eSEN/esen_allL_130k")

N_FOLDS = 5
RANDOM_SEED = 42
SOLVENT_COL = 0                      # 0=Gas
ELEM_TO_IDX = {"H": 0, "C": 1, "N": 2, "O": 3, "F": 4}
N_ELEM = 5

NUC = {
    "13C": {"element": "C", "mask": "c_mask", "out": "13C_esen"},
    "1H":  {"element": "H", "mask": "h_mask", "out": "1H_esen"},
}


def parse_nmr_file(filepath, target_element, solvent_col):
    print(f"[1/5] Parsing NMR data: {filepath}", flush=True)
    mol_data = {}
    with open(filepath) as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.isdigit():
            n_atoms = int(line)
            mol_key = lines[i + 1].strip() + ".xyz"
            shielding = []
            for j in range(i + 2, i + 2 + n_atoms):
                parts = lines[j].split()
                if parts[0] == target_element:
                    shielding.append(float(parts[1:][solvent_col]))
            if shielding:
                mol_data[mol_key] = np.array(shielding, dtype=np.float32)
            i += 2 + n_atoms
        else:
            i += 1
    print(f"  molecules containing {target_element}: {len(mol_data):,}", flush=True)
    return mol_data


def read_xyz(path):
    with open(path) as f:
        lines = f.readlines()
    n = int(lines[0].strip())
    atoms, pos = [], []
    for line in lines[2:2 + n]:
        p = line.split()
        atoms.append(p[0])
        pos.append([float(v.replace("*^", "e")) for v in p[1:4]])
    return atoms, np.array(pos, dtype=np.float32)


def build_node_features(positions, atoms, desc):
    center = positions.mean(axis=0)
    feats = []
    for i in range(len(positions)):
        dists = [np.linalg.norm(positions[i] - positions[j])
                 for j in range(len(positions)) if j != i]
        oh = np.zeros(N_ELEM, dtype=np.float32)
        oh[ELEM_TO_IDX.get(atoms[i], 0)] = 1.0
        feats.append(np.concatenate([
            desc[i], oh,
            [np.linalg.norm(positions[i] - center),
             np.min(dists) if dists else 0.0,
             np.mean(dists) if dists else 0.0,
             float(np.sum(np.array(dists) < 3.0))],
        ]))
    return np.array(feats, dtype=np.float32)


def build_edges(positions, desc):
    edge_index, edge_feats = [], []
    n = len(positions)
    norms = np.linalg.norm(desc, axis=1)
    for i in range(n):
        for j in range(i + 1, n):
            dist = float(np.linalg.norm(positions[i] - positions[j]))
            cos_sim = float(np.dot(desc[i], desc[j]) / (norms[i] * norms[j] + 1e-8))
            l2 = float(np.linalg.norm(desc[i] - desc[j]))
            f = [dist, cos_sim, l2, dist * cos_sim]
            edge_index.extend([[i, j], [j, i]])
            edge_feats.extend([f, f])
    return edge_index, edge_feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nucleus", choices=list(NUC), required=True)
    ap.add_argument("--mapping", default=MAPPING); ap.add_argument("--folds-from", default=None); ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = NUC[args.nucleus]
    out_dir = os.path.join(BASE_DIR, "EGNN_PFP/graphs", args.out or cfg["out"])
    mapping = args.mapping if os.path.isabs(args.mapping) else os.path.join(BASE_DIR, "EGNN_PFP", args.mapping)
    os.makedirs(out_dir, exist_ok=True)

    nmr = parse_nmr_file(NMR_FILE, cfg["element"], SOLVENT_COL)

    print(f"[2/5] Loading mapping: {mapping}", flush=True)
    m = np.load(mapping, allow_pickle=True)
    tag_of = dict(zip(m["dsgdb9"].tolist(), m["tag"].tolist()))
    perm_of = dict(zip(m["dsgdb9"].tolist(), list(m["perm"])))
    print(f"  Mapped molecules: {len(tag_of):,}", flush=True)

    keys = sorted(set(nmr) & set(tag_of))
    print(f"[3/5] NMR ∩ eSEN common molecules: {len(keys):,}", flush=True)

    all_keys = np.array(keys)
    if args.folds_from:   # reuse the fold assignment of another variant's graphs
        ks = set(keys); fold_keys = {}
        for fi in range(N_FOLDS):
            ids = [g.mol_id for g in torch.load(os.path.join(BASE_DIR, "EGNN_PFP/graphs", args.folds_from, f"fold_{fi}_graphs.pt"), weights_only=False)]
            fold_keys[fi] = [k for k in ids if k in ks]
            print(f"  fold {fi}: {len(fold_keys[fi]):,} of {len(ids):,} molecules in {args.folds_from} have eSEN", flush=True)
    else:
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        fold_keys = {k: all_keys[idx].tolist()
                     for k, (_, idx) in enumerate(kf.split(all_keys))}

    print("[4/5] Building graphs", flush=True)
    fold_graphs, n_fail = {}, 0
    for fi in range(N_FOLDS):
        graphs = []
        for key in tqdm(fold_keys[fi], desc=f"Fold {fi}"):
            atoms, positions = read_xyz(os.path.join(XYZ_DIR, key))
            ep = os.path.join(ESEN_DIR, f"{tag_of[key]}.xyz_esen.npz")
            if not os.path.exists(ep):
                n_fail += 1
                continue
            try:
                l0 = np.load(ep)["esen_l0"]
            except Exception:
                n_fail += 1
                continue
            perm = perm_of[key]
            if l0.shape[0] != len(atoms) or perm.max() >= l0.shape[0]:
                n_fail += 1
                continue
            desc = l0[perm].astype(np.float32)      # reorder to qm9nmr atom order

            tgt = [i for i, a in enumerate(atoms) if a == cfg["element"]]
            if not tgt or len(tgt) != len(nmr[key]):
                n_fail += 1
                continue

            ei, ef = build_edges(positions, desc)
            y = torch.full((len(atoms),), -1.0, dtype=torch.float32)
            for k, ai in enumerate(tgt):
                y[ai] = float(nmr[key][k])
            mask = torch.zeros(len(atoms), dtype=torch.bool)
            mask[tgt] = True

            g = Data(
                x=torch.FloatTensor(build_node_features(positions, atoms, desc)),
                pos=torch.FloatTensor(positions),
                edge_index=(torch.LongTensor(ei).T if ei
                            else torch.zeros((2, 0), dtype=torch.long)),
                edge_attr=(torch.FloatTensor(ef) if ef else torch.zeros((0, 4))),
                y=y, mol_id=key,
            )
            setattr(g, cfg["mask"], mask)
            graphs.append(g)
        fold_graphs[fi] = graphs
        torch.save(graphs, os.path.join(out_dir, f"fold_{fi}_graphs.pt"))
        print(f"  Fold {fi}: saved {len(graphs):,} graphs", flush=True)

    print(f"[5/5] Statistics (failed {n_fail:,})", flush=True)
    allg = [g for v in fold_graphs.values() for g in v]
    sh = np.concatenate([g.y[getattr(g, cfg["mask"])].numpy() for g in allg])
    stats = {
        "target": f"{args.nucleus}_NMR_shielding",
        "descriptor": "eSEN(OMol25) esen_l0 128-dim",
        "element": cfg["element"],
        "graph_type": "fully_connected",
        "node_feature_dim": int(allg[0].x.shape[1]),
        "edge_feature_dim": 4,
        "n_molecules": len(allg),
        "n_failed": int(n_fail),
        "fold_sizes": {str(i): len(fold_graphs[i]) for i in range(N_FOLDS)},
        "total_target_atoms": int(sum(getattr(g, cfg["mask"]).sum().item()
                                      for g in allg)),
        "split_method": (f"folds copied from {args.folds_from}" if args.folds_from else f"KFold(n_splits={N_FOLDS}, shuffle=True)"),
        "mapping": os.path.basename(mapping),
        "random_seed": RANDOM_SEED,
        "shielding_stats": {"min": float(sh.min()), "max": float(sh.max()),
                            "mean": float(sh.mean()), "std": float(sh.std())},
    }
    with open(os.path.join(out_dir, "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"Done -> {out_dir}  node dim {stats['node_feature_dim']}  "
          f"target atoms {stats['total_target_atoms']:,}", flush=True)


if __name__ == "__main__":
    main()
