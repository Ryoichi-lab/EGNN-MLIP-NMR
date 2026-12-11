#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
# SOAP version (non-MLIP local descriptor, ~/qm9nmr/local_desc/compute_local_desc.py): only the descriptor file and output path are swapped (2026-10-11). Split and feature construction are identical to make_graph_13C.py.
Graph construction script for the QM9NMR dataset (¹³C NMR)
- Node features: PFP descriptor (256) + one-hot element (5) + distance features (4) = 265 dims
- Edges: complete graph (no cutoff)
- Edge features: [distance, cosine similarity, L2 distance, distance×cosine similarity] = 4 dims
- Target: ¹³C shielding constants of carbon atoms (gas phase, column 1)
- Data split: 5-fold KFold (per molecule), each fold saved separately
  Any folds can be combined at training time
  Example: 80/20 → train=fold0-3, val/test=fold4
  Follows the GroupKFold of prior work (matlantis-contrib)
"""

import os
import json
import numpy as np
import torch
from torch_geometric.data import Data
from sklearn.model_selection import KFold
from tqdm import tqdm

# ===== Paths =====
BASE_DIR     = os.path.expanduser("~/qm9nmr")
NMR_FILE     = os.path.join(BASE_DIR, "main/SI_DFT_NMR.txt")
XYZ_DIR      = os.path.join(BASE_DIR, "split")
DESC_FILE    = os.path.join(BASE_DIR, "QM9NMR_SOAP_descriptor.npz")
OUTPUT_DIR   = os.path.join(BASE_DIR, "EGNN_PFP/graphs/13C_soap")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TARGET_ELEMENT = 'C'
TARGET_Z       = 6
SOLVENT_COL    = 0   # 0=Gas, 1=CCl4, 2=THF, 3=Acetone, 4=Methanol, 5=DMSO
N_FOLDS        = 5    # each fold saved separately, combined at training time
RANDOM_SEED    = 42

ELEM_TO_IDX  = {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4}  # for one-hot
N_ELEM       = 5

print("=" * 60)
print("QM9NMR ¹³C NMR graph construction")
print(f"  Solvent: Gas phase (col={SOLVENT_COL})")
print(f"  Complete graph × all-atom nodes (H, C, N, O, F)")
print("=" * 60)


# ===== Load NMR data =====
def parse_nmr_file(filepath, target_element, solvent_col):
    """
    Parse SI_DFT_NMR.txt.
    Returns: {mol_name: {'elements': [...], 'shielding': [...]}}
    """
    print(f"\n[1/4] Parsing NMR data: {filepath}")
    mol_data = {}
    with open(filepath) as f:
        lines = f.readlines()

    i = 0
    mol_count = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.isdigit():
            n_atoms   = int(line)
            mol_name  = lines[i + 1].strip()          # e.g. dsgdb9_000001
            mol_key   = mol_name + ".xyz"              # e.g. dsgdb9_000001.xyz
            target_shielding = []
            for j in range(i + 2, i + 2 + n_atoms):
                parts = lines[j].split()
                elem  = parts[0]
                if elem == target_element:
                    vals = [float(v) for v in parts[1:]]
                    target_shielding.append(vals[solvent_col])
            if target_shielding:
                mol_data[mol_key] = {
                    'shielding': np.array(target_shielding, dtype=np.float32)
                }
            i += 2 + n_atoms
            mol_count += 1
        else:
            i += 1

    print(f"  Total molecules: {mol_count}")
    print(f"  molecules containing {target_element} atoms: {len(mol_data)}")
    return mol_data


# ===== Utilities =====
def read_xyz(xyz_path):
    with open(xyz_path) as f:
        lines = f.readlines()
    n = int(lines[0].strip())
    atoms, positions = [], []
    for line in lines[2:2 + n]:
        parts = line.split()
        atoms.append(parts[0])
        positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return atoms, np.array(positions, dtype=np.float32)


def build_node_features(positions, atoms, pfp_desc):
    """PFP(256) + one-hot element (5) + distance features (4) = 265 dims"""
    center = positions.mean(axis=0)
    feats  = []
    for i in range(len(positions)):
        dists = [np.linalg.norm(positions[i] - positions[j])
                 for j in range(len(positions)) if j != i]
        oh = np.zeros(N_ELEM, dtype=np.float32)
        oh[ELEM_TO_IDX.get(atoms[i], 0)] = 1.0
        feat = np.concatenate([
            pfp_desc[i],                                    # 256
            oh,                                             # 5 (one-hot)
            [np.linalg.norm(positions[i] - center),        # dist to center
             np.min(dists) if dists else 0.0,               # min dist
             np.mean(dists) if dists else 0.0,              # mean dist
             float(np.sum(np.array(dists) < 3.0))]         # coordination
        ])
        feats.append(feat)
    return np.array(feats, dtype=np.float32)


def build_edges_fully_connected(positions, pfp_desc):
    """Complete graph (bidirectional edges), 4-dim edge features"""
    edge_index, edge_feats = [], []
    n = len(positions)
    for i in range(n):
        for j in range(i + 1, n):
            dist   = float(np.linalg.norm(positions[i] - positions[j]))
            dot    = float(np.dot(pfp_desc[i], pfp_desc[j]))
            norm_i = float(np.linalg.norm(pfp_desc[i]))
            norm_j = float(np.linalg.norm(pfp_desc[j]))
            cos_sim = dot / (norm_i * norm_j + 1e-8)
            l2_dist = float(np.linalg.norm(pfp_desc[i] - pfp_desc[j]))
            feat = [dist, cos_sim, l2_dist, dist * cos_sim]
            edge_index.extend([[i, j], [j, i]])
            edge_feats.extend([feat, feat])
    return edge_index, edge_feats


def create_graph(mol_key, xyz_dir, pfp_data, nmr_data):
    xyz_path = os.path.join(xyz_dir, mol_key)
    atoms, positions = read_xyz(xyz_path)
    pfp_desc = pfp_data[mol_key]

    if len(atoms) != pfp_desc.shape[0]:
        return None

    target_indices = [i for i, a in enumerate(atoms) if a == TARGET_ELEMENT]
    if len(target_indices) == 0:
        return None
    if len(target_indices) != len(nmr_data[mol_key]['shielding']):
        return None

    node_feats = build_node_features(positions, atoms, pfp_desc)
    edge_index, edge_feats = build_edges_fully_connected(positions, pfp_desc)

    # Target: values only for target atoms, -1 otherwise
    y = torch.full((len(atoms),), -1.0, dtype=torch.float32)
    for idx, atom_i in enumerate(target_indices):
        y[atom_i] = float(nmr_data[mol_key]['shielding'][idx])

    # Masks
    mask = torch.zeros(len(atoms), dtype=torch.bool)
    mask[target_indices] = True

    return Data(
        x          = torch.FloatTensor(node_feats),
        pos        = torch.FloatTensor(positions),
        edge_index = torch.LongTensor(edge_index).T if edge_index else torch.zeros((2, 0), dtype=torch.long),
        edge_attr  = torch.FloatTensor(edge_feats) if edge_feats else torch.zeros((0, 4)),
        y          = y,
        c_mask     = mask,
        mol_id     = mol_key
    )


# ===== Main =====

# 1. Load NMR data
nmr_data = parse_nmr_file(NMR_FILE, TARGET_ELEMENT, SOLVENT_COL)

# 2. Load PFP descriptors
print(f"\n[2/4] Loading PFP descriptors: {DESC_FILE}")
pfp_data = np.load(DESC_FILE, allow_pickle=True)
pfp_keys = set(pfp_data.keys())
print(f"  PFP molecules: {len(pfp_keys)}")
sample_key = list(pfp_keys)[0]
print(f"  Descriptor dim: {pfp_data[sample_key].shape}")

# 3. Extract common molecules and make a 5-fold split (each fold saved separately)
print(f"\n[3/4] Data split (5-fold KFold: each fold saved separately)")
common_keys = sorted(set(nmr_data.keys()) & pfp_keys)
print(f"  NMR ∩ PFP common molecules: {len(common_keys)}")

all_keys = np.array(common_keys)
kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
fold_keys = {}
for fold_idx, (_, held_idx) in enumerate(kf.split(all_keys)):
    fold_keys[fold_idx] = all_keys[held_idx].tolist()
    print(f"  Fold {fold_idx}: {len(fold_keys[fold_idx])} molecules")

# 4. Build graphs (per fold)
def build_graphs(keys, split_name):
    graphs, failed = [], []
    for mol_key in tqdm(keys, desc=split_name):
        g = create_graph(mol_key, XYZ_DIR, pfp_data, nmr_data)
        if g is not None:
            graphs.append(g)
        else:
            failed.append(mol_key)
    print(f"  {split_name}: {len(graphs)} succeeded / {len(failed)} failed")
    return graphs

print(f"\n[4/4] Building graphs...")
fold_graphs = {}
for fold_idx in range(N_FOLDS):
    fold_graphs[fold_idx] = build_graphs(fold_keys[fold_idx], f"Fold {fold_idx}")

# 5. Save per fold
for fold_idx in range(N_FOLDS):
    torch.save(fold_graphs[fold_idx],
               os.path.join(OUTPUT_DIR, f"fold_{fold_idx}_graphs.pt"))

# 6. Statistics
all_graphs    = [g for fold in fold_graphs.values() for g in fold]
total_target  = sum(g.c_mask.sum().item() for g in all_graphs)
all_shielding = np.concatenate([g.y[g.c_mask].numpy() for g in all_graphs])

stats = {
    'target':           '13C_NMR_shielding',
    'element':          TARGET_ELEMENT,
    'solvent':          'Gas phase',
    'solvent_col':      SOLVENT_COL,
    'graph_type':       'fully_connected',
    'node_feature_dim': int(fold_graphs[0][0].x.shape[1]),
    'edge_feature_dim': 4,
    'n_common_molecules': len(common_keys),
    'fold_sizes':       {str(i): len(fold_graphs[i]) for i in range(N_FOLDS)},
    'total_target_atoms': int(total_target),
    'split_method':     f'KFold(n_splits={N_FOLDS}, shuffle=True)',
    'n_folds':          N_FOLDS,
    'random_seed':      RANDOM_SEED,
    'usage':            '80/20: train=fold0+1+2+3, val/test=fold4  |  60/20/20: train=fold0+1+2, val=fold3, test=fold4',
    'shielding_stats': {
        'min':  float(all_shielding.min()),
        'max':  float(all_shielding.max()),
        'mean': float(all_shielding.mean()),
        'std':  float(all_shielding.std()),
    }
}
with open(os.path.join(OUTPUT_DIR, "dataset_stats.json"), 'w') as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)

print(f"\n{'='*60}")
print(f"Done! -> {OUTPUT_DIR}")
for fold_idx in range(N_FOLDS):
    print(f"  Fold {fold_idx}: {len(fold_graphs[fold_idx])} graphs → fold_{fold_idx}_graphs.pt")
print(f"\n  [Usage example]")
print(f"  80/20 (as in the original paper): train=fold0+1+2+3, val/test=fold4")
print(f"  60/20/20:         train=fold0+1+2, val=fold3, test=fold4")
print(f"\n  Node feature dim: {stats['node_feature_dim']}")
print(f"  Total {TARGET_ELEMENT} atoms (targets): {total_target}")
print(f"  Shielding stats: {all_shielding.mean():.2f} ± {all_shielding.std():.2f} ppm")
print(f"  Range: {all_shielding.min():.2f} ~ {all_shielding.max():.2f} ppm")
print(f"{'='*60}")
