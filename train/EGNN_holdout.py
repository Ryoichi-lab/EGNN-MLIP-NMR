#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
QM9NMR NMR shielding constant prediction - 60/20/20 independent holdout evaluation

Split as designed in dataset_stats.json:
    train = fold0 + fold1 + fold2   (60%)
    val   = fold3                   (20%, for early stopping and model selection)
    test  = fold4                   (20%, never used for training)

With --train-atoms, molecules are sampled from the train pool until the number of target-nucleus atoms
reaches the given value (paper Table 4,
matching the 100K training size).

Usage:
    python3 EGNN_holdout.py --nucleus 13C --variant pfp
    python3 EGNN_holdout.py --nucleus 13C --variant pfp --train-atoms 100000
"""

import argparse
import json
import math
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import r2_score
try:                                   # PyG 2.x
    from torch_geometric.loader import DataLoader
except ImportError:                    # PyG 1.x / 2.0
    from torch_geometric.data import DataLoader
from tqdm import tqdm

BASE_DIR = os.path.expanduser("~/qm9nmr/EGNN_PFP")

# Per-nucleus settings (same as the existing CV script)
NUCLEUS_CFG = {
    "13C": {"mask_attr": "c_mask", "outlier_thr": -50.0},
    "1H":  {"mask_attr": "h_mask", "outlier_thr": 0.0},
}

# Per-variant model settings
VARIANT_CFG = {
    "pfp":         {"graph_suffix": "",             "in_node_nf": 265, "in_edge_nf": 4},
    "baseline":    {"graph_suffix": "_baseline",    "in_node_nf": 9,   "in_edge_nf": 1},
    # baseline_v2 uses element one-hot only (no geometric features). In in-distribution 5-fold CV
    # This was best for ¹³C, so it is included in the holdout comparison too.
    "baseline_v2": {"graph_suffix": "_baseline_v2", "in_node_nf": 5,   "in_edge_nf": 1},
    # Versions isolating the effect of the complete graph (2026-11-14, make_baseline_cut5_graphs.py). cut5: edges within 5 Å only; local5: also only the 2 local geometric features.
    "baseline_cut5":   {"graph_suffix": "_baseline_cut5",   "in_node_nf": 9, "in_edge_nf": 1},
    "baseline_local5": {"graph_suffix": "_baseline_local5", "in_node_nf": 7, "in_edge_nf": 1},
    # Variants keeping PFP descriptors but dropping geometric features (PFP 256 + one-hot 5 = 261 dims)
    "pfp_nogeo":   {"graph_suffix": "_pfp_nogeo",   "in_node_nf": 261, "in_edge_nf": 1},
    # Variants with the descriptor swapped for eSEN (OMol25) L=0 scalars, 128 dims.
    # Same design as the PFP version (descriptor + one-hot 5 + geometric 4; edge features also built from the descriptor).
    "esen":        {"graph_suffix": "_esen",        "in_node_nf": 137, "in_edge_nf": 4},
    # Variants with the descriptor swapped for MACE-OFF23-small invariants, 192 dims (+ one-hot 5 + geometric 4).
    "maceoff":     {"graph_suffix": "_maceoff",     "in_node_nf": 201, "in_edge_nf": 4},
    "uma12":       {"graph_suffix": "_uma12",       "in_node_nf": 137, "in_edge_nf": 4},
    # eSEN version with split aligned to the other variants (2026-11-15). Uses mapping v2 (restores the 2,103 molecules lost to rounding) and the fold assignment of the baseline graphs (make_graph_esen.py --folds-from).
    "esen_v2":       {"graph_suffix": "_esen_v2", "in_node_nf": 137, "in_edge_nf": 4},
    "esen_nogeo_v2": {"graph_suffix": "_esen_v2", "in_node_nf": 133, "in_edge_nf": 1, "node_keep": 133, "edge_keep": 1},
    # Added 2026-11-21: from g_i, drop the molecule-size-dependent (1) distance to centroid and (3) mean distance to all other atoms; keep only (2) nearest-neighbor distance and (4) number of atoms within 3 Å.
    # node_idx: columns kept from node features (g_i is the 4 columns after descriptor + one-hot 5, in order (1)(2)(3)(4)). Edge features are the same as the original version.
    "baseline_geo24": {"graph_suffix": "_baseline", "in_node_nf": 7, "in_edge_nf": 1, "node_idx": [0, 1, 2, 3, 4, 6, 8]},
    "esen_v2_geo24":  {"graph_suffix": "_esen_v2", "in_node_nf": 135, "in_edge_nf": 4, "node_idx": list(range(133)) + [134, 136]},
    "uma12_nogeo":   {"graph_suffix": "_uma12",   "in_node_nf": 133, "in_edge_nf": 1, "node_keep": 133, "edge_keep": 1},   # added 2026-11-15 (to have a no-g_i variant for every MLIP)   # UMA uma-s-1p2p1 omol l=0, 128 dims (make_graph_uma12.py, 2026-11-10)
    # Same experimental ¹³C data as Ivković et al. (2024) (nmrshiftdb2, MMFF structures). Element one-hot covers 8 elements (H C N O F P S Cl).
    # Graphs are built by ~/qm9nmr/exp_ivkovic/build_graphs.py (folds 0-2 train, 3 validation, 4 is that paper's test set).
    "exp_baseline": {"graph_suffix": "_exp_baseline", "in_node_nf": 12,  "in_edge_nf": 1},
    "exp_esen":     {"graph_suffix": "_exp_esen",     "in_node_nf": 140, "in_edge_nf": 4},
    "exp_pfpv8":    {"graph_suffix": "_exp_pfpv8",    "in_node_nf": 268, "in_edge_nf": 4},   # exp_ivkovic/build_pfp_graphs.py
    "exp_maceoff":  {"graph_suffix": "_exp_maceoff",  "in_node_nf": 204, "in_edge_nf": 4},   # same as above (MACE-OFF23-small, 192 dims)
    "exp_uma12":    {"graph_suffix": "_exp_uma12",    "in_node_nf": 140, "in_edge_nf": 4},   # UMA uma-s-1p2p1, 128 dims (build_pfp_graphs.py <npz> uma12, 2026-11-10)
    # Version for studying the effect of molecule-size-dependent inputs on extrapolation (2026-10-31)
    "exp_esen_nogeo": {"graph_suffix": "_exp_esen", "in_node_nf": 136, "in_edge_nf": 1, "node_keep": 136, "edge_keep": 1},   # no geometric features, edges use distance only
    "exp_esen_cut5":  {"graph_suffix": "_exp_esen_cut5", "in_node_nf": 138, "in_edge_nf": 4},   # 5 Å cutoff, 2 local geometric features (exp_large/make_cut_graphs.py)
    # eSEN / MACE-OFF variants without geometric features and descriptor-based edge features (same slicing as pfp_nogeo).
    # No dedicated graphs; existing graphs are sliced to x[:, :node_keep], edge_attr[:, :edge_keep] on load.
    "esen_nogeo":    {"graph_suffix": "_esen",    "in_node_nf": 133, "in_edge_nf": 1,
                      "node_keep": 133, "edge_keep": 1},
    "maceoff_nogeo": {"graph_suffix": "_maceoff", "in_node_nf": 197, "in_edge_nf": 1,
                      "node_keep": 197, "edge_keep": 1},
    # Variants rebuilt with PFP v8 (wB97XD mode) descriptors (2026-10-09). Different version from the old PFP (pfp / pfp_nogeo).
    "pfpv8":         {"graph_suffix": "_pfpv8",   "in_node_nf": 265, "in_edge_nf": 4},
    "pfpv8_nogeo":   {"graph_suffix": "_pfpv8",   "in_node_nf": 261, "in_edge_nf": 1,
                      "node_keep": 261, "edge_keep": 1},
    # Controls with non-MLIP local descriptors (2026-10-11, ~/qm9nmr/local_desc/compute_local_desc.py).
    # SOAP: 840 dims standardized → PCA 256 dims; ACSF: 165 dims standardized (both fitted on training-fold atoms).
    "soap":        {"graph_suffix": "_soap", "in_node_nf": 265, "in_edge_nf": 4},
    "soap_nogeo":  {"graph_suffix": "_soap", "in_node_nf": 261, "in_edge_nf": 1,
                    "node_keep": 261, "edge_keep": 1},
    "acsf":        {"graph_suffix": "_acsf", "in_node_nf": 174, "in_edge_nf": 4},
    "acsf_nogeo":  {"graph_suffix": "_acsf", "in_node_nf": 170, "in_edge_nf": 1,
                    "node_keep": 170, "edge_keep": 1},
}

# Per-solvent models and Δσ (solvent shift) models. Feature design is identical to pfp;
# Only the graph directory and target differ.
for _s in ["CCl4", "THF", "Acetone", "Methanol", "DMSO"]:
    VARIANT_CFG[_s.lower()] = {
        "graph_suffix": f"_{_s}", "in_node_nf": 265, "in_edge_nf": 4}
for _s in ["CCl4", "DMSO"]:
    VARIANT_CFG[f"delta_{_s.lower()}"] = {
        "graph_suffix": f"_delta_{_s}", "in_node_nf": 265, "in_edge_nf": 4}


# =============================================
# Utility
# =============================================

def unsorted_segment_mean(data, segment_ids, num_segments):
    result_shape = (num_segments, data.size(1))
    segment_ids_expanded = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result = data.new_full(result_shape, 0)
    count  = data.new_full(result_shape, 0)
    result.scatter_add_(0, segment_ids_expanded, data)
    count.scatter_add_(0, segment_ids_expanded, torch.ones_like(data))
    return result / count.clamp(min=1)


# =============================================
# E_GCL_mask Layer
# =============================================

class E_GCL_mask(nn.Module):
    def __init__(self, input_nf, output_nf, hidden_nf, edges_in_d=0,
                 nodes_attr_dim=0, act_fn=nn.SiLU(), recurrent=True,
                 coords_weight=1.0, attention=False):
        super().__init__()
        self.recurrent = recurrent
        self.attention = attention
        self.epsilon   = 1e-8

        self.edge_mlp = nn.Sequential(
            nn.Linear(input_nf * 2 + 1 + edges_in_d, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf + nodes_attr_dim, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, output_nf)
        )
        if self.attention:
            self.att_mlp = nn.Sequential(nn.Linear(hidden_nf, 1), nn.Sigmoid())

    def edge_model(self, source, target, radial, edge_attr):
        inp = torch.cat([source, target, radial], dim=1) if edge_attr is None \
              else torch.cat([source, target, radial, edge_attr], dim=1)
        out = self.edge_mlp(inp)
        if self.attention:
            out = out * self.att_mlp(out)
        return out

    def node_model(self, x, edge_index, edge_feat, node_attr):
        row, _ = edge_index
        agg = unsorted_segment_mean(edge_feat, row, num_segments=x.size(0))
        agg = torch.cat([x, agg, node_attr], dim=1) if node_attr is not None \
              else torch.cat([x, agg], dim=1)
        out = self.node_mlp(agg)
        if self.recurrent:
            out = x + out
        return out, agg

    def coord2radial(self, edge_index, coord):
        row, col = edge_index
        diff   = coord[row] - coord[col]
        radial = torch.sum(diff ** 2, dim=1, keepdim=True)
        return radial, diff

    def forward(self, h, edge_index, coord, node_mask, edge_mask,
                edge_attr=None, node_attr=None, n_nodes=None):
        row, col  = edge_index
        radial, _ = self.coord2radial(edge_index, coord)
        edge_feat  = self.edge_model(h[row], h[col], radial, edge_attr)
        edge_feat  = edge_feat * edge_mask
        h, _       = self.node_model(h, edge_index, edge_feat, node_attr)
        return h, coord, edge_attr


# =============================================
# EGNN model
# =============================================

class EGNN_NMR(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device='cpu',
                 act_fn=nn.SiLU(), n_layers=7, coords_weight=1.0,
                 attention=False, node_attr=True):
        super().__init__()
        self.hidden_nf = hidden_nf
        self.device    = device
        self.n_layers  = n_layers
        self.node_attr = node_attr

        self.embedding = nn.Linear(in_node_nf, hidden_nf)
        n_node_attr    = in_node_nf if node_attr else 0

        for i in range(n_layers):
            self.add_module(f"gcl_{i}", E_GCL_mask(
                hidden_nf, hidden_nf, hidden_nf,
                edges_in_d=in_edge_nf,
                nodes_attr_dim=n_node_attr,
                act_fn=act_fn,
                recurrent=True,
                coords_weight=coords_weight,
                attention=attention
            ))

        self.node_dec = nn.Sequential(
            nn.Linear(hidden_nf, hidden_nf), act_fn,
            nn.Linear(hidden_nf, hidden_nf)
        )
        self.nmr_head = nn.Sequential(
            nn.Linear(hidden_nf, hidden_nf), act_fn,
            nn.Linear(hidden_nf, 1)
        )
        self.to(device)

    def forward(self, h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes):
        h = self.embedding(h0)
        for i in range(self.n_layers):
            node_attr_in = h0 if self.node_attr else None
            h, _, _ = self._modules[f"gcl_{i}"](
                h, edges, x, node_mask, edge_mask,
                edge_attr=edge_attr, node_attr=node_attr_in, n_nodes=n_nodes
            )
        h    = self.node_dec(h) * node_mask
        pred = self.nmr_head(h)
        return pred.squeeze(-1)


# =============================================
# Batch preprocessing (target-nucleus mask selected by argument)
# =============================================

def prepare_batch(batch, device, mask_attr):
    batch_size = batch.batch.max().item() + 1
    node_counts, max_nodes = [], 0
    for i in range(batch_size):
        n = (batch.batch == i).sum().item()
        node_counts.append(n)
        max_nodes = max(max_nodes, n)

    total_nodes  = batch_size * max_nodes
    h0           = torch.zeros(total_nodes, batch.x.size(1), device=device)
    x            = torch.zeros(total_nodes, 3, device=device)
    node_mask    = torch.zeros(total_nodes, 1, device=device)
    target       = torch.zeros(total_nodes, device=device)
    target_mask  = torch.zeros(total_nodes, dtype=torch.bool, device=device)

    nuc_mask = getattr(batch, mask_attr)

    for i, n in enumerate(node_counts):
        mask = (batch.batch == i)
        s    = i * max_nodes
        h0[s:s+n]          = batch.x[mask].to(device)
        x[s:s+n]           = batch.pos[mask].to(device)
        node_mask[s:s+n]   = 1.0
        target[s:s+n]      = batch.y[mask].to(device)
        target_mask[s:s+n] = nuc_mask[mask].to(device)

    edges_list, edge_attr_list, edge_mask_list = [], [], []
    for i in range(batch_size):
        g_mask  = (batch.batch == i)
        g_nodes = g_mask.nonzero(as_tuple=True)[0]
        e_mask  = g_mask[batch.edge_index[0]] & g_mask[batch.edge_index[1]]
        if e_mask.sum() == 0:
            continue
        g_edges = batch.edge_index[:, e_mask]
        g_eattr = batch.edge_attr[e_mask]
        remap   = torch.zeros(batch.x.size(0), dtype=torch.long, device=device)
        remap[g_nodes] = torch.arange(len(g_nodes), device=device) + i * max_nodes
        edges_list.append(remap[g_edges.to(device)])
        edge_attr_list.append(g_eattr.to(device))
        edge_mask_list.append(torch.ones(g_eattr.size(0), 1, device=device))

    if edges_list:
        edges     = torch.cat(edges_list, dim=1)
        edge_attr = torch.cat(edge_attr_list, dim=0)
        edge_mask = torch.cat(edge_mask_list, dim=0)
    else:
        edges     = torch.zeros(2, 0, dtype=torch.long, device=device)
        edge_attr = torch.zeros(0, batch.edge_attr.size(1), device=device)
        edge_mask = torch.zeros(0, 1, device=device)

    return h0, x, edges, edge_attr, node_mask, edge_mask, max_nodes, target, target_mask


# =============================================
# Cosine Annealing Scheduler
# =============================================

class CosineAnnealingScheduler:
    def __init__(self, optimizer, max_epochs, eta_min=1e-7):
        self.optimizer  = optimizer
        self.max_epochs = max_epochs
        self.eta_min    = eta_min
        self.base_lr    = optimizer.param_groups[0]['lr']
        self.epoch      = 0

    def step(self):
        lr = self.eta_min + (self.base_lr - self.eta_min) * \
             0.5 * (1 + math.cos(math.pi * self.epoch / self.max_epochs))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        self.epoch += 1
        return lr


# =============================================
# Training and evaluation
# =============================================

def train_epoch(model, loader, optimizer, device, mask_attr, loss_fn=nn.MSELoss()):
    model.train()
    total_loss, total_mae, n_samples = 0, 0, 0
    for batch in tqdm(loader, desc="Train", leave=False, disable=True):
        batch = batch.to(device)
        h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes, target, tmask = \
            prepare_batch(batch, device, mask_attr)
        optimizer.zero_grad()
        pred = model(h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes)
        p, t = pred[tmask], target[tmask]
        loss = loss_fn(p, t)
        if torch.isnan(loss) or torch.isinf(loss):
            continue
        mae = torch.abs(p - t).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if not torch.isnan(mae):
            total_loss += loss.item() * len(t)
            total_mae  += mae.item()  * len(t)
            n_samples  += len(t)
    return (total_loss / n_samples, total_mae / n_samples) if n_samples else (float('inf'), float('inf'))


def evaluate(model, loader, device, mask_attr):
    model.eval()
    total_mae, n_samples = 0, 0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Eval", leave=False, disable=True):
            batch = batch.to(device)
            h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes, target, tmask = \
                prepare_batch(batch, device, mask_attr)
            pred = model(h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes)
            if torch.isnan(pred).any():
                continue
            p, t = pred[tmask], target[tmask]
            mae  = torch.abs(p - t).mean()
            if not torch.isnan(mae):
                total_mae += mae.item() * len(t)
                n_samples += len(t)
                all_preds.append(p.cpu().numpy())
                all_targets.append(t.cpu().numpy())
    if n_samples == 0:
        return float('inf'), np.array([]), np.array([])
    return (total_mae / n_samples,
            np.concatenate(all_preds),
            np.concatenate(all_targets))


# =============================================
# Data preparation
# =============================================

def load_split(graph_dir, fold_ids, mask_attr, outlier_thr, node_keep=None, edge_keep=None, node_idx=None):
    """Load the given fold, remove outlier molecules, and return it.

    If node_keep / edge_keep are given, only the leading node/edge feature columns are kept (for *_nogeo variants).
    """
    graphs = []
    for fi in fold_ids:
        graphs += torch.load(os.path.join(graph_dir, f"fold_{fi}_graphs.pt"),
                             weights_only=False)
    kept, removed = [], 0
    for g in graphs:
        if node_keep is not None:
            g.x = g.x[:, :node_keep].contiguous()
        if node_idx is not None:   # keep selected columns (for *_geo24 variants, 2026-11-21)
            g.x = g.x[:, node_idx].contiguous()
        if edge_keep is not None:
            g.edge_attr = g.edge_attr[:, :edge_keep].contiguous()
        mask = getattr(g, mask_attr).bool()
        if mask.sum() == 0 or (g.y[mask] < outlier_thr).any():
            removed += 1
        else:
            kept.append(g)
    return kept, removed


def count_target_atoms(graphs, mask_attr):
    return int(sum(int(getattr(g, mask_attr).bool().sum()) for g in graphs))


def subsample_by_atoms(graphs, mask_attr, target_atoms, seed=42):
    """Sample per molecule until the number of target-nucleus atoms reaches target_atoms."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(graphs))
    picked, total = [], 0
    for idx in order:
        g = graphs[idx]
        n = int(getattr(g, mask_attr).bool().sum())
        if n == 0:
            continue
        picked.append(g)
        total += n
        if total >= target_atoms:
            break
    return picked, total


# =============================================
# Main
# =============================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nucleus", choices=list(NUCLEUS_CFG), required=True)
    ap.add_argument("--variant", choices=list(VARIANT_CFG), required=True)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--train-atoms", type=int, default=None,
                    help="number of target-nucleus atoms used for training (for paper comparison; default: all of fold0-2)")
    ap.add_argument("--val-mols", type=int, default=None,
                    help="subsample the validation set to this many molecules (reduces per-epoch validation cost with small training sets)")
    ap.add_argument("--no-val", action="store_true",
                    help="skip validation, train on all of fold0-3, and test with the final-epoch model (same procedure as Ivković et al. 2024)")
    ap.add_argument("--loss", choices=["mse", "l1"], default="mse",
                    help="l1 is the same L1 loss as Ivković et al. 2024")
    ap.add_argument("--adamw-wd", type=float, default=None,
                    help="if set, use AdamW with this weight decay instead of Adam(weight_decay=1e-8) (Ivković et al. use 0.01)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--resume", action="store_true",
                    help="resume training from last_model.pth (or best_model.pth if absent)")
    args = ap.parse_args()

    ncfg = NUCLEUS_CFG[args.nucleus]
    vcfg = VARIANT_CFG[args.variant]
    mask_attr   = ncfg["mask_attr"]
    outlier_thr = ncfg["outlier_thr"]

    graph_dir = os.path.join(BASE_DIR, "graphs",
                             f"{args.nucleus}{vcfg['graph_suffix']}")

    tag = f"{args.nucleus}_{args.variant}_holdout"
    if args.train_atoms:
        tag += f"_{args.train_atoms // 1000}k"
    outdir = args.outdir or os.path.join(BASE_DIR, f"training_{tag}")
    os.makedirs(outdir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("=" * 70)
    print(f"  {args.nucleus} / {args.variant}  60-20-20 independent holdout")
    print(f"  train=fold0,1,2   val=fold3   test=fold4")
    print("=" * 70)
    print(f"  graph_dir : {graph_dir}")
    print(f"  outdir    : {outdir}")
    print(f"  device    : {device}", flush=True)

    # --- Data ---
    keep = dict(node_keep=vcfg.get("node_keep"), edge_keep=vcfg.get("edge_keep"), node_idx=vcfg.get("node_idx"))
    train_graphs, r_tr = load_split(graph_dir, [0, 1, 2, 3] if args.no_val else [0, 1, 2], mask_attr, outlier_thr, **keep)
    val_graphs,   r_va = load_split(graph_dir, [3],       mask_attr, outlier_thr, **keep)
    test_graphs,  r_te = load_split(graph_dir, [4],       mask_attr, outlier_thr, **keep)
    print(f"  Outliers removed  train={r_tr}  val={r_va}  test={r_te}", flush=True)

    if args.train_atoms:
        train_graphs, n_at = subsample_by_atoms(
            train_graphs, mask_attr, args.train_atoms, seed=args.seed)
        print(f"  Training subsample: {len(train_graphs):,} molecules / {n_at:,} atoms", flush=True)

    if args.val_mols and args.val_mols < len(val_graphs):
        rng = np.random.default_rng(args.seed)
        pick = rng.choice(len(val_graphs), size=args.val_mols, replace=False)
        val_graphs = [val_graphs[i] for i in pick]
        print(f"  Validation set subsampled to {len(val_graphs):,} molecules (for model selection)", flush=True)

    n_train_atoms = count_target_atoms(train_graphs, mask_attr)
    n_val_atoms   = count_target_atoms(val_graphs, mask_attr)
    n_test_atoms  = count_target_atoms(test_graphs, mask_attr)
    print(f"  train {len(train_graphs):,} mol / {n_train_atoms:,} atoms")
    print(f"  val   {len(val_graphs):,} mol / {n_val_atoms:,} atoms")
    print(f"  test  {len(test_graphs):,} mol / {n_test_atoms:,} atoms", flush=True)

    train_loader = DataLoader(train_graphs, batch_size=args.batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_graphs,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_graphs,  batch_size=args.batch_size, shuffle=False, num_workers=0)

    # --- Model ---
    model = EGNN_NMR(
        in_node_nf   = vcfg["in_node_nf"],
        in_edge_nf   = vcfg["in_edge_nf"],
        hidden_nf    = 128,
        device       = device,
        act_fn       = nn.SiLU(),
        n_layers     = 7,
        coords_weight= 1.0,
        attention    = True,
        node_attr    = True
    ).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    optimizer = (optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.adamw_wd) if args.adamw_wd is not None
                 else optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-8))
    loss_fn = nn.L1Loss() if args.loss == "l1" else nn.MSELoss()
    scheduler = CosineAnnealingScheduler(optimizer, args.epochs, eta_min=1e-7)

    best_val_mae, best_epoch = float('inf'), -1
    min_improve = 0.001
    history = {'train_loss': [], 'train_mae': [], 'val_mae': [], 'lr': []}
    ckpt_path = os.path.join(outdir, 'best_model.pth')
    last_path = os.path.join(outdir, 'last_model.pth')
    start_epoch = 0

    # --- Resume ---
    if args.resume:
        src = last_path if os.path.exists(last_path) else ckpt_path
        if os.path.exists(src):
            ck = torch.load(src, map_location=device, weights_only=False)
            model.load_state_dict(ck['model_state_dict'])
            if 'optimizer_state_dict' in ck:
                optimizer.load_state_dict(ck['optimizer_state_dict'])
            history = ck.get('history', history)
            start_epoch = len(history['val_mae'])
            finite = [v for v in history['val_mae'] if np.isfinite(v)]
            best_val_mae = min(finite) if finite else float('inf')
            best_epoch = (history['val_mae'].index(best_val_mae) + 1) if finite else -1
            # advance the LR schedule to the resume point
            scheduler.epoch = start_epoch
            print(f"  [resume] resuming from {os.path.basename(src)}: "
                  f"completed through epoch {start_epoch} / best_val_mae={best_val_mae:.4f} "
                  f"(epoch {best_epoch})", flush=True)
        else:
            print("  [resume] No checkpoint found; training from scratch", flush=True)

    if start_epoch >= args.epochs:
        print(f"  Already completed {start_epoch} epochs. Skipping training.", flush=True)

    print("\n  Starting training...\n", flush=True)
    for epoch in range(start_epoch, args.epochs):
        train_loss, train_mae = train_epoch(model, train_loader, optimizer, device, mask_attr, loss_fn)
        val_mae = float('nan') if args.no_val else evaluate(model, val_loader, device, mask_attr)[0]
        lr = scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_mae'].append(train_mae)
        history['val_mae'].append(val_mae)
        history['lr'].append(lr)

        msg = (f"Epoch {epoch+1:3d}/{args.epochs}  TrainLoss={train_loss:.4f}  "
               f"TrainMAE={train_mae:.4f}  ValMAE={val_mae:.4f}  LR={lr:.2e}")

        if val_mae < best_val_mae - min_improve:
            best_val_mae = val_mae
            best_epoch   = epoch + 1
            torch.save({'epoch': best_epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'val_mae': val_mae,
                        'history': history}, ckpt_path)
            msg += "  ★"
        print(msg, flush=True)

        # also save the latest state every epoch so training can resume after a crash
        torch.save({'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_mae': val_mae,
                    'history': history}, last_path)

    # --- Test evaluation (apply the best model selected on val, once) ---
    print("\n" + "=" * 70)
    print("  Independent test evaluation (fold4)", flush=True)
    ckpt = torch.load(last_path if args.no_val else ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    test_mae, test_pred, test_true = evaluate(model, test_loader, device, mask_attr)
    test_r2 = float(r2_score(test_true, test_pred)) if len(test_true) else float('nan')
    val_mae, val_pred, val_true = evaluate(model, val_loader, device, mask_attr)
    val_r2 = float(r2_score(val_true, val_pred)) if len(val_true) else float('nan')

    print(f"  best epoch : {ckpt['epoch']}")
    print(f"  val  MAE   : {val_mae:.4f} ppm   R2 = {val_r2:.6f}")
    print(f"  TEST MAE   : {test_mae:.4f} ppm   R2 = {test_r2:.6f}")
    print("=" * 70, flush=True)

    stats = {
        'nucleus': args.nucleus,
        'variant': args.variant,
        'protocol': ('no-val: train=fold0+1+2+3, last epoch, test=fold4' if args.no_val
                     else '60/20/20 holdout: train=fold0+1+2, val=fold3, test=fold4'),
        'train_atoms_requested': args.train_atoms,
        'val_mols_requested': args.val_mols,
        'n_train_mol': len(train_graphs),
        'n_train_atoms': n_train_atoms,
        'n_val_mol': len(val_graphs),
        'n_val_atoms': n_val_atoms,
        'n_test_mol': len(test_graphs),
        'n_test_atoms': n_test_atoms,
        'best_epoch': int(ckpt['epoch']),
        'val_mae': float(val_mae),
        'val_r2': val_r2,
        'test_mae': float(test_mae),
        'test_r2': test_r2,
        'model_config': {'in_node_nf': vcfg['in_node_nf'],
                         'in_edge_nf': vcfg['in_edge_nf'],
                         'hidden_nf': 128, 'n_layers': 7, 'attention': True},
        'training_config': {'epochs': args.epochs, 'batch_size': args.batch_size,
                            'lr': args.lr, 'loss': args.loss,
                            'optimizer': 'AdamW' if args.adamw_wd is not None else 'Adam',
                            'weight_decay': args.adamw_wd if args.adamw_wd is not None else 1e-8,
                            'scheduler': 'CosineAnnealing', 'seed': args.seed},
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    }
    with open(os.path.join(outdir, 'holdout_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)
    np.savez_compressed(os.path.join(outdir, 'test_predictions.npz'),
                        pred=test_pred, true=test_true)
    print(f"Output: {outdir}/holdout_stats.json", flush=True)


if __name__ == "__main__":
    main()
