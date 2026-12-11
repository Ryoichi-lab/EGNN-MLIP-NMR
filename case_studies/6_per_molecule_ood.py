#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the OOD case studies **per molecule**.

The existing 2_/3_ scripts only output per-category aggregates, so
"chemical distance from QM9 vs improvement" cannot be plotted per molecule.
This script runs the same models and preprocessing with batch_size=1
and writes per-molecule MAE to JSON (material for Fig. 2).

PFP graph node features are x = [PFP(256), one-hot(5), geometry(4)],
edge features are [distance, cos similarity, L2 distance, distance×cos], so inputs for all 4 variants
can be sliced from this one graph (matching the order in make_graph_*.py):

  baseline     x[:, 256:265] (one-hot+geom)   edge[:, :1]
  baseline_v2  x[:, 256:261] (one-hot only)   edge[:, :1]
  pfp_nogeo    x[:, :261]    (PFP+one-hot)    edge[:, :1]
  pfp          x             (all)            edge (4 dims)

This 2x2 (geometry features yes/no x PFP yes/no) separates whether OOD differences come from
"geometry features breaking under extrapolation" or "PFP descriptors helping".
Category aggregates are checked against the existing ood_*_holdout.json at the end,
so simply running it verifies the slicing.

    python 6_per_molecule_ood.py            # -> ../results/per_molecule_ood.json
"""
import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser("~/qm9nmr")
GRAPHS = os.path.join(BASE, "EGNN_PFP/graphs/case_studies")
OUT = os.path.normpath(os.path.join(HERE, "..", "results", "per_molecule_ood.json"))
REF = os.path.normpath(os.path.join(HERE, "..", "results"))

CATEGORIES = ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]

# Models trained only on the train fold of the holdout (60/20/20).
# Single-split models are not used, so bars and the in-distribution reference line share the same models.
VARIANTS = ["baseline", "baseline_v2", "pfp_nogeo", "pfp"]
MODELS = {(nuc, v): f"training_{nuc}_{v}_holdout/best_model.pth"
          for nuc in ("13C", "1H") for v in VARIANTS}
NUC_CFG = {"13C": ("c_mask", -50.0), "1H": ("h_mask", 0.0)}
# variant -> (in_node_nf, in_edge_nf, node feature slice, edge feature slice)
VAR_CFG = {
    "baseline":    (9, 1, slice(256, 265), slice(0, 1)),
    "baseline_v2": (5, 1, slice(256, 261), slice(0, 1)),
    "pfp_nogeo":   (261, 1, slice(0, 261), slice(0, 1)),
    "pfp":         (265, 4, slice(0, 265), slice(0, 4)),
}


# ===== EGNN (same as training script) =====================================
def unsorted_segment_mean(data, segment_ids, num_segments):
    seg_exp = segment_ids.unsqueeze(-1).expand(-1, data.size(1))
    result = data.new_full((num_segments, data.size(1)), 0)
    count = data.new_full((num_segments, data.size(1)), 0)
    result.scatter_add_(0, seg_exp, data)
    count.scatter_add_(0, seg_exp, torch.ones_like(data))
    return result / count.clamp(min=1)


class E_GCL_mask(nn.Module):
    def __init__(self, input_nf, output_nf, hidden_nf, edges_in_d=0, nodes_attr_dim=0,
                 act_fn=nn.SiLU(), recurrent=True, coords_weight=1.0, attention=False):
        super().__init__()
        self.recurrent, self.attention = recurrent, attention
        self.edge_mlp = nn.Sequential(
            nn.Linear(input_nf * 2 + 1 + edges_in_d, hidden_nf), act_fn,
            nn.Linear(hidden_nf, hidden_nf), act_fn)
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf + nodes_attr_dim, hidden_nf), act_fn,
            nn.Linear(hidden_nf, output_nf))
        if attention:
            self.att_mlp = nn.Sequential(nn.Linear(hidden_nf, 1), nn.Sigmoid())

    def forward(self, h, edge_index, coord, node_mask, edge_mask,
                edge_attr=None, node_attr=None, n_nodes=None):
        row, col = edge_index
        diff = coord[row] - coord[col]
        radial = torch.sum(diff ** 2, dim=1, keepdim=True)
        inp = torch.cat([h[row], h[col], radial], dim=1) if edge_attr is None \
            else torch.cat([h[row], h[col], radial, edge_attr], dim=1)
        edge_feat = self.edge_mlp(inp)
        if self.attention:
            edge_feat = edge_feat * self.att_mlp(edge_feat)
        edge_feat = edge_feat * edge_mask
        agg = unsorted_segment_mean(edge_feat, row, num_segments=h.size(0))
        agg = torch.cat([h, agg, node_attr], dim=1) if node_attr is not None \
            else torch.cat([h, agg], dim=1)
        out = self.node_mlp(agg)
        if self.recurrent:
            out = h + out
        return out, coord, edge_attr


class EGNN_NMR(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, device="cpu", act_fn=nn.SiLU(),
                 n_layers=7, coords_weight=1.0, attention=False, node_attr=True):
        super().__init__()
        self.n_layers, self.node_attr = n_layers, node_attr
        self.embedding = nn.Linear(in_node_nf, hidden_nf)
        n_node_attr = in_node_nf if node_attr else 0
        for i in range(n_layers):
            self.add_module(f"gcl_{i}", E_GCL_mask(
                hidden_nf, hidden_nf, hidden_nf, edges_in_d=in_edge_nf,
                nodes_attr_dim=n_node_attr, act_fn=act_fn, recurrent=True,
                coords_weight=coords_weight, attention=attention))
        self.node_dec = nn.Sequential(nn.Linear(hidden_nf, hidden_nf), act_fn,
                                      nn.Linear(hidden_nf, hidden_nf))
        self.nmr_head = nn.Sequential(nn.Linear(hidden_nf, hidden_nf), act_fn,
                                      nn.Linear(hidden_nf, 1))
        self.to(device)

    def forward(self, h0, x, edges, edge_attr, node_mask, edge_mask, n_nodes):
        h = self.embedding(h0)
        for i in range(self.n_layers):
            h, _, _ = self._modules[f"gcl_{i}"](
                h, edges, x, node_mask, edge_mask, edge_attr=edge_attr,
                node_attr=h0 if self.node_attr else None, n_nodes=n_nodes)
        return self.nmr_head(self.node_dec(h) * node_mask).squeeze(-1)


# ===== Evaluation =======================================================
def load_model(path, variant, device):
    in_node_nf, in_edge_nf, _, _ = VAR_CFG[variant]
    model = EGNN_NMR(in_node_nf=in_node_nf, in_edge_nf=in_edge_nf, hidden_nf=128,
                     device=device, n_layers=7, attention=True, node_attr=True)
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def predict_one(model, g, variant, device):
    """Run a single molecule. With batch_size=1 no padding or remap is needed."""
    _, _, xs, es = VAR_CFG[variant]
    x, ea = g.x[:, xs], g.edge_attr[:, es]
    n = x.size(0)
    node_mask = torch.ones(n, 1, device=device)
    edge_mask = torch.ones(ea.size(0), 1, device=device)
    pred = model(x.to(device), g.pos.to(device), g.edge_index.to(device),
                 ea.to(device), node_mask, edge_mask, n)
    return pred.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    print(f"device: {device}")

    out = {}
    for nucleus in ("13C", "1H"):
        mask_attr, outlier_thr = NUC_CFG[nucleus]
        models = {v: load_model(os.path.join(BASE, "EGNN_PFP", MODELS[(nucleus, v)]), v, device)
                  for v in VARIANTS}
        out[nucleus] = {}
        for cat in CATEGORIES:
            graphs = torch.load(os.path.join(GRAPHS, f"{cat}_graphs.pt"),
                                map_location="cpu", weights_only=False)
            rows = []
            for g in graphs:
                m = getattr(g, mask_attr).bool()
                if m.sum() == 0 or (g.y[m] < outlier_thr).any():
                    continue
                y = g.y[m].numpy()
                rec = {"name": g.mol_name, "n_atoms": int(m.sum()),
                       "n_heavy": int((g.x[:, 256 + 0] < 0.5).sum())}  # atoms whose H one-hot is 0
                for v, model in models.items():
                    p = predict_one(model, g, v, device)[m.numpy()]
                    rec[f"mae_{v}"] = float(np.mean(np.abs(p - y)))
                    rec[f"rmse_{v}"] = float(np.sqrt(np.mean((p - y) ** 2)))
                rows.append(rec)
            out[nucleus][cat] = rows
            w = np.array([r["n_atoms"] for r in rows], dtype=float)
            agg = {v: float(np.sum(w * [r[f"mae_{v}"] for r in rows]) / w.sum())
                   for v in VARIANTS}
            print(f"  [{nucleus:3s} {cat:13s}] {len(rows):3d} mol  " +
                  "  ".join(f"{v} {agg[v]:.4f}" for v in VARIANTS))

    out["meta"] = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   "models": {f"{n}_{v}": p for (n, v), p in MODELS.items()},
                   "note": "MAE over target atoms in each molecule only. Aggregates are atom-weighted means."}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", OUT)

    # --- verify against existing aggregates (also checks the baseline feature slicing) ---
    print("\n=== Check against existing JSON (atom-weighted mean vs reported) ===")
    for v, ref_name in (("baseline", "ood_baseline_holdout.json"), ("pfp", "ood_pfp_holdout.json")):
        ref = json.load(open(os.path.join(REF, ref_name)))
        for nucleus in ("13C", "1H"):
            for cat in CATEGORIES:
                rows = out[nucleus][cat]
                w = np.array([r["n_atoms"] for r in rows], dtype=float)
                mine = float(np.sum(w * [r[f"mae_{v}"] for r in rows]) / w.sum())
                theirs = ref[nucleus][cat]["mae"]
                flag = "OK " if abs(mine - theirs) < 1e-3 * max(1.0, theirs) else "!! "
                print(f"  {flag}{v:8s} {nucleus:3s} {cat:13s} {mine:9.4f} vs {theirs:9.4f}")


if __name__ == "__main__":
    main()
