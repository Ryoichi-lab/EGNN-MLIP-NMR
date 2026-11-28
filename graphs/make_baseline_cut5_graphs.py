#!/usr/bin/env python3
"""QM9NMR のベースライングラフから、5 Å カットオフ版を 2 種類作る（2026-11-14、査読想定の点 1：完全グラフの影響の切り分け）。
  baseline_cut5  : エッジを原子間距離 5 Å 以内に限る。ノード特徴は baseline と同じ 9 次元（one-hot 5 + 幾何 4）。
  baseline_local5: エッジは同上。ノードの幾何から重心からの距離（0 番）と全原子との平均距離（2 番）を除き、
                   最近接距離と 3 Å 以内の原子数だけ残す → 7 次元。すべての入力が局所（exp_esen_cut5 と同じ切り出し）。
入力: graphs/{nuc}_baseline/fold_{0..4}_graphs.pt   出力: graphs/{nuc}_baseline_cut5/、graphs/{nuc}_baseline_local5/
"""
import json, os, sys, torch
G = os.path.expanduser("~/qm9nmr/EGNN_PFP/graphs"); RC = 5.0
def cut(g, local):
    k = g.edge_attr[:, 0] <= RC; g = g.clone()
    g.edge_index = g.edge_index[:, k]; g.edge_attr = g.edge_attr[k]
    if local: g.x = g.x[:, [0, 1, 2, 3, 4, 6, 8]].contiguous()
    return g
for nuc in sys.argv[1:] or ("13C", "1H"):
    for name, local in (("baseline_cut5", False), ("baseline_local5", True)):
        dst = f"{G}/{nuc}_{name}"; os.makedirs(dst, exist_ok=True)
        for f in range(5):
            gs = [cut(g, local) for g in torch.load(f"{G}/{nuc}_baseline/fold_{f}_graphs.pt", weights_only=False)]
            iso = sum(int((torch.bincount(g.edge_index[0], minlength=g.num_nodes) == 0).sum()) for g in gs)
            torch.save(gs, f"{dst}/fold_{f}_graphs.pt")
            print(nuc, name, f, len(gs), "分子  ノード", gs[0].x.size(1), "次元  平均エッジ数", round(sum(g.edge_index.size(1) for g in gs) / len(gs), 1), " 孤立原子", iso, flush=True)
        S = json.load(open(f"{G}/{nuc}_baseline/dataset_stats.json"))
        S.update({"graph_type": f"radius_{RC}A", "node_feature_dim": 7 if local else 9, "derived_from": f"{nuc}_baseline (make_baseline_cut5_graphs.py)"})
        json.dump(S, open(f"{dst}/dataset_stats.json", "w"), ensure_ascii=False, indent=2)
