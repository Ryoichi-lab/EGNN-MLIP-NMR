#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OOD ケーススタディを **MACE-OFF23-small 記述子** でも測る。

「事前学習記述子は外挿を買う」という主張が PFP 固有の話でないことを確かめる。
MACE-OFF23-small は共通テスト集合で PFP を上回った記述子で、
ローカルで記述子を計算できる（PFP は Matlantis 側でしか計算できない）。

既存の case_studies グラフ（PFP版）を土台にして、記述子部分だけ差し替える:
  x         = [MACEOFF(192), one-hot(5), 幾何(4)]   ← one-hot と幾何は元グラフから複製
  edge_attr = [距離, cos類似度, L2距離, 距離×cos]   ← 距離は元グラフ、残りは MACE-OFF から再計算
こうすると y / c_mask / h_mask / 原子順序 / エッジ順序が元グラフと完全に一致するので、
PFP 版・baseline 版の分子単位の値とそのまま突き合わせられる。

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
    """MACE-OFF23-small の不変量記述子を全ケーススタディ分子について計算する。"""
    if os.path.exists(DESC_NPZ):
        print(f"既存の記述子を使う: {DESC_NPZ}")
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
        print(f"  {cat}: {len(files)} 分子", flush=True)
    np.savez_compressed(DESC_NPZ, **out)
    print(f"保存: {DESC_NPZ}")
    return out


def swap_descriptor(g, desc):
    """PFP グラフの記述子部分だけ MACE-OFF に差し替える。"""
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

    # maceoff は in_node_nf=201 / in_edge_nf=4。6_ の VAR_CFG に無いので足す。
    ood.VAR_CFG["maceoff"] = (201, 4, slice(0, 201), slice(0, 4))

    res = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "note": "MACE-OFF23-small(192次元) 記述子での OOD 評価。"
                   "グラフは PFP 版から記述子部分だけ差し替えたもので、"
                   "y・マスク・原子順序は 6_per_molecule_ood.py と完全に同一。"}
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
            print(f"{nucleus} {cat:14s} {len(rows):4d} 分子  原子数重み付き MAE = {agg:.4f}"
                  + (f"  (記述子なしでスキップ {n_skip})" if n_skip else ""), flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"\n出力: {OUT}")


if __name__ == "__main__":
    main()
