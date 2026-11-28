#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""OOD ケーススタディを **eSEN(OMol25) 記述子** でも測る。

eSEN は共通テスト集合で最良だった記述子（¹³C 0.4408 / ¹H 0.03605）。
外挿でも同じ序列になるのかを確かめて、記述子比較を OOD 側でも閉じる。

11_maceoff_ood.py と同じ手口で、既存の PFP グラフの記述子部分だけを
eSEN の L=0 スカラー 128 次元に差し替える:
  x         = [eSEN(128), one-hot(5), 幾何(4)]  = 137 次元
  edge_attr = [距離, cos類似度, L2距離, 距離×cos]
y・マスク・原子順序・エッジ順序は元グラフのままなので、分子単位で突き合わせられる。

⚠️ eSEN 版の QM9 fold 割り当ては PFP 版とずれている（対象分子数が違うため）。
in-distribution の比較には `eval_common_test.py` が要るが、
**OOD 分子はどの分割にも入っていないのでここでは問題にならない。**

    python 13_esen_ood.py [--device cpu] [--chignolin]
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
DESC_NPZ = os.path.join(BASE, "case_studies", "case_studies_ESEN_descriptor.npz")
OUT = os.path.normpath(os.path.join(HERE, "..", "results", "per_molecule_ood_esen.json"))
CKPT = os.path.expanduser(
    "~/.cache/fairchem/models--facebook--OMol25/snapshots/"
    "cfde8f099598605c6817b3adfa616b2238139b21/checkpoints/esen_md_direct_all.pt")

CATEGORIES = ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]
NUC_CFG = {"13C": ("c_mask", -50.0), "1H": ("h_mask", 0.0)}
ESEN_DIM = 128

_spec = importlib.util.spec_from_file_location(
    "ood_eval", os.path.join(HERE, "6_per_molecule_ood.py"))
ood = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ood)
ood.VAR_CFG["esen"] = (137, 4, slice(0, 137), slice(0, 4))


def esen_extractor(device):
    from fairchem.core import FAIRChemCalculator
    calc = FAIRChemCalculator.from_model_checkpoint(CKPT, task_name="omol", device=device)
    backbone = calc.predictor.app_state()["model"].module.backbone

    def run(atoms_obj):
        atoms_obj.info["charge"] = 0
        atoms_obj.info["spin_multiplicity"] = 1
        atoms_obj.calc = calc
        box = {}

        def hook(module, inp, out):
            box["x"] = out["node_embedding"].detach().cpu()
        h = backbone.register_forward_hook(hook)
        try:
            atoms_obj.get_potential_energy()
        finally:
            h.remove()
        return box["x"][:, 0, :].numpy().astype(np.float32)   # L=0 スカラー
    return run


def build_descriptors(device):
    if os.path.exists(DESC_NPZ):
        print(f"既存の記述子を使う: {DESC_NPZ}")
        return dict(np.load(DESC_NPZ, allow_pickle=True))
    from ase.io import read
    run = esen_extractor(device)
    out = {}
    for cat in CATEGORIES:
        files = sorted(f for f in os.listdir(os.path.join(XYZ, cat)) if f.endswith(".xyz"))
        for i, f in enumerate(files):
            if i % 50 == 0:
                print(f"    {cat} {i}/{len(files)}", flush=True)
            out[f"{cat}/{f}"] = run(read(os.path.join(XYZ, cat, f)))
        print(f"  {cat}: {len(files)} 分子", flush=True)
    np.savez_compressed(DESC_NPZ, **out)
    print(f"保存: {DESC_NPZ}")
    return out


def swap(g, desc):
    from torch_geometric.data import Data
    n = g.x.shape[0]
    assert desc.shape == (n, ESEN_DIM), (desc.shape, n)
    x = torch.cat([torch.tensor(desc), g.x[:, 256:265]], dim=1)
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

    res = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "note": "eSEN(OMol25) L=0 スカラー 128次元での OOD 評価。"
                   "グラフは PFP 版から記述子部分だけ差し替え。"}
    for nucleus, (mask_attr, thr) in NUC_CFG.items():
        model = ood.load_model(
            os.path.join(BASE, "EGNN_PFP", f"training_{nucleus}_esen_holdout/best_model.pth"),
            "esen", device)
        res[nucleus] = {}
        for cat in CATEGORIES:
            gs = torch.load(os.path.join(GRAPHS, f"{cat}_graphs.pt"), weights_only=False)
            rows = []
            for g in gs:
                m = getattr(g, mask_attr).bool()
                if m.sum() == 0 or (g.y[m] < thr).any():
                    continue
                key = f"{cat}/{g.mol_name}.xyz"
                if key not in desc_all:
                    continue
                p = ood.predict_one(model, swap(g, desc_all[key]), "esen", device).ravel()[m.numpy()]
                t = g.y[m].numpy()
                rows.append({"name": g.mol_name, "n_atoms": int(m.sum()),
                             "n_heavy": int((g.x[:, 256] < 0.5).sum()),
                             "mae_esen": float(np.abs(p - t).mean())})
            res[nucleus][cat] = rows
            w = np.array([r["n_atoms"] for r in rows], dtype=float)
            agg = float(np.average([r["mae_esen"] for r in rows], weights=w)) if len(rows) else float("nan")
            print(f"{nucleus} {cat:14s} {len(rows):4d} 分子  原子数重み付き MAE = {agg:.4f}", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"\n出力: {OUT}")


if __name__ == "__main__":
    main()
