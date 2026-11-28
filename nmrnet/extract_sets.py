#!/usr/bin/env python3
"""NMRNet 用のデータを、本研究と同じ分子・同じ分割・同じ除外で取り出す（2026-11-21）。fairchem_env（torch_geometric がある）で実行する。
QM9NMR：graphs/{13C,1H}_baseline の fold_0〜4（KFold 5 分割、乱数シード 42。本研究の学習と同じファイル）。load_split と同じ除外
（13C は対象原子に −50 ppm 未満、1H は 0 ppm 未満を含む分子を除く）。構造はグラフの pos（QM9 の B3LYP/6-31G(2df,p)）、元素は one-hot 5 列（H C N O F）。
外部 5 集合：graphs/case_studies/<集合>_graphs.pt（step2_eval_mol.py と同じ除外）。元素は split_xyz の xyz から取り、座標がグラフと一致することを確かめる。
17 分子：<分子>_opt_final.xyz（DFT 構造）と <分子>_nmr.log の遮蔽定数（step2_eval_mol.py と同じ）。
出力：sets/<名前>.npz（atoms・coords・target・mask を原子方向に連結し、分子の境界 offsets と分子名 names を持つ）。
    python extract_sets.py
"""
import os, sys
import numpy as np, torch
H = os.path.expanduser("~"); G = f"{H}/qm9nmr/EGNN_PFP/graphs"; OUT = f"{H}/qm9nmr/nmrnet/sets"; os.makedirs(OUT, exist_ok=True)
EL = np.array(["H", "C", "N", "O", "F"]); NUC = {"13C": ("c_mask", -50.0, "C"), "1H": ("h_mask", 0.0, "H")}
def save(name, recs):
    atoms = np.concatenate([r[0] for r in recs]); coords = np.concatenate([r[1] for r in recs]).astype(np.float64)
    tgt = np.concatenate([r[2] for r in recs]).astype(np.float64); mask = np.concatenate([r[3] for r in recs]).astype(np.int64)
    off = np.cumsum([0] + [len(r[0]) for r in recs]); names = np.array([r[4] for r in recs])
    np.savez(f"{OUT}/{name}.npz", atoms=atoms, coords=coords, target=tgt, mask=mask, offsets=off, names=names)
    print(name, len(recs), "分子", int(mask.sum()), "対象原子", flush=True)
for nuc, (mattr, thr, el) in NUC.items():
    for f in range(5):
        recs = []; removed = 0
        for g in torch.load(f"{G}/{nuc}_baseline/fold_{f}_graphs.pt", weights_only=False):
            m = getattr(g, mattr).bool()
            if m.sum() == 0 or (g.y[m] < thr).any(): removed += 1; continue
            sym = EL[g.x[:, :5].argmax(1).numpy()]; assert np.all(sym[m.numpy()] == el)
            recs.append((sym, g.pos.numpy(), np.where(m.numpy(), g.y.numpy(), 0.0), m.numpy().astype(int), g.mol_id))
        print(nuc, "fold", f, "除外", removed); save(f"{nuc}_fold{f}", recs)
    for c in ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]:
        recs = []
        for g in torch.load(f"{G}/case_studies/{c}_graphs.pt", weights_only=False):
            m = getattr(g, mattr).bool()
            if m.sum() == 0 or (g.y[m] < thr).any(): continue
            L = open(f"{H}/qm9nmr/case_studies/split_xyz/{c}/{g.mol_name}.xyz").read().split("\n"); n = int(L[0])
            sym = np.array([l.split()[0] for l in L[2:2 + n]]); xyz = np.array([[float(q) for q in l.split()[1:4]] for l in L[2:2 + n]])
            assert n == g.pos.shape[0] and np.abs(xyz - g.pos.numpy()).max() < 1e-3, (c, g.mol_name); assert np.all(sym[m.numpy()] == el)
            recs.append((sym, xyz, np.where(m.numpy(), g.y.numpy(), 0.0), m.numpy().astype(int), f"{c}/{g.mol_name}.xyz"))
        save(f"{nuc}_ext_{c}", recs)
MOLS = ["strychnine", "nirmatrelvir", "sotorasib", "atorvastatin", "erythromycin", "paclitaxel", "4CzIPN", "rapamycin", "betaCD", "CB7",
        "gammaCD", "valinomycin", "cyclosporinA", "gramicidinA", "zervamicinIIB", "trichotoxinA50E", "chrysosperminC"]
for nuc, (_, _, el) in NUC.items():
    recs = []
    for N in MOLS:
        D = [x for x in (f"{H}/organics_gas/{N}", f"{H}/peptides_gas/{N}") if os.path.isdir(x)][0]
        L = open(f"{D}/{N}_opt_final.xyz").read().split("\n"); n = int(L[0])
        sym = np.array([l.split()[0] for l in L[2:2 + n]]); xyz = np.array([[float(q) for q in l.split()[1:4]] for l in L[2:2 + n]])
        ref = np.full(n, np.nan)
        for l in open(f"{D}/{N}_nmr.log"):
            if "Isotropic =" in l: t = l.split(); i = int(t[0]) - 1; assert t[1] == sym[i]; ref[i] = float(t[4])
        m = sym == el; assert not np.isnan(ref[m]).any()
        recs.append((sym, xyz, np.where(m, np.nan_to_num(ref), 0.0), m.astype(int), N))
    save(f"{nuc}_large17", recs)
