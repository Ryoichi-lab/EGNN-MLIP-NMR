#!/usr/bin/env python3
"""Extract data for NMRNet with the same molecules, splits and exclusions as this work (2026-11-21). Run in fairchem_env (has torch_geometric).
QM9NMR: fold_0-4 of graphs/{13C,1H}_baseline (5-fold KFold, random seed 42; same files as our training). Same exclusions as load_split
(drop molecules whose target atoms include values below −50 ppm for 13C or below 0 ppm for 1H). Geometry from graph pos (QM9 B3LYP/6-31G(2df,p)), elements from 5 one-hot columns (H C N O F).
5 external sets: graphs/case_studies/<set>_graphs.pt (same exclusions as step2_eval_mol.py). Elements are taken from the split_xyz xyz files, checking that coordinates match the graphs.
17 molecules: <molecule>_opt_final.xyz (DFT geometry) and shielding constants from <molecule>_nmr.log (same as step2_eval_mol.py).
Output: sets/<name>.npz (atoms, coords, target, mask concatenated along atoms, with molecule boundaries offsets and molecule names names).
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
    print(name, len(recs), "molecules", int(mask.sum()), "target atoms", flush=True)
for nuc, (mattr, thr, el) in NUC.items():
    for f in range(5):
        recs = []; removed = 0
        for g in torch.load(f"{G}/{nuc}_baseline/fold_{f}_graphs.pt", weights_only=False):
            m = getattr(g, mattr).bool()
            if m.sum() == 0 or (g.y[m] < thr).any(): removed += 1; continue
            sym = EL[g.x[:, :5].argmax(1).numpy()]; assert np.all(sym[m.numpy()] == el)
            recs.append((sym, g.pos.numpy(), np.where(m.numpy(), g.y.numpy(), 0.0), m.numpy().astype(int), g.mol_id))
        print(nuc, "fold", f, "excluded", removed); save(f"{nuc}_fold{f}", recs)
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
