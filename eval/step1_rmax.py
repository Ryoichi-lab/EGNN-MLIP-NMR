#!/usr/bin/env python3
"""Task 1 (2026-11-14): compute r_max, the max intramolecular interatomic distance, from the QM9NMR training split (folds 0-2, KFold seed 42),
and count molecules in each evaluation set containing atom pairs beyond r_max. Distances are computed in float64 from the stored coordinates (pos), without rounding.
Training molecules are filtered as in training (containing the target nucleus and not hitting the outlier threshold). Baseline graphs are used (they contain all molecules).
Experimental ¹³C models use a different training set (folds 0-3 of the Ivković et al. split, no validation), so their r_max is computed separately.
    python step1_rmax.py  ->  rmax.json, tables/rmax_sets.csv
"""
import csv, json, os, sys
import numpy as np, torch
H = os.path.expanduser("~"); G = f"{H}/qm9nmr/EGNN_PFP/graphs"; OUT = os.path.dirname(os.path.abspath(__file__))
NUC = {"13C": ("c_mask", -50.0), "1H": ("h_mask", 0.0)}
def dmax(pos):
    p = np.asarray(pos, dtype=np.float64); d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)); return float(d.max())
def kept(gs, mattr, thr):
    out = []
    for g in gs:
        m = getattr(g, mattr).bool()
        if m.sum() and not (g.y[m] < thr).any(): out.append(g)
    return out
def load(path): return torch.load(path, weights_only=False)
R = {}; rows = []
def add(name, ds, rmax, rmax_name):
    ds = np.asarray(ds); n_over = int((ds > rmax).sum())
    rows.append([name, len(ds), f"{ds.max():.6f}", n_over, f"{100 * n_over / len(ds):.3f}", rmax_name])
    print(f"{name:40s} n={len(ds):6d}  max {ds.max():9.4f} Å  over r_max {n_over:5d} ({100 * n_over / len(ds):.2f}%)  reference {rmax_name}", flush=True)
# QM9: train (folds 0-2), validation (fold 3), test (fold 4)
Q = {}
for nuc, (mattr, thr) in NUC.items():
    for f in range(5):
        gs = load(f"{G}/{nuc}_baseline/fold_{f}_graphs.pt"); Q[(nuc, f)] = {g.mol_id: dmax(g.pos) for g in kept(gs, mattr, thr)}; del gs
    tr = [d for f in (0, 1, 2) for d in Q[(nuc, f)].values()]
    R[f"rmax_{nuc}"] = max(tr); R[f"rmax_{nuc}_argmax"] = max(((d, k) for f in (0, 1, 2) for k, d in Q[(nuc, f)].items()))[1]
    R[f"n_train_{nuc}"] = len(tr)
R["rmax"] = max(R["rmax_13C"], R["rmax_1H"])
print("r_max ¹³C", R["rmax_13C"], R["rmax_13C_argmax"], " ¹H", R["rmax_1H"], R["rmax_1H_argmax"], flush=True)
for nuc in NUC:
    add(f"QM9 {nuc} train (fold 0-2)", [d for f in (0, 1, 2) for d in Q[(nuc, f)].values()], R[f"rmax_{nuc}"], f"rmax_{nuc}")
    add(f"QM9 {nuc} val (fold 3)", list(Q[(nuc, 3)].values()), R[f"rmax_{nuc}"], f"rmax_{nuc}")
    add(f"QM9 {nuc} test (fold 4)", list(Q[(nuc, 4)].values()), R[f"rmax_{nuc}"], f"rmax_{nuc}")
    J = json.load(open(f"{H}/qm9nmr/EGNN_PFP/results_common/common_test_seeds_{nuc}_1113.json"))
    # rebuild common test set molecule IDs (same rule as eval_common_test_seeds.py)
    sys.path.insert(0, f"{H}/qm9nmr/EGNN_PFP"); os.chdir(f"{H}/qm9nmr/EGNN_PFP")
    from eval_common_test import load_test_fold
    mattr, thr = NUC[nuc]
    common = None
    for v in J["variants"]:   # to save memory, load each variant and keep only IDs
        ids = {g.mol_id for g in load_test_fold(nuc, v, mattr, thr)}; R.setdefault(f"test_n_{nuc}", {})[v] = len(ids)
        common = ids if common is None else common & ids
        import gc; gc.collect()
    assert len(common) == J["n_common_mol"], (len(common), J["n_common_mol"])
    R[f"common_ids_{nuc}"] = sorted(common)
    add(f"QM9 {nuc} common test", [Q[(nuc, 4)][k] for k in common], R[f"rmax_{nuc}"], f"rmax_{nuc}")
# 5 external sets (all molecules, including those identical to QM9)
for c in ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]:
    add(f"external {c} (all)", [dmax(g.pos) for g in load(f"{G}/case_studies/{c}_graphs.pt")], R["rmax"], "rmax")
# 17 large molecules
MOLS = ["strychnine", "nirmatrelvir", "sotorasib", "atorvastatin", "erythromycin", "paclitaxel", "4CzIPN", "rapamycin", "betaCD", "CB7",
        "gammaCD", "valinomycin", "cyclosporinA", "gramicidinA", "zervamicinIIB", "trichotoxinA50E", "chrysosperminC"]
L17 = {}
for N in MOLS:
    D = [x for x in (f"{H}/organics_gas/{N}", f"{H}/peptides_gas/{N}") if os.path.isdir(x)][0]
    L = open(f"{D}/{N}_opt_final.xyz").read().split("\n"); n = int(L[0])
    L17[N] = dmax([[float(q) for q in l.split()[1:4]] for l in L[2:2 + n]])
R["large17_maxdist"] = L17
add("large 17 molecules", list(L17.values()), R["rmax"], "rmax")
# experimental ¹³C (Ivković et al. split): train folds 0-3, test fold 4
E = {f: [dmax(g.pos) for g in kept(load(f"{G}/13C_exp_baseline/fold_{f}_graphs.pt"), "c_mask", -50.0)] for f in range(5)}
R["rmax_exp"] = max(d for f in range(4) for d in E[f])
add("exp 13C train (fold 0-3)", [d for f in range(4) for d in E[f]], R["rmax_exp"], "rmax_exp")
add("exp 13C test (fold 4) vs rmax_exp", E[4], R["rmax_exp"], "rmax_exp")
add("exp 13C test (fold 4) vs QM9 rmax", E[4], R["rmax"], "rmax")
# chignolin (if computation has finished)
cx = f"{H}/peptides_gas/chignolin/chignolin_opt_final.xyz"
if os.path.exists(cx):
    L = open(cx).read().split("\n"); n = int(L[0]); add("chignolin", [dmax([[float(q) for q in l.split()[1:4]] for l in L[2:2 + n]])], R["rmax"], "rmax")
else: print("chignolin: computation not finished, not counted")
os.makedirs(f"{OUT}/tables", exist_ok=True)
with open(f"{OUT}/tables/rmax_sets.csv", "w") as f:
    w = csv.writer(f); w.writerow(["set", "n_mol", "max_dist_A", "n_mol_over_rmax", "pct_over", "rmax_used"]); w.writerows(rows)
json.dump(R, open(f"{OUT}/rmax.json", "w"), indent=1)
