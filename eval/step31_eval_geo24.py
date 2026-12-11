#!/usr/bin/env python3
"""Evaluate geo24 (models keeping only g_i terms (2) nearest-neighbor distance and (4) number of atoms within 3 Å) on the 5 external sets and 17 molecules (2026-11-25).
Copied from step2_eval_mol.py, with variants baseline/esen (sanity check against results_mol.json) and baseline_geo24/esen_geo24, and the r_max rule only.
Node feature columns are selected as in node_idx of EGNN_holdout.py. Output: results_geo24_mol.json.
Original description: Task 2 (2026-11-14): evaluate the 5 external sets and the 17 large molecules for all 9 variants x seeds 42/43 x ¹³C/¹H under two rules, "complete graph" and "r_max" (inference only).
r_max rule: only atom pairs within r_max, the max intramolecular interatomic distance of the model's training data (QM9NMR folds 0-2; per nucleus, rmax.json), become edges.
Graphs and descriptors as in the existing evaluation: for external sets, descriptors are swapped into the case_studies graphs (x columns 256-264 are one-hot 5 + geometry 4) (swap in 16_ood_seeds.py).
The 17 molecules use build_graph from 12_impg2_external.py. Descriptors: eSEN/MACE-OFF from <molecule>_desc.npz, UMA from uma12_large17.npz, PFP from per-molecule npz as in run_eval_s43.sh,
SOAP/ACSF from <molecule>_local.npz (external sets: case_studies_LOCAL_descriptor.npz).
Output (original): results_mol.json (per-set and per-molecule MAE, and per-atom predictions for external sets)
"""
import importlib.util, json, os, sys
import numpy as np, torch
from torch_geometric.data import Data
H = os.path.expanduser("~"); SC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "case_studies"); OUT = os.path.dirname(os.path.abspath(__file__))
RM = json.load(open(f"{OUT}/rmax.json")); RMAX = {"13C": RM["rmax_13C"], "1H": RM["rmax_1H"]}
# eSEN variants have a different molecule split, so use r_max from eSEN's own training data (step1b_rmax_esen.py, 2026-11-14)
RMAX_ESEN = {"13C": RM["rmax_esen_13C"], "1H": RM["rmax_esen_1H"]}
def rmax_of(v, nuc): return RMAX[nuc]   # 2026-11-17: eSEN is also v2 (same split as others), so r_max is shared by all models
VDIR = {"esen": "esen_v2", "esen_nogeo": "esen_nogeo_v2", "esen_geo24": "esen_v2_geo24", "baseline_geo24": "baseline_geo24"}   # eSEN variants use v2 models with aligned splits
ns = {"__file__": f"{SC}/16_ood_seeds.py"}; exec(compile(open(f"{SC}/16_ood_seeds.py").read().split("dev = torch.device")[0], "16", "exec"), ns)
ood, swap, DESC, NUC, CATS, GRAPHS, OVL = (ns[k] for k in ("ood", "swap", "DESC", "NUC", "CATS", "GRAPHS", "OVL"))
s = importlib.util.spec_from_file_location("impg2", f"{SC}/12_impg2_external.py"); imp = importlib.util.module_from_spec(s); s.loader.exec_module(imp)
P = np.load(f"{H}/pfp_nmr_ood_wb97xd_v9_1026.npz", allow_pickle=True)
DESC["pfpv8"] = {f"{c}/{k.split('__', 1)[1]}": P[k] for k in P.files for c in [k.split("__", 1)[0]] if c in CATS}
DESC["uma12"] = dict(np.load(f"{H}/qm9nmr/uma12/uma12_ood.npz", allow_pickle=True))
LO = np.load(f"{H}/qm9nmr/case_studies/case_studies_LOCAL_descriptor.npz")
DESC["soap"] = {k[5:]: LO[k] for k in LO.files if k.startswith("soap/")}; DESC["acsf"] = {k[5:]: LO[k] for k in LO.files if k.startswith("acsf/")}
DIM = {"esen": 128, "maceoff": 192, "uma12": 128, "pfpv8": 256, "soap": 256, "acsf": 165}
VARS = ["baseline", "esen", "baseline_geo24", "esen_geo24"]
DKEY = {"esen_nogeo": "esen", "esen_geo24": "esen"}   # descriptor source
def cfg(v, base_off):
    if v == "baseline": return (9, 1, slice(base_off, base_off + 9), slice(0, 1))
    if v == "baseline_v2": return (5, 1, slice(base_off, base_off + 5), slice(0, 1))
    if v == "baseline_geo24": return (7, 1, [base_off + i for i in (0, 1, 2, 3, 4, 6, 8)], slice(0, 1))   # one-hot 5 + g_i terms (2) and (4)
    if v == "esen_geo24": return (135, 4, list(range(133)) + [134, 136], slice(0, 4))                     # descriptor 128 + one-hot 5 + g_i terms (2) and (4)
    if v.endswith("_nogeo"): d = DIM[DKEY[v]]; return (d + 5, 1, slice(0, d + 5), slice(0, 1))
    d = DIM[v]; return (d + 9, 4, slice(0, d + 9), slice(0, 4))
def cut(g, r):
    k = g.edge_attr[:, 0] <= r; return Data(x=g.x, pos=g.pos, edge_index=g.edge_index[:, k], edge_attr=g.edge_attr[k])
dev = torch.device("cpu"); MOD = {}
def model(nuc, v, suf):
    if (nuc, v, suf) not in MOD:
        d = f"{H}/qm9nmr/EGNN_PFP/training_{nuc}_{VDIR.get(v, v)}_holdout{suf}"; assert os.path.exists(f"{d}/holdout_stats.json"), d
        ood.VAR_CFG[v] = cfg(v, 0 if not v.startswith("baseline") else 256)
        MOD[(nuc, v, suf)] = ood.load_model(f"{d}/best_model.pth", v, dev)
    return MOD[(nuc, v, suf)]
def pred(nuc, v, suf, g, base_off):
    mod = model(nuc, v, suf); ood.VAR_CFG[v] = cfg(v, base_off)
    with torch.no_grad(): return ood.predict_one(mod, g, v, dev).ravel()
SEEDS = (("", "s42"), ("_s43", "s43")); RULES = ("rmax",)
res = {"rmax": RMAX, "rmax_esen": RMAX_ESEN, "external": {}, "large": {}}
# 5 external sets: per molecule, record QM9 overlap and r_max exceedance, and keep per-atom predictions (Tables 4 and 5 are aggregated from here)
G = {c: torch.load(f"{GRAPHS}/{c}_graphs.pt", weights_only=False) for c in CATS}
for nuc, (mattr, thr) in NUC.items():
    E = res["external"][nuc] = {}
    for c in CATS:
        for g in G[c]:
            m = getattr(g, mattr).bool()
            if m.sum() == 0 or (g.y[m] < thr).any(): continue
            key = f"{c}/{g.mol_name}.xyz"; mn = m.numpy()
            rec = E.setdefault(key, {"set": c, "in_qm9": g.mol_name in OVL[c]["in_qm9"], "max_edge": float(g.edge_attr[:, 0].max()),
                                     "n_cut": {}, "true": g.y[m].numpy().tolist(), "pred": {}})
            for v in VARS:
                gv = g if v.startswith("baseline") else swap(g, DESC[DKEY.get(v, v)][key])
                for rule in RULES:
                    gg = gv if rule == "full" else cut(gv, rmax_of(v, nuc)); rec["n_cut"][rule] = int(g.edge_index.size(1) - gg.edge_index.size(1))
                    for suf, sk in SEEDS:
                        rec["pred"][f"{v}_{sk}_{rule}"] = pred(nuc, v, suf, gg, 256)[mn].tolist()
        print("external", nuc, c, "done", flush=True)
# 17 large molecules
MOLS = ["strychnine", "nirmatrelvir", "sotorasib", "atorvastatin", "erythromycin", "paclitaxel", "4CzIPN", "rapamycin", "betaCD", "CB7",
        "gammaCD", "valinomycin", "cyclosporinA", "gramicidinA", "zervamicinIIB", "trichotoxinA50E", "chrysosperminC"]
PN = {**{m: "nmr_pfp_request_v1" for m in ["strychnine", "nirmatrelvir", "sotorasib", "atorvastatin", "paclitaxel", "rapamycin", "cyclosporinA"]},
      **{m: "nmr_v8_wb97xd_1011" for m in ["erythromycin", "4CzIPN", "betaCD", "CB7"]},
      **{m: "nmr_v9_large6_1026" for m in ["gammaCD", "valinomycin", "gramicidinA", "zervamicinIIB", "trichotoxinA50E", "chrysosperminC"]}}
U = np.load(f"{H}/qm9nmr/uma12/uma12_large17.npz", allow_pickle=True)
def zk(z, N): return f"{N}_opt_final.xyz" if f"{N}_opt_final.xyz" in z.files else N
for N in MOLS:
    D = [x for x in (f"{H}/organics_gas/{N}", f"{H}/peptides_gas/{N}") if os.path.isdir(x)][0]
    L = open(f"{D}/{N}_opt_final.xyz").read().split("\n"); n = int(L[0])
    sym = [l.split()[0] for l in L[2:2 + n]]; pos = np.array([[float(q) for q in l.split()[1:4]] for l in L[2:2 + n]], dtype=np.float32)
    ref = np.full(n, np.nan)
    for l in open(f"{D}/{N}_nmr.log"):
        if "Isotropic =" in l: t = l.split(); i = int(t[0]) - 1; assert t[1] == sym[i]; ref[i] = float(t[4])
    zd = np.load(f"{D}/{N}_desc.npz"); zl = np.load(f"{D}/{N}_local.npz"); zp = np.load(f"{H}/organics_gas/pfp/{PN[N]}.npz", allow_pickle=True)
    dsc = {"esen": zd["esen"], "maceoff": zd["maceoff"], "uma12": np.asarray(U[zk(U, N)], np.float32), "pfpv8": np.asarray(zp[zk(zp, N)], np.float32),
           "soap": zl["soap"], "acsf": zl["acsf"]}
    y = np.nan_to_num(ref).astype(np.float32); GB = {k: imp.build_graph(sym, pos, a, y) for k, a in dsc.items()}
    R = res["large"][N] = {"n_heavy": int(sum(q != "H" for q in sym)), "n_atoms": n, "max_edge": float(GB["esen"].edge_attr[:, 0].max())}
    for nuc, el in (("13C", "C"), ("1H", "H")):
        m = np.array([q == el for q in sym]); R[nuc] = {"true": ref[m].tolist(), "pred": {}, "mae": {}}
        for v in VARS:
            if v.startswith("baseline"): g0, off = GB["maceoff"], 192   # as in the existing evaluation, use columns from 192 of the MACE-OFF graphs
            else: g0, off = GB[DKEY.get(v, v)], 0
            for rule in RULES:
                gg = g0 if rule == "full" else cut(g0, rmax_of(v, nuc))
                for suf, sk in SEEDS:
                    p = pred(nuc, v, suf, gg, off)[m]; k = f"{v}_{sk}_{rule}"
                    R[nuc]["pred"][k] = p.tolist(); R[nuc]["mae"][k] = float(np.abs(p - ref[m]).mean())
    print("large", N, "done", flush=True)
# check: baseline and esen should match results_mol.json
OLD = json.load(open(f"{OUT}/results_mol.json")); dmax = 0.0
for N in MOLS:
    for nuc in ("13C", "1H"):
        for v in ("baseline", "esen"):
            for sk in ("s42", "s43"): k = f"{v}_{sk}_rmax"; dmax = max(dmax, abs(res["large"][N][nuc]["mae"][k] - OLD["large"][N][nuc]["mae"][k]))
for nuc in ("13C", "1H"):
    for key, rec in res["external"][nuc].items():
        for v in ("baseline", "esen"):
            for sk in ("s42", "s43"): k = f"{v}_{sk}_rmax"; dmax = max(dmax, float(np.abs(np.array(rec["pred"][k]) - np.array(OLD["external"][nuc][key]["pred"][k])).max()))
json.dump(res, open(f"{OUT}/results_geo24_mol.json", "w"))   # save first (2026-11-25)
print("max difference from results_mol.json:", dmax); assert dmax < 1e-2   # 13C predictions (~100 ppm) differ by ~1e-3 ppm due to float32 operation order
print("wrote results_geo24_mol.json")
