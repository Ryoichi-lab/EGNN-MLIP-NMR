#!/usr/bin/env python3
"""Put NMRNet and our models (EGNN, EGNN-eSEN, local5) in the same tables (2026-11-21). All numbers are computed from result files.
Inputs: results_nmrnet.json (collect_nmrnet.py), ~/qm9nmr/rmax/results_mol.json (this work, r_max rule), ~/qm9nmr/rmax/results_qm9stats_{13C,1H}.json (QM9 test),
      ~/organics_gas/eval/results_cut5.json (local5), sets/*_large17.npz (maximum interatomic distance).
QM9 test: NMRNet uses fold 4 minus threshold-excluded molecules; check that the molecule count matches our common test set (13C 26,156, 1H 26,157).
5 external sets: MAE over pooled atoms per set, excluding molecules identical to QM9. For 40drugs and 12drugs, also report the all-molecule version (same as Table 5).
17 molecules: per-molecule MAE and the number of molecules where NMRNet was lower, compared on the 2-seed mean.
    python make_nmrnet_tables.py  ->  ~/qm9nmr/rmax/results_nmrnet_1121/tables/nmrnet_*.csv
"""
import csv, json, os, statistics as st, sys
import numpy as np
H = os.path.expanduser("~"); W = os.path.dirname(os.path.abspath(__file__)); T = sys.argv[2] if len(sys.argv) > 2 else f"{H}/qm9nmr/rmax/results_nmrnet_1121/tables"; os.makedirs(T, exist_ok=True)
NR = json.load(open(f"{W}/" + (sys.argv[1] if len(sys.argv) > 1 else "results_nmrnet.json"))); MOL = json.load(open(f"{H}/qm9nmr/rmax/results_mol.json"))   # 2026-11-23: input and output can now be changed via arguments
C5 = json.load(open(f"{H}/organics_gas/eval/results_cut5.json"))["large"]
SEEDS = ("s42", "s43"); CATS = ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]
def wcsv(n, h, rows):
    with open(f"{T}/{n}", "w", newline="") as f: w = csv.writer(f); w.writerow(h); w.writerows(rows)
def stats(p, t):
    p, t = np.asarray(p, float), np.asarray(t, float); e = p - t
    return {"mae": float(np.abs(e).mean()), "rmse": float(np.sqrt((e ** 2).mean())), "r2": float(1 - (e ** 2).sum() / ((t - t.mean()) ** 2).sum()), "max_ae": float(np.abs(e).max()), "n_atoms": int(len(t))}
def ms(a): return (st.mean(a), st.stdev(a)) if len(a) == 2 else (a[0], float("nan"))
def f6(x): return f"{x:.6f}"
# ---------- QM9 test ----------
rows = []
for nuc in ("13C", "1H"):
    Q = json.load(open(f"{H}/qm9nmr/rmax/results_qm9stats_{nuc}.json")); R = NR[nuc]["fold4"]
    assert len(R) == Q["n_common_mol"], (nuc, len(R), Q["n_common_mol"])
    t = np.concatenate([R[m]["true"] for m in R])
    for name, get in (("NMRNet", lambda s: stats(np.concatenate([R[m]["pred"][s] for m in R]), t) if all(s in R[m]["pred"] for m in R) else None),
                      ("EGNN", lambda s: Q["results"][f"baseline_{s}_rmax"]), ("EGNN-eSEN", lambda s: Q["results"][f"esen_{s}_rmax"])):
        d = [get(s) for s in SEEDS]; d = [x for x in d if x]
        if not d: continue
        r = [nuc, name, len(d), d[0]["n_atoms"]]
        for k in ("mae", "rmse", "r2", "max_ae"):
            a = [x[k] for x in d]; mu, sd = ms(a); r += [f6(a[0]), f6(a[1]) if len(a) > 1 else "", f6(mu), f6(sd) if len(a) > 1 else ""]
        rows.append(r)
wcsv("nmrnet_qm9_test.csv", ["nucleus", "model", "n_seeds", "n_atoms"] + [f"{k}_{s}" for k in ("mae", "rmse", "r2", "max_ae") for s in ("s42", "s43", "mean", "sd")], rows)
# ---------- 5 external sets ----------
rows = []
for nuc in ("13C", "1H"):
    E = MOL["external"][nuc]
    for c in CATS + ["40drugs_all", "12drugs_all"]:
        cc = c.replace("_all", ""); incl = c.endswith("_all")
        if incl and nuc != "13C": continue
        keys = [k for k, e in E.items() if e["set"] == cc and (incl or not e["in_qm9"])]
        R = NR[nuc][f"ext_{cc}"]; assert all(k in R for k in keys)
        t = np.concatenate([E[k]["true"] for k in keys]); t2 = np.concatenate([R[k]["true"] for k in keys]); assert np.allclose(t, t2, atol=1e-2)
        line = [nuc, c, len(keys), len(t)]
        for name, get in (("NMRNet", lambda s: np.concatenate([R[k]["pred"][s] for k in keys]) if all(s in R[k]["pred"] for k in keys) else None),
                          ("EGNN", lambda s: np.concatenate([E[k]["pred"][f"baseline_{s}_rmax"] for k in keys])),
                          ("EGNN-eSEN", lambda s: np.concatenate([E[k]["pred"][f"esen_{s}_rmax"] for k in keys]))):
            a = [stats(get(s), t)["mae"] for s in SEEDS if get(s) is not None]
            line += [f6(a[0]) if a else "", f6(a[1]) if len(a) > 1 else "", f6(st.mean(a)) if a else "", f6(st.stdev(a)) if len(a) > 1 else ""]
        r2 = [stats(np.concatenate([R[k]["pred"][s] for k in keys]), t)["r2"] for s in SEEDS if all(s in R[k]["pred"] for k in keys)]   # 2026-11-23: NMRNet R² (computed over pooled atoms per set; mean is the mean of the 2 seeds' R²)
        line += [f6(r2[0]) if r2 else "", f6(r2[1]) if len(r2) > 1 else "", f6(st.mean(r2)) if r2 else ""]
        rows.append(line)
wcsv("nmrnet_external.csv", ["nucleus", "set", "n_mol", "n_atoms"] + [f"{m}_mae_{s}" for m in ("NMRNet", "EGNN", "EGNN-eSEN") for s in ("s42", "s43", "mean", "sd")] + ["NMRNet_r2_s42", "NMRNet_r2_s43", "NMRNet_r2_mean"], rows)
# ---------- 17 molecules ----------
rows = []; cnt = {}
for nuc in ("13C", "1H"):
    z = np.load(f"{W}/sets/{nuc}_large17.npz"); o = z["offsets"]; X = z["coords"]; names = [str(x) for x in z["names"]]
    for i, N in enumerate(names):
        P = X[o[i]:o[i + 1]]; dmax = float(np.linalg.norm(P[:, None] - P[None], axis=-1).max())
        R = NR[nuc]["large17"][N]; L = MOL["large"][N]; assert np.allclose(R["true"], L[nuc]["true"], atol=1e-2)
        nm = [stats(R["pred"][s], R["true"])["mae"] for s in SEEDS if s in R["pred"]]
        es = [L[nuc]["mae"][f"esen_{s}_rmax"] for s in SEEDS]; bl = [L[nuc]["mae"][f"baseline_{s}_rmax"] for s in SEEDS]
        lc = [C5[N][nuc][f"baseline_local5_{s}"] for s in SEEDS]
        rows.append([nuc, N, L["n_heavy"], L["n_atoms"], f"{dmax:.4f}"] + [f6(x) for x in nm] + [""] * (2 - len(nm)) + [f6(st.mean(nm)) if nm else ""] +
                    [f6(x) for x in es] + [f6(st.mean(es))] + [f6(x) for x in bl] + [f6(st.mean(bl))] + [f6(x) for x in lc] + [f6(st.mean(lc))])
        if nm:
            c = cnt.setdefault(nuc, {"n": 0, "lt_esen": 0, "lt_local5": 0, "lt_egnn": 0}); m = st.mean(nm)
            c["n"] += 1; c["lt_esen"] += m < st.mean(es); c["lt_local5"] += m < st.mean(lc); c["lt_egnn"] += m < st.mean(bl)
wcsv("nmrnet_large17_per_molecule.csv", ["nucleus", "molecule", "n_heavy", "n_atoms", "max_interatomic_distance_A", "NMRNet_s42", "NMRNet_s43", "NMRNet_mean",
     "EGNN-eSEN_s42", "EGNN-eSEN_s43", "EGNN-eSEN_mean", "EGNN_s42", "EGNN_s43", "EGNN_mean", "local5_s42", "local5_s43", "local5_mean"], rows)
wcsv("nmrnet_large17_counts.csv", ["nucleus", "n_molecules", "NMRNet_lt_EGNN-eSEN", "NMRNet_lt_local5", "NMRNet_lt_EGNN"],
     [[n, c["n"], c["lt_esen"], c["lt_local5"], c["lt_egnn"]] for n, c in cnt.items()])
print("wrote", T)
