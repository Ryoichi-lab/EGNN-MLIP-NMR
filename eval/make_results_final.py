#!/usr/bin/env python3
"""Build results_final_<date>/, the full set of manuscript values, tables and figures (2026-11-17). All values are computed from result files.
Prerequisite: run make_results_rmax.py first to create results_rmax_1114/ (eSEN uses v2 with aligned splits). Tables and figures are copied from there.
Rounding: ¹³C to 2 decimals, ¹H to 3 decimals, 17-molecule means to 3 significant figures. SD is the sample SD over seeds 42 and 43. Full-precision values are also kept in the CSV.
    python make_results_final.py [date, e.g. 1117]
"""
import csv, json, os, shutil, statistics as st, sys
import numpy as np
H = os.path.expanduser("~"); W = os.path.dirname(os.path.abspath(__file__)); TAG = sys.argv[1] if len(sys.argv) > 1 else "1117"
SRC = f"{W}/results_rmax_1114"; B = f"{W}/results_final_{TAG}"
for d in ("tables", "figures", "si_large17"): os.makedirs(f"{B}/{d}", exist_ok=True)
for f in os.listdir(f"{SRC}/tables"): shutil.copy(f"{SRC}/tables/{f}", f"{B}/tables/{f}")
for f in os.listdir(f"{SRC}/figures"): shutil.copy(f"{SRC}/figures/{f}", f"{B}/figures/{f}")
Q = {n: json.load(open(f"{W}/results_qm9_{n}.json")) for n in ("13C", "1H")}; MOL = json.load(open(f"{W}/results_mol.json"))
EU = json.load(open(f"{W}/esen_vs_uma.json")); RM = json.load(open(f"{W}/rmax.json"))
NAME = {"baseline": "EGNN", "esen": "EGNN-eSEN", "uma12": "EGNN-UMA", "maceoff": "EGNN-MACE-OFF", "pfpv8": "EGNN-PFP", "soap": "EGNN-SOAP", "acsf": "EGNN-ACSF"}
M7 = list(NAME); M5 = ["baseline", "esen", "uma12", "maceoff", "pfpv8"]; MOLS = list(MOL["large"]); PEP = {"zervamicinIIB", "trichotoxinA50E", "chrysosperminC"}
CATS = ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]
def r13(x): return f"{x:.2f}"
def r1h(x): return f"{x:.3f}"
def sig3(x):
    if x == 0: return "0"
    from math import floor, log10
    d = max(0, 2 - int(floor(log10(abs(x))))); return f"{x:.{d}f}"
def fmt(nuc, x, large=False): return sig3(x) if large else (r13(x) if nuc == "13C" else r1h(x))
def pm(nuc, a, large=False):
    m, s = st.mean(a), st.stdev(a)
    if large:   # mean to 3 significant figures; SD to the same number of decimals
        t = sig3(m); d = len(t.split(".")[1]) if "." in t else 0; return f"{t} ± {s:.{d}f}", m, s
    return f"{fmt(nuc, m)} ± {fmt(nuc, s)}", m, s
ROWS = []
def add(where, what, val, src, full=""): ROWS.append([where, what, val, src, full])
fq = "results_qm9_{13C,1H}.json（step2_eval_qm9.py）"; fm = "results_mol.json（step2_eval_mol.py）"
# ---------- value extraction ----------
def qm9(nuc, v, rule="rmax"): return [Q[nuc]["results"][f"{v}_{s}_{rule}"]["mae"] for s in ("s42", "s43")]
def l17(nuc, v, rule="rmax", excl=None): return [st.mean(MOL["large"][N][nuc]["mae"][f"{v}_{s}_{rule}"] for N in MOLS if not (excl and N in excl)) for s in ("s42", "s43")]
def ext(nuc, v, cats, incl_qm9=False, rule="rmax"):
    out = []
    for s in ("s42", "s43"):
        rows = [(len(e["true"]), float(np.abs(np.array(e["pred"][f"{v}_{s}_{rule}"]) - np.array(e["true"])).mean())) for e in MOL["external"][nuc].values() if e["set"] in cats and (incl_qm9 or not e["in_qm9"])]
        w = np.array([r[0] for r in rows], float); out.append(float(np.average([r[1] for r in rows], weights=w)))
    return out
def molmean(nuc, v, N): return st.mean(MOL["large"][N][nuc]["mae"][f"{v}_{s}_rmax"] for s in ("s42", "s43"))
# ---------- Table 3 ----------
for v in M7:
    for nuc in ("13C", "1H"):
        t, m, s = pm(nuc, qm9(nuc, v)); add("Table 3", f"{NAME[v]} QM9 test {nuc} (r_max)", t, fq, f"{m:.6f} ± {s:.6f}")
        t, m, s = pm(nuc, l17(nuc, v), large=True); add("Table 3", f"{NAME[v]} mean over 17 molecules {nuc} (r_max)", t, fm, f"{m:.6f} ± {s:.6f}")
# ---------- Tables 4 and 5 ----------
for v in ("baseline", "esen"):
    for nuc in ("13C", "1H"):
        for c in CATS + ["all"]:
            t, m, s = pm(nuc, ext(nuc, v, CATS if c == "all" else [c])); add("Table 4", f"{NAME[v]} external {c} {nuc} (molecules also in QM9 excluded, per atom)", t, fm, f"{m:.6f} ± {s:.6f}")
    for c in ("40drugs", "12drugs"):
        t, m, s = pm("13C", ext("13C", v, [c], incl_qm9=True)); add("Table 5", f"{NAME[v]} {c} all molecules 13C", t, fm, f"{m:.6f} ± {s:.6f}")
# ---------- Section 4.1: improvement on QM9 test ----------
for v in ("esen", "uma12", "maceoff", "pfpv8"):
    for nuc in ("13C", "1H"):
        b, x = st.mean(qm9(nuc, "baseline")), st.mean(qm9(nuc, v)); add("Section 4.1", f"{NAME[v]}  improvement on QM9 test {nuc} (relative to EGNN, from MAE averaged over 2 runs)", f"{100 * (b - x) / b:.1f}%", fq, f"{100 * (b - x) / b:.4f}%")
# ---------- Section 4.2 ----------
for v in ("baseline", "esen", "uma12"):
    for nuc in ("13C", "1H"):
        t, m, s = pm(nuc, ext(nuc, v, CATS)); add("Section 4.2", f"{NAME[v]} all external test sets {nuc}", t, fm, f"{m:.6f} ± {s:.6f}")
for v in M5:
    t, m, s = pm("13C", ext("13C", v, ["12drugs"])); add("Section 4.2", f"{NAME[v]} 12drugs 13C (molecules also in QM9 excluded)", t, fm, f"{m:.6f} ± {s:.6f}")
    t, m, s = pm("1H", ext("1H", v, ["PAH"])); add("Section 4.2", f"{NAME[v]} PAH 1H", t, fm, f"{m:.6f} ± {s:.6f}")
# ---------- Section 4.3 ----------
for v in M7:
    for nuc in ("13C", "1H"):
        t, m, s = pm(nuc, l17(nuc, v), large=True); add("Section 4.3", f"{NAME[v]} mean over 17 molecules {nuc}", t, fm, f"{m:.6f} ± {s:.6f}")
for nuc in ("13C", "1H"):
    t, m, s = pm(nuc, l17(nuc, "esen", excl=PEP), large=True); add("Section 4.3", f"EGNN-eSEN mean over 14 molecules excluding the 3 peptaibols {nuc}", t, fm, f"{m:.6f} ± {s:.6f}")
pfp_bad = []
for nuc, thr in (("13C", 20.0), ("1H", 5.0)):
    for N in MOLS:
        for s in ("s42", "s43"):
            x = MOL["large"][N][nuc]["mae"][f"pfpv8_{s}_rmax"]
            if x > thr: pfp_bad.append(f"{N} {nuc} {s} {sig3(x)}")
add("Section 4.3", "EGNN-PFP outliers (molecule, seed, MAE where per-molecule MAE exceeds 20 ppm for 13C or 5 ppm for 1H)", "; ".join(pfp_bad), fm)
# ---------- Section 4.4 ----------
for v in ("esen", "uma12", "maceoff", "pfpv8"):
    for nuc in ("13C", "1H"):
        k = sum(1 for N in MOLS if molmean(nuc, v, N) < molmean(nuc, "soap", N)); add("Section 4.4", f"{NAME[v]} : number of molecules with per-molecule MAE (mean of 2 runs) below SOAP {nuc}", f"{k} / 17", fm)
for v in ("pfpv8", "soap"):
    x = st.median(molmean("13C", v, N) for N in MOLS); add("Section 4.4", f"{NAME[v]} : median over 17 molecules 13C (median of per-molecule MAE averaged over 2 runs)", sig3(x), fm, f"{x:.6f}")
# ---------- rankings ----------
def rank(f): return " > ".join(NAME[v].replace("EGNN-", "") for v in sorted(["esen", "uma12", "maceoff", "pfpv8"], key=f))
rq = rank(lambda v: st.mean(qm9("13C", v))); re = rank(lambda v: st.mean(ext("13C", v, CATS))); rl = rank(lambda v: st.mean(l17("13C", v)))
add("Ranking", "13C descriptor ranking: QM9 test", rq, fq); add("Ranking", "13C descriptor ranking: all external test sets", re, fm); add("Ranking", "13C descriptor ranking: mean over 17 molecules", rl, fm)
# ---------- Table 5 / Section 4.2: training limited to 100k atoms (step11_eval_100k.py; r_max is the max interatomic distance of each seed's training set) ----------
K100 = json.load(open(f"{W}/results_100k.json")); f100 = "results_100k.json（step11_eval_100k.py）"
for v in ("baseline", "esen_v2"):
    for c in ("40drugs", "12drugs"):
        a = [K100[f"{v}_100k_{s}_rmax"][c]["mae"] for s in ("s42", "s43")]; m, sd = st.mean(a), st.stdev(a)
        add("Table 5", f"{NAME['esen' if v == 'esen_v2' else v]} trained on 100k atoms {c} all molecules 13C (r_max)", f"{m:.2f} ± {sd:.2f}", f100, f"{m:.6f} ± {sd:.6f}")
with open(f"{B}/manuscript_values.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["location", "item", "value", "source_file", "full_precision_value"]); w.writerows(ROWS)
# ---------- SI: structures and DFT shielding constants of the 17 molecules ----------
srows = []
for N in MOLS:
    D = [x for x in (f"{H}/organics_gas/{N}", f"{H}/peptides_gas/{N}") if os.path.isdir(x)][0]
    shutil.copy(f"{D}/{N}_opt_final.xyz", f"{B}/si_large17/{N}.xyz")
    L = open(f"{D}/{N}_opt_final.xyz").read().split("\n"); n = int(L[0]); sym = [l.split()[0] for l in L[2:2 + n]]
    for l in open(f"{D}/{N}_nmr.log"):
        if "Isotropic =" in l:
            t = l.split(); i = int(t[0]); assert t[1] == sym[i - 1]; srows.append([N, i, t[1], t[4]])
with open(f"{B}/si_large17/large17_dft_shielding.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["molecule", "atom_index_1based", "element", "isotropic_shielding_ppm"]); w.writerows(srows)
# ---------- SI: localized baselines and no g_i ----------
C5 = json.load(open(f"{H}/organics_gas/eval/results_cut5.json"))
def hs(nuc, v, suf):
    p = f"{H}/qm9nmr/EGNN_PFP/training_{nuc}_{v}_holdout{suf}/holdout_stats.json"; return json.load(open(p)) if os.path.exists(p) else None
lrows = []
for v in ("baseline_cut5", "baseline_local5"):
    for nuc in ("13C", "1H"):
        q = [hs(nuc, v, s) for s in ("", "_s43")]
        l = [st.mean(C5["large"][N][nuc][f"{v}_{s}"] for N in C5["large"]) if all(f"{v}_{s}" in C5["large"][N].get(nuc, {}) for N in C5["large"]) else None for s in ("s42", "s43")]
        lrows.append([v, nuc] + [(f"{x['test_mae']:.6f}" if x else "training") for x in q] + [(f"{x:.4f}" if x is not None else "not_evaluated") for x in l])
with open(f"{B}/tables/si_local_baseline.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["variant", "nucleus", "qm9_test_s42", "qm9_test_s43", "large17_mean_s42", "large17_mean_s43"]); w.writerows(lrows)
NG = json.load(open(f"{W}/results_nogeo_large.json")) if os.path.exists(f"{W}/results_nogeo_large.json") else None
nrows = []
for nuc in ("13C", "1H"):   # baseline_v2: no descriptor and no g_i (17 molecules from r_max in results_mol.json)
    q = [hs(nuc, "baseline_v2", s) for s in ("", "_s43")]
    nrows.append(["baseline_v2", nuc] + [(f"{x['test_mae']:.6f}" if x else "training") for x in q] + [f"{st.mean(MOL['large'][N][nuc]['mae'][f'baseline_v2_{s}_rmax'] for N in MOLS):.4f}" for s in ("s42", "s43")])
for v in ("esen_nogeo_v2", "uma12_nogeo", "maceoff_nogeo", "pfpv8_nogeo", "soap_nogeo", "acsf_nogeo"):
    for nuc in ("13C", "1H"):
        q = [hs(nuc, v, s) for s in ("", "_s43")]
        l = []
        for s in ("s42", "s43"):
            ks = [NG["large"][N].get(nuc, {}).get(f"{v}_{s}_rmax") for N in MOLS] if NG else [None]
            l.append(f"{st.mean(ks):.4f}" if all(x is not None for x in ks) else "n/a")
        nrows.append([v, nuc] + [(f"{x['test_mae']:.6f}" if x else "training") for x in q] + l)
with open(f"{B}/tables/si_nogeo_ablation.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["variant", "nucleus", "qm9_test_s42", "qm9_test_s43", "large17_mean_s42_rmax", "large17_mean_s43_rmax"]); w.writerows(nrows)
# MACE-OFF without g_i, ¹H: find atoms inflating the QM9 test MAE (test_predictions.npz)
orows = []
for suf, sk in (("", "s42"), ("_s43", "s43")):
    z = np.load(f"{H}/qm9nmr/EGNN_PFP/training_1H_maceoff_nogeo_holdout{suf}/test_predictions.npz"); e = np.abs(z["pred"] - z["true"]); o = np.argsort(-e)[:2]
    k = np.ones(len(e), bool); k[o] = False
    orows.append([sk, f"{e.mean():.6f}", f"{np.median(e):.6f}", " ".join(str(int(i)) for i in o), " ".join(f"{z['true'][i]:.4f}" for i in o), " ".join(f"{z['pred'][i]:.3f}" for i in o), f"{e[k].mean():.6f}", int((e > 1).sum())])
with open(f"{B}/tables/si_nogeo_maceoff_1H_outlier.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["seed", "test_mae", "test_median_ae", "worst2_test_atom_index", "worst2_true", "worst2_pred", "test_mae_excl_worst2", "n_atoms_err_gt_1ppm"]); w.writerows(orows)
json.dump({"rows": ROWS, "local": lrows, "nogeo": nrows, "rank": [rq, re, rl], "pfp_bad": pfp_bad,
           "n_test": {n: Q[n]["n_common_mol"] for n in Q}, "edges_cut": {n: Q[n]["results"]["baseline_s42_rmax"]["n_edges_cut"] for n in Q}},
          open(f"{B}/final_values.json", "w"), ensure_ascii=False, indent=1)
print("wrote", B, len(ROWS), "rows")
