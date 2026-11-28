#!/usr/bin/env python3
"""論文の数値と図表の一式 results_final_<日付>/ を作る（2026-11-17）。数値はすべて結果のファイルから計算する。
前提：make_results_rmax.py を先に流して results_rmax_1114/（eSEN は分割をそろえた v2）を作っておく。表と図はそこからコピーする。
丸め：¹³C は小数 2 桁、¹H は小数 3 桁、17 分子平均は有効数字 3 桁。標準偏差は seed 42・43 の 2 本の標本標準偏差。全桁の値も CSV に残す。
    python make_results_final.py [日付 例 1117]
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
    if large:   # 平均を有効数字 3 桁にし、標準偏差は同じ小数桁にそろえる
        t = sig3(m); d = len(t.split(".")[1]) if "." in t else 0; return f"{t} ± {s:.{d}f}", m, s
    return f"{fmt(nuc, m)} ± {fmt(nuc, s)}", m, s
ROWS = []
def add(where, what, val, src, full=""): ROWS.append([where, what, val, src, full])
fq = "results_qm9_{13C,1H}.json（step2_eval_qm9.py）"; fm = "results_mol.json（step2_eval_mol.py）"
# ---------- 値の取り出し ----------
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
        t, m, s = pm(nuc, qm9(nuc, v)); add("Table 3", f"{NAME[v]} QM9 テスト {nuc}（r_max）", t, fq, f"{m:.6f} ± {s:.6f}")
        t, m, s = pm(nuc, l17(nuc, v), large=True); add("Table 3", f"{NAME[v]} 17 分子平均 {nuc}（r_max）", t, fm, f"{m:.6f} ± {s:.6f}")
# ---------- Table 4・5 ----------
for v in ("baseline", "esen"):
    for nuc in ("13C", "1H"):
        for c in CATS + ["all"]:
            t, m, s = pm(nuc, ext(nuc, v, CATS if c == "all" else [c])); add("Table 4", f"{NAME[v]} 外部 {c} {nuc}（QM9 と同一の分子を除く、原子単位）", t, fm, f"{m:.6f} ± {s:.6f}")
    for c in ("40drugs", "12drugs"):
        t, m, s = pm("13C", ext("13C", v, [c], incl_qm9=True)); add("Table 5", f"{NAME[v]} {c} 全分子 13C", t, fm, f"{m:.6f} ± {s:.6f}")
# ---------- 4.1 節：QM9 テストでの改善率 ----------
for v in ("esen", "uma12", "maceoff", "pfpv8"):
    for nuc in ("13C", "1H"):
        b, x = st.mean(qm9(nuc, "baseline")), st.mean(qm9(nuc, v)); add("4.1 節", f"{NAME[v]} の QM9 テスト {nuc} の改善率（EGNN 比、2 本平均の MAE で計算）", f"{100 * (b - x) / b:.1f}%", fq, f"{100 * (b - x) / b:.4f}%")
# ---------- 4.2 節 ----------
for v in ("baseline", "esen", "uma12"):
    for nuc in ("13C", "1H"):
        t, m, s = pm(nuc, ext(nuc, v, CATS)); add("4.2 節", f"{NAME[v]} 外部テスト集合全体 {nuc}", t, fm, f"{m:.6f} ± {s:.6f}")
for v in M5:
    t, m, s = pm("13C", ext("13C", v, ["12drugs"])); add("4.2 節", f"{NAME[v]} 12drugs 13C（QM9 と同一の分子を除く）", t, fm, f"{m:.6f} ± {s:.6f}")
    t, m, s = pm("1H", ext("1H", v, ["PAH"])); add("4.2 節", f"{NAME[v]} PAH 1H", t, fm, f"{m:.6f} ± {s:.6f}")
# ---------- 4.3 節 ----------
for v in M7:
    for nuc in ("13C", "1H"):
        t, m, s = pm(nuc, l17(nuc, v), large=True); add("4.3 節", f"{NAME[v]} 17 分子平均 {nuc}", t, fm, f"{m:.6f} ± {s:.6f}")
for nuc in ("13C", "1H"):
    t, m, s = pm(nuc, l17(nuc, "esen", excl=PEP), large=True); add("4.3 節", f"EGNN-eSEN ペプタイボール 3 分子を除いた 14 分子平均 {nuc}", t, fm, f"{m:.6f} ± {s:.6f}")
pfp_bad = []
for nuc, thr in (("13C", 20.0), ("1H", 5.0)):
    for N in MOLS:
        for s in ("s42", "s43"):
            x = MOL["large"][N][nuc]["mae"][f"pfpv8_{s}_rmax"]
            if x > thr: pfp_bad.append(f"{N} {nuc} {s} {sig3(x)}")
add("4.3 節", "EGNN-PFP の外れ（1 分子の MAE が 13C 20 ppm、1H 5 ppm を超える分子・seed・MAE）", "；".join(pfp_bad), fm)
# ---------- 4.4 節 ----------
for v in ("esen", "uma12", "maceoff", "pfpv8"):
    for nuc in ("13C", "1H"):
        k = sum(1 for N in MOLS if molmean(nuc, v, N) < molmean(nuc, "soap", N)); add("4.4 節", f"{NAME[v]} の分子ごとの MAE（2 本平均）が SOAP より小さかった分子の数 {nuc}", f"{k} / 17", fm)
for v in ("pfpv8", "soap"):
    x = st.median(molmean("13C", v, N) for N in MOLS); add("4.4 節", f"{NAME[v]} の 17 分子の中央値 13C（分子ごとの MAE の 2 本平均の中央値）", sig3(x), fm, f"{x:.6f}")
# ---------- 順位 ----------
def rank(f): return " > ".join(NAME[v].replace("EGNN-", "") for v in sorted(["esen", "uma12", "maceoff", "pfpv8"], key=f))
rq = rank(lambda v: st.mean(qm9("13C", v))); re = rank(lambda v: st.mean(ext("13C", v, CATS))); rl = rank(lambda v: st.mean(l17("13C", v)))
add("順位", "13C の記述子の順位：QM9 テスト", rq, fq); add("順位", "13C の記述子の順位：外部テスト集合全体", re, fm); add("順位", "13C の記述子の順位：17 分子平均", rl, fm)
# ---------- Table 5・4.2 節：学習を 10 万原子に絞った版（step11_eval_100k.py、r_max は seed ごとの学習集合の最大原子間距離） ----------
K100 = json.load(open(f"{W}/results_100k.json")); f100 = "results_100k.json（step11_eval_100k.py）"
for v in ("baseline", "esen_v2"):
    for c in ("40drugs", "12drugs"):
        a = [K100[f"{v}_100k_{s}_rmax"][c]["mae"] for s in ("s42", "s43")]; m, sd = st.mean(a), st.stdev(a)
        add("Table 5", f"{NAME['esen' if v == 'esen_v2' else v]} 学習 10 万原子 {c} 全分子 13C（r_max）", f"{m:.2f} ± {sd:.2f}", f100, f"{m:.6f} ± {sd:.6f}")
with open(f"{B}/manuscript_values.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["箇所", "内容", "値", "出典ファイル", "全桁の値"]); w.writerows(ROWS)
# ---------- SI：17 分子の構造と DFT の遮蔽定数 ----------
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
# ---------- SI：局所化ベースラインと g_i なし ----------
C5 = json.load(open(f"{H}/organics_gas/eval/results_cut5.json"))
def hs(nuc, v, suf):
    p = f"{H}/qm9nmr/EGNN_PFP/training_{nuc}_{v}_holdout{suf}/holdout_stats.json"; return json.load(open(p)) if os.path.exists(p) else None
lrows = []
for v in ("baseline_cut5", "baseline_local5"):
    for nuc in ("13C", "1H"):
        q = [hs(nuc, v, s) for s in ("", "_s43")]
        l = [st.mean(C5["large"][N][nuc][f"{v}_{s}"] for N in C5["large"]) if all(f"{v}_{s}" in C5["large"][N].get(nuc, {}) for N in C5["large"]) else None for s in ("s42", "s43")]
        lrows.append([v, nuc] + [(f"{x['test_mae']:.6f}" if x else "学習中") for x in q] + [(f"{x:.4f}" if x is not None else "未評価") for x in l])
with open(f"{B}/tables/si_local_baseline.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["variant", "nucleus", "qm9_test_s42", "qm9_test_s43", "large17_mean_s42", "large17_mean_s43"]); w.writerows(lrows)
NG = json.load(open(f"{W}/results_nogeo_large.json")) if os.path.exists(f"{W}/results_nogeo_large.json") else None
nrows = []
for nuc in ("13C", "1H"):   # 記述子なしで g_i も除いた baseline_v2（17 分子は results_mol.json の r_max）
    q = [hs(nuc, "baseline_v2", s) for s in ("", "_s43")]
    nrows.append(["baseline_v2", nuc] + [(f"{x['test_mae']:.6f}" if x else "学習中") for x in q] + [f"{st.mean(MOL['large'][N][nuc]['mae'][f'baseline_v2_{s}_rmax'] for N in MOLS):.4f}" for s in ("s42", "s43")])
for v in ("esen_nogeo_v2", "uma12_nogeo", "maceoff_nogeo", "pfpv8_nogeo", "soap_nogeo", "acsf_nogeo"):
    for nuc in ("13C", "1H"):
        q = [hs(nuc, v, s) for s in ("", "_s43")]
        l = []
        for s in ("s42", "s43"):
            ks = [NG["large"][N].get(nuc, {}).get(f"{v}_{s}_rmax") for N in MOLS] if NG else [None]
            l.append(f"{st.mean(ks):.4f}" if all(x is not None for x in ks) else "未")
        nrows.append([v, nuc] + [(f"{x['test_mae']:.6f}" if x else "学習中") for x in q] + l)
with open(f"{B}/tables/si_nogeo_ablation.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["variant", "nucleus", "qm9_test_s42", "qm9_test_s43", "large17_mean_s42_rmax", "large17_mean_s43_rmax"]); w.writerows(nrows)
# MACE-OFF の g_i なし ¹H：QM9 テストの MAE を押し上げている原子を調べる（test_predictions.npz）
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
