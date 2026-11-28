#!/usr/bin/env python3
"""タスク 1（2026-11-14）：QM9NMR の訓練分割（fold 0〜2、seed 42 の KFold）から分子内の最大原子間距離 r_max を求め、
各評価集合で r_max を超える原子対を含む分子の数を数える。距離は保存されている座標（pos）から float64 で計算する（丸めない）。
訓練に使う分子は学習時と同じ条件（対象核を含み、外れ値の閾値に当たらない分子）に絞る。ベースラインのグラフを使う（全分子が入っている）。
実験 ¹³C のモデルは別の訓練集合（Ivković らの分割の fold 0〜3、検証なし）で学習しているので、その r_max も別に求める。
    python step1_rmax.py  ->  rmax.json、tables/rmax_sets.csv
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
    print(f"{name:40s} n={len(ds):6d}  最大 {ds.max():9.4f} Å  r_max 超え {n_over:5d} ({100 * n_over / len(ds):.2f}%)  基準 {rmax_name}", flush=True)
# QM9：訓練（fold 0〜2）、検証（fold 3）、テスト（fold 4）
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
    # 共通テスト集合の分子 ID を作り直す（eval_common_test_seeds.py と同じ規則）
    sys.path.insert(0, f"{H}/qm9nmr/EGNN_PFP"); os.chdir(f"{H}/qm9nmr/EGNN_PFP")
    from eval_common_test import load_test_fold
    mattr, thr = NUC[nuc]
    common = None
    for v in J["variants"]:   # メモリを抑えるため、変種ごとに読み込んで ID だけ残す
        ids = {g.mol_id for g in load_test_fold(nuc, v, mattr, thr)}; R.setdefault(f"test_n_{nuc}", {})[v] = len(ids)
        common = ids if common is None else common & ids
        import gc; gc.collect()
    assert len(common) == J["n_common_mol"], (len(common), J["n_common_mol"])
    R[f"common_ids_{nuc}"] = sorted(common)
    add(f"QM9 {nuc} common test", [Q[(nuc, 4)][k] for k in common], R[f"rmax_{nuc}"], f"rmax_{nuc}")
# 外部 5 集合（全分子。QM9 と同一の分子も含めて数える）
for c in ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]:
    add(f"external {c} (all)", [dmax(g.pos) for g in load(f"{G}/case_studies/{c}_graphs.pt")], R["rmax"], "rmax")
# 大きな 17 分子
MOLS = ["strychnine", "nirmatrelvir", "sotorasib", "atorvastatin", "erythromycin", "paclitaxel", "4CzIPN", "rapamycin", "betaCD", "CB7",
        "gammaCD", "valinomycin", "cyclosporinA", "gramicidinA", "zervamicinIIB", "trichotoxinA50E", "chrysosperminC"]
L17 = {}
for N in MOLS:
    D = [x for x in (f"{H}/organics_gas/{N}", f"{H}/peptides_gas/{N}") if os.path.isdir(x)][0]
    L = open(f"{D}/{N}_opt_final.xyz").read().split("\n"); n = int(L[0])
    L17[N] = dmax([[float(q) for q in l.split()[1:4]] for l in L[2:2 + n]])
R["large17_maxdist"] = L17
add("large 17 molecules", list(L17.values()), R["rmax"], "rmax")
# 実験 ¹³C（Ivković らの分割）：訓練 fold 0〜3、テスト fold 4
E = {f: [dmax(g.pos) for g in kept(load(f"{G}/13C_exp_baseline/fold_{f}_graphs.pt"), "c_mask", -50.0)] for f in range(5)}
R["rmax_exp"] = max(d for f in range(4) for d in E[f])
add("exp 13C train (fold 0-3)", [d for f in range(4) for d in E[f]], R["rmax_exp"], "rmax_exp")
add("exp 13C test (fold 4) vs rmax_exp", E[4], R["rmax_exp"], "rmax_exp")
add("exp 13C test (fold 4) vs QM9 rmax", E[4], R["rmax"], "rmax")
# chignolin（計算が終わっていれば）
cx = f"{H}/peptides_gas/chignolin/chignolin_opt_final.xyz"
if os.path.exists(cx):
    L = open(cx).read().split("\n"); n = int(L[0]); add("chignolin", [dmax([[float(q) for q in l.split()[1:4]] for l in L[2:2 + n]])], R["rmax"], "rmax")
else: print("chignolin: 計算が終わっていないので未集計")
os.makedirs(f"{OUT}/tables", exist_ok=True)
with open(f"{OUT}/tables/rmax_sets.csv", "w") as f:
    w = csv.writer(f); w.writerow(["set", "n_mol", "max_dist_A", "n_mol_over_rmax", "pct_over", "rmax_used"]); w.writerows(rows)
json.dump(R, open(f"{OUT}/rmax.json", "w"), indent=1)
