#!/usr/bin/env python3
"""NMRNet の推論結果（runs/<run>/infer/<集合>/*.out.pkl）を分子ごとの予測にまとめる（2026-11-21）。nmrnet_env で実行する。
pkl の各要素はバッチ 1 つ分で、matid（LMDB のレコード番号）と、選んだ原子の予測 predict（バッチ内の分子順・原子順）を持つ。
分子ごとの対象原子数は sets/<核種>_<集合>.npz の mask から取り、正解 target が npz の値と一致することを確かめる。
    python collect_nmrnet.py <エポック数>  ->  results_nmrnet.json（{核種: {集合: {分子名: {"true": [...], "pred": {"s42": [...], "s43": [...]}}}}}）
"""
import glob, json, os, pickle, sys
import numpy as np
def arr(x): return (x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x))   # GPU で推論すると matid が cuda のテンソルになる
W = os.path.dirname(os.path.abspath(__file__)); EP = sys.argv[1] if len(sys.argv) > 1 else "20"
EPN = {"13C": EP.split(",")[0], "1H": EP.split(",")[-1]}   # 核種でエポックが違うときは "200_authorcfg,400_authorcfg" のように渡す（2026-11-23）
OUTJ = sys.argv[2] if len(sys.argv) > 2 else "results_nmrnet.json"
SETS = ["fold4", "ext_pyrimidinone", "ext_40drugs", "ext_GDB", "ext_12drugs", "ext_PAH", "large17"]
res = {}
for nuc in ("13C", "1H"):
    for s in SETS:
        z = np.load(f"{W}/sets/{nuc}_{s}.npz"); o = z["offsets"]; m = z["mask"]; t = z["target"]; names = [str(x) for x in z["names"]]
        R = res.setdefault(nuc, {}).setdefault(s, {})
        for i, nm in enumerate(names):
            R[nm] = {"true": t[o[i]:o[i + 1]][m[o[i]:o[i + 1]] == 1].tolist(), "pred": {}}
        order = sorted(str(i) for i in range(len(names)))   # Uni-Core の LMDBDataset はキーを文字列の順（"0","1","10",…）に並べるので、matid はこの順の番号
        for seed in ("42", "43"):
            fs = glob.glob(f"{W}/runs/{nuc}_s{seed}_ep{EPN[nuc]}/infer/{s}/*.out.pkl")
            if not fs: continue
            got = 0
            for b in pickle.load(open(fs[0], "rb")):
                p = arr(b["predict"]).ravel(); tt = arr(b["target"]).ravel(); k = 0
                for mid in arr(b["matid"]).ravel():
                    nm = names[int(order[int(mid)])]; n = len(R[nm]["true"])
                    assert np.allclose(tt[k:k + n], R[nm]["true"], atol=1e-2), (nuc, s, nm)
                    R[nm]["pred"][f"s{seed}"] = p[k:k + n].astype(float).tolist(); k += n; got += 1
                assert k == len(p)
            assert got == len(names), (nuc, s, seed, got, len(names))
        print(nuc, s, len(names), "分子", flush=True)
json.dump(res, open(f"{W}/{OUTJ}", "w")); print("wrote", OUTJ)
