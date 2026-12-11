#!/usr/bin/env python3
"""Collect NMRNet inference results (runs/<run>/infer/<set>/*.out.pkl) into per-molecule predictions (2026-11-21). Run in nmrnet_env.
Each pkl element is one batch, holding matid (LMDB record index) and predict, the predictions for selected atoms (in molecule and atom order within the batch).
The number of target atoms per molecule is taken from the mask in sets/<nucleus>_<set>.npz, checking that the ground-truth target matches the npz values.
    python collect_nmrnet.py <epochs>  ->  results_nmrnet.json ({nucleus: {set: {molecule_name: {"true": [...], "pred": {"s42": [...], "s43": [...]}}}}})
"""
import glob, json, os, pickle, sys
import numpy as np
def arr(x): return (x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x))   # with GPU inference, matid is a CUDA tensor
W = os.path.dirname(os.path.abspath(__file__)); EP = sys.argv[1] if len(sys.argv) > 1 else "20"
EPN = {"13C": EP.split(",")[0], "1H": EP.split(",")[-1]}   # if epochs differ by nucleus, pass e.g. "200_authorcfg,400_authorcfg" (2026-11-23)
OUTJ = sys.argv[2] if len(sys.argv) > 2 else "results_nmrnet.json"
SETS = ["fold4", "ext_pyrimidinone", "ext_40drugs", "ext_GDB", "ext_12drugs", "ext_PAH", "large17"]
res = {}
for nuc in ("13C", "1H"):
    for s in SETS:
        z = np.load(f"{W}/sets/{nuc}_{s}.npz"); o = z["offsets"]; m = z["mask"]; t = z["target"]; names = [str(x) for x in z["names"]]
        R = res.setdefault(nuc, {}).setdefault(s, {})
        for i, nm in enumerate(names):
            R[nm] = {"true": t[o[i]:o[i + 1]][m[o[i]:o[i + 1]] == 1].tolist(), "pred": {}}
        order = sorted(str(i) for i in range(len(names)))   # Uni-Core's LMDBDataset sorts keys as strings ("0","1","10",...), so matid indexes this order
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
        print(nuc, s, len(names), "molecules", flush=True)
json.dump(res, open(f"{W}/{OUTJ}", "w")); print("wrote", OUTJ)
