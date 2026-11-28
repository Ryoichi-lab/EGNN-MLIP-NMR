#!/usr/bin/env python3
"""外部テスト集合 5 つ（pyrimidinone, 40drugs, GDB, 12drugs, PAH）の分子のうち、QM9 と同じ分子を探す。
同一かどうかは、xyz から原子のつながり（結合次数は使わない）を決め、水素を明示した正準 SMILES で比べる。
立体と配座は区別しない（QM9 の別配座も同一とみなす）。
    python -I 15_qm9_overlap.py  ->  ../results/qm9_overlap.json
"""
import json, os, sys
from multiprocessing import Pool
from rdkit import Chem, RDLogger
from rdkit.Chem import rdDetermineBonds
RDLogger.DisableLog("rdApp.*")
QM9 = os.path.expanduser("~/qm9nmr/split")
OOD = os.path.expanduser("~/qm9nmr/case_studies/split_xyz")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "qm9_overlap.json")
CATS = ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]


def key(path):
    try:
        L = open(path).read().split("\n"); n = int(L[0].split()[0])
        block = f"{n}\n\n" + "\n".join(" ".join(l.split()[:4]) for l in L[2:2 + n]) + "\n"
        m = Chem.MolFromXYZBlock(block)
        rdDetermineBonds.DetermineConnectivity(m)
        m.UpdatePropertyCache(strict=False)
        for a in m.GetAtoms():
            a.SetNoImplicit(True)
        return Chem.MolToSmiles(m, canonical=True, allHsExplicit=True)
    except Exception as e:
        return None


if __name__ == "__main__":
    files = sorted(f for f in os.listdir(QM9) if f.endswith(".xyz"))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        ks = p.map(key, [os.path.join(QM9, f) for f in files], chunksize=500)
    qm9 = {}
    for f, k in zip(files, ks):
        if k:
            qm9.setdefault(k, []).append(f[:-4])
    print(f"QM9: {len(files)} 分子, 鍵を作れなかったもの {sum(k is None for k in ks)}", flush=True)
    res = {}
    for c in CATS:
        fs = sorted(f for f in os.listdir(os.path.join(OOD, c)) if f.endswith(".xyz"))
        hit = {}
        for f in fs:
            k = key(os.path.join(OOD, c, f))
            if k in qm9:
                hit[f[:-4]] = qm9[k]
        res[c] = {"n": len(fs), "n_in_qm9": len(hit), "in_qm9": hit}
        print(f"{c:13s} {len(hit):4d} / {len(fs)} が QM9 と同一", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
