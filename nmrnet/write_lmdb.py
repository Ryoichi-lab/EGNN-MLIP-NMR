#!/usr/bin/env python3
"""sets/*.npz を NMRNet（uninmr タスク）の LMDB に書き出す（2026-11-21）。nmrnet_env（numpy 1.x）で実行する（numpy 2 の pickle は numpy 1 で読めないため）。
レコードは demo と同じ形：{"atoms": 元素記号のリスト, "coordinates": (n,3) float64, "atoms_target": (n,) float64, "atoms_target_mask": (n,) int64}、キーは "0", "1", …
学習用：data/<核種>/train.lmdb（fold 0〜2）、valid.lmdb（fold 3）、dict.txt（Uni-Mol の分子用の辞書）。
推論用：data/<核種>_<集合>/valid.lmdb（infer モードは valid.lmdb を読む）と names.txt（レコードの順の分子名）。
    python write_lmdb.py
"""
import os, pickle, shutil
import lmdb, numpy as np
H = os.path.expanduser("~"); S = f"{H}/qm9nmr/nmrnet/sets"; D = f"{H}/qm9nmr/nmrnet/data"
DICT = f"{H}/qm9nmr/exp_large/ivk/Uni-Mol/unimol/example_data/molecule/dict.txt"
def records(name):
    z = dict(np.load(f"{S}/{name}.npz")); o = z["offsets"]   # NpzFile は添字のたびに読み直すので、先に配列を読み込む
    for i in range(len(o) - 1):
        a, b = o[i], o[i + 1]
        yield str(z["names"][i]), {"atoms": [str(x) for x in z["atoms"][a:b]], "coordinates": z["coords"][a:b], "atoms_target": z["target"][a:b], "atoms_target_mask": z["mask"][a:b]}
def write(path, names):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    env = lmdb.open(path, subdir=False, readonly=False, lock=False, readahead=False, meminit=False, map_size=int(100e9))
    ids = []
    with env.begin(write=True) as t:
        k = 0
        for nm in names:
            for mid, r in records(nm):
                t.put(str(k).encode(), pickle.dumps(r, protocol=pickle.HIGHEST_PROTOCOL)); ids.append(mid); k += 1
    env.close(); open(path.replace(".lmdb", "_names.txt"), "w").write("\n".join(ids) + "\n"); print(path, k)
for nuc in ("13C", "1H"):
    d = f"{D}/{nuc}"; write(f"{d}/train.lmdb", [f"{nuc}_fold{f}" for f in (0, 1, 2)]); write(f"{d}/valid.lmdb", [f"{nuc}_fold3"]); shutil.copy(DICT, f"{d}/dict.txt")
    for s in ["fold4"] + [f"ext_{c}" for c in ("pyrimidinone", "40drugs", "GDB", "12drugs", "PAH")] + ["large17"]:
        d = f"{D}/{nuc}_{s}"; write(f"{d}/valid.lmdb", [f"{nuc}_{s}"]); shutil.copy(DICT, f"{d}/dict.txt")
