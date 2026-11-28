#!/usr/bin/env python3
"""外部 5 集合の全分子に、QM9NMR と同じ SOAP / ACSF 変換をかける（2026-11-14）。設定と標準化・PCA の係数は compute_local_desc.py と同じ（compute_local_mol.py と同じ共有方法）。
出力: ~/qm9nmr/case_studies/case_studies_LOCAL_descriptor.npz（キー "soap/<集合>/<分子>.xyz" と "acsf/<集合>/<分子>.xyz"）
    ~/venvs/dscribe_env/bin/python compute_local_ood.py
"""
import os, glob, numpy as np
from ase.io import read
H = os.path.expanduser("~"); LD = f"{H}/qm9nmr/local_desc"
src = open(f"{LD}/compute_local_desc.py").read(); ns = {"__file__": f"{LD}/compute_local_desc.py"}
import sys; argv = sys.argv; sys.argv = sys.argv[:1]; exec(src[:src.index('print("SOAP dim"')], ns); sys.argv = argv
T = np.load(f"{LD}/local_desc_transform.npz"); out = {}
for c in ["pyrimidinone", "40drugs", "GDB", "12drugs", "PAH"]:
    for p in sorted(glob.glob(f"{H}/qm9nmr/case_studies/split_xyz/{c}/*.xyz")):
        at = read(p); k = f"{c}/{os.path.basename(p)}"
        out[f"soap/{k}"] = (((ns["soap"].create(at) - T["soap_mu"]) / T["soap_sd"]) @ T["soap_pca"]).astype(np.float32)
        out[f"acsf/{k}"] = ((ns["acsf"].create(at) - T["acsf_mu"]) / T["acsf_sd"]).astype(np.float32)
    print(c, "done", flush=True)
np.savez(f"{H}/qm9nmr/case_studies/case_studies_LOCAL_descriptor.npz", **out); print(len(out) // 2, "分子")
