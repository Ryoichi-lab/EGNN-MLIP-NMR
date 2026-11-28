#!/usr/bin/env python3
"""UMA uma-s-1p2p1（omol、スピン多重度 1）の l=0 128 次元記述子を、評価用の構造集合ごとに計算する（2026-11-10）。
extract_uma_qm9nmr.py と同じテンソル（backbone 出力 node_embedding の l=0、traineval 設定）。全電荷は xyz の 2 行目の charge=<q>（なければ 0）。
集合:
  ood      : ~/qm9nmr/case_studies/split_xyz/<集合>/*.xyz        キー "<集合>/<ファイル名>"（16_ood_seeds.py の DESC と同じ）
  large17  : ~/organics_gas|peptides_gas/<分子>/<分子>_opt_final.xyz   キー "<分子>_opt_final.xyz"
  exp      : ~/qm9nmr/exp_ivkovic/pfp_nmr_exp_xyz_1028/*.xyz       キー ファイル名（train_00000.xyz など）
  explarge : ~/qm9nmr/exp_large/pfp_nmr_explarge_xyz_1030/*.xyz    キー ファイル名（large_00000.xyz）
    python extract_uma_sets.py <集合> [--part i --nparts n]  ->  ~/qm9nmr/uma12/uma12_<集合>[_part<i>].npz
"""
import argparse, glob, os, time
import numpy as np
from ase import Atoms
from fairchem.core import FAIRChemCalculator
H = os.path.expanduser("~"); CKPT = f"{H}/.cache/huggingface/hub/models--facebook--UMA/snapshots/1f43bb7ff24084b72e8253f9e16fbac19320adae/checkpoints/uma-s-1p2p1.pt"
MOLS = ["strychnine","nirmatrelvir","sotorasib","atorvastatin","erythromycin","paclitaxel","4CzIPN","rapamycin","betaCD","CB7",
        "gammaCD","valinomycin","cyclosporinA","gramicidinA","zervamicinIIB","trichotoxinA50E","chrysosperminC"]
def items(s):
    if s == "ood":
        return [(f"{c}/{os.path.basename(p)}", p) for c in ("pyrimidinone", "40drugs", "GDB", "12drugs", "PAH") for p in sorted(glob.glob(f"{H}/qm9nmr/case_studies/split_xyz/{c}/*.xyz"))]
    if s == "large17":
        return [(f"{m}_opt_final.xyz", [p for p in (f"{H}/organics_gas/{m}/{m}_opt_final.xyz", f"{H}/peptides_gas/{m}/{m}_opt_final.xyz") if os.path.exists(p)][0]) for m in MOLS]
    d = {"exp": f"{H}/qm9nmr/exp_ivkovic/pfp_nmr_exp_xyz_1028", "explarge": f"{H}/qm9nmr/exp_large/pfp_nmr_explarge_xyz_1030"}[s]
    return [(os.path.basename(p), p) for p in sorted(glob.glob(f"{d}/*.xyz"))]
def read(p):
    L = open(p).read().split("\n"); n = int(L[0].split()[0]); q = 0
    for t in L[1].split():
        if t.startswith("charge="): q = int(t.split("=")[1])
    return [l.split()[0] for l in L[2:2 + n]], np.array([[float(v.replace("*^", "e")) for v in l.split()[1:4]] for l in L[2:2 + n]]), q
ap = argparse.ArgumentParser(); ap.add_argument("set"); ap.add_argument("--part", type=int, default=0); ap.add_argument("--nparts", type=int, default=1); a = ap.parse_args()
its = items(a.set)[a.part::a.nparts]
calc = FAIRChemCalculator.from_model_checkpoint(CKPT, task_name="omol", device="cuda", inference_settings="traineval")
feat = {}; calc.predictor.model.module.backbone.register_forward_hook(lambda m, i, o: feat.__setitem__("x", o["node_embedding"].detach()))
out, fail, t0 = {}, [], time.time()
for k, (key, p) in enumerate(its):
    try:
        s, x, q = read(p); at = Atoms(symbols=s, positions=x); at.info.update(charge=q, spin=1); at.calc = calc; at.get_potential_energy()
        v = feat["x"][:, 0, :].float().cpu().numpy(); assert v.shape == (len(s), 128); out[key] = v.astype(np.float32)
    except Exception as e:
        fail.append(key); print("FAIL", key, str(e)[:200], flush=True)
    if k % 1000 == 0: print(f"{k}/{len(its)} {time.time()-t0:.0f}s", flush=True)
fn = f"{H}/qm9nmr/uma12/uma12_{a.set}" + (f"_part{a.part}" if a.nparts > 1 else "") + ".npz"
np.savez_compressed(fn, **out); print(f"保存 {fn}: {len(out)} 分子、失敗 {len(fail)} {fail[:10]}", flush=True)
