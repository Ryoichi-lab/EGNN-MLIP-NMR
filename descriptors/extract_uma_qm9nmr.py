#!/usr/bin/env python3
"""QM9NMR 全分子（~/qm9nmr/split/dsgdb9_*.xyz）について、UMA uma-s-1p2p1（omol タスク、全電荷 0、スピン多重度 1）の
backbone 出力 node_embedding（最終の RMS ノルムの後）の l=0 成分 128 次元を取り出す（2026-11-09）。
eSEN-md の記述子（extract_esen_all_L.py）と同じ位置のテンソルで、エネルギーの読み出しに入るもの。
出力: 分割ごとの npz（キー 'dsgdb9_XXXXXX.xyz'、値 (n_atoms, 128) float32、原子の並びは split の xyz と同じ）
    python extract_uma_qm9nmr.py --start 0 --end 130831 --out part0.npz
"""
import argparse, glob, os, time
import numpy as np, torch
from ase import Atoms
from fairchem.core import FAIRChemCalculator
CKPT = os.path.expanduser("~/.cache/huggingface/hub/models--facebook--UMA/snapshots/1f43bb7ff24084b72e8253f9e16fbac19320adae/checkpoints/uma-s-1p2p1.pt")
def read_xyz(p):
    L = open(p).read().split("\n"); n = int(L[0])
    return [l.split()[0] for l in L[2:2 + n]], np.array([[float(v.replace("*^", "e")) for v in l.split()[1:4]] for l in L[2:2 + n]])
ap = argparse.ArgumentParser(); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int, default=None)
ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
files = sorted(glob.glob(os.path.expanduser("~/qm9nmr/split/dsgdb9_*.xyz")))[a.start:a.end]
calc = FAIRChemCalculator.from_model_checkpoint(CKPT, task_name="omol", device=a.device, inference_settings="traineval")   # FP32・MoLE 非結合（学習・評価と同じ設定）。nitro はフックが使えない
bb = calc.predictor.model.module.backbone
feat = {}
bb.register_forward_hook(lambda m, i, o: feat.__setitem__("x", o["node_embedding"].detach()))
out, fail, t0 = {}, [], time.time()
for k, p in enumerate(files):
    try:
        s, x = read_xyz(p); at = Atoms(symbols=s, positions=x); at.info.update(charge=0, spin=1); at.calc = calc
        at.get_potential_energy()
        v = feat["x"][:, 0, :].float().cpu().numpy(); assert v.shape == (len(s), 128)
        out[os.path.basename(p)] = v.astype(np.float32)
    except Exception as e:
        fail.append(os.path.basename(p)); print("FAIL", os.path.basename(p), e, flush=True)
    if k % 2000 == 0: print(f"{k}/{len(files)} {time.time()-t0:.0f}s", flush=True)
np.savez_compressed(a.out, **out); print(f"保存 {a.out}: {len(out)} 分子、失敗 {len(fail)}", flush=True)
