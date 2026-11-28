#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QM9NMR 全分子について MACE-OFF23-small の不変量記述子を計算して保存する。

EGNN のノード特徴に使うため、PFP(256次元) / eSEN(128次元) と同じ立場の
「そのNNPが出す不変スカラー表現をそのまま使う」方針を取る。
MACE-OFF23-small は 2層 × 96チャネル = 192次元の不変量を返す。

出力: QM9NMR_MACEOFF_descriptor.npz
      キーは 'dsgdb9_XXXXXX.xyz'、値は (n_atoms, 192) float32
      （PFP記述子ファイル QM9NMR_PFP_descriptor.npz と同じ形式）
"""

import argparse
import glob
import os
import time

import numpy as np

QM9NMR_XYZ = os.path.expanduser("~/qm9nmr/split")
OUT = os.path.expanduser("~/qm9nmr/QM9NMR_MACEOFF_descriptor.npz")


def read_xyz(path):
    with open(path) as f:
        L = f.read().split("\n")
    n = int(L[0].strip())
    sym, pos = [], []
    for ln in L[2:2 + n]:
        q = ln.split()
        sym.append(q[0])
        pos.append([float(v.replace("*^", "e")) for v in q[1:4]])
    return sym, np.array(pos, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from ase import Atoms
    from mace.calculators import mace_off

    print(f"[1/3] MACE-OFF23-{args.model} をロード", flush=True)
    # 記述子だけ取り出すので float32 で十分（float64 は数倍遅い）
    calc = mace_off(model=args.model, device=args.device, default_dtype="float32")

    files = sorted(glob.glob(os.path.join(QM9NMR_XYZ, "dsgdb9_*.xyz")))
    if args.limit:
        files = files[:args.limit]
    print(f"[2/3] {len(files):,} 分子の記述子を計算", flush=True)

    out = {}
    t0 = time.time()
    n_fail = 0
    for i, p in enumerate(files):
        if i % 5000 == 0 and i:
            el = time.time() - t0
            print(f"    {i:,} / {len(files):,}  {el:.0f}s  "
                  f"({i/el:.1f} mol/s, 残り {(len(files)-i)/(i/el)/60:.1f} 分)",
                  flush=True)
        try:
            sym, pos = read_xyz(p)
            d = calc.get_descriptors(Atoms(symbols=sym, positions=pos),
                                     invariants_only=True)
            out[os.path.basename(p)] = np.asarray(d, dtype=np.float32)
        except Exception as e:
            n_fail += 1
            if n_fail <= 5:
                print(f"    [WARN] {os.path.basename(p)}: {e}", flush=True)

    dim = next(iter(out.values())).shape[1]
    print(f"[3/3] 保存 ({len(out):,} 分子 / 失敗 {n_fail:,} / 次元 {dim})", flush=True)
    np.savez_compressed(OUT, **out)
    print(f"保存: {OUT}  ({os.path.getsize(OUT)/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
