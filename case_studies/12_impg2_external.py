#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Validate on the IMPG2 external molecule sets (IMPRESSION Dataset3 / ChEMBL Holdout / CASCADE DFT8K).

Previous external data were only the 5 SI sets of Shiota et al. (465 molecules),
and 12drugs (n=12) and PAH (n=5) were small. Here we check whether the same claim holds on
**independent sources with thousands of molecules**.

Warning: two assumptions differ, so MAEs must not be compared directly:
  1. values are **chemical shifts δ** (not shielding constants σ)
  2. the DFT functional is **wB97XD**, unlike QM9NMR's mPW1PW91/6-311+G(2d,p)
Both are absorbed by a linear relation between σ and δ, so **for each variant the same
linear fit δ ≈ a·σ_pred + b is made on that dataset before** measuring residuals.
The same procedure is applied to all variants, so **comparisons between variants are valid**.
Absolute values are not comparable with QM9NMR MAEs.

Warning: PFP descriptors cannot be computed on this machine (Matlantis only), so
only baseline / baseline_v2 / MACE-OFF23-small are evaluated here.
MACE-OFF provides the "pretrained descriptor vs none" contrast.

    python 12_impg2_external.py --sets Dataset3 Holdout [--device cpu]
"""
import argparse
import glob
import importlib.util
import json
import os
from datetime import datetime

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.expanduser("~/qm9nmr")
IMPG2 = os.path.join(BASE, "IMPG2-testing-data")
OUT = os.path.normpath(os.path.join(HERE, "..", "results", "impg2_external.json"))
CACHE = os.path.join(BASE, "IMPG2-testing-data", "maceoff_desc")

ELEM_TO_IDX = {"H": 0, "C": 1, "N": 2, "O": 3, "F": 4}
Z_TO_SYM = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
MACEOFF_DIM = 192

_spec = importlib.util.spec_from_file_location(
    "ood_eval", os.path.join(HERE, "6_per_molecule_ood.py"))
ood = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ood)
# This graph is x = [MACEOFF(192), one-hot(5), geometry(4)], so slice positions shift
VAR_CFG = {
    "maceoff":     (201, 4, slice(0, 201), slice(0, 4)),
    "baseline":    (9, 1, slice(192, 201), slice(0, 1)),
    "baseline_v2": (5, 1, slice(192, 197), slice(0, 1)),
}
ood.VAR_CFG.update(VAR_CFG)


def parse_nmredata(path):
    """Read V2000 SDF + NMREDATA_ASSIGNMENT. Returns (symbols, pos, shift_by_index)."""
    L = open(path).read().split("\n")
    n_atom = int(L[3][:3])
    sym, pos = [], []
    for i in range(n_atom):
        f = L[4 + i].split()
        pos.append([float(f[0]), float(f[1]), float(f[2])])
        sym.append(f[3])
    shift = {}
    try:
        k = next(i for i, l in enumerate(L) if "NMREDATA_ASSIGNMENT" in l)
    except StopIteration:
        return sym, np.array(pos, dtype=np.float32), None
    for l in L[k + 1:]:
        s = l.strip().rstrip("\\").strip()
        if not s or s.startswith(">") or s.startswith("$$$$"):
            break
        f = [q.strip() for q in s.split(",")]
        if len(f) < 3:
            continue
        try:
            shift[int(f[0])] = (float(f[1]), int(f[2]))
        except ValueError:
            continue
    return sym, np.array(pos, dtype=np.float32), shift


def load_set(name, max_atoms):
    """Return only CHNOF molecules with assignments for all C/H."""
    mols, stat = [], {"total": 0, "excluded_element": 0, "missing_assignment": 0, "too_large": 0}
    for p in sorted(glob.glob(os.path.join(IMPG2, name, "*.sdf"))):
        stat["total"] += 1
        try:
            sym, pos, shift = parse_nmredata(p)
        except Exception:
            stat["missing_assignment"] += 1
            continue
        if shift is None:
            stat["missing_assignment"] += 1
            continue
        if not set(sym) <= set(ELEM_TO_IDX):
            stat["excluded_element"] += 1
            continue
        if len(sym) > max_atoms:
            stat["too_large"] += 1
            continue
        # verify that assigned atom numbers match the structure
        ok = all(i in shift and Z_TO_SYM.get(shift[i][1]) == sym[i]
                 for i in range(len(sym)) if sym[i] in ("C", "H"))
        if not ok:
            stat["missing_assignment"] += 1
            continue
        y = np.array([shift[i][0] if i in shift else np.nan for i in range(len(sym))],
                     dtype=np.float32)
        mols.append({"name": os.path.basename(p).replace(".nmredata.sdf", ""),
                     "sym": sym, "pos": pos, "y": y})
    return mols, stat


def descriptors(mols, name, device):
    cache = os.path.join(CACHE, f"{name}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if len(z.files) == len(mols):
            print(f"  Using descriptor cache: {cache}")
            return {k: z[k] for k in z.files}
    os.makedirs(CACHE, exist_ok=True)
    from ase import Atoms
    from mace.calculators import mace_off
    calc = mace_off(model="small", device=device, default_dtype="float32")
    out = {}
    for i, m in enumerate(mols):
        if i % 200 == 0:
            print(f"    descriptors {i}/{len(mols)}", flush=True)
        out[m["name"]] = np.asarray(
            calc.get_descriptors(Atoms(symbols=m["sym"], positions=m["pos"]),
                                 invariants_only=True), dtype=np.float32)
    np.savez_compressed(cache, **out)
    return out


def build_graph(sym, pos, desc, y):
    from torch_geometric.data import Data
    n = len(sym)
    center = pos.mean(axis=0)
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    feats = []
    for i in range(n):
        dd = np.delete(d[i], i)
        oh = np.zeros(5, dtype=np.float32)
        oh[ELEM_TO_IDX[sym[i]]] = 1.0
        feats.append(np.concatenate([
            desc[i].astype(np.float32), oh,
            [np.linalg.norm(pos[i] - center), float(dd.min()),
             float(dd.mean()), float((dd < 3.0).sum())]]))
    iu = np.triu_indices(n, 1)
    src = np.concatenate([iu[0], iu[1]])
    dst = np.concatenate([iu[1], iu[0]])
    nrm = np.linalg.norm(desc, axis=1)
    cos = (desc[src] * desc[dst]).sum(1) / (nrm[src] * nrm[dst] + 1e-8)
    l2 = np.linalg.norm(desc[src] - desc[dst], axis=1)
    dist = d[src, dst]
    ea = np.stack([dist, cos, l2, dist * cos], axis=1).astype(np.float32)
    return Data(x=torch.tensor(np.array(feats, dtype=np.float32)),
                pos=torch.tensor(pos),
                edge_index=torch.tensor(np.stack([src, dst]), dtype=torch.long),
                edge_attr=torch.tensor(ea),
                y=torch.tensor(np.nan_to_num(y)))


def scaled_mae(sigma_pred, delta_true):
    """Fit δ ≈ a·σ + b by least squares, then measure residuals (same procedure for all variants)."""
    A = np.stack([sigma_pred, np.ones_like(sigma_pred)], axis=1)
    coef, *_ = np.linalg.lstsq(A, delta_true, rcond=None)
    resid = A @ coef - delta_true
    return float(np.abs(resid).mean()), float(coef[0]), float(coef[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["Dataset3", "Holdout"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max-atoms", type=int, default=120)
    args = ap.parse_args()
    device = torch.device(args.device)

    models = {(nuc, v): ood.load_model(
        os.path.join(BASE, "EGNN_PFP", f"training_{nuc}_{v}_holdout/best_model.pth"), v, device)
        for nuc in ("13C", "1H") for v in VAR_CFG}

    res = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "protocol": "Values are chemical shifts δ, functional wB97XD. For each variant δ ≈ a·σ_pred + b is "
                       "fitted on the dataset before computing the residual MAE. "
                       "The procedure is identical for all variants, so comparisons between variants are valid, but "
                       "absolute values are not comparable with QM9NMR MAEs.",
           "sets": {}}

    for name in args.sets:
        print(f"\n=== {name} ===", flush=True)
        mols, stat = load_set(name, args.max_atoms)
        print(f"  {stat}  -> kept {len(mols)} molecules", flush=True)
        if not mols:
            continue
        desc = descriptors(mols, name, args.device)

        acc = {nuc: {v: {"sigma": [], "delta": []} for v in VAR_CFG} for nuc in ("13C", "1H")}
        per_mol = []
        for k, m in enumerate(mols):
            if k % 200 == 0:
                print(f"    inference {k}/{len(mols)}", flush=True)
            g = build_graph(m["sym"], m["pos"], desc[m["name"]], m["y"])
            n_heavy = int(sum(s != "H" for s in m["sym"]))
            rec = {"name": m["name"], "n_heavy": n_heavy, "idx": k}
            for nuc, s in (("13C", "C"), ("1H", "H")):
                mask = np.array([q == s for q in m["sym"]])
                if mask.sum() == 0:
                    continue
                rec[f"n_{nuc}"] = int(mask.sum())
                for v in VAR_CFG:
                    p = ood.predict_one(models[(nuc, v)], g, v, device).ravel()[mask]
                    acc[nuc][v]["sigma"].append(p)
                    acc[nuc][v]["delta"].append(m["y"][mask])
                    acc[nuc][v].setdefault("mol", []).append(np.full(mask.sum(), k))
            per_mol.append(rec)

        out = {"n_mol": len(mols), "filter": stat,
               "heavy_atoms": {"min": int(min(r["n_heavy"] for r in per_mol)),
                               "median": float(np.median([r["n_heavy"] for r in per_mol])),
                               "max": int(max(r["n_heavy"] for r in per_mol))},
               "results": {}}
        for nuc in ("13C", "1H"):
            out["results"][nuc] = {}
            if not acc[nuc]["maceoff"]["sigma"]:
                continue
            n_at = sum(len(a) for a in acc[nuc]["maceoff"]["sigma"])
            dt0 = np.concatenate(acc[nuc]["maceoff"]["delta"])
            mol_of = np.concatenate(acc[nuc]["maceoff"]["mol"])
            for v in VAR_CFG:
                sp = np.concatenate(acc[nuc][v]["sigma"])
                dt = np.concatenate(acc[nuc][v]["delta"])
                mae, a, b = scaled_mae(sp, dt)
                out["results"][nuc][v] = {"scaled_mae": mae, "slope": a, "intercept": b}
                # per-molecule scaled MAE (using the linear fit over the whole set)
                resid = np.abs(a * sp + b - dt)
                per = np.bincount(mol_of, weights=resid, minlength=len(mols)) / \
                    np.maximum(np.bincount(mol_of, minlength=len(mols)), 1)
                for r in per_mol:
                    if np.any(mol_of == r["idx"]):
                        r[f"{nuc}_{v}_mae"] = float(per[r["idx"]])
            # zero-information baseline: predict the mean δ for all atoms
            out["results"][nuc]["null_constant_mae"] = float(np.abs(dt0 - dt0.mean()).mean())
            out["results"][nuc]["delta_std"] = float(dt0.std())
            out["results"][nuc]["n_atoms"] = n_at
            b_, m_ = (out["results"][nuc]["baseline"]["scaled_mae"],
                      out["results"][nuc]["maceoff"]["scaled_mae"])
            out["results"][nuc]["reduction_baseline_over_maceoff"] = b_ / m_
            print(f"  {nuc} ({n_at:,} atoms): " +
                  "  ".join(f"{v}={out['results'][nuc][v]['scaled_mae']:.4f}" for v in VAR_CFG) +
                  f"   baseline/MACE-OFF = {b_ / m_:.2f}x"
                  f"   [zero-information baseline {out['results'][nuc]['null_constant_mae']:.4f}]", flush=True)
        out["per_molecule"] = per_mol
        res["sets"][name] = out

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"\nOutput: {OUT}")


if __name__ == "__main__":
    main()
