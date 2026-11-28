#!/usr/bin/env python3
"""NMR_large.sdf（build_sdf.py）から、実験 ¹³C の外挿テスト用グラフを作る。グラフの作り方は ../exp_ivkovic/build_graphs.py の
read() と graph() をそのまま使い（完全グラフ、幾何 4 次元）、記述子も同じ設定（eSEN-md の L=0、MACE-OFF23-small の不変量）。
    DEV=cpu python build_large_graphs.py   ->  ~/qm9nmr/EGNN_PFP/graphs/13C_explarge_{baseline,esen,maceoff}/fold_0_graphs.pt
"""
import importlib.util, json, os, time
import numpy as np, torch, builtins
torch.serialization.add_safe_globals([builtins.slice])
HERE = os.path.dirname(os.path.abspath(__file__)); IV = os.path.join(HERE, "..", "exp_ivkovic")
spec = importlib.util.spec_from_file_location("bg", f"{IV}/build_graphs.py"); bg = importlib.util.module_from_spec(spec); spec.loader.exec_module(bg)
from ase import Atoms
from mace.calculators import mace_off
dev = os.environ.get("DEV", "cpu")
recs = bg.read(f"{HERE}/NMR_large.sdf")
esen = bg.esen_extractor() if dev == "cuda" else None
if esen is None:   # esen_extractor は cuda 固定なので、CPU 用に同じものを作る
    from fairchem.core import FAIRChemCalculator
    calc = FAIRChemCalculator.from_model_checkpoint(bg.CKPT, task_name="omol", device="cpu"); bb = calc.predictor.app_state()["model"].module.backbone
    def esen(atoms, charge):
        atoms.info["charge"], atoms.info["spin_multiplicity"] = int(charge), 1
        atoms.calc = calc; box = {}
        h = bb.register_forward_hook(lambda m, i, o: box.__setitem__("x", o["node_embedding"].detach().cpu()))
        try: atoms.get_potential_energy()
        finally: h.remove()
        return box["x"][:, 0, :].numpy().astype(np.float32)
mo = mace_off(model="small", device=dev, default_dtype="float32")
G = os.path.expanduser("~/qm9nmr/EGNN_PFP/graphs"); out = {v: [] for v in ("baseline", "esen", "maceoff")}; fail = []; t0 = time.time()
for k, r in enumerate(recs, 1):
    try:
        at = Atoms(r["sym"], positions=r["pos"])
        de = esen(at.copy(), r["charge"]); dm = np.asarray(mo.get_descriptors(at.copy(), invariants_only=True), np.float32)
    except Exception as e:
        fail.append([r["name"], str(e)[:200]]); continue
    gb, ge = bg.graph(r, de); _, gm = bg.graph(r, dm)
    out["baseline"].append(gb); out["esen"].append(ge); out["maceoff"].append(gm)
    if k % 100 == 0: print(f"{k}/{len(recs)}  {time.time() - t0:.0f}s", flush=True)
for v, gs in out.items():
    os.makedirs(f"{G}/13C_explarge_{v}", exist_ok=True); torch.save(gs, f"{G}/13C_explarge_{v}/fold_0_graphs.pt")
    json.dump({"n": len(gs), "failed": fail}, open(f"{G}/13C_explarge_{v}/dataset_stats.json", "w"), indent=1)
print("分子数", len(out["esen"]), "失敗", len(fail))
