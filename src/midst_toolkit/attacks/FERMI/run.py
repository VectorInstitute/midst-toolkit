import argparse, sys
import numpy as np
import fermi as f

ap = argparse.ArgumentParser()
ap.add_argument("cell")
ap.add_argument("--modes", nargs="*")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
C = f.CELLS[a.cell]
if C["kind"] == "ts":
    tr, y, ev, labels = f.ts_data(C["dataset"])
    S = f.run_modes(dict(C["c"], dual=True), tr, y, ev, a.seed, a.modes)
    f.show(f.summarize(labels, S, emp=True))
else:
    _, D = f.cell_data(a.cell)
    tr, y, ev, G, _ = D.tensors(C["c"])
    print("targets", D.targets, "shadows", D.shadows)
    S = f.run_modes(C["c"], tr, y, ev, a.seed, a.modes)
    f.show(f.summarize([g[2] for g in G], S))
