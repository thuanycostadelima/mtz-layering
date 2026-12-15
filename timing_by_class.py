#!/usr/bin/env python3
"""
660 and 410 timing residuals (data minus synthetic, s) of the best M0, M1 and M2 model of every cap, by assigned class.
Answers: do the M2 caps show a 660 that the thermal class cannot place?
    python timing_by_class.py OBS_DIR INPUTS_DIR RUN_DIR --lib ... --mech mech_filters.npz
"""
import argparse, glob, json, numpy as np
from invert_bins2 import load_lib, bin_weights, TW, DT
ap = argparse.ArgumentParser(); ap.add_argument("obs"); ap.add_argument("inputs"); ap.add_argument("run"); ap.add_argument("--lib", nargs="+", required=True); ap.add_argument("--mech", required=True)
a = ap.parse_args()
names, S, meta, tg, dist = load_lib(a.lib); M = dict(zip(names, range(len(names)))); mech = dict(zip(*[np.load(a.mech)[k] for k in ("names", "h")]))
tobs = np.arange(TW[0], TW[1] + 1e-9, DT); i0 = int(round(TW[0] - tg[0])); nt = tobs.size
def pk(x, t, lo, hi):
    w = (t >= lo) & (t <= hi); return t[w][np.argmax(x[w])]
rows = []
for f in sorted(glob.glob(f"{a.run}/*.json")):
    J = json.load(open(f)); name = J["bin"]
    if name not in mech: continue
    W, _ = bin_weights(f"{a.inputs}/{name}.txt", dist); t, p, x, sg = np.loadtxt(f"{a.obs}/{name}.txt", unpack=True); d = np.interp(tobs, t, x)
    cls = 2 if J["lnB21"] > 3 else (1 if J["lnB10"] > 3 else 0); row = [cls]
    for c in ("M0", "M1", "M2"):
        b = J["classes"][c]; g = np.convolve(W @ S[M[b["best"]]], mech[name], mode="same"); tau = int(b["best_tau"]); g = g[i0 + tau:i0 + tau + nt]
        t6 = pk(g, tobs, -260, -210); t4 = pk(g, tobs, -190, -140)
        row += [pk(d, tobs, t6 - 15, t6 + 15) - t6, pk(d, tobs, t4 - 15, t4 + 15) - t4]
    rows.append(row)
R = np.array(rows)
print("timing residual data - synthetic (s), median [IQR] over caps; positive = observed pulse later (deeper) than the model's")
print(f"{'caps':10s} {'n':>4s} | {'660, best M0':>16s} {'660, best M1':>16s} {'660, best M2':>16s} | {'410, best M1':>16s} {'410, best M2':>16s}")
for lab, m in (("all", np.ones(len(R), bool)), ("M0 caps", R[:, 0] == 0), ("M1 caps", R[:, 0] == 1), ("M2 caps", R[:, 0] == 2)):
    r = R[m]; f = lambda j: f"{np.median(r[:, j]):+5.1f} [{np.percentile(r[:, j],25):+4.1f},{np.percentile(r[:, j],75):+4.1f}]"
    print(f"{lab:10s} {m.sum():4d} | {f(1):>16s} {f(3):>16s} {f(5):>16s} | {f(4):>16s} {f(6):>16s}")
