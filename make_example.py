#!/usr/bin/env python3
"""Extract a small, self-contained example (two caps) from the full data set, for the quick start in the README.

Run from mtzsyn/ after the reference inversion:
    python code/make_example.py [--caps LAT_LON LAT_LON] [--out code/example/data]

Copies, for each cap: the observed stack, the record list, that cap's source-mechanism filter (as a two-cap
mech_filters_example.npz), plus the noise autocorrelation and the PREM time-depth table. By default it takes the cap
with the strongest evidence for compositional layering and the cap most clearly fitted by a uniform transition zone,
as in Fig. 3. The model library (lib_shift_*.npz, from the Zenodo deposit) is not copied: it is the same for every cap.
"""
import argparse, glob, json, os, shutil
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="inv_v7_SS10"); ap.add_argument("--obs", default="crosssections_2024_SNR/SS/10deg_caps")
ap.add_argument("--inputs", default="crosssections_2024_SNR/SSinputs/10deg_caps"); ap.add_argument("--mech", default="mech_filters_SS10_v7.npz")
ap.add_argument("--noise", default="noise_R_SS10_v7.npz"); ap.add_argument("--table", default="prem_sds_S.npz")
ap.add_argument("--caps", nargs="+", default=None, help="cap names (<lat>_<lon>); default: strongest M2 cap and clearest M0 cap of --run")
ap.add_argument("--out", default="code/example/data")
a = ap.parse_args()

if a.caps is None:
    J = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(a.run, "*.json"))}
    m2 = max(J, key=lambda k: J[k]["lnB21"])
    m0 = min((k for k in J if J[k]["lnB21"] < -3), key=lambda k: J[k]["lnB10"])
    a.caps = [m2, m0]
    print(f"caps: {m2} (strongest M2, lnB21 = {J[m2]['lnB21']:+.1f}), {m0} (clearest M0, lnB10 = {J[m0]['lnB10']:+.1f})")

os.makedirs(f"{a.out}/SS/10deg_caps", exist_ok=True); os.makedirs(f"{a.out}/SSinputs/10deg_caps", exist_ok=True)
for c in a.caps:
    shutil.copy(f"{a.obs}/{c}.txt", f"{a.out}/SS/10deg_caps/{c}.txt")
    shutil.copy(f"{a.inputs}/{c}.txt", f"{a.out}/SSinputs/10deg_caps/{c}.txt")
z = np.load(a.mech); keep = [i for i, n in enumerate(z["names"]) if str(n) in a.caps]
assert len(keep) == len(a.caps), "cap not found in the mechanism filters"
np.savez(f"{a.out}/mech_filters_example.npz", names=z["names"][keep], h=z["h"][keep], r2=z["r2"][keep], L=z["L"])
shutil.copy(a.noise, f"{a.out}/noise_R_SS10_v7.npz"); shutil.copy(a.table, f"{a.out}/prem_sds_S.npz")
print(f"written to {a.out}: {len(a.caps)} caps, mechanism filters, noise autocorrelation, PREM table")
