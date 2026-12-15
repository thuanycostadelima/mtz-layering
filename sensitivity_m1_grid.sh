#!/bin/bash
# Sensitivity tests, part 3 (Supplementary Table 1 row 40; Methods, Model classes): the M1 class without the 48 models
# with T1 = T2 (uniform profiles joined to themselves at 523 km). Run from mtzsyn/ after run_v7.sh invert 10.
set -e
CODE=$(cd "$(dirname "$0")" && pwd)
X=crosssections_2024_SNR/SS/10deg_caps; I=crosssections_2024_SNR/SSinputs/10deg_caps
LIB="lib_shift_0.npz lib_shift_1.npz lib_shift_2.npz lib_shift_3.npz lib_shift50_0.npz"
COMMON="--noise-factor 1.0 --noise-fit"; V7="--corr-noise noise_R_SS10_v7.npz --marginal"
run() { out=$1; shift; python $CODE/invert_bins2.py $X $I $out --lib $LIB --mech mech_filters_SS10_v7.npz $COMMON $V7 "$@" > $out.log; echo "$(date '+%H:%M') $out done: $(grep -m1 'models:' $out.log)"; }
run inv_v7_noeqT --no-equal-t
python $CODE/compare_runs.py inv_v7_SS10 "M1 without the equal-temperature models=inv_v7_noeqT"
echo "--- M1 caps: thermal contrast"
python - <<'PY'
import glob, json, numpy as np
for d in ("inv_v7_SS10", "inv_v7_noeqT"):
    J = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/*.json"))]
    m1 = [j for j in J if j["lnB10"] > 3 and not j["lnB21"] > 3]
    dT = np.array([j["classes"]["M1"]["mean_dT"] for j in m1])
    print(f"{d}: {len(m1)} M1 caps, mean dT {dT.mean():+.0f} K, median {np.median(dT):+.0f} K, lower layer colder in {np.mean(dT<0)*100:.0f}%")
PY
