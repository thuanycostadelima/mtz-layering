#!/bin/bash
# Quick start: invert the two example caps and plot the data against the best model of each class.
# Needs the model library (lib_shift_0..3.npz, lib_shift50_0.npz, from the Zenodo deposit). Usage, from any directory:
#     bash code/example/run_example.sh /path/to/library_dir
# Runs in about a minute (two caps x 1,288 models x 25 shifts) and writes example_out/<cap>.json and example_out/fits.pdf.
set -e
EX=$(cd "$(dirname "$0")" && pwd); CODE=$(dirname "$EX"); D=$EX/data
LIBDIR=${1:?usage: bash run_example.sh /path/to/library_dir}
LIB="$LIBDIR/lib_shift_0.npz $LIBDIR/lib_shift_1.npz $LIBDIR/lib_shift_2.npz $LIBDIR/lib_shift_3.npz $LIBDIR/lib_shift50_0.npz"
for f in $LIB; do [ -f "$f" ] || { echo "missing library file $f"; exit 1; }; done
python $CODE/invert_bins2.py $D/SS/10deg_caps $D/SSinputs/10deg_caps example_out --lib $LIB --mech $D/mech_filters_example.npz \
       --noise-factor 1.0 --noise-fit --corr-noise $D/noise_R_SS10_v7.npz --marginal
echo; echo "--- class probabilities"
python - <<'PY'
import glob, json, os, numpy as np
for f in sorted(glob.glob("example_out/*.json")):
    j = json.load(open(f)); lz = np.array([j["classes"][c]["logZ"] for c in ("M0", "M1", "M2")]); P = np.exp(lz - lz.max()); P /= P.sum()
    cls = "M2" if j["lnB21"] > 3 else ("M1" if j["lnB10"] > 3 else "M0")
    print(f"{os.path.basename(f)[:-5]:>14s}  records {j['n_records']:5d}  lnB10 {j['lnB10']:+6.1f}  lnB21 {j['lnB21']:+6.1f}  P(M0,M1,M2) = {P[0]:.2f} {P[1]:.2f} {P[2]:.2f}  -> {cls}")
PY
python $CODE/plot_all_fits.py example_out $D/SS/10deg_caps $D/SSinputs/10deg_caps example_out/fits.pdf --lib $LIB --mech $D/mech_filters_example.npz --table $D/prem_sds_S.npz
echo "wrote example_out/fits.pdf"
