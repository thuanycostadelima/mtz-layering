#!/bin/bash
# Sensitivity tests, part 2 (Supplementary Table 1 rows 24-32; Methods, Discontinuity mismatch, 660 topography, Timing): library 660 shifts, 410/660 amplitude mismatch, matched grids across classes; also prints the noise autocorrelation R(k) and N_eff.
set -e
X=crosssections_2024_SNR/SS/10deg_caps; I=crosssections_2024_SNR/SSinputs/10deg_caps
LIB="lib_shift_0.npz lib_shift_1.npz lib_shift_2.npz lib_shift_3.npz lib_shift50_0.npz"
COMMON="--noise-factor 1.0 --noise-fit"; V7="--corr-noise noise_R_SS10_v7.npz --marginal"
REC="--synthetic MM0.2_1600 --amp 0.6 --noise-obs"
run() { out=$1; shift; python invert_bins2.py $X $I $out --lib $LIB --mech mech_filters_SS10_v7.npz $COMMON $V7 "$@" > $out.log; echo "$(date '+%H:%M') $out done"; }
run inv_v7_d660p  --d660 3.5          # library 660 3.5 s later  (~ +10 km) for every model
run inv_v7_d660m  --d660 -3.5         # library 660 3.5 s earlier
run recmm_410a08  $REC --syn-410-amp 0.8
run recmm_410a125 $REC --syn-410-amp 1.25
run recmm_660a08  $REC --syn-660-amp 0.8
run recmm_660a125 $REC --syn-660-amp 1.25
# matched grids: M0 restricted to f in {0,.2,.4,.6} and T in 1400-1800 K at the layered nodes; M1/M2 to T in 1400-1800 K
run inv_v7_matched --exclude MM0.1_ MM0.3_ MM0.5_ _1450 _1850 _1900 _1950 _2000 _1300- -1450_ -1850_ -1900_
python compare_runs.py inv_v7_SS10 "library 660 shifted +3.5 s=inv_v7_d660p" "library 660 shifted -3.5 s=inv_v7_d660m" \
  "matched grids across classes=inv_v7_matched" \
  "recovery, uniform model, 410 amplitude x 0.8=recmm_410a08" "recovery, uniform model, 410 amplitude x 1.25=recmm_410a125" \
  "recovery, uniform model, 660 amplitude x 0.8=recmm_660a08" "recovery, uniform model, 660 amplitude x 1.25=recmm_660a125"
echo "--- noise autocorrelation R(k) and its sum"
python - <<'PY'
import numpy as np
z = np.load("noise_R_SS10_v7.npz"); print("keys:", z.files)
k = [key for key in z.files if z[key].ndim == 1 and z[key].size > 10][0]; R = z[k]
print("R(k), k = 0..20 s:", np.round(R[:21], 2)); print("negative minimum %.2f at %d s; sum over the tapered range %.2f -> N_eff = 191/%.2f = %.0f" % (R.min(), R.argmin(), R.sum() * 2 - 1, R.sum() * 2 - 1, 191 / (R.sum() * 2 - 1)))
PY
echo "--- 660/410 timing residuals by class"
python timing_by_class.py $X $I inv_v7_SS10 --lib $LIB --mech mech_filters_SS10_v7.npz
echo "--- auto-picked records"
python autopick_fraction.py $I v7_SS10_results.csv
