#!/bin/bash
# Rebuild sensitivity_v7.csv (Supplementary Table 1, 40 rows) from the existing runs; run from mtzsyn/.
set -e
CODE=$(cd "$(dirname "$0")" && pwd)
python $CODE/compare_runs.py inv_v7_SS10 \
  "optimised (profile) A,τ instead of marginal=inv_v7_profile" \
  "independent-sample likelihood, bootstrap σ=inv_v7_pre_SS10" \
  "independent samples, σ × 1.5=inv_v7_nf15" \
  "independent samples, σ × 2=inv_v7_nf20" \
  "prior N(0, 150 K) on T₂ − T₁=inv_v7_prior" \
  "mechanism filter from reference model B=inv_v7_filterB" \
  "no mechanism filter=inv_v7_nomech" \
  "single 124° trace, no cap geometry (independent-sample likelihood)=inv_v7_nogeo" \
  "sharp interfaces only=inv_v7_sharp" \
  "gradational interfaces only=inv_v7_grad" \
  "fit window without the 660 (−195 to −110 s)=inv_v7_no660" \
  "fit window without the 410 (−300 to −185 s)=inv_v7_no410" \
  "fit window 520 region only (−225 to −185 s)=inv_v7_win520" \
  "recovery, uniform model, 660 broadened 3 s=recmm_660b3" \
  "recovery, uniform model, 410 broadened 3 s=recmm_410b3" \
  "recovery, uniform model, both broadened 1.5 s (observed)=recmm_both15" \
  "recovery, uniform model, 660 broadened 6 s=recmm_660b6" \
  "recovery, uniform model, 410 broadened 6 s=recmm_410b6" \
  "recovery, uniform model, 410 narrowed 7 %=recmm_410n07" \
  "recovery, uniform model, 410 narrowed 20 %=recmm_410n20" \
  "recovery, uniform model, 660 narrowed 7 %=recmm_660n07" \
  "matched grids across classes=inv_v7_matched" \
  "library 660 shifted +1 s=inv_v7_d660p1" \
  "library 660 shifted -1 s=inv_v7_d660m1" \
  "library 660 shifted +3.5 s=inv_v7_d660p" \
  "library 660 shifted -3.5 s=inv_v7_d660m" \
  "recovery, uniform model, 410 amplitude x 0.8=recmm_410a08" \
  "recovery, uniform model, 410 amplitude x 1.25=recmm_410a125" \
  "recovery, uniform model, 660 amplitude x 0.8=recmm_660a08" \
  "recovery, uniform model, 660 amplitude x 1.25=recmm_660a125" \
  "lower layer and uniform models down to 1300 K=inv_v7_t2min1300" \
  "660 moved with lower-layer temperature (-0.075 km/K)=inv_v7_clap" \
  "both of the above=inv_v7_clap_t1300" \
  "recovery, uniform model, 410 x 1.2 and 660 x 0.8=recmm_410up660dn" \
  "recovery, uniform model, 410 x 0.8 and 660 x 1.2=recmm_410dn660up" \
  "recovery, uniform model, 660 broadened 3 s and x 0.8 in the coldest half of caps=recmm_cold660" \
  "recovery, uniform model, 660 broadened 6 s and x 0.8 in the coldest half of caps=recmm_cold660_6s" \
  "M1 without the equal-temperature models=inv_v7_noeqT" \
  --csv sensitivity_v7.csv
cp sensitivity_v7.csv $CODE/tables/sensitivity_v7.csv
