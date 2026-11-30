#!/bin/bash
# 3D(Solver3D nz=20, 확산일사 차단, 형상계수 버리기 1e-4)로 비교 결과와 그림을 모두 다시 만든다. 산출물은 results/3d/ (2D 결과는 건드리지 않음).
# 사용: bash examples/run_3d_all.sh   (4코어 약 40 ~ 60분)
set -u
cd "$(dirname "$0")/.."
export HB_VARIANT=3d OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results/3d; LOG=results/3d/run.log; : > $LOG
step() { echo "== $(date +%H:%M:%S) $*" | tee -a $LOG; python "$@" >> $LOG 2>&1 || echo "!! 실패: $*" | tee -a $LOG; }
rm -f results/3d/_abs_cache.pkl
( step examples/compare_surface_temperature.py ) &
( step examples/compare_test_wall_results.py voltra_results/test_walls
  step examples/compare_test_wall_results.py voltra_results/test_walls_nonheating
  step examples/compare_variant_results.py
  step examples/eval_independent_test.py ) &
wait
step examples/plot_validation_overview.py
step examples/plot_nonheating_overview.py
step examples/plot_try3_timeseries.py
step examples/plot_abs_profile_many.py
step examples/plot_scatter_hourly.py
rm -f results/3d/psi_endtoend/emu_*.xlsx
step examples/psi_endtoend.py
step examples/plot_psi_effect.py
step examples/plot_psi_by_model.py
echo "== $(date +%H:%M:%S) 끝" | tee -a $LOG
