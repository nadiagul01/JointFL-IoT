#!/usr/bin/env bash
# Experiment queue for all 336 reported IoT runs (Widar and UT-HAR). Each run is 1000 rounds on one GPU; several runs
# share the GPU. Re-running the script resumes unfinished runs and skips finished ones.
#
#   bash run_iot_experiments.sh <widar|uthar|all> [parallel_jobs=6]
#   DRYRUN=1 bash run_iot_experiments.sh <dataset>     # only print the run.py commands
#
# Per dataset: 7 methods x 2 models x alpha {0.3, 0.6} x {no dropout, dropout} x seeds {42, 43, 44} = 168 runs.
# RAFL uses cross-tier sharing 0.3 on Widar (tag b08s03) and no sharing on UT-HAR (tag b08).
# Prepare the data first: python3 prepare_widar.py / python3 prepare_uthar.py
# Results go to results/<dataset>_litenet-<S|L>/<run>/. LiteNet-S = --width 1, LiteNet-L = --width 2.
set -u
WHICH=${1:?usage: bash run_iot_experiments.sh <widar|uthar|all> [parallel_jobs]}
P=${2:-6}
cd "$(dirname "$(readlink -f "$0")")"
export OMP_NUM_THREADS=2
[[ $WHICH == all ]] && DATASETS="widar uthar" || DATASETS=$WHICH
jobs=()
for ds in $DATASETS; do
  [[ $ds == widar ]] && RAFL="--method rafl --tag b08s03 --budget 0.8 --agg hybrid --share 0.3" \
                     || RAFL="--method rafl --tag b08 --budget 0.8 --agg hybrid"
  for w in 1 2; do
    [[ $w == 1 ]] && name=S || name=L
    for a in 0.3 0.6; do
      for d in "" "--dropout"; do
        for s in 42 43 44; do
          B="--dataset $ds --width $w --alpha $a --seed $s $d --out results/${ds}_litenet-$name"
          jobs+=("$B $RAFL")
          for m in adaptivefl heterofl fedcs scalefl decoupled fedavg; do jobs+=("$B --method $m"); done
        done
      done
    done
  done
done

if [[ -n ${DRYRUN:-} ]]; then
  printf 'python3 run.py %s\n' "${jobs[@]}" | tr -s ' '
  exit 0
fi
[[ $DATASETS != *widar* ]] || ls data/widar/federated/*.pkl > /dev/null 2>&1 || { echo "Widar not prepared: python3 prepare_widar.py"; exit 1; }
[[ $DATASETS != *uthar* ]] || ls data/UT_HAR/data/X_train.csv > /dev/null 2>&1 || { echo "UT-HAR not found: see prepare_uthar.py"; exit 1; }
mkdir -p logs
job() {
  local log="logs/$(echo "$*" | tr -s ' -/' '_').log"
  if python3 run.py "$@" > "$log" 2>&1; then echo "done    $*"; else echo "FAILED  $*   (see $log)"; fi
}
export -f job
echo "$(date '+%F %T') start: $DATASETS, ${#jobs[@]} runs, $P in parallel"
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -I{} bash -c 'job {}'
echo "$(date '+%F %T') finished"
