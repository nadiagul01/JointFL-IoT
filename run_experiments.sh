#!/usr/bin/env bash
# Experiment queue for all 728 reported CIFAR runs. Each run is 1000 rounds on one GPU; several runs share the GPU.
# Re-running the script resumes unfinished runs and skips finished ones.
#
#   bash run_experiments.sh <study> [parallel_jobs=6]
#   DRYRUN=1 bash run_experiments.sh <study>      # only print the run.py commands
#
# Studies (runs):
#   main         7 methods x 2 datasets x 2 models x alpha {0.3, 0.6} x {no dropout, dropout} x seeds {42, 43, 44}  (336)
#   aggregation  RAFL with synchronous and simplified asynchronous aggregation, same grid as main                  (96)
#   ablation     RAFL without readiness gate / participation floor / energy budget / server momentum             (108)
#   hybrid-tier  RAFL with one aggregation deadline per device tier, same grid as main                             (48)
#   cv           5-fold cross-validation on CIFAR-10, dropout, seed 42, 7 methods x 2 models x 2 alpha x 5 folds (140)
#   all          every study above                                                                                (728)
#
# Results go to results/<dataset>_litenet-<S|L>/<run>/ and results/cv_cifar10_litenet-<S|L>/<run>/.
# LiteNet-S = --width 1, LiteNet-L = --width 2.
set -u
STUDY=${1:?usage: bash run_experiments.sh <main|aggregation|ablation|hybrid-tier|cv|all> [parallel_jobs]}
P=${2:-6}
cd "$(dirname "$(readlink -f "$0")")"
export OMP_NUM_THREADS=2

RAFL="--method rafl --tag b08 --budget 0.8"
BASELINES="adaptivefl heterofl fedcs scalefl decoupled fedavg"
jobs=()

grid() {   # grid <callback>: calls <callback> "<common args>" "<dropout flag>" for every dataset/model/alpha/dropout/seed
  local ds w a d s name
  for ds in cifar10 cifar100; do
    for w in 1 2; do
      [[ $w == 1 ]] && name=S || name=L
      for a in 0.3 0.6; do
        for d in "" "--dropout"; do
          for s in 42 43 44; do
            "$1" "--dataset $ds --width $w --alpha $a --seed $s --out results/${ds}_litenet-$name" "$d" "$ds" "$w"
          done
        done
      done
    done
  done
}

main_jobs() {
  local m
  jobs+=("$1 $2 $RAFL --agg hybrid")
  for m in $BASELINES; do jobs+=("$1 $2 --method $m"); done
}
aggregation_jobs() { jobs+=("$1 $2 $RAFL --agg sync" "$1 $2 $RAFL --agg async"); }
hybrid_tier_jobs() { jobs+=("$1 $2 $RAFL --agg hybrid-tier"); }
ablation_jobs() {
  # all four ablations with dropout; no-momentum runs without dropout exist for CIFAR-10 LiteNet-S and
  # CIFAR-100 LiteNet-L only (they are part of the 108 runs, not of the ablation table)
  local B="--method rafl --budget 0.8 --agg hybrid"
  if [[ -n $2 ]]; then
    jobs+=("$1 $2 $B --tag b08nogate --no-gate" "$1 $2 $B --tag b08nofloor --window 0"
           "$1 $2 --method rafl --budget 1.0 --agg hybrid --tag b08nobudget"
           "$1 $2 $B --tag b08nomom --server-momentum 0")
  elif [[ "$3 $4" == "cifar10 1" || "$3 $4" == "cifar100 2" ]]; then
    jobs+=("$1 $2 $B --tag b08nomom --server-momentum 0")
  fi
}
cv_jobs() {
  local w a f m name B
  for w in 1 2; do
    [[ $w == 1 ]] && name=S || name=L
    for a in 0.3 0.6; do
      for f in 0 1 2 3 4; do
        B="--dataset cifar10 --dropout --seed 42 --width $w --alpha $a --fold $f --out results/cv_cifar10_litenet-$name"
        jobs+=("$B $RAFL --agg hybrid")
        for m in $BASELINES; do jobs+=("$B --method $m"); done
      done
    done
  done
}

case $STUDY in
  main) grid main_jobs ;;
  aggregation) grid aggregation_jobs ;;
  ablation) grid ablation_jobs ;;
  hybrid-tier) grid hybrid_tier_jobs ;;
  cv) cv_jobs ;;
  all) grid main_jobs; grid aggregation_jobs; grid ablation_jobs; grid hybrid_tier_jobs; cv_jobs ;;
  *) echo "unknown study: $STUDY"; exit 1 ;;
esac

if [[ -n ${DRYRUN:-} ]]; then
  printf 'python3 run.py %s\n' "${jobs[@]}" | tr -s ' '
  exit 0
fi

for ds in cifar10 cifar100; do   # download the datasets once before the parallel runs start
  python3 -c "import torchvision as t; [t.datasets.${ds^^}('./data', train=s, download=True) for s in (True, False)]" || exit 1
done
mkdir -p logs
job() {
  local log="logs/$(echo "$*" | tr -s ' -/' '_').log"
  if python3 run.py "$@" > "$log" 2>&1; then echo "done    $*"; else echo "FAILED  $*   (see $log)"; fi
}
export -f job
echo "$(date '+%F %T') start: $STUDY, ${#jobs[@]} runs, $P in parallel"
printf '%s\n' "${jobs[@]}" | xargs -P "$P" -I{} bash -c 'job {}'
echo "$(date '+%F %T') finished"
