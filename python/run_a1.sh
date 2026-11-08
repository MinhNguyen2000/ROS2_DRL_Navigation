#!/bin/bash
# P14 phase A1: train the TD3_direct seeds in parallel inside one memory-capped systemd user scope.
# Every seed runs with --resume, so after a crash or a reboot the same command continues each seed from its last
# complete checkpoint and skips the seeds that are finished. Meant to run in a tmux window:
#     tmux new -s p14 python/run_a1.sh
# Settings (environment variables): PREFIX (run name prefix, default a1_h), SEEDS ("101 102 103"), ENVS (env workers
# per seed, 6), STEPS (1500000), CKPT (checkpoint every N steps, 100000), MEM (memory cap of the scope, 16G),
# EXTRA (more train_td3_a1.py options for every seed, e.g. "--action-mode delta --delta-bound 0.1").
# The cap includes every env worker (about 0.5 GB each, as each SB3 subprocess imports torch). If the training needs
# more, the kernel kills the training inside the scope instead of freezing the desktop; rerun to resume.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
PREFIX=${PREFIX:-a1_h}
SEEDS=${SEEDS:-"101 102 103"}
ENVS=${ENVS:-6}
STEPS=${STEPS:-1500000}
CKPT=${CKPT:-100000}
MEM=${MEM:-16G}
EXTRA=${EXTRA:-}
OUT=$REPO/python/environments/results/Nav2D_TD3_SB3_p14
LOGDIR=$OUT/logs
mkdir -p "$LOGDIR"

if [ -z "${P14_INSIDE_SCOPE:-}" ]; then
    unit="p14-$PREFIX-$(date +%Y%m%d-%H%M%S)"
    echo "$unit" > "$LOGDIR/current_scope.txt"
    echo "starting scope $unit (MemoryMax=$MEM, no swap)"
    P14_INSIDE_SCOPE=1 PREFIX=$PREFIX SEEDS=$SEEDS ENVS=$ENVS STEPS=$STEPS CKPT=$CKPT MEM=$MEM EXTRA=$EXTRA \
        exec systemd-run --user --scope --unit="$unit" -p MemoryMax="$MEM" -p MemorySwapMax=0 "$0"
fi

cd "$REPO/python/environments"
for seed in $SEEDS; do
    name=${PREFIX}_s$seed
    echo "$(date +%F_%T) start or resume $name" | tee -a "$LOGDIR/$name.log"
    nice -n 10 ../../.venv/bin/python train_td3_a1.py --name "$name" --seed "$seed" --n-envs "$ENVS" --lr 3e-4 \
        --utd 0.25 --total-steps "$STEPS" --ckpt-every "$CKPT" --resume $EXTRA 2>&1 \
        | grep --line-buffered -v -i -E "warn|deprecat" | tee -a "$LOGDIR/$name.log" &
done
wait
echo "$(date +%F_%T) all seeds stopped; check $LOGDIR for errors before rerunning"
