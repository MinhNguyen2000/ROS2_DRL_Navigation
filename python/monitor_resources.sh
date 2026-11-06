#!/bin/bash
# Every INTERVAL seconds (default 30) append one line to results/Nav2D_TD3_SB3_p14/resources.csv: time, available
# memory, swap used, memory of the training scope started by run_a1.sh, GPU memory used and total, GPU utilisation,
# and the last checkpoint of each run with the prefix PREFIX (default a1_h). Warns when available memory is below
# 4 GB or GPU memory above 7 GB. Run it in its own tmux window: python/monitor_resources.sh
REPO=$(cd "$(dirname "$0")/.." && pwd)
OUT_DIR=$REPO/python/environments/results/Nav2D_TD3_SB3_p14
CSV=$OUT_DIR/resources.csv
PREFIX=${PREFIX:-a1_h}
INTERVAL=${INTERVAL:-30}
mkdir -p "$OUT_DIR"
[ -f "$CSV" ] || echo "time,mem_available_mb,swap_used_mb,scope_mem_mb,gpu_mem_used_mb,gpu_mem_total_mb,gpu_util_pct,checkpoints" > "$CSV"

while true; do
    avail=$(awk '/^MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
    swap=$(awk '/^SwapTotal/ {t = $2} /^SwapFree/ {f = $2} END {print int((t - f) / 1024)}' /proc/meminfo)
    scope=NA
    unit=$(cat "$OUT_DIR/logs/current_scope.txt" 2>/dev/null)
    if [ -n "$unit" ]; then
        cg=$(systemctl --user show -p ControlGroup --value "$unit.scope" 2>/dev/null)
        [ -n "$cg" ] && [ -r "/sys/fs/cgroup$cg/memory.current" ] && scope=$(( $(cat "/sys/fs/cgroup$cg/memory.current") / 1048576 ))
    fi
    IFS=', ' read -r gpu_used gpu_total gpu_util < <(nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits)
    ckpts=""
    for d in "$OUT_DIR/${PREFIX}"_s*; do
        [ -f "$d/progress.json" ] && ckpts+="$(basename "$d"):$(sed -n 's/.*"last_tag": "\([^"]*\)".*/\1/p' "$d/progress.json") "
    done
    line="$(date +%F_%T),$avail,$swap,$scope,$gpu_used,$gpu_total,$gpu_util,${ckpts% }"
    echo "$line" >> "$CSV"
    echo "$line"
    [ "$avail" -lt 4096 ] && echo "WARNING: available memory ${avail} MB is below 4 GB"
    [ "$gpu_used" -gt 7168 ] && echo "WARNING: GPU memory ${gpu_used} MB is above 7 GB"
    sleep "$INTERVAL"
done
