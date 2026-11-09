#!/bin/bash
# P14 phase A1: MuJoCo evaluation of the A1 seeds against the paper's TD3_direct policies, following the protocol in
# personal_hub projects/springer_autonomous_robots_2026/notes/a1_eval_protocol_20261106.md (fixed before running).
#   1. selection: every A1 checkpoint from 800k to 1500k, 500 episodes, 10 obstacles, evaluation seed 11
#   2. Best per A1 seed: highest success, then fewest collisions, then shortest median time; Final = 1500k
#   3. report: A1 Final and Best, paper TD3_direct Final (run 1000) and Best (the deployed best checkpoints),
#      500 episodes each at 10 and at 20 obstacles, evaluation seed 1073
# Resumable: an evaluation already in the output file is skipped. Runs in a memory-capped user scope (10G).
set -eu
REPO=$(cd "$(dirname "$0")/.." && pwd)
if [ -z "${P14_INSIDE_SCOPE:-}" ]; then
    P14_INSIDE_SCOPE=1 exec systemd-run --user --scope --unit="p14-eval-$(date +%Y%m%d-%H%M%S)" \
        -p MemoryMax=10G -p MemorySwapMax=0 "$0" "$@"
fi
PY=$REPO/.venv/bin/python
P14=$REPO/python/environments/results/Nav2D_TD3_SB3_p14
PAPER=$REPO/python/environments/results/Nav2D_TD3_SB3_results
PREFIX=${PREFIX:-a1_h}
SEEDS=${SEEDS:-"101 102 103"}
LABEL=${LABEL:-A1}    # label of the P14 runs in the output files
# paper policies in the report: mode, Final ids (run 1000) and Best id:tag pairs; set to "" to skip them
PAPER_MODE=${PAPER_MODE:-direct}
PAPER_FINAL=${PAPER_FINAL-"00396 00397 00398 00399 00400 00401 00402 00403 00404 00405"}
PAPER_BEST=${PAPER_BEST-"00396:500 00399:900 00400:700 00401:900 00402:700 00403:900 00404:500"}
SEL=$P14/eval_${PREFIX}_selection.jsonl
REP=$P14/eval_${PREFIX}_report.jsonl
ENVS=10
EPISODES=500
touch "$SEL" "$REP"

evaluate() {    # out_file label args...
    local out=$1 label=$2; shift 2
    if grep -q "\"label\": \"$label\"" "$out"; then return; fi
    line=$(nice -n 5 "$PY" "$REPO/python/eval_policy.py" "$@" --envs $ENVS --episodes $EPISODES 2>/dev/null | grep '^{')
    echo "${line%\}}, \"label\": \"$label\"}" | tee -a "$out"
}

# 1. selection
for s in $SEEDS; do
    d=$P14/${PREFIX}_s$s
    for k in 800 900 1000 1100 1200 1300 1400 1500; do
        evaluate "$SEL" "sel ${PREFIX}_s$s ${k}k" --ckpt-dir "$d" --tag ${k}k --config "$d/config.json" --obstacles 10 --seed 11
    done
done

# 2. Best checkpoint per A1 seed
best_tags=$("$PY" - "$SEL" "$PREFIX" "$SEEDS" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for s in sys.argv[3].split():
    cand = [r for r in rows if r["label"].startswith(f"sel {sys.argv[2]}_s{s} ")]
    best = max(cand, key=lambda r: (r["success_pct"], -r["collision_pct"], -(r["median_time_s"] or 1e9)))
    print(f"{s}:{best['ckpt'].split('/')[1]}")
PYEOF
)
echo "$LABEL Best checkpoints: $best_tags" | tee "$P14/eval_${PREFIX}_best.txt"

# 3. report
for obst in 10 20; do
    for s in $SEEDS; do
        d=$P14/${PREFIX}_s$s
        evaluate "$REP" "$LABEL final s$s o$obst" --ckpt-dir "$d" --tag 1500k --config "$d/config.json" --obstacles $obst --seed 1073
        tag=$(echo "$best_tags" | sed -n "s/^$s://p")
        evaluate "$REP" "$LABEL best s$s $tag o$obst" --ckpt-dir "$d" --tag "$tag" --config "$d/config.json" --obstacles $obst --seed 1073
    done
    for id in $PAPER_FINAL; do
        evaluate "$REP" "paper final $id 1000 o$obst" --ckpt-dir "$PAPER/result_$id" --tag 1000 --mode $PAPER_MODE --obstacles $obst --seed 1073
    done
    for idtag in $PAPER_BEST; do
        id=${idtag%%:*}; tag=${idtag##*:}
        evaluate "$REP" "paper best $id $tag o$obst" --ckpt-dir "$PAPER/result_$id" --tag $tag --mode $PAPER_MODE --obstacles $obst --seed 1073
    done
done
echo "done: $REP"
