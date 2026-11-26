#!/usr/bin/env bash
set -euo pipefail

# RaSP on ML-1M with the hyperparameters selected by experiments/search/run_search.bash.
gpu_id=${GPU_ID:-0}
dataset="ml_1m"
# Paper protocol: run 5 seeds and report the average.
seed_list=(${SEED_LIST:-2026 2027 2028 2029 2030})
result_dir=${RESULT_DIR:-results/main}

for seed in ${seed_list[@]}
do
    python -m rasp.cli.train --dataset ${dataset} \
                --lr 0.0003 \
                --dim 128 \
                --adapter_dropout 0.2 \
                --mlp_dropout 0.2 \
                --batch_size 4096 \
                --seed ${seed} \
                --device cuda:${gpu_id} \
                --tag rasp \
                --result_dir ${result_dir}
done
