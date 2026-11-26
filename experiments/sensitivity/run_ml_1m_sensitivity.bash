#!/usr/bin/env bash
set -euo pipefail

# Sensitivity of the alignment weight alpha and the rating loss weight beta on ML-1M.
# Both take values in {0, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1}. Only the other values
# are run here: 0 is the no_align / no_aux ablation, and the defaults (alpha = 0.01,
# beta = 0.5) are the main run of experiments/ml_1m/rasp.bash.
gpu_id=${GPU_ID:-0}
dataset="ml_1m"
seed_list=(${SEED_LIST:-2026 2027 2028 2029 2030})
result_dir=${RESULT_DIR:-results/sensitivity}
trial="--lr 0.0003 --dim 128 --adapter_dropout 0.2 --mlp_dropout 0.2 --batch_size 4096"

for alpha in 0.001 0.005 0.05 0.1 0.5 1
do
    for seed in ${seed_list[@]}
    do
        python -m rasp.cli.train --dataset ${dataset} \
                    ${trial} \
                    --alpha ${alpha} \
                    --seed ${seed} \
                    --device cuda:${gpu_id} \
                    --tag alpha_${alpha} \
                    --result_dir ${result_dir}
    done
done

for beta in 0.001 0.005 0.01 0.05 0.1 1
do
    for seed in ${seed_list[@]}
    do
        python -m rasp.cli.train --dataset ${dataset} \
                    ${trial} \
                    --rating_loss_weight ${beta} \
                    --seed ${seed} \
                    --device cuda:${gpu_id} \
                    --tag beta_${beta} \
                    --result_dir ${result_dir}
    done
done
