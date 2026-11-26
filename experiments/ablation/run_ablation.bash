#!/usr/bin/env bash
set -euo pipefail

# Subtractive ablation: remove one component at a time and keep everything else,
# including the selected hyperparameters. The full-model row is experiments/<dataset>/rasp.bash.
gpu_id=${GPU_ID:-0}
dataset_list=(${DATASET_LIST:-goodreads_comics amazon_games ml_1m})
seed_list=(${SEED_LIST:-2026 2027 2028 2029 2030})
result_dir=${RESULT_DIR:-results/ablation}

# variant name and the arguments that remove the component
variants=(
    "no_align|--alpha 0"                                      # w/o semantic-ID alignment
    "no_profile|--use_profile false"                          # w/o profile branch and match score
    "no_seminit|--id_init random"                             # w/o semantic ID initialization
    "no_aux|--rating_loss_weight 0"                           # w/o auxiliary rating regression
    "no_semantic|--use_text false --use_profile false --id_init random"   # w/o LLM semantics
)

for dataset in ${dataset_list[@]}
do
    case ${dataset} in
        ml_1m) trial="--lr 0.0003 --dim 128 --adapter_dropout 0.2 --mlp_dropout 0.2 --batch_size 4096" ;;
        *) trial="--lr 0.0003 --dim 64 --adapter_dropout 0.1 --mlp_dropout 0.1 --batch_size 1024" ;;
    esac
    for variant in "${variants[@]}"
    do
        name=${variant%%|*}
        removed=${variant#*|}
        for seed in ${seed_list[@]}
        do
            python -m rasp.cli.train --dataset ${dataset} \
                        ${trial} \
                        ${removed} \
                        --seed ${seed} \
                        --device cuda:${gpu_id} \
                        --tag ${name} \
                        --result_dir ${result_dir}
        done
    done
done
