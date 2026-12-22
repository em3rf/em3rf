#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash scripts/run.sh {pretrain|train|eval} {repair|breaking_bad|fantastic_breaks|presious|fractura} DATA.hdf5 [CHECKPOINT] [Hydra overrides...]" >&2
    exit 2
}

[[ $# -ge 3 ]] || usage
stage=$1
dataset=$2
data=$3
shift 3
[[ -f "$data" ]] || { echo "Missing HDF5 file: $data" >&2; exit 1; }

categories='[fresco]'
sampling=weighted
max_parts=44
one_step=true
case "$dataset" in
    repair) sampling=weighted_color ;;
    breaking_bad) categories='[everyday]'; max_parts=20; one_step=false ;;
    fantastic_breaks) categories='[breaks]' ;;
    presious) ;;
    fractura)
        categories='[hip,leg,pig,rib,vertebra]'
        if [[ $stage == eval ]]; then categories='[pig_bone]'; fi
        max_parts=22 ;;
    *) usage ;;
esac

entry=train.py
args=("data.data_root='$data'" "data.categories=$categories" "data.sample_method=$sampling"
      "data.max_parts=$max_parts" "experiment_name=${dataset}_${stage}" loggers=csv)
if [[ $dataset == repair ]]; then args+=(data.center_assembly=true); fi
if [[ $stage != pretrain ]]; then
    [[ $# -ge 1 ]] || usage
    [[ -f "$1" ]] || { echo "Missing checkpoint: $1" >&2; exit 1; }
    checkpoint=$1
    shift
fi
case "$stage" in
    pretrain)
        args+=(experiment=pretrain)
        if [[ $dataset == repair ]]; then args+=(+trainer.accumulate_grad_batches=4); fi ;;
    train)
        args+=(experiment=flow_matching "model.feature_extractor_ckpt='$checkpoint'" trainer.check_val_every_n_epoch=10)
        case "$dataset" in
            breaking_bad|repair) args+=(trainer.max_epochs=500 +trainer.accumulate_grad_batches=4) ;;
            fractura) args+=(trainer.max_epochs=500 +trainer.accumulate_grad_batches=8) ;;
        esac ;;
    eval)
        entry=eval.py
        args+=(experiment=flow_matching seed=42 "ckpt_path='$checkpoint'"
               "model.inference_config.one_step_init=$one_step") ;;
    *) usage ;;
esac
exec python "$(dirname "$0")/../$entry" "${args[@]}" "$@"
