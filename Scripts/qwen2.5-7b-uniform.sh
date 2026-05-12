#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONIOENCODING=utf-8

cuda_device="3"
export CUDA_VISIBLE_DEVICES=$cuda_device

run_python_command() {
  python ../folding.py \
  --gpus=0 \
  --model=qwen2_5_7b_hf \
  --model_perm_config_path='../config/qwen2_5_7b_hf_perm.json' \
  --pr=$pr \
  --uniform_recipe \
  --auto_recipe_target=attn_vo_mlp \
  --repair output_energy_compensation \
  --repair_scale_clip 3.0 \
  --zero_shot_eval \
  --log_suffix "$log_suffix"
}


# --auto_recipe_target options:
#   mlp          — only MLP layers uniform compression
#   attn_qk_mlp  — MLP + attention head-count jointly, writes pr_head to config
#   attn_vo_mlp  — MLP + attention V/O row-dim jointly, writes pr_vo to config


pr=0.12
log_suffix="_pr${pr}_uniform"
run_python_command


pr=0.24
log_suffix="_pr${pr}_uniform"
run_python_command
