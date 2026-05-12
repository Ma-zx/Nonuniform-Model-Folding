#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONIOENCODING=utf-8

cuda_device="1"
export CUDA_VISIBLE_DEVICES=$cuda_device

run_python_command() {
  python ../folding.py \
  --gpus=0 \
  --model=llama_2_7b_hf \
  --model_perm_config_path='../config/llama_2_7b_hf_perm.json' \
  --pr=$pr \
  --auto_recipe \
  --auto_recipe_target=$auto_recipe_target \
  --auto_recipe_pr_min=0.05 \
  --auto_recipe_pr_max=0.85 \
  --auto_recipe_alpha=0.7 \
  --auto_recipe_beta=0.0 \
  --auto_recipe_gamma=0.3 \
  --repair output_energy_compensation \
  --repair_scale_clip 3.0 \
  --zero_shot_eval \
  --goemotions_eval \
  --log_suffix "$log_suffix"
}

auto_recipe_target="attn_vo_mlp"

# --auto_recipe_target options:
#   mlp          — only MLP layers uniform compression
#   attn_qk_mlp  — MLP + attention head-count jointly, writes pr_head to config
#   attn_vo_mlp  — MLP + attention V/O row-dim jointly, writes pr_vo to config

pr=0
log_suffix="_pr${pr}_nonuniform"
run_python_command


pr=0.1
log_suffix="_pr${pr}_nonuniform"
run_python_command

pr=0.2
log_suffix="_pr${pr}_nonuniform"
run_python_command
