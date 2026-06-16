#!/bin/bash
# LTX-2.3 单阶段推理 (TI2VidOneStagePipeline)
# 使用方法: CUDA_VISIBLE_DEVICES=<空闲GPU编号> bash run_one_stage.sh
# 特点: 单阶段直接生成，30步，无上采样

set -e

source /usr/local/miniconda3/bin/activate LTX2_hxh
export HF_HOME=/nvmedata/workspace2/users/hxh/.hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME=/nvmedata/workspace2/users/hxh/.cache

cd /nvmedata/workspace2/users/hxh/LTX-2

echo "=== LTX-2.3 One-Stage Pipeline ==="
echo "GPU: ${CUDA_VISIBLE_DEVICES:-all}"
echo "特点: 单阶段生成，30步，512x768 直接输出"

python -m ltx_pipelines.ti2vid_one_stage \
    --checkpoint-path /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors \
    --gemma-root /nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized \
    --enhance-prompt \
    --prompt "A golden retriever playing fetch on a sunny beach, waves gently rolling in the background, cinematic lighting" \
    --height 512 \
    --width 768 \
    --num-frames 57 \
    --frame-rate 25 \
    --num-inference-steps 30 \
    --seed 42 \
    --output-path output_one_stage.mp4

echo "Done! Output: output_one_stage.mp4"
