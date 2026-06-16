#!/bin/bash
# LTX-2.3 超高质量推理 (TI2VidTwoStagesHQPipeline)
# 使用方法: CUDA_VISIBLE_DEVICES=<空闲GPU编号> bash run_super_hq.sh
# 特点: 使用 res_2s 二阶采样器，更少步数+更高质量，接近1080p输出

set -e

source /usr/local/miniconda3/bin/activate LTX2_hxh
export HF_HOME=/nvmedata/workspace2/users/hxh/.hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME=/nvmedata/workspace2/users/hxh/.cache

cd /nvmedata/workspace2/users/hxh/LTX-2

echo "=== LTX-2.3 Two-Stage HQ Pipeline (res_2s sampler) ==="
echo "GPU: ${CUDA_VISIBLE_DEVICES:-all}"
echo "特点: res_2s 二阶采样器，15+4步，1088x1920 输出（接近1080p）"
echo "警告: 需要约 60-70GB 显存！"

python -m ltx_pipelines.ti2vid_two_stages_hq \
    --checkpoint-path /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors \
    --distilled-lora /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-lora-384-1.1.safetensors \
    --distilled-lora-strength-stage-1 0.5 \
    --distilled-lora-strength-stage-2 0.8 \
    --spatial-upsampler-path /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors \
    --gemma-root /nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized \
    --enhance-prompt \
    --prompt "A golden retriever playing fetch on a sunny beach, waves gently rolling in the background, cinematic lighting" \
    --height 1088 \
    --width 1920 \
    --num-frames 57 \
    --frame-rate 25 \
    --num-inference-steps 15 \
    --seed 42 \
    --output-path output_super_hq.mp4

echo "Done! Output: output_super_hq.mp4"
