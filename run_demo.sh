#!/bin/bash
# LTX-2.3 蒸馏管线推理示例
# 使用方法: CUDA_VISIBLE_DEVICES=<空闲GPU编号> bash run_demo.sh
# 示例: CUDA_VISIBLE_DEVICES=0 bash run_demo.sh

set -e

# 激活环境
source /usr/local/miniconda3/bin/activate LTX2_hxh
export HF_HOME=/nvmedata/workspace2/users/hxh/.hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME=/nvmedata/workspace2/users/hxh/.cache

cd /nvmedata/workspace2/users/hxh/LTX-2

echo "=== LTX-2.3 Distilled Pipeline ==="
echo "GPU: ${CUDA_VISIBLE_DEVICES:-all}"

# DistilledPipeline: 最快推理（8+4步）
python -m ltx_pipelines.distilled \
    --distilled-checkpoint-path /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors \
    --spatial-upsampler-path /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors \
    --gemma-root /nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized \
    --quantization fp8-cast \
    --enhance-prompt \
    --prompt "A golden retriever playing fetch on a sunny beach, waves gently rolling in the background, cinematic lighting" \
    --height 512 \
    --width 768 \
    --num-frames 57 \
    --frame-rate 25 \
    --seed 42 \
    --output-path output_demo.mp4

echo "Done! Output: output_demo.mp4"
