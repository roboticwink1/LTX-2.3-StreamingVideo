#!/bin/bash
# LTX-2.3 两阶段高质量推理
# 使用方法: CUDA_VISIBLE_DEVICES=<空闲GPU编号> bash run_hq.sh
# 注意: 需要更多显存（建议至少 40GB 空闲 VRAM 或使用 fp8-cast 量化）

set -e

source /usr/local/miniconda3/bin/activate LTX2_hxh
export HF_HOME=/nvmedata/workspace2/users/hxh/.hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME=/nvmedata/workspace2/users/hxh/.cache

cd /nvmedata/workspace2/users/hxh/LTX-2

echo "=== LTX-2.3 Two-Stage HQ Pipeline ==="
echo "GPU: ${CUDA_VISIBLE_DEVICES:-all}"

python -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors \
    --distilled-lora /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-lora-384-1.1.safetensors 0.8 \
    --spatial-upsampler-path /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors \
    --gemma-root /nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized \
    --enhance-prompt \
    --prompt "A golden retriever playing fetch on a sunny beach, waves gently rolling in the background, cinematic lighting" \
    --height 512 \
    --width 768 \
    --num-frames 57 \
    --frame-rate 25 \
    --seed 42 \
    --output-path output_hq.mp4

echo "Done! Output: output_hq.mp4"
