#!/bin/bash
# LTX-2.3 环境激活脚本
# 使用方法: source setup_env.sh

source /usr/local/miniconda3/bin/activate LTX2_hxh

export HF_HOME=/nvmedata/workspace2/users/hxh/.hf_cache
export MODELSCOPE_CACHE=/nvmedata/workspace2/users/hxh/.ms_cache
export PIP_CACHE_DIR=/nvmedata/workspace2/users/hxh/.pip_cache
export TORCH_HOME=/nvmedata/workspace2/users/hxh/.torch_cache
export XDG_CACHE_HOME=/nvmedata/workspace2/users/hxh/.cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export LTX_CHECKPOINT=/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors
export LTX_DISTILLED_LORA=/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-lora-384-1.1.safetensors
export LTX_SPATIAL_UPSAMPLER=/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors
export LTX_GEMMA_ROOT=/nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized

echo "LTX-2.3 env activated"
