#!/bin/bash
set -e
source ~/.bashrc
conda activate LTX2_hxh

cd /nvmedata/workspace2/users/hxh/LTX-2/

echo "Starting dataset precomputation (VAE + Text Encoder)..."
# 这里的 resolution-bucket 需要高度是 32 的整数倍 (1088), 帧数余 8 等于 1 (241)
nohup python packages/ltx-trainer/scripts/process_dataset.py \
    /nvmedata/workspace2/dataset/VideoEffect-130K/effect_608x1080_243f_30fps-processed/dataset.json \
    --resolution-buckets 608x1088x241 \
    --model-path /nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors \
    --text-encoder-path /nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized \
    --caption-column "caption" \
    --video-column "video_path" \
    --reference-column "reference_path" \
    > precompute_dataset.log 2>&1 &

echo "Precomputation started in background. PID = $!"
echo "After it finishes, you can run training with:"
echo "accelerate launch --config_file packages/ltx-trainer/configs/accelerate/ddp.yaml -m ltx_trainer.train --config packages/ltx-trainer/configs/ltx2_in_context_v2v.yaml"
