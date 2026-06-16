#!/bin/bash
# =============================================================================
# Step 1: captions  → 用 LTX2_hxh (Gemma 正常)
# Step 2: latents   → 用 WorldWander_hxh (cuDNN Conv3d 正常)
# Step 3: train     → 用 LTX2_hxh
# =============================================================================

set -e

DATASET_JSON="/nvmedata/workspace2/dataset/VideoEffect-130K/effect_608x1080_243f_30fps-processed/dataset.json"
PRECOMPUTED_DIR="/mnt/highspeed/hxh/precomputed"
MODEL_PATH="/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors"
TEXT_ENCODER_PATH="/nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized"
SCRIPTS_DIR="/nvmedata/workspace2/users/hxh/LTX-2/packages/ltx-trainer/scripts"
CONFIGS_DIR="/nvmedata/workspace2/users/hxh/LTX-2/packages/ltx-trainer/configs"

PYTHON_LTX="/nvmedata/workspace2/conda_data/envs/LTX2_hxh/bin/python3"
PYTHON_WW="/nvmedata/workspace2/conda_data/envs/WorldWander_hxh/bin/python3"

export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH="/nvmedata/workspace2/users/hxh/LTX-2/packages/ltx-trainer/src:/nvmedata/workspace2/users/hxh/LTX-2/packages/ltx-core/src:/nvmedata/workspace2/users/hxh/LTX-2/packages/ltx-trainer/scripts"

CONDITIONS_DIR="${PRECOMPUTED_DIR}/conditions"
LATENTS_DIR="${PRECOMPUTED_DIR}/latents"
REF_LATENTS_DIR="${PRECOMPUTED_DIR}/reference_latents"

mkdir -p ${CONDITIONS_DIR} ${LATENTS_DIR} ${REF_LATENTS_DIR}

# ============================================================
# Step 1: captions (LTX2_hxh, Gemma OK)
# ============================================================
CONDITIONS_COUNT=$(find ${CONDITIONS_DIR} -name "*.pt" 2>/dev/null | wc -l)
if [ "$CONDITIONS_COUNT" -ge "3860" ]; then
    echo "✅ Step 1 已完成，跳过 (${CONDITIONS_COUNT}/3860)"
else
    echo "=========================================="
    echo "Step 1: Computing text embeddings..."
    echo "  env: LTX2_hxh | GPU: $CUDA_VISIBLE_DEVICES"
    echo "  已有: ${CONDITIONS_COUNT}/3860"
    echo "=========================================="
    ${PYTHON_LTX} ${SCRIPTS_DIR}/process_captions.py \
        ${DATASET_JSON} \
        --output-dir ${CONDITIONS_DIR} \
        --model-path ${MODEL_PATH} \
        --text-encoder-path ${TEXT_ENCODER_PATH} \
        --caption-column "caption" \
        --media-column "video_path" \
        --load-text-encoder-in-8bit \
        --device cuda
    echo "✅ Step 1 完成: $(find ${CONDITIONS_DIR} -name '*.pt' | wc -l)/3860"
fi

# ============================================================
# Step 2a: target video latents (WorldWander_hxh, cuDNN OK)
# ============================================================
LATENTS_COUNT=$(find ${LATENTS_DIR} -name "*.pt" 2>/dev/null | wc -l)
if [ "$LATENTS_COUNT" -ge "3860" ]; then
    echo "✅ Step 2a 已完成，跳过 (${LATENTS_COUNT}/3860)"
else
    echo "=========================================="
    echo "Step 2a: Computing target video latents..."
    echo "  env: WorldWander_hxh | GPU: $CUDA_VISIBLE_DEVICES"
    echo "  已有: ${LATENTS_COUNT}/3860"
    echo "=========================================="
    ${PYTHON_WW} ${SCRIPTS_DIR}/process_videos.py \
        ${DATASET_JSON} \
        --resolution-buckets "608x1056x97" \
        --output-dir ${LATENTS_DIR} \
        --model-path ${MODEL_PATH} \
        --video-column "video_path" \
        --vae-tiling \
        --device cuda
    echo "✅ Step 2a 完成: $(find ${LATENTS_DIR} -name '*.pt' | wc -l)/3860"
fi

# ============================================================
# Step 2b: reference video latents (WorldWander_hxh, cuDNN OK)
# ============================================================
REF_COUNT=$(find ${REF_LATENTS_DIR} -name "*.pt" 2>/dev/null | wc -l)
if [ "$REF_COUNT" -ge "3860" ]; then
    echo "✅ Step 2b 已完成，跳过 (${REF_COUNT}/3860)"
else
    echo "=========================================="
    echo "Step 2b: Computing reference video latents..."
    echo "  env: WorldWander_hxh | GPU: $CUDA_VISIBLE_DEVICES"
    echo "  已有: ${REF_COUNT}/3860"
    echo "=========================================="
    ${PYTHON_WW} ${SCRIPTS_DIR}/process_videos.py \
        ${DATASET_JSON} \
        --resolution-buckets "608x1056x97" \
        --output-dir ${REF_LATENTS_DIR} \
        --model-path ${MODEL_PATH} \
        --video-column "reference_path" \
        --vae-tiling \
        --device cuda
    echo "✅ Step 2b 完成: $(find ${REF_LATENTS_DIR} -name '*.pt' | wc -l)/3860"
fi

# ============================================================
# Step 3: Train (LTX2_hxh)
# ============================================================
echo "=========================================="
echo "Step 3: Starting training..."
echo "=========================================="
${PYTHON_LTX} ${SCRIPTS_DIR}/train.py \
    ${CONFIGS_DIR}/ltx2_in_context_v2v_lr2e4.yaml \
    --disable-progress-bars

echo "🎉 All done!"
