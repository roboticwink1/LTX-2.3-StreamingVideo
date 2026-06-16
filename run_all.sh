#!/bin/bash
# =============================================================================
# LTX-2.3 统一推理脚本
# 一键运行所有 Pipeline，统一管理参数
# 使用方法: CUDA_VISIBLE_DEVICES=0 bash run_all.sh
# =============================================================================

set -e

# =============================================================================
# 🎛️ 统一参数配置（在这里修改）
# =============================================================================

# 提示词
PROMPT="Hayao Miyazaki Ghibli animation style, hand-painted watercolor texture, warm healing light, summer seaside meadow. A gentle young girl stands in the soft wind, she speaks naturally with lip-sync and real dialogue: “The wind feels so nice… it’s like all my worries are being blown away.” Blue ocean and white waves in the distance, fluffy clouds, warm sunlight floating down, hair and skirt swaying gently, slow camera movement, peaceful and heartwarming atmosphere, cinematic anime quality, natural talking expression, smooth lip movement, fluid dynamics."

# 视频参数
NUM_FRAMES=121           # 帧数，必须满足 8K+1（如 9,17,25,33,41,49,57,65,73,81,89,97,105,113,121）
FRAME_RATE=25           # 帧率
SEED=42                 # 随机种子

# 分辨率（两阶段 Pipeline 的 Stage 1 分辨率，输出会 2x 上采样）480p（512 × 768）（高度需要调整为64的倍数） 720p=1280 × 720（同上） 1080p=1920 × 1088（同上）
HEIGHT=512              # 高度，两阶段需是64的倍数，单阶段需是32的倍数 
WIDTH=768               # 宽度

# 超高质量分辨率（run_super_hq 专用，输出接近 1080p）
SUPER_HQ_HEIGHT=1088    # 超高质量高度
SUPER_HQ_WIDTH=1920     # 超高质量宽度

# 是否开启 prompt 增强
ENHANCE_PROMPT=true     # true 或 false

# 输出目录（自动创建带时间戳的子文件夹）
OUTPUT_BASE_DIR="outputs"

# 选择要运行的 Pipeline（设为 true 启用，false 禁用）
RUN_DISTILLED=true      # 快速推理 (12步)
RUN_TWO_STAGES=true     # 高质量推理 (34步)
RUN_ONE_STAGE=true      # 单阶段推理 (30步)
RUN_SUPER_HQ=true      # 超高质量推理 (19步, 1080p) - 默认关闭，显存需求高

# =============================================================================
# 模型路径配置（通常不需要修改）
# =============================================================================
CHECKPOINT_PATH="/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors"
DISTILLED_LORA_PATH="/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-lora-384-1.1.safetensors"
SPATIAL_UPSAMPLER_PATH="/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
GEMMA_ROOT="/nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized"

# =============================================================================
# 环境设置
# =============================================================================
source /usr/local/miniconda3/bin/activate LTX2_hxh
export HF_HOME=/nvmedata/workspace2/users/hxh/.hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export XDG_CACHE_HOME=/nvmedata/workspace2/users/hxh/.cache

cd /nvmedata/workspace2/users/hxh/LTX-2

# =============================================================================
# 创建输出目录
# =============================================================================
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="${OUTPUT_BASE_DIR}/${TIMESTAMP}"
mkdir -p "${OUTPUT_DIR}"

# 构建 enhance-prompt 参数
ENHANCE_FLAG=""
if [ "$ENHANCE_PROMPT" = true ]; then
    ENHANCE_FLAG="--enhance-prompt"
fi

# 日志文件（用于捕获增强后的 prompt）
LOG_FILE="${OUTPUT_DIR}/run.log"
ENHANCED_PROMPT_FILE="${OUTPUT_DIR}/enhanced_prompt.txt"

# 提取增强后的 prompt 的函数
extract_enhanced_prompt() {
    if [ "$ENHANCE_PROMPT" = true ] && [ -f "$LOG_FILE" ]; then
        # 从日志中提取 "Enhanced prompt: " 后面的内容
        ENHANCED=$(grep -m1 "Enhanced prompt:" "$LOG_FILE" | sed 's/.*Enhanced prompt: //')
        if [ -n "$ENHANCED" ]; then
            echo "=== Enhanced Prompt ===" > "$ENHANCED_PROMPT_FILE"
            echo "" >> "$ENHANCED_PROMPT_FILE"
            echo "$ENHANCED" >> "$ENHANCED_PROMPT_FILE"
            echo "" >> "$ENHANCED_PROMPT_FILE"
            echo "=== Original Prompt ===" >> "$ENHANCED_PROMPT_FILE"
            echo "" >> "$ENHANCED_PROMPT_FILE"
            echo "$PROMPT" >> "$ENHANCED_PROMPT_FILE"
            echo ""
            echo "✨ Enhanced Prompt 已保存到: $ENHANCED_PROMPT_FILE"
        fi
    fi
}

# =============================================================================
# 输出配置信息
# =============================================================================
echo "=============================================="
echo "🎬 LTX-2.3 统一推理脚本"
echo "=============================================="
echo "📝 Prompt: ${PROMPT:0:50}..."
echo "🎞️  帧数: ${NUM_FRAMES} @ ${FRAME_RATE}fps"
echo "📐 分辨率: ${WIDTH}x${HEIGHT}"
echo "🎲 Seed: ${SEED}"
echo "✨ Enhance Prompt: ${ENHANCE_PROMPT}"
echo "📁 输出目录: ${OUTPUT_DIR}"
echo "🖥️  GPU: ${CUDA_VISIBLE_DEVICES:-all}"
echo "=============================================="
echo ""

# 保存本次运行的配置
cat > "${OUTPUT_DIR}/config.txt" << EOF
=== LTX-2.3 运行配置 ===
时间: $(date)
GPU: ${CUDA_VISIBLE_DEVICES:-all}

Prompt: ${PROMPT}

视频参数:
- 帧数: ${NUM_FRAMES}
- 帧率: ${FRAME_RATE}
- Seed: ${SEED}
- 分辨率: ${WIDTH}x${HEIGHT}
- 超高质量分辨率: ${SUPER_HQ_WIDTH}x${SUPER_HQ_HEIGHT}
- Enhance Prompt: ${ENHANCE_PROMPT}

运行的 Pipeline:
- Distilled: ${RUN_DISTILLED}
- Two-Stages: ${RUN_TWO_STAGES}
- One-Stage: ${RUN_ONE_STAGE}
- Super-HQ: ${RUN_SUPER_HQ}
EOF

# =============================================================================
# 运行各个 Pipeline
# =============================================================================

# 1. Distilled Pipeline (快速推理)
if [ "$RUN_DISTILLED" = true ]; then
    echo ""
    echo "=============================================="
    echo "🚀 [1/4] Running Distilled Pipeline (快速推理, 12步)"
    echo "=============================================="
    START_TIME=$(date +%s)
    
    python -m ltx_pipelines.distilled \
        --distilled-checkpoint-path "${CHECKPOINT_PATH}" \
        --spatial-upsampler-path "${SPATIAL_UPSAMPLER_PATH}" \
        --gemma-root "${GEMMA_ROOT}" \
        ${ENHANCE_FLAG} \
        --prompt "${PROMPT}" \
        --height ${HEIGHT} \
        --width ${WIDTH} \
        --num-frames ${NUM_FRAMES} \
        --frame-rate ${FRAME_RATE} \
        --seed ${SEED} \
        --output-path "${OUTPUT_DIR}/distilled.mp4" 2>&1 | tee -a "${LOG_FILE}"
    
    # 提取增强后的 prompt（只在第一个 Pipeline 后执行一次）
    extract_enhanced_prompt
    
    END_TIME=$(date +%s)
    echo "✅ Distilled Pipeline 完成! 耗时: $((END_TIME - START_TIME))秒"
    echo "   输出: ${OUTPUT_DIR}/distilled.mp4"
fi

# 2. Two-Stages Pipeline (高质量推理)
if [ "$RUN_TWO_STAGES" = true ]; then
    echo ""
    echo "=============================================="
    echo "🎨 [2/4] Running Two-Stages Pipeline (高质量推理, 34步)"
    echo "=============================================="
    START_TIME=$(date +%s)
    
    python -m ltx_pipelines.ti2vid_two_stages \
        --checkpoint-path "${CHECKPOINT_PATH}" \
        --distilled-lora "${DISTILLED_LORA_PATH}" 0.8 \
        --spatial-upsampler-path "${SPATIAL_UPSAMPLER_PATH}" \
        --gemma-root "${GEMMA_ROOT}" \
        ${ENHANCE_FLAG} \
        --prompt "${PROMPT}" \
        --height ${HEIGHT} \
        --width ${WIDTH} \
        --num-frames ${NUM_FRAMES} \
        --frame-rate ${FRAME_RATE} \
        --seed ${SEED} \
        --output-path "${OUTPUT_DIR}/two_stages.mp4" 2>&1 | tee -a "${LOG_FILE}"
    
    # 如果这是第一个运行的 Pipeline，提取增强 prompt
    if [ ! -f "$ENHANCED_PROMPT_FILE" ]; then
        extract_enhanced_prompt
    fi
    
    END_TIME=$(date +%s)
    echo "✅ Two-Stages Pipeline 完成! 耗时: $((END_TIME - START_TIME))秒"
    echo "   输出: ${OUTPUT_DIR}/two_stages.mp4"
fi

# 3. One-Stage Pipeline (单阶段推理)
if [ "$RUN_ONE_STAGE" = true ]; then
    echo ""
    echo "=============================================="
    echo "⚡ [3/4] Running One-Stage Pipeline (单阶段推理, 30步)"
    echo "=============================================="
    START_TIME=$(date +%s)
    
    python -m ltx_pipelines.ti2vid_one_stage \
        --checkpoint-path "${CHECKPOINT_PATH}" \
        --gemma-root "${GEMMA_ROOT}" \
        ${ENHANCE_FLAG} \
        --prompt "${PROMPT}" \
        --height ${HEIGHT} \
        --width ${WIDTH} \
        --num-frames ${NUM_FRAMES} \
        --frame-rate ${FRAME_RATE} \
        --num-inference-steps 30 \
        --seed ${SEED} \
        --output-path "${OUTPUT_DIR}/one_stage.mp4" 2>&1 | tee -a "${LOG_FILE}"
    
    # 如果这是第一个运行的 Pipeline，提取增强 prompt
    if [ ! -f "$ENHANCED_PROMPT_FILE" ]; then
        extract_enhanced_prompt
    fi
    
    END_TIME=$(date +%s)
    echo "✅ One-Stage Pipeline 完成! 耗时: $((END_TIME - START_TIME))秒"
    echo "   输出: ${OUTPUT_DIR}/one_stage.mp4"
fi

# 4. Super-HQ Pipeline (超高质量推理)
if [ "$RUN_SUPER_HQ" = true ]; then
    echo ""
    echo "=============================================="
    echo "💎 [4/4] Running Super-HQ Pipeline (超高质量推理, 19步, 1080p)"
    echo "⚠️  警告: 需要约 60-70GB 显存!"
    echo "=============================================="
    START_TIME=$(date +%s)
    
    python -m ltx_pipelines.ti2vid_two_stages_hq \
        --checkpoint-path "${CHECKPOINT_PATH}" \
        --distilled-lora "${DISTILLED_LORA_PATH}" \
        --distilled-lora-strength-stage-1 0.5 \
        --distilled-lora-strength-stage-2 0.8 \
        --spatial-upsampler-path "${SPATIAL_UPSAMPLER_PATH}" \
        --gemma-root "${GEMMA_ROOT}" \
        ${ENHANCE_FLAG} \
        --prompt "${PROMPT}" \
        --height ${SUPER_HQ_HEIGHT} \
        --width ${SUPER_HQ_WIDTH} \
        --num-frames ${NUM_FRAMES} \
        --frame-rate ${FRAME_RATE} \
        --num-inference-steps 15 \
        --seed ${SEED} \
        --output-path "${OUTPUT_DIR}/super_hq.mp4" 2>&1 | tee -a "${LOG_FILE}"
    
    # 如果这是第一个运行的 Pipeline，提取增强 prompt
    if [ ! -f "$ENHANCED_PROMPT_FILE" ]; then
        extract_enhanced_prompt
    fi
    
    END_TIME=$(date +%s)
    echo "✅ Super-HQ Pipeline 完成! 耗时: $((END_TIME - START_TIME))秒"
    echo "   输出: ${OUTPUT_DIR}/super_hq.mp4"
fi

# =============================================================================
# 完成
# =============================================================================
echo ""
echo "=============================================="
echo "🎉 所有任务完成!"
echo "=============================================="
echo "📁 输出目录: ${OUTPUT_DIR}"
echo "📄 配置文件: ${OUTPUT_DIR}/config.txt"
if [ -f "$ENHANCED_PROMPT_FILE" ]; then
    echo "✨ 增强 Prompt: ${ENHANCED_PROMPT_FILE}"
    echo ""
    echo "--- Enhanced Prompt 内容 ---"
    head -5 "$ENHANCED_PROMPT_FILE"
    echo "..."
    echo "----------------------------"
fi
echo ""
echo "📂 输出文件列表:"
ls -la "${OUTPUT_DIR}"
echo "=============================================="
