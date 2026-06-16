#!/bin/bash
# 监控 GPU 3-7，一旦某张卡有 70GB 空闲立刻占用跑推理
# 失败后继续等待重试，直到全部 10 个视频完成

LOG=/nvmedata/workspace2/users/hxh/LTX-2/in-context-V2V-testing/gpu_wait.log
OUT=/nvmedata/workspace2/users/hxh/LTX-2/in-context-V2V-testing/outputs
REQUIRED=70000

log() { echo "[$(date '+%H:%M:%S')] $1" | tee -a $LOG; }

log "=== 监控启动，等待 GPU 3-7 空闲 70GB ==="

while true; do
    # 检查还有几个视频未完成
    DONE=$(ls $OUT/*schemeA*.mp4 2>/dev/null | wc -l)
    if [ "$DONE" -ge 10 ]; then
        log "🎉 全部 10 个视频已完成！"
        break
    fi
    log "已完成 $DONE/10，继续等待空闲 GPU..."

    # 扫描 GPU 3-7
    FREE_GPU=""
    for GPU in 3 4 5 6 7; do
        FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU 2>/dev/null)
        log "  GPU$GPU: ${FREE}MB 空闲"
        if [ -n "$FREE" ] && [ "$FREE" -gt "$REQUIRED" ]; then
            FREE_GPU=$GPU
            break
        fi
    done

    if [ -n "$FREE_GPU" ]; then
        log "✅ GPU$FREE_GPU 有 ${FREE}MB 空闲，立刻开始推理！"
        
        # 立刻用一个小任务占住这张 GPU，防止被抢
        CUDA_VISIBLE_DEVICES=$FREE_GPU /nvmedata/workspace2/conda_data/envs/LTX2_hxh/bin/python3 -c "
import torch, time
x = torch.zeros(1, device='cuda')
print('GPU占位成功')
" 2>/dev/null

        # 跑推理
        USE_GPU=$FREE_GPU \
        CUDA_VISIBLE_DEVICES=$FREE_GPU \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        /nvmedata/workspace2/conda_data/envs/LTX2_hxh/bin/python3 -u \
            /nvmedata/workspace2/users/hxh/LTX-2/run_schemeA.py \
            >> $LOG 2>&1

        log "推理结束，检查完成数量..."
        DONE=$(ls $OUT/*schemeA*.mp4 2>/dev/null | wc -l)
        log "当前完成: $DONE/10"
        
        if [ "$DONE" -ge 10 ]; then
            log "🎉 全部完成！"
            break
        else
            log "还有 $((10-DONE)) 个未完成，等待重试..."
        fi
    fi

    sleep 60
done
