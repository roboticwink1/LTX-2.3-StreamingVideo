#!/usr/bin/env python3
"""
Loss 自动监控 + 自动停止脚本
每30分钟检查一次，满足收敛条件时自动停止训练
"""
import os
import re
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--train-log", default="/nvmedata/workspace2/users/hxh/LTX-2/preprocess_and_train.log")
parser.add_argument("--monitor-log", default="/nvmedata/workspace2/users/hxh/LTX-2/loss_monitor.log")
parser.add_argument("--checkpoint-dir", default="/mnt/highspeed/hxh/ltx2_in_context_v2v_outputs/checkpoints")
parser.add_argument("--label", default="")
args = parser.parse_args()

LOG_FILE = args.train_log
MONITOR_LOG = args.monitor_log
CHECKPOINT_DIR = args.checkpoint_dir
CHECK_INTERVAL = 1800  # 30分钟

# 收敛阈值
CONVERGE_THRESHOLD = 0.08   # 均值低于此值
STABLE_DELTA = 0.03         # 连续3次变化 < 3%
WINDOW = 50                 # 移动平均窗口

history = []  # 记录每次检查的均值


def parse_losses():
    losses = []
    with open(LOG_FILE) as f:
        for line in f:
            m = re.search(r'Step (\d+)/\d+ - Loss: ([\d.]+)', line)
            if m:
                losses.append((int(m.group(1)), float(m.group(2))))
    return losses


def moving_avg(losses, window):
    if len(losses) < window:
        return sum(l for _, l in losses) / len(losses)
    return sum(l for _, l in losses[-window:]) / window


def get_train_pids():
    result = subprocess.run(
        ["pgrep", "-f", "train.py"],
        capture_output=True, text=True
    )
    return [int(p) for p in result.stdout.strip().split() if p]


def stop_training_gracefully():
    """发送 SIGTERM，等模型保存完再退出"""
    pids = get_train_pids()
    if not pids:
        log("训练进程已不存在")
        return False
    log(f"发送 SIGTERM 到训练进程 {pids}，等待优雅退出...")
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    # 等待进程退出（最多等5分钟）
    for _ in range(60):
        time.sleep(5)
        if not get_train_pids():
            log("✅ 训练进程已正常退出")
            return True
    # 超时则强制 kill
    log("⚠️ 超时，强制 kill 训练进程")
    for pid in get_train_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return True


def get_latest_checkpoint():
    ckpt_dir = Path(CHECKPOINT_DIR)
    if not ckpt_dir.exists():
        return None
    ckpts = sorted(ckpt_dir.glob("lora_weights_step_*.safetensors"))
    return ckpts[-1] if ckpts else None


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(MONITOR_LOG, "a") as f:
        f.write(line + "\n")


log("=" * 60)
log("=== Loss 监控启动 ===")
log(f"收敛条件: 移动均值(w={WINDOW}) < {CONVERGE_THRESHOLD}, 连续3次变化 < {STABLE_DELTA*100:.0f}%")
log(f"检查间隔: {CHECK_INTERVAL//60} 分钟")
log("=" * 60)

while True:
    time.sleep(CHECK_INTERVAL)

    # 检查训练进程是否还在
    pids = get_train_pids()
    if not pids:
        log("⚠️ 训练进程已不存在，监控退出")
        break

    try:
        losses = parse_losses()
    except Exception as e:
        log(f"⚠️ 读取日志失败: {e}")
        continue

    if len(losses) < 10:
        log(f"数据不足 ({len(losses)}条)，继续等待...")
        continue

    avg = moving_avg(losses, WINDOW)
    latest_step = losses[-1][0]
    history.append((latest_step, avg))

    recent_raw = [f"{l:.4f}" for _, l in losses[-5:]]
    log(f"step={latest_step} | 移动均值(w={WINDOW})={avg:.4f} | 最近5条={recent_raw}")

    # ============================================================
    # 判断是否过拟合（均值连续3次上升）
    # ============================================================
    if len(history) >= 3:
        last3_avg = [h[1] for h in history[-3:]]
        if last3_avg[0] < last3_avg[1] < last3_avg[2]:
            log(f"⚠️ 【警告：可能过拟合】loss连续3次上升: {[f'{v:.4f}' for v in last3_avg]}")
            ckpt = get_latest_checkpoint()
            log(f"   建议使用上一个checkpoint: {ckpt}")

    # ============================================================
    # 判断是否收敛 → 自动停止
    # ============================================================
    if avg < CONVERGE_THRESHOLD and len(history) >= 3:
        last3_avg = [h[1] for h in history[-3:]]
        changes = [
            abs(last3_avg[i] - last3_avg[i-1]) / last3_avg[i-1]
            for i in range(1, 3)
        ]
        if all(c < STABLE_DELTA for c in changes):
            log("=" * 60)
            log(f"🎉 【收敛！准备停止训练】")
            log(f"   当前 step={latest_step}, 移动均值={avg:.4f}")
            log(f"   最近3次均值变化: {[f'{c*100:.1f}%' for c in changes]}")

            # 停止训练
            stopped = stop_training_gracefully()

            # 确认最终 checkpoint
            ckpt = get_latest_checkpoint()
            if ckpt:
                import os
                size_mb = os.path.getsize(ckpt) / 1024 / 1024
                log(f"✅ 最终权重已保存: {ckpt} ({size_mb:.1f} MB)")
            else:
                log("⚠️ 未找到 checkpoint 文件，请手动检查")

            log("=" * 60)
            log("监控任务完成，退出")
            break

    # 正常进展日志
    if len(history) >= 2:
        prev_avg = history[-2][1]
        delta = (avg - prev_avg) / prev_avg * 100
        trend = "↓下降" if delta < 0 else "↑上升"
        log(f"   趋势: {trend} {abs(delta):.1f}% (上次={prev_avg:.4f} → 本次={avg:.4f})")
