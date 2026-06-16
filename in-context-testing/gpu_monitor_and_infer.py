#!/usr/bin/env python3
"""监控 GPU 3-7，一旦有足够空闲（>60GB）就自动跑方案A推理"""
import subprocess, time, os, sys
from datetime import datetime

REQUIRED_FREE_MB = 62000  # 需要 62GB 空闲
OUR_GPUS = [3, 4, 5, 6, 7]
LOG = "/nvmedata/workspace2/users/hxh/LTX-2/in-context-V2V-testing/gpu_monitor.log"

def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)
    with open(LOG, "a") as f:
        f.write(f"[{ts}] {msg}\n")

def get_free_mb(gpu_id):
    r = subprocess.run(
        ["nvidia-smi", f"--id={gpu_id}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True
    )
    try:
        return int(r.stdout.strip())
    except:
        return 0

def run_inference(gpu_id):
    log(f"🚀 GPU {gpu_id} 空闲！开始推理...")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env["USE_GPU"] = str(gpu_id)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    # 修改 run_schemeA.py 里的 gpu 参数
    script = "/nvmedata/workspace2/users/hxh/LTX-2/run_schemeA.py"
    content = open(script).read()
    # 更新 gpu 参数
    import re
    content2 = re.sub(r'"--gpu", "\d+"', f'"--gpu", "{gpu_id}"', content)
    open(script, "w").write(content2)
    
    python = "/nvmedata/workspace2/conda_data/envs/LTX2_hxh/bin/python3"
    result = subprocess.run(
        [python, "-u", script],
        env=env,
        capture_output=True, text=True,
        timeout=7200
    )
    log(f"推理结束 exit={result.returncode}")
    # 打印最后几行
    for line in (result.stdout + result.stderr).strip().split("\n")[-10:]:
        log(f"  {line}")
    return result.returncode == 0

log("=== GPU 监控启动，等待 GPU 3-7 空闲 ===")
log(f"需要空闲显存: {REQUIRED_FREE_MB/1024:.0f} GB")

while True:
    status = []
    for gpu in OUR_GPUS:
        free = get_free_mb(gpu)
        status.append(f"GPU{gpu}:{free//1024}GB")
        if free >= REQUIRED_FREE_MB:
            log(f"✅ GPU {gpu} 有 {free//1024}GB 空闲，满足条件！")
            success = run_inference(gpu)
            if success:
                log("🎉 推理完成！")
                sys.exit(0)
            else:
                log("❌ 推理失败，继续等待...")
    
    log(f"等待中... {' | '.join(status)}")
    time.sleep(60)  # 每60秒检查一次
