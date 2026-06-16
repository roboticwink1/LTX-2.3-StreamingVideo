#!/usr/bin/env python3
"""方案A批量推理：每个视频用其训练时对应的 caption"""
import os
import subprocess

LORA = "/mnt/highspeed/hxh/ltx2_in_context_v2v_lr2e4_outputs/checkpoints/lora_weights_step_07500.safetensors"
PYTHON = "/nvmedata/workspace2/conda_data/envs/LTX2_hxh/bin/python3"
SCRIPT = "/nvmedata/workspace2/users/hxh/LTX-2/infer_in_context_v2v.py"
INPUT_DIR = "/nvmedata/workspace2/users/hxh/LTX-2/in-context-V2V-testing/processed"
OUTPUT_DIR = "/nvmedata/workspace2/users/hxh/LTX-2/in-context-V2V-testing/outputs"

VIDEOS = {
    "001_01": "[编辑指令] 添加特效：在人物头部上方添加了卡通海豚和小熊的贴图，以及蓝色虚线边框和粉色腮红特效，同时保留了人物原有的动作和表情。",
    "050_03": "[编辑指令] 添加特效：在人物头顶添加了一副橙色边框的太阳镜，镜片为深色，保持在头顶位置不随表情变化而移动。",
    "100_05": "[编辑指令] 添加特效：在人物眼睛位置叠加了两个圆形金色边框的发财字样的装饰性太阳镜，遮挡了原眼睛，其余画面保持不变。",
    "150_07": "[编辑指令] 添加特效：在人物头部添加了红色和白色相间的鹿角装饰。",
    "200_02": "[编辑指令] 添加了卡通滤镜特效，包括脸颊的爱心和波浪线、头顶的花朵装饰。",
    "250_04": "[编辑指令] 添加特效：在人物面部叠加了猫耳和小熊帽子的卡通贴纸，并在脸颊添加了白色线条装饰。",
    "300_06": "[编辑指令] 对人物面部和发型进行了古风化处理：头发造型为古代发髻并添加紫色花朵发饰，耳朵上添加紫色流苏耳坠，面部调整为古风妆容。",
    "350_08": "[编辑指令] 添加特效：在人物面部添加了猫耳和猫脸贴纸，猫耳为黑色线条加粉色花朵装饰，位置在额头两侧和脸颊。",
    "390_09": "[编辑指令] 添加特效：在人物头部添加了卡通牛角和牛粪的贴图，覆盖原视频中人物的额头和发际线区域。",
    "400_10": "[编辑指令] 添加特效：在人物头部上方添加了一副粉色的卡通太阳镜，其余画面内容保持不变。",
}

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

for vid, prompt in VIDEOS.items():
    input_path = f"{INPUT_DIR}/{vid}.mp4"
    output_path = f"{OUTPUT_DIR}/{vid}_schemeA.mp4"
    print(f"\n=== {vid} ===")
    print(f"prompt: {prompt[:50]}...")
    cmd = [
        PYTHON, "-u", SCRIPT,
        "--reference-video", input_path,
        "--prompt", prompt,
        "--output", output_path,
        "--lora", LORA,
        "--height", "1056", "--width", "608",
        "--num-frames", "49", "--frame-rate", "30",
        "--gpu", str(os.environ.get("USE_GPU", "3")), "--skip-stage2",
    ]
    if os.path.exists(output_path) and os.path.getsize(output_path) > 1000:
        print(f'跳过已完成: {vid}')
        continue
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    output = (result.stdout + result.stderr).strip()
    # 只打印最后几行
    for line in output.split("\n")[-5:]:
        print(line)
    if "完成" in output:
        print(f"✅ {vid} 成功")
    else:
        print(f"❌ {vid} 失败")

print("\n=== 全部完成 ===")
import os
for f in sorted(os.listdir(OUTPUT_DIR)):
    if "schemeA" in f:
        size = os.path.getsize(f"{OUTPUT_DIR}/{f}")
        print(f"  {f}: {size//1024}KB")
