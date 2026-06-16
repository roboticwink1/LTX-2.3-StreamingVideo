"""
LTX-2.3 推理示例脚本
使用 DistilledPipeline（最快推理方式）

使用方法:
  cd /nvmedata/workspace2/users/hxh/LTX-2
  source setup_env.sh
  CUDA_VISIBLE_DEVICES=0 python run_demo.py
"""
import os
import torch

# 模型路径（从环境变量读取）
checkpoint_path = os.environ.get("LTX_CHECKPOINT", "/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors")
spatial_upsampler_path = os.environ.get("LTX_SPATIAL_UPSAMPLER", "/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors")
gemma_root = os.environ.get("LTX_GEMMA_ROOT", "/nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized")

print(f"Checkpoint: {checkpoint_path}")
print(f"Upsampler: {spatial_upsampler_path}")
print(f"Gemma root: {gemma_root}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB")

# 验证文件存在
for p in [checkpoint_path, spatial_upsampler_path, gemma_root]:
    if not os.path.exists(p):
        print(f"ERROR: {p} not found!")
        exit(1)

print("\nLoading DistilledPipeline...")
from ltx_pipelines.distilled import DistilledPipeline

pipeline = DistilledPipeline(
    checkpoint_path=checkpoint_path,
    distilled_lora=[],
    spatial_upsampler_path=spatial_upsampler_path,
    gemma_root=gemma_root,
    loras=[],
)

print("Pipeline loaded! Running inference...")

output_path = "output_demo.mp4"
pipeline(
    prompt="A golden retriever playing fetch on a sunny beach, waves gently rolling in the background, cinematic lighting",
    output_path=output_path,
    seed=42,
    height=512,
    width=768,
    num_frames=57,
    frame_rate=25.0,
)

print(f"\nDone! Output saved to: {os.path.abspath(output_path)}")
