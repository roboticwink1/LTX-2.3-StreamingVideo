# In-Context V2V 数据准备指南

## 概述

In-Context V2V 训练需要**成对的视频数据**：参考视频（编辑前）和目标视频（编辑后），
以及描述编辑意图的文本 prompt。

## 数据集结构

```
preprocessed_data_root/
├── latents/              # 目标视频的 VAE latent（编辑后的视频）
│   ├── sample_0000.pt
│   ├── sample_0001.pt
│   └── ...
├── conditions/           # 文本 prompt 的编码
│   ├── sample_0000.pt
│   ├── sample_0001.pt
│   └── ...
└── reference_latents/    # 参考视频的 VAE latent（编辑前的视频/条件视频）
    ├── sample_0000.pt
    ├── sample_0001.pt
    └── ...
```

## 文本 Prompt 设计（关键！）

与普通 T2V 训练不同，In-Context V2V 的 prompt 需要**描述编辑意图**，而不仅仅是描述画面内容。

### 好的 Prompt 示例

| 编辑类型 | Prompt |
|---------|--------|
| 风格转换 | "Convert this video to anime style" |
| 深度→视频 | "Generate a realistic video from this depth map" |
| 边缘→视频 | "Create a natural video following these edge contours" |
| 视角变换 | "Transform from first-person to third-person perspective" |
| 背景替换 | "Replace the background with a sunset beach scene" |
| 超分辨率 | "Enhance this video to high resolution with fine details" |
| 去雾/增强 | "Remove haze and enhance the contrast and colors" |

### 不好的 Prompt 示例（避免！）

- ❌ "A woman walking in a park" （只描述内容，没说编辑意图）
- ❌ "Beautiful landscape" （太笼统）

## 数据预处理脚本

使用 LTX-2 自带的预处理流程，分别对目标视频和参考视频进行 VAE 编码：

```bash
# 1. 预处理目标视频（编辑后的视频）
python -m ltx_trainer.precompute \
    --data_root /path/to/target_videos/ \
    --output_root /path/to/preprocessed_data/latents/ \
    --model_path /path/to/ltx-2-model.safetensors \
    --text_encoder_path /path/to/gemma-text-encoder

# 2. 预处理参考视频（编辑前的视频）
python -m ltx_trainer.precompute \
    --data_root /path/to/reference_videos/ \
    --output_root /path/to/preprocessed_data/reference_latents/ \
    --model_path /path/to/ltx-2-model.safetensors \
    --text_encoder_path /path/to/gemma-text-encoder
```

## 训练命令

```bash
cd /nvmedata/workspace2/users/hxh/LTX-2

# 单 GPU 训练
CUDA_VISIBLE_DEVICES=0 python -m ltx_trainer.train \
    --config packages/ltx-trainer/configs/ltx2_in_context_v2v.yaml

# 多 GPU 训练 (accelerate)
accelerate launch --config_file packages/ltx-trainer/configs/accelerate/ddp.yaml \
    -m ltx_trainer.train \
    --config packages/ltx-trainer/configs/ltx2_in_context_v2v.yaml
```

## 推理命令

```bash
python -m ltx_pipelines.in_context_v2v \
    --ckpt-dir /path/to/trained_checkpoint/ \
    --spatial-upsampler-ckpt /path/to/spatial_upsampler.safetensors \
    --gemma-root /path/to/gemma-text-encoder \
    --prompt "Convert this video to anime style" \
    --negative-prompt "worst quality, low quality, blurry" \
    --video-conditioning /path/to/reference_video.mp4,1.0 \
    --height 704 --width 1280 --num-frames 49 \
    --output-path output.mp4
```

## 与 WorldWander 的对比

| 特性 | WorldWander (Wan2) | In-Context V2V (LTX-2.3) |
|------|-------------------|--------------------------|
| 基础模型 | Wan2.2 TI2V 5B | LTX-2.3 |
| 训练框架 | PyTorch Lightning | Accelerate |
| in-context 实现 | DiT forward 中 concat | Patchify 后 token concat |
| 位置编码 | 3D RoPE (collaborative) | 3D coords (可选 collaborative) |
| 条件注入 | attention_kwargs | Modality + ConditioningItem |
| 噪声调度 | FlowMatchScheduler | Flow Matching (shifted logit normal) |
| 参考 dropping | masks_like (p=0.2) | ref_drop_p (可配置) |
| 文本 dropping | use_drop_text=True (0.1) | text_drop_p (可配置) |
| 训练目标 | v_target (velocity) | noise - latent (velocity) |
| Loss 范围 | 全序列 | 只在 target token |
