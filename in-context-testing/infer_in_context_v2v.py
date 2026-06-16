#!/usr/bin/env python3
"""
In-Context V2V 推理脚本 (v2)
基于 hdr_ic_lora.py 的底层 API 实现，绕过 InContextV2VPipeline 的兼容性问题

用法:
    CUDA_VISIBLE_DEVICES=3 python infer_in_context_v2v.py \
        --reference-video /path/to/source.mp4 \
        --prompt "[编辑指令] ..." \
        --output output.mp4 \
        --lora /path/to/lora_weights.safetensors
"""

import argparse
import os
import sys

sys.path.insert(0, '/nvmedata/workspace2/users/hxh/LTX-2/packages/ltx-pipelines/src')
sys.path.insert(0, '/nvmedata/workspace2/users/hxh/LTX-2/packages/ltx-core/src')

import torch
# 禁用 cuDNN 绕过 torch 2.6.0 的 CUDNN_STATUS_NOT_INITIALIZED bug
torch.backends.cudnn.enabled = False
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.conditioning import VideoConditionByReferenceLatent
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig
from ltx_pipelines.utils.blocks import (
    DiffusionStage,
    ImageConditioner,
    PromptEncoder,
    VideoDecoder,
    VideoUpsampler,
)
from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_pipelines.utils.helpers import get_device
from ltx_pipelines.utils.media_io import encode_video, decode_video_by_frame, video_preprocess
from ltx_pipelines.utils.types import ModalitySpec, OffloadMode

MODEL_PATH     = "/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-22b-distilled-1.1.safetensors"
UPSAMPLER_PATH = "/nvmedata/workspace2/share_model/LTX-2.3/ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
GEMMA_PATH     = "/nvmedata/workspace2/share_model/gemma-3-12b-it-qat-q4_0-unquantized"
DEFAULT_CKPT   = "/mnt/highspeed/hxh/ltx2_in_context_v2v_lr2e4_outputs/checkpoints/lora_weights_step_04500.safetensors"
DEFAULT_NEG    = "worst quality, inconsistent motion, blurry, jittery, distorted"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--reference-video", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--output", default="output_v2v.mp4")
    p.add_argument("--lora", default=DEFAULT_CKPT)
    p.add_argument("--lora-strength", type=float, default=1.0)
    p.add_argument("--height", type=int, default=544)
    p.add_argument("--width", type=int, default=608)
    p.add_argument("--num-frames", type=int, default=97)
    p.add_argument("--frame-rate", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--negative-prompt", default=DEFAULT_NEG)
    p.add_argument("--ref-strength", type=float, default=1.0)
    p.add_argument("--gpu", type=int, default=3)
    p.add_argument("--skip-stage2", action="store_true")
    return p.parse_args()


def _quant():
    """延迟导入 QuantizationPolicy，避免循环导入"""
    from ltx_core.quantization.policy import QuantizationPolicy  # noqa
    return QuantizationPolicy.fp8_cast()


def main():
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    print(f"=== In-Context V2V 推理 ===")
    print(f"参考视频 : {args.reference_video}")
    print(f"编辑指令 : {args.prompt[:80]}...")
    print(f"LoRA     : {args.lora}  (strength={args.lora_strength})")
    print(f"输出     : {args.output}  ({args.width}x{args.height}, {args.num_frames}f)")
    print(f"GPU      : cuda:{args.gpu}")
    print()

    # LoRA
    loras = ()
    if args.lora and os.path.exists(args.lora):
        loras = (LoraPathStrengthAndSDOps(args.lora, args.lora_strength, LTXV_LORA_COMFY_RENAMING_MAP),)
        print(f"LoRA 已加载: {os.path.basename(args.lora)}")
    else:
        print(f"⚠️  未找到 LoRA，使用原始模型")

    # --- 1. 编码文本 ---
    print("\n[1/5] 编码文本 prompt...")
    # Gemma 先放 CPU，编码完立即释放，再加载 LTX 22B
    prompt_encoder = PromptEncoder(
        MODEL_PATH, GEMMA_PATH, dtype, torch.device("cpu"),
        offload_mode=OffloadMode.NONE,
    )
    (ctx_p,) = prompt_encoder(prompts=[args.prompt])
    # 先保存到 CPU，避免占用 GPU 显存
    video_context = ctx_p.video_encoding.to("cpu")
    audio_context = ctx_p.audio_encoding
    print(f"  text encoding OK, video_context shape: {video_context.shape}")
    del prompt_encoder, ctx_p
    torch.cuda.empty_cache()
    import gc; gc.collect()
    print(f"  GPU memory after Gemma: {torch.cuda.memory_allocated(device)/1024**3:.1f} GB")

    # --- 2. 编码参考视频 ---
    print("[2/5] 编码参考视频...")
    # Stage 1 分辨率 = 全分辨率的一半，对齐到 32 的倍数
    # Stage 2 全分辨率也要对齐到 32 的倍数
    align = 32
    full_h = (args.height // align) * align
    full_w = (args.width // align) * align
    s1_h = (full_h // 2 // align) * align if (full_h // 2) % align != 0 else full_h // 2
    s1_w = (full_w // 2 // align) * align if (full_w // 2) % align != 0 else full_w // 2
    print(f"Stage1: {s1_w}x{s1_h}  Stage2: {full_w}x{full_h}")

    image_conditioner = ImageConditioner(MODEL_PATH, dtype, device)

    def create_conditionings(encoder):
        frame_gen = decode_video_by_frame(
            path=args.reference_video,
            frame_cap=args.num_frames,
            device=device,
        )
        video_tensor = video_preprocess(frame_gen, s1_h, s1_w, dtype, device)
        encoded = encoder(video_tensor)
        ref_cond = VideoConditionByReferenceLatent(
            latent=encoded,
            strength=args.ref_strength,
            downscale_factor=1,
        )
        return [ref_cond]

    stage_1_conditionings = image_conditioner(create_conditionings)

    # --- 3. Stage 1: 半分辨率生成 ---
    print("[3/5] Stage 1 扩散 (半分辨率)...")
    # 把 text context 移回 GPU
    video_context = video_context.to(device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    noiser = GaussianNoiser(generator=generator)
    sigmas = torch.tensor(DISTILLED_SIGMA_VALUES, device=device)

    stage_1 = DiffusionStage(
        checkpoint_path=MODEL_PATH,
        dtype=dtype,
        device=device,
        loras=loras,
        offload_mode=OffloadMode.CPU,
    )

    video_state, audio_state = stage_1(
        denoiser=SimpleDenoiser(video_context, None),
        sigmas=sigmas,
        noiser=noiser,
        width=s1_w,
        height=s1_h,
        frames=args.num_frames,
        fps=args.frame_rate,
        video=ModalitySpec(
            context=video_context,
            conditionings=stage_1_conditionings,
        ),
    )
    del stage_1
    torch.cuda.empty_cache()

    if args.skip_stage2:
        print("[4/5] 跳过 Stage 2，直接解码...")
        video_decoder = VideoDecoder(MODEL_PATH, dtype, device)
        frames = list(video_decoder(video_state.latent, output_dtype=torch.uint8))
        video = torch.cat(frames, dim=0)
    else:
        # --- 4. Stage 2: 上采样 ---
        print("[4/5] Stage 2 上采样...")
        upsampler = VideoUpsampler(MODEL_PATH, UPSAMPLER_PATH, dtype, device)
        upscaled_latent = upsampler(video_state.latent[:1])
        del upsampler
        torch.cuda.empty_cache()

        stage_2 = DiffusionStage(
            checkpoint_path=UPSAMPLER_PATH,
            dtype=dtype,
            device=device,
            loras=(),
            offload_mode=OffloadMode.NONE,
            quantization=_quant(),
        )

        from ltx_pipelines.utils.constants import STAGE_2_DISTILLED_SIGMA_VALUES
        s2_sigmas = torch.tensor(STAGE_2_DISTILLED_SIGMA_VALUES[0], device=device)

        video_state_2, _ = stage_2(
            denoiser=SimpleDenoiser(video_context, None),
            sigmas=s2_sigmas,
            noiser=noiser,
            width=full_w,
            height=full_h,
            frames=args.num_frames,
            fps=args.frame_rate,
            video=ModalitySpec(
                context=video_context,
                conditionings=[],
            ),
            latent=upscaled_latent,
        )
        del stage_2
        torch.cuda.empty_cache()

        print("[5/5] 解码视频...")
        video_decoder = VideoDecoder(MODEL_PATH, dtype, device)
        frames = list(video_decoder(video_state_2.latent, output_dtype=torch.uint8))
        video = torch.cat(frames, dim=0)

    # --- 5. 保存 ---
    print(f"\n保存到: {args.output}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    encode_video(video=video, fps=args.frame_rate, audio=None, output_path=args.output, video_chunks_number=1)
    print("✅ 完成！")


if __name__ == "__main__":
    main()
