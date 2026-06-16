"""In-context V2V inference pipeline.

Universal video-to-video editing pipeline inspired by WorldWander.
Supports both text-guided and image-guided editing without per-task LoRA switching.

Usage:
    python -m ltx_pipelines.in_context_v2v \
        --checkpoint <model_path> \
        --prompt "Apply anime style to this video" \
        --video-conditioning <reference_video.mp4>,1.0 \
        --height 704 --width 1280 --num-frames 49
"""

import logging
from collections.abc import Iterator

import torch
from einops import rearrange

from ltx_core.components.noisers import GaussianNoiser
from ltx_core.conditioning import (
    ConditioningItem,
    ConditioningItemAttentionStrengthWrapper,
    VideoConditionByReferenceLatent,
)
from ltx_core.loader import LoraPathStrengthAndSDOps
from ltx_core.loader.registry import Registry
from ltx_core.model.video_vae import TilingConfig, VideoEncoder, get_video_chunks_number
from ltx_core.quantization import QuantizationPolicy
from ltx_core.types import Audio, VideoLatentShape, VideoPixelShape
from ltx_pipelines.utils.args import (
    ImageConditioningInput,
    VideoConditioningAction,
    VideoMaskConditioningAction,
    default_2_stage_distilled_arg_parser,
    detect_checkpoint_path,
)
from ltx_pipelines.utils.blocks import (
    AudioDecoder,
    DiffusionStage,
    ImageConditioner,
    PromptEncoder,
    VideoDecoder,
    VideoUpsampler,
)
from ltx_pipelines.utils.constants import (
    DISTILLED_SIGMAS,
    STAGE_2_DISTILLED_SIGMAS,
    detect_params,
)
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_pipelines.utils.helpers import assert_resolution, combined_image_conditionings, get_device
from ltx_pipelines.utils.media_io import decode_video_by_frame, encode_video, video_preprocess
from ltx_pipelines.utils.types import ModalitySpec, OffloadMode


class InContextV2VPipeline:
    """Universal In-Context Video-to-Video editing pipeline.

    Key differences from ICLoraPipeline:
    - No per-task LoRA switching: one model handles all editing types
    - Text prompt controls the editing intent
    - Reference video/image provides visual conditioning
    - Both text-only and text+image editing supported
    - Optional LoRA for fine-tuning, but not required

    Two-stage pipeline:
        Stage 1: Generate at half resolution (with optional LoRA)
        Stage 2: Upsample 2x and refine (distilled, no LoRA)
    """

    def __init__(
        self,
        distilled_checkpoint_path: str,
        spatial_upsampler_path: str,
        gemma_root: str,
        loras: list[LoraPathStrengthAndSDOps] | None = None,
        device: torch.device | None = None,
        quantization: QuantizationPolicy | None = None,
        registry: Registry | None = None,
        torch_compile: bool = False,
        offload_mode: OffloadMode = OffloadMode.NONE,
        reference_downscale_factor: int = 1,
    ):
        self.device = device or get_device()
        self.dtype = torch.bfloat16
        self.reference_downscale_factor = reference_downscale_factor

        self.prompt_encoder = PromptEncoder(
            distilled_checkpoint_path,
            gemma_root,
            self.dtype,
            self.device,
            registry=registry,
            offload_mode=offload_mode,
        )

        self.image_conditioner = ImageConditioner(
            distilled_checkpoint_path, self.dtype, self.device, registry=registry
        )

        loras = loras or []

        # Stage 1: main generation (with optional LoRA)
        self.stage_1 = DiffusionStage(
            checkpoint_path=distilled_checkpoint_path,
            denoiser=SimpleDenoiser(sigmas=DISTILLED_SIGMAS),
            dtype=self.dtype,
            device=self.device,
            loras=tuple(loras),
            quantization=quantization,
            registry=registry,
            torch_compile=torch_compile,
            offload_mode=offload_mode,
        )

        # Stage 2: upsampling + refinement (no LoRA)
        self.stage_2 = DiffusionStage(
            checkpoint_path=spatial_upsampler_path,
            denoiser=SimpleDenoiser(sigmas=STAGE_2_DISTILLED_SIGMAS),
            dtype=self.dtype,
            device=self.device,
            loras=(),
            quantization=quantization,
            registry=registry,
            torch_compile=torch_compile,
            offload_mode=offload_mode,
        )

        self.video_decoder = VideoDecoder(
            distilled_checkpoint_path, self.dtype, self.device, registry=registry
        )

        self.audio_decoder = AudioDecoder(
            distilled_checkpoint_path, self.dtype, self.device, registry=registry
        )

        self.upsampler = VideoUpsampler(
            spatial_upsampler_path, self.dtype, self.device,
            quantization=quantization, registry=registry
        )

    @torch.inference_mode()
    def __call__(
        self,
        prompt: str,
        negative_prompt: str,
        images: list[ImageConditioningInput],
        video_conditioning: list[tuple[str, float]],
        height: int,
        width: int,
        num_frames: int,
        frame_rate: int = 24,
        seed: int = 171198,
        tiling_config: TilingConfig | None = None,
        conditioning_attention_strength: float = 1.0,
        skip_stage_2: bool = False,
        conditioning_attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Audio | None]:
        """Generate edited video from reference video and text prompt.

        Args:
            prompt: Text description of the desired edit / transformation.
            negative_prompt: Negative prompt for guidance.
            images: Image conditioning inputs (path, frame_idx, strength).
            video_conditioning: Reference video(s) as (path, strength) tuples.
            height: Output video height in pixels.
            width: Output video width in pixels.
            num_frames: Number of output frames.
            frame_rate: Output frame rate.
            seed: Random seed.
            tiling_config: Optional VAE tiling configuration.
            conditioning_attention_strength: How strongly the reference video
                influences the output. 0.0 = ignore, 1.0 = full influence.
            skip_stage_2: If True, skip the upsampling stage.
            conditioning_attention_mask: Optional pixel-space attention mask.

        Returns:
            Tuple of (video_tensor, optional_audio).
        """
        if not (0.0 <= conditioning_attention_strength <= 1.0):
            raise ValueError(
                f"conditioning_attention_strength must be in [0.0, 1.0], got {conditioning_attention_strength}"
            )

        assert_resolution(height=height, width=width)
        torch.manual_seed(seed)

        # Encode text prompt
        video_context = self.prompt_encoder(
            prompt=prompt,
            negative_prompt=negative_prompt,
            enhance_prompt_image=images[0][0] if len(images) > 0 else None,
        )

        # Determine output shapes
        params = detect_params(self.stage_1.model)

        # Stage 1 at half resolution
        stage_1_shape = VideoPixelShape(
            width=width // 2,
            height=height // 2,
            num_frames=num_frames,
        )

        # Encode conditionings using the video encoder
        stage_1_conditionings = self.image_conditioner(
            lambda enc: self._create_conditionings(
                images=images,
                video_conditioning=video_conditioning,
                height=stage_1_shape.height,
                width=stage_1_shape.width,
                num_frames=num_frames,
                video_encoder=enc,
                conditioning_attention_strength=conditioning_attention_strength,
                conditioning_attention_mask=conditioning_attention_mask,
            ),
        )

        # Stage 1: generate at half resolution
        stage_1_latent, audio = self.stage_1(
            context=video_context,
            target_shape=stage_1_shape,
            frame_rate=frame_rate,
            conditionings=stage_1_conditionings,
            tiling_config=tiling_config,
            modality_specs=[ModalitySpec.VIDEO, ModalitySpec.AUDIO],
        )

        if skip_stage_2:
            video = self.video_decoder(
                stage_1_latent, tiling_config=tiling_config, target_shape=stage_1_shape
            )
            decoded_audio = self.audio_decoder(audio)
            return video, decoded_audio

        # Stage 2: upsample and refine
        stage_2_shape = VideoPixelShape(
            width=width,
            height=height,
            num_frames=num_frames,
        )

        stage_2_latent = self.upsampler(stage_1_latent, stage_2_shape)

        stage_2_conditionings = self.image_conditioner(
            lambda enc: combined_image_conditionings(
                images=images,
                height=stage_2_shape.height,
                width=stage_2_shape.width,
                video_encoder=enc,
                dtype=self.dtype,
                device=self.device,
            ),
        )

        stage_2_latent, _ = self.stage_2(
            context=video_context,
            target_shape=stage_2_shape,
            frame_rate=frame_rate,
            conditionings=stage_2_conditionings,
            latent=stage_2_latent,
            tiling_config=tiling_config,
            modality_specs=[ModalitySpec.VIDEO],
        )

        video = self.video_decoder(
            stage_2_latent, tiling_config=tiling_config, target_shape=stage_2_shape
        )
        decoded_audio = self.audio_decoder(audio)

        return video, decoded_audio

    def _create_conditionings(
        self,
        images: list[ImageConditioningInput],
        video_conditioning: list[tuple[str, float]],
        height: int,
        width: int,
        num_frames: int,
        video_encoder: VideoEncoder,
        conditioning_attention_strength: float = 1.0,
        conditioning_attention_mask: torch.Tensor | None = None,
    ) -> list[ConditioningItem]:
        """Create conditioning items for video generation.

        Same structure as ICLoraPipeline but without LoRA-specific logic.
        """
        conditionings = combined_image_conditionings(
            images=images,
            height=height,
            width=width,
            video_encoder=video_encoder,
            dtype=self.dtype,
            device=self.device,
        )

        # Calculate scaled dimensions for reference video conditioning
        scale = self.reference_downscale_factor
        if scale != 1 and (height % scale != 0 or width % scale != 0):
            raise ValueError(
                f"Output dimensions ({height}x{width}) must be divisible by "
                f"reference_downscale_factor ({scale})"
            )
        ref_height = height // scale
        ref_width = width // scale

        for video_path, strength in video_conditioning:
            frame_gen = decode_video_by_frame(
                path=video_path, frame_cap=num_frames, device=self.device
            )
            video = video_preprocess(frame_gen, ref_height, ref_width, self.dtype, self.device)
            encoded_video = video_encoder(video)
            reference_video_shape = VideoLatentShape.from_torch_shape(encoded_video.shape)

            # Build attention mask for conditioning
            if conditioning_attention_mask is not None:
                latent_mask = self._downsample_mask_to_latent(
                    mask=conditioning_attention_mask,
                    target_latent_shape=reference_video_shape,
                )
                attn_mask = latent_mask * conditioning_attention_strength
            elif conditioning_attention_strength < 1.0:
                attn_mask = conditioning_attention_strength
            else:
                attn_mask = None

            ref_cond = VideoConditionByReferenceLatent(
                latent=encoded_video,
                strength=strength,
                downscale_factor=scale,
            )

            if attn_mask is not None:
                ref_cond = ConditioningItemAttentionStrengthWrapper(
                    item=ref_cond,
                    attention_mask=attn_mask,
                )

            conditionings.append(ref_cond)

        return conditionings

    @staticmethod
    def _downsample_mask_to_latent(
        mask: torch.Tensor,
        target_latent_shape: VideoLatentShape,
    ) -> torch.Tensor:
        """Downsample a pixel-space mask to latent-space dimensions."""
        import torch.nn.functional as F
        # mask shape: (B, 1, F_pixel, H_pixel, W_pixel)
        # target: (B, 1, F_latent, H_latent, W_latent)
        target_size = (
            target_latent_shape.frames,
            target_latent_shape.height,
            target_latent_shape.width,
        )
        downsampled = F.interpolate(
            mask.float(),
            size=target_size,
            mode="trilinear",
            align_corners=False,
        )
        return downsampled


def main():
    """CLI entry point for in-context V2V inference."""
    args = default_2_stage_distilled_arg_parser().parse_args()
    checkpoint_path = detect_checkpoint_path(args.ckpt_dir)

    # Determine reference downscale factor
    # For universal V2V, default to 1 (same resolution) unless specified
    reference_downscale_factor = getattr(args, "reference_downscale_factor", 1)

    # Optional LoRA loading (not required for universal V2V)
    loras = []
    if hasattr(args, "loras") and args.loras:
        loras = args.loras

    pipeline = InContextV2VPipeline(
        distilled_checkpoint_path=checkpoint_path,
        spatial_upsampler_path=args.spatial_upsampler_ckpt,
        gemma_root=args.gemma_root,
        loras=loras,
        quantization=QuantizationPolicy.from_args(args),
        offload_mode=OffloadMode.from_str(args.offload_mode),
        reference_downscale_factor=reference_downscale_factor,
    )

    video_conditioning: list[tuple[str, float]] = []
    if args.video_conditioning:
        for vc in args.video_conditioning:
            if isinstance(vc, VideoConditioningAction):
                video_conditioning.append((vc.path, vc.strength))
            elif isinstance(vc, tuple):
                video_conditioning.append(vc)
            else:
                video_conditioning.append((str(vc), 1.0))

    # Handle attention mask
    conditioning_attention_mask = None
    if hasattr(args, "video_mask_conditioning") and args.video_mask_conditioning:
        conditioning_attention_mask = _load_mask_video(
            mask_path=args.video_mask_conditioning.path,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
        )

    conditioning_attention_strength = getattr(args, "conditioning_attention_strength", 1.0)

    tiling_config = TilingConfig() if getattr(args, "enable_tiling", False) else None
    video_chunks_number = None
    if tiling_config:
        video_chunks_number = get_video_chunks_number(
            pixel_shape=VideoPixelShape(
                width=args.width, height=args.height, num_frames=args.num_frames
            ),
            tiling_config=tiling_config,
        )

    video, audio = pipeline(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        images=args.images or [],
        video_conditioning=video_conditioning,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        frame_rate=args.frame_rate,
        seed=args.seed,
        tiling_config=tiling_config,
        conditioning_attention_strength=conditioning_attention_strength,
        skip_stage_2=getattr(args, "skip_stage_2", False),
        conditioning_attention_mask=conditioning_attention_mask,
    )

    encode_video(
        video=video,
        fps=args.frame_rate,
        audio=audio,
        output_path=args.output_path,
        video_chunks_number=video_chunks_number,
    )


def _load_mask_video(
    mask_path: str,
    height: int,
    width: int,
    num_frames: int,
) -> torch.Tensor:
    """Load a mask video and return a pixel-space tensor of shape (1, 1, F, H, W)."""
    device = get_device()
    frame_gen = decode_video_by_frame(path=mask_path, frame_cap=num_frames, device=device)
    mask_video = video_preprocess(frame_gen, height, width, torch.bfloat16, device)
    mask = mask_video.mean(dim=1, keepdim=True)
    mask = (mask + 1.0) / 2.0
    return mask.clamp(0.0, 1.0)


if __name__ == "__main__":
    main()
