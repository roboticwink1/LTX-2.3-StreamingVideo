"""In-context Video-to-Video training strategy.

Inspired by WorldWander: a universal V2V editing model that uses in-context
conditioning without per-task LoRA weights. Both text prompts and reference
video/image conditions control the editing behaviour.

Key differences from the original video_to_video.py (IC-LoRA):
  1. No LoRA dependency: trains the full model (or LoRA) as a single universal editor
  2. Text prompt describes the *editing intent*, not just scene content
  3. Supports both text-only and text+image editing via stochastic ref dropping
  4. Collaborative position encoding (WorldWander style) as an option
"""

from typing import Any, Literal

import torch
from pydantic import Field
from torch import Tensor

from ltx_core.model.transformer.modality import Modality
from ltx_trainer import logger
from ltx_trainer.timestep_samplers import TimestepSampler
from ltx_trainer.training_strategies.base_strategy import (
    DEFAULT_FPS,
    ModelInputs,
    TrainingStrategy,
    TrainingStrategyConfigBase,
)


class InContextV2VConfig(TrainingStrategyConfigBase):
    """Configuration for in-context V2V training strategy."""

    name: Literal["in_context_v2v"] = "in_context_v2v"

    first_frame_conditioning_p: float = Field(
        default=0.1,
        description="Probability of conditioning on the first frame of the target during training",
        ge=0.0,
        le=1.0,
    )

    reference_latents_dir: str = Field(
        default="reference_latents",
        description="Directory name for latents of reference (condition) videos",
    )

    text_drop_p: float = Field(
        default=0.1,
        description="Probability of dropping text prompt for classifier-free guidance training",
        ge=0.0,
        le=1.0,
    )

    ref_drop_p: float = Field(
        default=0.1,
        description="Probability of dropping reference video condition (enables text-only editing)",
        ge=0.0,
        le=1.0,
    )

    collaborative_position_encoding: bool = Field(
        default=True,
        description=(
            "Use collaborative position encoding (WorldWander style): "
            "reference and target share the same temporal coordinate space."
        ),
    )


class InContextV2VStrategy(TrainingStrategy):
    """In-context V2V training strategy -- universal video editing.

    This strategy implements training for a universal video editor where:
    - Reference video latents (clean) are concatenated with target latents (noised)
    - Text prompts describe the editing intent (not just scene content)
    - The model learns to edit the target video guided by both text and visual reference
    - No per-task LoRA switching needed: one model handles all editing types
    - Reference dropping enables text-only editing capability

    Conditioning modes during training (stochastic per sample):
      1. text + ref video  (most common)
      2. text only         (ref dropped -> model learns text-only editing)
      3. ref only          (text dropped -> model learns example-guided editing)
      4. unconditional     (both dropped -> for CFG)
    """

    config: InContextV2VConfig
    reference_downscale_factor: int | None

    def __init__(self, config: InContextV2VConfig):
        super().__init__(config)
        self.reference_downscale_factor = None

    def get_data_sources(self) -> dict[str, str]:
        """Requires latents, conditions, and reference latents."""
        return {
            "latents": "latents",
            "conditions": "conditions",
            self.config.reference_latents_dir: "ref_latents",
        }

    def prepare_training_inputs(
        self,
        batch: dict[str, Any],
        timestep_sampler: TimestepSampler,
    ) -> ModelInputs:
        """Prepare inputs for in-context V2V training.

        Core idea (same as WorldWander):
          1. Encode reference video -> clean latent tokens
          2. Encode target video -> noised latent tokens
          3. Concatenate [ref_tokens | target_tokens] in sequence dimension
          4. Per-token timestep: ref tokens get sigma=0 (clean), target tokens get sigma=sampled
          5. Loss only on target tokens
          6. Stochastically drop ref for CFG training
        """
        # === 1. Extract latents ===
        latents = batch["latents"]
        target_latents = latents["latents"]
        ref_latents_data = batch["ref_latents"]
        ref_latents = ref_latents_data["latents"]

        num_frames = latents["num_frames"][0].item()
        height = latents["height"][0].item()
        width = latents["width"][0].item()

        ref_frames = ref_latents_data["num_frames"][0].item()
        ref_height = ref_latents_data["height"][0].item()
        ref_width = ref_latents_data["width"][0].item()

        # Infer reference downscale factor
        reference_downscale_factor = self._infer_reference_downscale_factor(
            target_height=height,
            target_width=width,
            ref_height=ref_height,
            ref_width=ref_width,
        )
        if self.reference_downscale_factor is None:
            self.reference_downscale_factor = reference_downscale_factor
        elif self.reference_downscale_factor != reference_downscale_factor:
            raise ValueError(
                f"Inconsistent reference downscale factor across batches. "
                f"First batch: {self.reference_downscale_factor}, current: {reference_downscale_factor}"
            )

        batch_size = target_latents.shape[0]
        device = target_latents.device
        dtype = target_latents.dtype

        # === 2. Patchify ===
        target_latents = self._video_patchifier.patchify(target_latents)
        ref_latents = self._video_patchifier.patchify(ref_latents)

        target_seq_len = target_latents.shape[1]
        ref_seq_len = ref_latents.shape[1]

        # === 3. Stochastic reference dropping (for CFG) ===
        # Per-sample Bernoulli: decide whether to drop the reference
        drop_ref = torch.rand(batch_size, device=device) < self.config.ref_drop_p
        # When reference is dropped, zero out the ref latents
        # Model learns: zero latent + timestep=0 = no reference available
        ref_mask = (~drop_ref).float().view(batch_size, 1, 1)  # [B, 1, 1]
        ref_latents_maybe_dropped = ref_latents * ref_mask

        # === 4. Conditioning masks ===
        # Reference tokens: always conditioning (timestep=0)
        ref_conditioning_mask = torch.ones(batch_size, ref_seq_len, dtype=torch.bool, device=device)

        # Target tokens: optionally condition first frame
        target_conditioning_mask = self._create_first_frame_conditioning_mask(
            batch_size=batch_size,
            sequence_length=target_seq_len,
            height=height,
            width=width,
            device=device,
            first_frame_conditioning_p=self.config.first_frame_conditioning_p,
        )

        conditioning_mask = torch.cat([ref_conditioning_mask, target_conditioning_mask], dim=1)

        # === 5. Noise target latents (flow matching) ===
        sigmas = timestep_sampler.sample_for(target_latents)
        noise = torch.randn_like(target_latents)
        sigmas_expanded = sigmas.view(-1, 1, 1)

        noisy_target = (1 - sigmas_expanded) * target_latents + sigmas_expanded * noise

        # First-frame conditioning: replace noisy with clean
        target_cond_expanded = target_conditioning_mask.unsqueeze(-1)
        noisy_target = torch.where(target_cond_expanded, target_latents, noisy_target)

        # Targets for loss: v = noise - latent (flow matching)
        targets = noise - target_latents

        # === 6. Concatenate [ref (clean/dropped) | target (noisy)] ===
        combined_latents = torch.cat([ref_latents_maybe_dropped, noisy_target], dim=1)

        # === 7. Per-token timesteps ===
        timesteps = self._create_per_token_timesteps(conditioning_mask, sigmas)

        # === 8. Position encoding ===
        fps_val = latents.get("fps", [DEFAULT_FPS])
        if isinstance(fps_val, Tensor):
            fps_val = fps_val[0].item()
        elif isinstance(fps_val, list):
            fps_val = fps_val[0] if fps_val else DEFAULT_FPS

        ref_positions = self._get_video_positions(
            num_frames=ref_frames,
            height=ref_height,
            width=ref_width,
            fps=fps_val,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )
        target_positions = self._get_video_positions(
            num_frames=num_frames,
            height=height,
            width=width,
            fps=fps_val,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
        )

        # Scale ref spatial coords to match target coordinate space
        if reference_downscale_factor != 1:
            ref_positions[:, 1, ...] *= reference_downscale_factor  # height
            ref_positions[:, 2, ...] *= reference_downscale_factor  # width

        if self.config.collaborative_position_encoding:
            # Collaborative position encoding (WorldWander style):
            # In WorldWander, RoPE is computed independently for condition and target
            # inside the transformer, then concatenated. In LTX-2, RoPE is computed
            # from the positions tensor coordinate values (not token indices). Since
            # ref_positions and target_positions both start from t=0 with identical
            # temporal coordinates, the resulting RoPE will naturally be aligned
            # frame-by-frame (ref frame i == target frame i in time dimension).
            # Spatial alignment is ensured above via reference_downscale_factor.
            # No additional manipulation needed -- the coordinate-based RoPE in
            # LTX-2 achieves the same effect as WorldWander split-compute-concat.
            pass
        else:
            # Non-collaborative: offset ref temporal coords so they form a prefix
            # in time, making the model see [ref_t<0 ... | target_t>=0 ...].
            max_ref_time = ref_positions[:, 0, ...].max()
            ref_positions[:, 0, ...] -= (max_ref_time + 1.0 / fps_val)

        positions = torch.cat([ref_positions, target_positions], dim=2)

        # === 9. Text prompt embeddings ===
        conditions = batch["conditions"]
        video_prompt_embeds = conditions["video_prompt_embeds"]
        prompt_attention_mask = conditions["prompt_attention_mask"]

        # === 10. Loss mask ===
        ref_loss_mask = torch.zeros(batch_size, ref_seq_len, dtype=torch.bool, device=device)
        target_loss_mask = ~target_conditioning_mask
        loss_mask = torch.cat([ref_loss_mask, target_loss_mask], dim=1)

        # === 11. Build Modality and return ===
        video_modality = Modality(
            enabled=True,
            latent=combined_latents,
            sigma=sigmas,
            timesteps=timesteps,
            positions=positions,
            context=video_prompt_embeds,
            context_mask=prompt_attention_mask,
        )

        return ModelInputs(
            video=video_modality,
            audio=None,
            video_targets=targets,
            audio_targets=None,
            video_loss_mask=loss_mask,
            audio_loss_mask=None,
            ref_seq_len=ref_seq_len,
        )

    def compute_loss(
        self,
        video_pred: Tensor,
        _audio_pred: Tensor | None,
        inputs: ModelInputs,
    ) -> Tensor:
        """Compute loss only on target portion."""
        ref_seq_len = inputs.ref_seq_len
        target_pred = video_pred[:, ref_seq_len:, :]

        target_loss_mask = inputs.video_loss_mask[:, ref_seq_len:]

        loss = (target_pred - inputs.video_targets).pow(2)
        loss_mask = target_loss_mask.unsqueeze(-1).float()
        masked = loss.mul(loss_mask)
        return masked.mean(dim=[-2, -1]) / loss_mask.mean(dim=[-2, -1]).clamp(min=1e-8)

    def get_checkpoint_metadata(self) -> dict[str, Any]:
        """Include reference_downscale_factor in checkpoint metadata."""
        metadata: dict[str, Any] = {}
        if self.reference_downscale_factor is not None:
            metadata["reference_downscale_factor"] = self.reference_downscale_factor
        return metadata

    @staticmethod
    def _infer_reference_downscale_factor(
        target_height: int,
        target_width: int,
        ref_height: int,
        ref_width: int,
    ) -> int:
        """Infer the reference downscale factor from target and reference dimensions."""
        if target_height == ref_height and target_width == ref_width:
            return 1
        if target_height % ref_height != 0 or target_width % ref_width != 0:
            raise ValueError(
                f"Target dimensions ({target_height}x{target_width}) must be exact multiples "
                f"of reference dimensions ({ref_height}x{ref_width})"
            )
        scale_h = target_height // ref_height
        scale_w = target_width // ref_width
        if scale_h != scale_w:
            raise ValueError(
                f"Reference scale must be uniform. Got height={scale_h}, width={scale_w}."
            )
        return scale_h
