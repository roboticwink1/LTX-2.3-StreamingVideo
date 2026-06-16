"""Three-stage progressive distillation training strategy.

Implements the Causal-Forcing / StreamingT2V style three-stage distillation:
  Stage 1: Bidirectional → Causal AR (attention distillation)
  Stage 2: Multi-step → Few-step (step distillation)
  Stage 3: CFG → CFG-free (guidance distillation)

Each stage uses the previous stage's converged model as the teacher,
and trains a student with one additional constraint.

Usage:
  - Configure `distillation_stage` in yaml to select which stage to run
  - Point `teacher_model_path` to the teacher checkpoint
  - The same code handles all three stages; the difference is config + mask logic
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


# ---------------------------------------------------------------------------
# Distilled sigma schedules (from LTX-2 distilled.py)
# Used in Stage 2 for few-step denoising
# ---------------------------------------------------------------------------
DISTILLED_8_STEP_SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]
DISTILLED_16_STEP_SIGMAS = [
    1.0, 0.996875, 0.99375, 0.990625, 0.9875, 0.984375, 0.98125, 0.978125,
    0.975, 0.9625, 0.94375, 0.909375, 0.846875, 0.725, 0.578125, 0.421875, 0.0,
]


class CausalDistillationConfig(TrainingStrategyConfigBase):
    """Configuration for three-stage progressive distillation."""

    name: Literal["causal_distillation"] = "causal_distillation"

    # === Stage Selection ===
    distillation_stage: int = Field(
        default=1,
        description="Which distillation stage to run: 1=attention, 2=step, 3=cfg-free",
        ge=1,
        le=3,
    )

    # === Teacher Configuration ===
    teacher_model_path: str = Field(
        default="",
        description="Path to teacher model checkpoint. Stage 1: bidirectional model; "
        "Stage 2: causal model from stage 1; Stage 3: few-step causal model from stage 2",
    )

    # === In-Context V2V Configuration (inherited from teacher) ===
    reference_latents_dir: str = Field(
        default="reference_latents",
        description="Directory name for reference video latents",
    )

    collaborative_position_encoding: bool = Field(
        default=True,
        description="Use collaborative position encoding (WorldWander style)",
    )

    first_frame_conditioning_p: float = Field(
        default=0.1,
        description="Probability of conditioning on the first frame of target",
        ge=0.0,
        le=1.0,
    )

    # === Stage 1: Attention Distillation ===
    causal_mask_type: str = Field(
        default="chunk_causal",
        description=(
            "Type of causal mask for student in stage 1. "
            "'full_causal': strict token-level causal; "
            "'chunk_causal': chunk-level causal (ref fully visible, target chunk-wise causal); "
            "'frame_causal': frame-level causal (each frame can see all previous frames)"
        ),
    )

    chunk_size: int = Field(
        default=-1,
        description="Chunk size for chunk_causal mask (in number of frames). -1 = frame-level",
    )

    # === Stage 2: Step Distillation ===
    num_student_steps: int = Field(
        default=8,
        description="Number of denoising steps for student in stage 2 (8 or 16)",
    )

    num_teacher_steps: int = Field(
        default=50,
        description="Number of denoising steps for teacher in stage 2",
    )

    # === Stage 3: CFG-free Distillation ===
    teacher_cfg_scale: float = Field(
        default=3.0,
        description="CFG scale used by teacher in stage 3",
    )

    # === Loss Configuration ===
    loss_type: str = Field(
        default="mse",
        description="Loss type: 'mse' for output-level, 'feature' for feature-level + output",
    )

    feature_loss_weight: float = Field(
        default=0.1,
        description="Weight for feature-level distillation loss (when loss_type='feature')",
    )

    output_loss_weight: float = Field(
        default=1.0,
        description="Weight for output-level distillation loss",
    )

    # === Dropout (for student during training) ===
    text_drop_p: float = Field(
        default=0.0,
        description="Probability of dropping text prompt (stage 1&2: keep 0; stage 3: set >0 for robustness)",
        ge=0.0,
        le=1.0,
    )

    ref_drop_p: float = Field(
        default=0.0,
        description="Probability of dropping reference (stage 1&2: keep 0; stage 3: usually 0)",
        ge=0.0,
        le=1.0,
    )


class CausalDistillationStrategy(TrainingStrategy):
    """Three-stage progressive distillation training strategy.

    This strategy handles all three distillation stages through configuration:

    Stage 1 (Attention Distillation):
      - Teacher: bidirectional forward (full attention)
      - Student: causal forward (causal mask)
      - Loss: MSE between teacher and student velocity predictions
      - Both use the same number of denoising steps and same noise

    Stage 2 (Step Distillation):
      - Teacher: causal model, multi-step denoising (e.g., 50 steps)
      - Student: same causal model, few-step denoising (e.g., 8 steps)
      - Loss: MSE between teacher multi-step output and student single-step prediction
      - Progressive distillation: teacher does N steps, student matches in 1 step

    Stage 3 (CFG-free Distillation):
      - Teacher: causal few-step model WITH CFG (cfg_scale > 1)
      - Student: same model WITHOUT CFG (cfg_scale = 1)
      - Loss: MSE between teacher (w/ CFG) and student (w/o CFG) outputs
      - Internalizes guidance into the model
    """

    def __init__(self, config: CausalDistillationConfig):
        super().__init__(config)
        self.config: CausalDistillationConfig = config
        self.reference_downscale_factor: int | None = None

        # Build student sigma schedule for stage 2
        if config.distillation_stage == 2:
            if config.num_student_steps == 8:
                self._student_sigmas = torch.tensor(DISTILLED_8_STEP_SIGMAS)
            elif config.num_student_steps == 16:
                self._student_sigmas = torch.tensor(DISTILLED_16_STEP_SIGMAS)
            else:
                # Linear schedule as fallback
                self._student_sigmas = torch.linspace(1.0, 0.0, config.num_student_steps + 1)

        logger.info(
            f"\U0001f3af CausalDistillationStrategy initialized: stage={config.distillation_stage}, "
            f"causal_mask={config.causal_mask_type}, loss={config.loss_type}"
        )

    # =========================================================================
    # Data Sources
    # =========================================================================

    def get_data_sources(self) -> dict[str, str]:
        """Requires latents, conditions, and reference latents (same as in_context_v2v)."""
        return {
            "latents": "latents",
            "conditions": "conditions",
            self.config.reference_latents_dir: "reference_latents",
        }

    # =========================================================================
    # Causal Mask Generation
    # =========================================================================

    def _build_causal_mask(
        self,
        ref_seq_len: int,
        target_seq_len: int,
        height: int,
        width: int,
        num_frames: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Build the causal attention mask for the student model.

        The mask is an additive bias mask where:
          - 0.0 = attend (full attention)
          - -inf = block (no attention)

        Shape: (1, total_seq_len, total_seq_len) to broadcast over batch & heads.

        Structure for all causal mask types:
          - Reference tokens: fully visible to all tokens (bidirectional within ref)
          - Target tokens: causal within target (each token sees ref + previous target tokens)

        This means:
          mask[i, j] = 0.0   if token i can attend to token j
          mask[i, j] = -inf  if token i CANNOT attend to token j (future)
        """
        total_seq_len = ref_seq_len + target_seq_len
        # Start with full attention (all zeros = all attend)
        mask = torch.zeros(total_seq_len, total_seq_len, device=device, dtype=dtype)

        if self.config.causal_mask_type == "full_causal":
            # Strict token-level causal within target
            # Reference: visible to all (row i < ref_seq_len: all zeros)
            # Target: each target token can only see ref + previous target tokens
            target_mask = torch.triu(
                torch.full((target_seq_len, target_seq_len), float("-inf"), device=device, dtype=dtype),
                diagonal=1,
            )
            mask[ref_seq_len:, ref_seq_len:] = target_mask

        elif self.config.causal_mask_type == "frame_causal":
            # Frame-level causal: tokens within the same frame can attend bidirectionally
            # But cannot attend to future frames' tokens
            tokens_per_frame = height * width
            for i in range(num_frames):
                # Current frame's target token range
                frame_start = ref_seq_len + i * tokens_per_frame
                frame_end = ref_seq_len + (i + 1) * tokens_per_frame
                # Block attention to all future frames
                if frame_end < total_seq_len:
                    mask[frame_start:frame_end, frame_end:] = float("-inf")

        elif self.config.causal_mask_type == "chunk_causal":
            # Chunk-level causal: tokens within the same chunk attend bidirectionally
            # But cannot attend to future chunks
            chunk_frames = self.config.chunk_size if self.config.chunk_size > 0 else 1
            tokens_per_chunk = height * width * chunk_frames
            num_chunks = (target_seq_len + tokens_per_chunk - 1) // tokens_per_chunk

            for i in range(num_chunks):
                chunk_start = ref_seq_len + i * tokens_per_chunk
                chunk_end = min(ref_seq_len + (i + 1) * tokens_per_chunk, total_seq_len)
                # Block attention from this chunk to all future chunks
                if chunk_end < total_seq_len:
                    mask[chunk_start:chunk_end, chunk_end:] = float("-inf")
        else:
            raise ValueError(f"Unknown causal_mask_type: {self.config.causal_mask_type}")

        # Add batch dimension: (1, T, T)
        return mask.unsqueeze(0)

    # =========================================================================
    # Core Interface: prepare_training_inputs (Student)
    # =========================================================================

    def prepare_training_inputs(
        self,
        batch: dict[str, Any],
        timestep_sampler: TimestepSampler,
    ) -> ModelInputs:
        """Prepare training inputs for the student model.

        For all stages, this prepares the student's input with causal mask.
        The teacher forward pass is managed by the distillation trainer.

        Returns:
            ModelInputs for the student model forward pass.
        """
        # === 1. Load and validate latents ===
        target_latents = batch["latents"]  # (B, C, T, H, W)
        ref_latents = batch.get("reference_latents", None)

        if ref_latents is None:
            raise ValueError("Causal distillation requires reference_latents in batch")

        batch_size, channels, num_frames, height, width = target_latents.shape
        _, _, ref_frames, ref_h, ref_w = ref_latents.shape
        device = target_latents.device
        dtype = target_latents.dtype

        # Infer reference downscale factor
        reference_downscale_factor = self._infer_reference_downscale_factor(
            height, width, ref_h, ref_w
        )
        if self.reference_downscale_factor is None:
            self.reference_downscale_factor = reference_downscale_factor

        # === 2. Patchify ===
        target_latents = self._video_patchifier.patchify(target_latents)
        ref_latents = self._video_patchifier.patchify(ref_latents)

        target_seq_len = target_latents.shape[1]
        ref_seq_len = ref_latents.shape[1]

        # === 3. Stochastic reference dropping ===
        if self.config.ref_drop_p > 0:
            drop_ref = torch.rand(batch_size, device=device) < self.config.ref_drop_p
            ref_mask = (~drop_ref).float().view(batch_size, 1, 1)
            ref_latents_maybe_dropped = ref_latents * ref_mask
        else:
            ref_latents_maybe_dropped = ref_latents

        # === 4. Conditioning masks ===
        ref_conditioning_mask = torch.ones(batch_size, ref_seq_len, dtype=torch.bool, device=device)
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

        # Targets for loss: v = noise - latent (flow matching velocity)
        targets = noise - target_latents

        # === 6. Concatenate [ref (clean/dropped) | target (noisy)] ===
        combined_latents = torch.cat([ref_latents_maybe_dropped, noisy_target], dim=1)

        # === 7. Per-token timesteps ===
        timesteps = self._create_per_token_timesteps(conditioning_mask, sigmas)

        # === 8. Position encoding (collaborative / non-collaborative) ===
        fps_val = batch.get("fps", DEFAULT_FPS)
        if isinstance(fps_val, Tensor):
            fps_val = fps_val[0].item()

        ref_positions = self._get_video_positions(
            num_frames=ref_frames,
            height=ref_h,
            width=ref_w,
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

        # Scale ref spatial coords if downscaled
        if reference_downscale_factor != 1:
            ref_positions[:, 1, ...] *= reference_downscale_factor
            ref_positions[:, 2, ...] *= reference_downscale_factor

        if self.config.collaborative_position_encoding:
            # Collaborative: ref[i] and target[i] share temporal coord (WorldWander)
            # LTX-2 RoPE is coordinate-based, so same t-coords = same RoPE values
            pass
        else:
            # Non-collaborative: offset ref temporal coords to form a prefix
            max_ref_time = ref_positions[:, 0, ...].max()
            ref_positions[:, 0, ...] -= (max_ref_time + 1.0 / fps_val)

        positions = torch.cat([ref_positions, target_positions], dim=2)

        # === 9. Build causal attention mask for student ===
        causal_mask = self._build_causal_mask(
            ref_seq_len=ref_seq_len,
            target_seq_len=target_seq_len,
            height=height,
            width=width,
            num_frames=num_frames,
            device=device,
            dtype=dtype,
        )

        # === 10. Text prompt embeddings ===
        conditions = batch["conditions"]
        video_prompt_embeds = conditions["video_prompt_embeds"]
        prompt_attention_mask = conditions["prompt_attention_mask"]

        # === 11. Loss mask ===
        ref_loss_mask = torch.zeros(batch_size, ref_seq_len, dtype=torch.bool, device=device)
        target_loss_mask = ~target_conditioning_mask
        loss_mask = torch.cat([ref_loss_mask, target_loss_mask], dim=1)

        # === 12. Build Modality (student input with causal mask) ===
        video_modality = Modality(
            enabled=True,
            latent=combined_latents,
            sigma=sigmas,
            timesteps=timesteps,
            positions=positions,
            context=video_prompt_embeds,
            context_mask=prompt_attention_mask,
            attention_mask=causal_mask,
        )

        return ModelInputs(
            video=video_modality,
            audio=Modality(
                enabled=False,
                latent=torch.empty(0),
                sigma=torch.empty(0),
                timesteps=torch.empty(0),
                positions=torch.empty(0),
                context=torch.empty(0),
            ),
            video_targets=targets,
            audio_targets=None,
            video_loss_mask=loss_mask,
            audio_loss_mask=None,
            ref_seq_len=ref_seq_len,
        )

    # =========================================================================
    # Teacher Input Preparation
    # =========================================================================

    def prepare_teacher_inputs(
        self,
        student_inputs: ModelInputs,
    ) -> ModelInputs:
        """Prepare teacher model inputs based on student inputs.

        The teacher inputs differ per stage:
          - Stage 1: Same noise/timestep, but NO causal mask (full bidirectional)
          - Stage 2: Same causal mask, teacher runs multi-step internally
          - Stage 3: Same causal mask, teacher uses CFG (handled in trainer)

        Args:
            student_inputs: Already-prepared student ModelInputs

        Returns:
            ModelInputs for teacher forward pass
        """
        if self.config.distillation_stage == 1:
            # Stage 1: Teacher uses full attention (no mask)
            teacher_video = Modality(
                enabled=True,
                latent=student_inputs.video.latent,
                sigma=student_inputs.video.sigma,
                timesteps=student_inputs.video.timesteps,
                positions=student_inputs.video.positions,
                context=student_inputs.video.context,
                context_mask=student_inputs.video.context_mask,
                attention_mask=None,  # Full bidirectional attention
            )
            return ModelInputs(
                video=teacher_video,
                audio=student_inputs.audio,
                video_targets=student_inputs.video_targets,
                audio_targets=None,
                video_loss_mask=student_inputs.video_loss_mask,
                audio_loss_mask=None,
                ref_seq_len=student_inputs.ref_seq_len,
            )

        elif self.config.distillation_stage == 2:
            # Stage 2: Teacher uses same causal mask (both are causal models)
            # Multi-step logic is handled in the distillation trainer
            return ModelInputs(
                video=student_inputs.video,
                audio=student_inputs.audio,
                video_targets=student_inputs.video_targets,
                audio_targets=None,
                video_loss_mask=student_inputs.video_loss_mask,
                audio_loss_mask=None,
                ref_seq_len=student_inputs.ref_seq_len,
            )

        elif self.config.distillation_stage == 3:
            # Stage 3: Teacher uses same mask; CFG applied in trainer
            # Teacher does: output = uncond + cfg_scale * (cond - uncond)
            return ModelInputs(
                video=student_inputs.video,
                audio=student_inputs.audio,
                video_targets=student_inputs.video_targets,
                audio_targets=None,
                video_loss_mask=student_inputs.video_loss_mask,
                audio_loss_mask=None,
                ref_seq_len=student_inputs.ref_seq_len,
            )

        else:
            raise ValueError(f"Invalid distillation_stage: {self.config.distillation_stage}")

    # =========================================================================
    # Loss Computation
    # =========================================================================

    def compute_loss(
        self,
        video_pred: Tensor,
        _audio_pred: Tensor | None,
        inputs: ModelInputs,
    ) -> Tensor:
        """Compute standard flow matching loss (fallback / warm-up).

        This matches the base class signature. For distillation with teacher,
        use compute_distillation_loss() instead.

        Args:
            video_pred: Student model prediction (B, total_seq_len, D)
            _audio_pred: Unused (audio not supported in distillation)
            inputs: ModelInputs containing loss mask and ref_seq_len

        Returns:
            Per-sample loss tensor of shape (B,)
        """
        ref_seq_len = inputs.ref_seq_len

        # Extract target portion only (skip reference tokens)
        student_target_pred = video_pred[:, ref_seq_len:, :]
        target_loss_mask = inputs.video_loss_mask[:, ref_seq_len:]

        # Standard flow matching loss (v-prediction)
        loss = (student_target_pred - inputs.video_targets).pow(2)

        # Apply loss mask
        loss_mask = target_loss_mask.unsqueeze(-1).float()
        masked = loss.mul(loss_mask)
        return masked.mean(dim=[-2, -1]) / loss_mask.mean(dim=[-2, -1]).clamp(min=1e-8)

    def compute_distillation_loss(
        self,
        student_pred: Tensor,
        teacher_pred: Tensor,
        inputs: ModelInputs,
    ) -> Tensor:
        """Compute distillation loss: MSE(student, teacher.detach()).

        This is the primary loss used during distillation training.
        Called by the distillation trainer after obtaining both predictions.

        Args:
            student_pred: Student model prediction (B, total_seq_len, D)
            teacher_pred: Teacher model prediction (B, total_seq_len, D)
            inputs: ModelInputs containing loss mask and ref_seq_len

        Returns:
            Per-sample distillation loss of shape (B,)
        """
        ref_seq_len = inputs.ref_seq_len

        student_target_pred = student_pred[:, ref_seq_len:, :]
        teacher_target_pred = teacher_pred[:, ref_seq_len:, :].detach()
        target_loss_mask = inputs.video_loss_mask[:, ref_seq_len:]

        loss = (student_target_pred - teacher_target_pred).pow(2)
        loss_mask = target_loss_mask.unsqueeze(-1).float()
        masked = loss.mul(loss_mask)
        return masked.mean(dim=[-2, -1]) / loss_mask.mean(dim=[-2, -1]).clamp(min=1e-8)

    def compute_cfg_distillation_loss(
        self,
        student_pred: Tensor,
        teacher_cond_pred: Tensor,
        teacher_uncond_pred: Tensor,
        inputs: ModelInputs,
    ) -> Tensor:
        """Compute CFG distillation loss for Stage 3.

        Teacher output with CFG:
            teacher_guided = uncond + cfg_scale * (cond - uncond)

        Student should match this without needing CFG at inference.

        Args:
            student_pred: Student prediction (no CFG, cfg_scale=1)
            teacher_cond_pred: Teacher conditional prediction
            teacher_uncond_pred: Teacher unconditional prediction
            inputs: ModelInputs

        Returns:
            Per-sample loss
        """
        cfg_scale = self.config.teacher_cfg_scale
        ref_seq_len = inputs.ref_seq_len

        # Compute teacher guided output
        teacher_guided = teacher_uncond_pred + cfg_scale * (teacher_cond_pred - teacher_uncond_pred)

        # Extract target portion
        student_target = student_pred[:, ref_seq_len:, :]
        teacher_target = teacher_guided[:, ref_seq_len:, :].detach()
        target_loss_mask = inputs.video_loss_mask[:, ref_seq_len:]

        loss = (student_target - teacher_target).pow(2)
        loss_mask = target_loss_mask.unsqueeze(-1).float()
        masked = loss.mul(loss_mask)
        return masked.mean(dim=[-2, -1]) / loss_mask.mean(dim=[-2, -1]).clamp(min=1e-8)

    # =========================================================================
    # Utilities
    # =========================================================================

    def get_student_sigma_schedule(self, device: torch.device) -> Tensor:
        """Get the student sigma schedule for Stage 2 step distillation.

        Returns:
            Tensor of sigma values for few-step denoising
        """
        if self.config.distillation_stage != 2:
            raise RuntimeError("get_student_sigma_schedule only valid for Stage 2")
        return self._student_sigmas.to(device)

    def get_checkpoint_metadata(self) -> dict[str, Any]:
        """Include distillation metadata in checkpoint."""
        metadata: dict[str, Any] = {
            "distillation_stage": self.config.distillation_stage,
            "causal_mask_type": self.config.causal_mask_type,
        }
        if self.config.distillation_stage == 2:
            metadata["num_student_steps"] = self.config.num_student_steps
        if self.config.distillation_stage == 3:
            metadata["teacher_cfg_scale"] = self.config.teacher_cfg_scale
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
        """Infer the reference downscale factor from dimensions."""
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
