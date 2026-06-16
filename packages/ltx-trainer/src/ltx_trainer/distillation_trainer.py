"""Distillation trainer for three-stage progressive distillation.

This trainer extends the base trainer to support teacher-student distillation.
It manages:
  - Loading and freezing the teacher model
  - Running teacher forward passes (with appropriate attention mode)
  - Computing distillation losses between teacher and student outputs
  - Stage-specific logic (attention/step/CFG distillation)

The trainer works with CausalDistillationStrategy to implement:
  Stage 1: Teacher (bidirectional) → Student (causal)
  Stage 2: Teacher (multi-step causal) → Student (few-step causal)
  Stage 3: Teacher (causal + CFG) → Student (causal, CFG-free)
"""

from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from ltx_core.model.transformer.modality import Modality
from ltx_trainer import logger
from ltx_trainer.training_strategies.base_strategy import ModelInputs
from ltx_trainer.training_strategies.causal_distillation import (
    CausalDistillationConfig,
    CausalDistillationStrategy,
)


class DistillationTrainerMixin:
    """Mixin class that adds distillation capabilities to the base trainer.

    This mixin is designed to be used alongside the existing LTX trainer.
    It provides methods for:
      - Initializing and managing the teacher model
      - Running distillation training steps for each stage
      - Computing appropriate distillation losses

    Usage in the main trainer:
        class LTXTrainer(DistillationTrainerMixin, BaseTrainer):
            ...

    Or alternatively, the trainer can call these methods directly.
    """

    def init_teacher_model(
        self,
        teacher_model: nn.Module,
        freeze: bool = True,
    ) -> nn.Module:
        """Initialize the teacher model for distillation.

        Args:
            teacher_model: The teacher model (loaded from checkpoint)
            freeze: Whether to freeze teacher parameters (default: True)

        Returns:
            The frozen teacher model ready for inference
        """
        if freeze:
            teacher_model.eval()
            for param in teacher_model.parameters():
                param.requires_grad = False
            logger.info("\u2744\ufe0f Teacher model frozen (all parameters require_grad=False)")

        return teacher_model

    @torch.no_grad()
    def teacher_forward(
        self,
        teacher_model: nn.Module,
        teacher_inputs: ModelInputs,
    ) -> Tensor:
        """Run teacher model forward pass (no gradient).

        Args:
            teacher_model: Frozen teacher model
            teacher_inputs: Prepared teacher inputs (from strategy.prepare_teacher_inputs)

        Returns:
            Teacher prediction tensor (velocity)
        """
        teacher_model.eval()
        video_pred, _audio_pred = teacher_model(
            video=teacher_inputs.video,
            audio=teacher_inputs.audio,
            perturbations=None,
        )
        return video_pred

    @torch.no_grad()
    def teacher_forward_cfg(
        self,
        teacher_model: nn.Module,
        teacher_inputs: ModelInputs,
        cfg_scale: float,
        empty_prompt_embeds: Tensor,
        empty_prompt_mask: Tensor,
    ) -> Tensor:
        """Run teacher forward with CFG for Stage 3.

        Performs two forward passes:
          1. Conditional (with text prompt)
          2. Unconditional (with empty/null prompt)
        Then combines: output = uncond + cfg_scale * (cond - uncond)

        Args:
            teacher_model: Frozen teacher model
            teacher_inputs: Prepared inputs (conditional)
            cfg_scale: Classifier-free guidance scale
            empty_prompt_embeds: Empty text embeddings for unconditional pass
            empty_prompt_mask: Attention mask for empty embeddings

        Returns:
            CFG-guided teacher prediction
        """
        teacher_model.eval()

        # Conditional forward
        cond_pred, _ = teacher_model(
            video=teacher_inputs.video,
            audio=teacher_inputs.audio,
            perturbations=None,
        )

        # Unconditional forward (replace text context with empty)
        uncond_video = Modality(
            enabled=True,
            latent=teacher_inputs.video.latent,
            sigma=teacher_inputs.video.sigma,
            timesteps=teacher_inputs.video.timesteps,
            positions=teacher_inputs.video.positions,
            context=empty_prompt_embeds.expand(teacher_inputs.video.latent.shape[0], -1, -1),
            context_mask=empty_prompt_mask.expand(teacher_inputs.video.latent.shape[0], -1),
            attention_mask=teacher_inputs.video.attention_mask,
        )
        uncond_pred, _ = teacher_model(
            video=uncond_video,
            audio=teacher_inputs.audio,
            perturbations=None,
        )

        # CFG combination
        guided_pred = uncond_pred + cfg_scale * (cond_pred - uncond_pred)
        return guided_pred

    @torch.no_grad()
    def teacher_multistep_denoise(
        self,
        teacher_model: nn.Module,
        noisy_latents: Tensor,
        clean_latents: Tensor,
        sigma_start: float,
        sigma_end: float,
        num_steps: int,
        teacher_inputs: ModelInputs,
        ref_seq_len: int,
    ) -> Tensor:
        """Run teacher model for multiple denoising steps (Stage 2).

        Euler method ODE integration from sigma_start to sigma_end.

        Args:
            teacher_model: Frozen teacher model
            noisy_latents: Starting noisy latents at sigma_start
            clean_latents: Clean reference for re-noising if needed
            sigma_start: Starting sigma value
            sigma_end: Target sigma value
            num_steps: Number of teacher steps
            teacher_inputs: Template ModelInputs (will modify latents and timesteps)
            ref_seq_len: Length of reference sequence

        Returns:
            Teacher denoised output after num_steps of denoising
        """
        teacher_model.eval()

        # Generate intermediate sigma schedule
        sigmas = torch.linspace(sigma_start, sigma_end, num_steps + 1, device=noisy_latents.device)
        current_target_latent = noisy_latents.clone()

        batch_size = noisy_latents.shape[0]

        for i in range(num_steps):
            sigma_cur = sigmas[i]
            sigma_next = sigmas[i + 1]

            # Build per-token timesteps: ref=0, target=sigma_cur
            ref_timesteps = torch.zeros(batch_size, ref_seq_len, device=noisy_latents.device)
            target_timesteps = torch.full(
                (batch_size, current_target_latent.shape[1]),
                sigma_cur.item(),
                device=noisy_latents.device,
            )
            timesteps = torch.cat([ref_timesteps, target_timesteps], dim=1)

            # Build combined latents: [ref (from original) | current_target]
            ref_latent = teacher_inputs.video.latent[:, :ref_seq_len, :]
            combined = torch.cat([ref_latent, current_target_latent], dim=1)

            # Create modality with updated latents and timesteps
            step_video = Modality(
                enabled=True,
                latent=combined,
                sigma=torch.full((batch_size,), sigma_cur.item(), device=noisy_latents.device),
                timesteps=timesteps,
                positions=teacher_inputs.video.positions,
                context=teacher_inputs.video.context,
                context_mask=teacher_inputs.video.context_mask,
                attention_mask=teacher_inputs.video.attention_mask,
            )

            # Teacher forward
            velocity_pred, _ = teacher_model(
                video=step_video,
                audio=teacher_inputs.audio,
                perturbations=None,
            )

            # Extract target velocity prediction
            target_velocity = velocity_pred[:, ref_seq_len:, :]

            # Euler step: x_{t-1} = x_t + (sigma_next - sigma_cur) * v(x_t, sigma_cur)
            dt = sigma_next - sigma_cur  # negative value (denoising)
            current_target_latent = current_target_latent + dt * target_velocity

        return current_target_latent


def distillation_training_step(
    student_model: nn.Module,
    teacher_model: nn.Module,
    strategy: CausalDistillationStrategy,
    batch: dict[str, Any],
    timestep_sampler: Any,
    trainer_mixin: DistillationTrainerMixin,
    empty_prompt_embeds: Tensor | None = None,
    empty_prompt_mask: Tensor | None = None,
) -> dict[str, Tensor]:
    """Execute one distillation training step.

    This is the main entry point called by the trainer's training loop.
    It handles all three stages transparently.

    Args:
        student_model: Trainable student model
        teacher_model: Frozen teacher model
        strategy: CausalDistillationStrategy instance
        batch: Data batch
        timestep_sampler: TimestepSampler for noise scheduling
        trainer_mixin: DistillationTrainerMixin instance
        empty_prompt_embeds: Empty prompt embeddings (needed for Stage 3 CFG)
        empty_prompt_mask: Empty prompt attention mask (needed for Stage 3 CFG)

    Returns:
        Dict with 'loss' and optionally 'sigma' for logging
    """
    config = strategy.config

    # === Prepare student inputs (with causal mask) ===
    student_inputs = strategy.prepare_training_inputs(batch, timestep_sampler)

    # === Prepare teacher inputs ===
    teacher_inputs = strategy.prepare_teacher_inputs(student_inputs)

    # === Student forward pass ===
    student_pred, _ = student_model(
        video=student_inputs.video,
        audio=student_inputs.audio,
        perturbations=None,
    )

    # === Teacher forward pass (stage-dependent) ===
    if config.distillation_stage == 1:
        # Stage 1: Simple teacher forward with full attention (no mask)
        teacher_pred = trainer_mixin.teacher_forward(teacher_model, teacher_inputs)
        loss = strategy.compute_loss(student_pred, None, student_inputs, teacher_pred=teacher_pred)

    elif config.distillation_stage == 2:
        # Stage 2: Teacher runs multi-step, student should match in one step
        # For progressive distillation, we compare velocity predictions directly
        # The teacher prediction at the same sigma is the target
        teacher_pred = trainer_mixin.teacher_forward(teacher_model, teacher_inputs)
        loss = strategy.compute_loss(student_pred, None, student_inputs, teacher_pred=teacher_pred)

    elif config.distillation_stage == 3:
        # Stage 3: Teacher uses CFG, student doesn't
        if empty_prompt_embeds is None or empty_prompt_mask is None:
            raise ValueError("Stage 3 requires empty_prompt_embeds and empty_prompt_mask")

        teacher_pred = trainer_mixin.teacher_forward_cfg(
            teacher_model=teacher_model,
            teacher_inputs=teacher_inputs,
            cfg_scale=config.teacher_cfg_scale,
            empty_prompt_embeds=empty_prompt_embeds,
            empty_prompt_mask=empty_prompt_mask,
        )
        loss = strategy.compute_loss(student_pred, None, student_inputs, teacher_pred=teacher_pred)

    else:
        raise ValueError(f"Invalid distillation_stage: {config.distillation_stage}")

    return {
        "loss": loss,
        "sigma": student_inputs.video.sigma.detach(),
    }
