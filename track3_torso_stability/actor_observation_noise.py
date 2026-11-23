"""Gaussian perturbations for SAC's actor inputs sampled during replay updates."""

import math

import torch


def register_actor_observation_noise(model, *, std, fraction, seed):
    if not math.isfinite(std) or std <= 0 or not 0 < fraction <= 1:
        raise ValueError("Expected a positive finite noise std and a fraction in (0, 1]")
    extractor = model.actor.features_extractor
    if any(extractor is critic.features_extractor for critic in (model.critic, model.critic_target)):
        raise ValueError("Actor observation augmentation requires a separate actor feature extractor")
    generator = torch.Generator(device=model.device).manual_seed(seed)

    def add_noise(module, inputs):
        if not module.training:
            return None
        (observations,) = inputs
        if observations.ndim != 2:
            raise ValueError("Actor observation augmentation expects batched state vectors")
        perturbed = torch.rand((len(observations), 1), device=observations.device,
                               generator=generator) < fraction
        noise = torch.randn(observations.shape, dtype=observations.dtype, device=observations.device,
                            generator=generator)
        return (observations + (std * noise) * perturbed,)

    return extractor.register_forward_pre_hook(add_noise)
