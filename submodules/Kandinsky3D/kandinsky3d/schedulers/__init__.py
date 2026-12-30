"""Flow-matching schedule of the hybrid DiTs on the stock diffusers Euler scheduler.

The original sampler steps t from 1 to 0 over linspace(1, 0, N + 1) warped by
rescale_t * t / (1 + (rescale_t - 1) * t). FlowMatchEulerDiscreteScheduler(shift=rescale_t)
applies the same warp to the sigmas given to set_timesteps and appends the terminal zero.
"""

import numpy as np
import torch
from diffusers import (
    DPMSolverMultistepScheduler,
    DPMSolverSinglestepScheduler,
    FlowMatchEulerDiscreteScheduler,
    FlowMatchHeunDiscreteScheduler,
    SchedulerMixin,
    UniPCMultistepScheduler,
)


def flow_sigmas(num_inference_steps: int, device=None) -> np.ndarray:
    """Unwarped sigmas 1 .. 1/N, float32.

    torch.linspace on the sampling device matches the original schedule bit for bit;
    numpy.linspace can differ in the last ulp.
    """
    sigmas = torch.linspace(1, 0, num_inference_steps + 1, device=device, dtype=torch.float32)[:-1]
    return sigmas.cpu().numpy()


class KandinskyFlowMatchEulerScheduler(FlowMatchEulerDiscreteScheduler):
    """Deterministic Euler with an FP32 sample and a prediction-dtype increment."""

    def set_timesteps(self, num_inference_steps=None, device=None, **kwargs):
        if num_inference_steps is not None and not kwargs:
            kwargs["sigmas"] = flow_sigmas(num_inference_steps, device)
            num_inference_steps = None
        super().set_timesteps(num_inference_steps, device=device, **kwargs)

    def step(self, model_output, timestep, sample, *, return_dict=True, **kwargs):
        from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
            FlowMatchEulerDiscreteSchedulerOutput,
        )

        if kwargs or getattr(self.config, "stochastic_sampling", False):
            return super().step(model_output, timestep, sample, return_dict=return_dict, **kwargs)
        if self.step_index is None:
            self._init_step_index(timestep)
        i = self.step_index
        # The stock scheduler rounds the whole state to half outside guidance.
        prev_sample = sample.float() - (self.sigmas[i] - self.sigmas[i + 1]) * model_output
        self._step_index += 1
        if not return_dict:
            return (prev_sample,)
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev_sample)


def copy_flow_scheduler(scheduler):
    """Use evaluator arithmetic for Euler and fresh solver state for each sample."""
    if isinstance(scheduler, FlowMatchEulerDiscreteScheduler):
        # set_shift() changes the active shift without updating config.
        return KandinskyFlowMatchEulerScheduler.from_config(scheduler.config, shift=scheduler.shift)
    if isinstance(scheduler, (DPMSolverMultistepScheduler, DPMSolverSinglestepScheduler, UniPCMultistepScheduler)):
        cfg = scheduler.config
        if cfg.prediction_type != "flow_prediction" or not cfg.use_flow_sigmas:
            raise ValueError("Set prediction_type='flow_prediction' and use_flow_sigmas=True")
        if cfg.get("algorithm_type", "dpmsolver++") != "dpmsolver++" or not cfg.get("predict_x0", True):
            raise ValueError("Use deterministic DPM-Solver++ or UniPC with predict_x0=True")
        if cfg.use_karras_sigmas or cfg.use_exponential_sigmas or cfg.use_beta_sigmas:
            raise ValueError("Disable other sigma schedules when using flow sigmas")
    elif not isinstance(scheduler, FlowMatchHeunDiscreteScheduler):
        raise TypeError(f"Unsupported flow scheduler: {type(scheduler).__name__}")
    return type(scheduler).from_config(scheduler.config)
