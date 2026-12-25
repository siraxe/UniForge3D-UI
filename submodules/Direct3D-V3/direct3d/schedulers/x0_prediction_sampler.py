import math

import torch
from tqdm import trange


def _flow_timesteps(steps, time_shift, device):
    if not math.isfinite(time_shift) or time_shift <= 0:
        raise ValueError("time_shift must be finite and positive.")
    times = torch.linspace(0.0, 1.0, steps + 1, device=device)
    if time_shift == 1.0:
        return times
    factor = 1.0 / time_shift
    times = factor * times / (1 + (factor - 1) * times)
    times[-1] = 1.0
    if not (times[1:] > times[:-1]).all():
        raise ValueError("time_shift must produce strictly increasing timesteps.")
    return times


@torch.inference_mode()
def sample_x0(
    model, latents_index, cond, generator, *, patch_size, steps, guidance_scale, cfg_interval,
    resolution=None, clamp_range=(-1.0, 1.0), time_shift=1.0, occupied=None, on_sampling_step=None,
):
    """Sample clean predictions for dense SDF patches or occupied albedo voxels."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer.")
    clamp_min, clamp_max = clamp_range
    if not clamp_min <= clamp_max:
        raise ValueError("clamp_range requires a lower bound less than or equal to its upper bound.")

    device = latents_index.device
    # The entry script passes a float32 image into sample() inside CUDA autocast.
    num_patches = len(latents_index)
    shape = (num_patches, patch_size**3 * model.out_channels)
    layout = [slice(0, num_patches)]
    latents = torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
    missing = None if occupied is None else ~occupied.unsqueeze(-1)
    if missing is not None:
        latents.view(num_patches, patch_size**3, -1).masked_fill_(missing, 0)

    times = _flow_timesteps(steps, time_shift, device)
    low, high = cfg_interval
    guided = (times[:-1] < high) & ((low == 0) | (times[:-1] > low))
    # SDF uses unit guidance outside the interval to preserve low-precision rounding.
    sdf = occupied is None
    if sdf:
        scales = torch.where(guided, guidance_scale, 1.0)
    else:
        guided = guided.tolist()
    uncond = torch.zeros_like(cond) if guidance_scale > 1 else None

    def predict(state, timestep, context):
        clean = model(state, latents_index, layout, timestep, context).reshape_as(state)
        return clean if sdf else clean.float()

    label = "Sampling" if sdf else "Albedo"
    if resolution is not None:
        label += f" {resolution}³"
    for i in trange(steps, desc=f"{label} shape={shape}"):
        t = times[i].reshape(1).to(latents.dtype)
        pred = predict(latents, t, cond)
        if uncond is not None and (sdf or guided[i]):
            null = predict(latents, t, uncond)
            scale = scales[i] if sdf else guidance_scale
            pred = null + scale * (pred - null)

        latents = pred.clamp(clamp_min, clamp_max)
        # The final noise draw keeps the next SDF stage's RNG sequence unchanged.
        if sdf or i + 1 < steps:
            t_next = times[i + 1]
            noise = torch.randn(shape, dtype=latents.dtype, device=device, generator=generator)
            latents = latents * t_next + (1 - t_next) * noise
        if missing is not None:
            latents.view(num_patches, patch_size**3, -1).masked_fill_(missing, 0)
        if on_sampling_step is not None:
            on_sampling_step(resolution, i + 1, steps)
    return latents


@torch.inference_mode()
def sample_albedo(model, coords, context, generator, *, resolution, patch_size, time_shift=2.0, **sampling):
    """Pack surface voxels for diffusion and return RGB colors in input XYZ order."""
    p = patch_size
    if type(p) is not int or p <= 0 or resolution % p:
        raise ValueError("Texture patch_size must be a positive integer that divides the voxel resolution.")
    width = resolution // p
    x, y, z = (coords.long() // p).unbind(1)
    keys, block = torch.unique((x * width + y) * width + z, sorted=True, return_inverse=True)
    index = torch.stack((torch.zeros_like(keys), keys // width**2, keys // width % width, keys % width), 1).int()
    x, y, z = (coords.long() % p).unbind(1)
    slots = (x * p + y) * p + z
    occupied = torch.zeros((len(keys), p**3), dtype=torch.bool, device=coords.device)
    occupied[block, slots] = True
    latents = sample_x0(
        model, index, context, generator, patch_size=p, resolution=resolution,
        time_shift=time_shift, occupied=occupied, **sampling,
    )
    colors = latents.view(len(keys), p**3, 3)[block, slots]
    if not torch.isfinite(colors).all():
        raise FloatingPointError("Non-finite albedo prediction.")
    return ((colors + 1) * 0.5).clamp_(0, 1)
