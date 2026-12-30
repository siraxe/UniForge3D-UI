"""Pipeline-owned flow matching loop with explicit per-call sampling state."""
import torch
from ..schedulers import KandinskyFlowMatchEulerScheduler, copy_flow_scheduler


@torch.no_grad()
def sample_flow_latents(transformer, *, image_embeds, image_positions, image_token,
                        key_pcd=None, generator=None, scheduler=None,
                        num_inference_steps=None, guidance_scale=None,
                        guidance_interval=None, callback=None):
    defaults = transformer.sampling_defaults()
    steps = defaults["num_inference_steps"] if num_inference_steps is None else int(num_inference_steps)
    cfg = defaults["guidance_scale"] if guidance_scale is None else float(guidance_scale)
    cfg_range = defaults["guidance_interval"] if guidance_interval is None else tuple(guidance_interval)
    if steps < 1:
        raise ValueError("num_inference_steps must be positive")
    if len(cfg_range) != 2 or not 0 <= cfg_range[0] <= cfg_range[1] <= 1:
        raise ValueError("guidance_interval must satisfy 0 <= start <= end <= 1")
    if scheduler is None:
        scheduler = KandinskyFlowMatchEulerScheduler(shift=defaults["shift"])
    else:
        scheduler = copy_flow_scheduler(scheduler)
    batch_size = len(image_embeds)
    if len(image_positions) != batch_size:
        raise ValueError(
            f"image_positions length {len(image_positions)} != image_embeds batch {batch_size}"
        )

    emb = transformer.embed_image(image_embeds, image_token, batch_size=batch_size)
    context = emb.context
    device = context[0].device
    context_uncond = emb.context_uncond
    clf_token = emb.pooled
    # Embeddings identify the execution device even when sequential offload
    # leaves model parameters on meta between submodule calls.
    context_pos = [item.to(device=device, dtype=torch.float32) for item in image_positions]
    pos = transformer.latent_positions(batch_size, key_pcd, device=device)

    xt = torch.randn(
        len(context), pos.shape[1], transformer.latent_dim, dtype=torch.float32, device=device, generator=generator,
    )
    scheduler.set_timesteps(steps, device=device)
    t_seq = scheduler.sigmas.to(device)
    for index, timestep in enumerate(scheduler.timesteps):
        t = t_seq[index]
        do_cfg = (cfg > 0.0) and (cfg_range[0] <= t.item() <= cfg_range[1])
        with transformer._autocast(device):
            pred = transformer.flow(xt, pos, t.repeat_interleave(len(context)), clf_token, context, context_pos)
        if do_cfg:
            with transformer._autocast(device):
                neg_pred = transformer.flow(
                    xt,
                    pos,
                    t.repeat_interleave(len(context)),
                    clf_token,
                    context_uncond,
                    [cpos[:5] for cpos in context_pos],
                )
            pred = pred.float() + cfg * (pred.float() - neg_pred.float())
        if not isinstance(scheduler, KandinskyFlowMatchEulerScheduler):
            pred = pred.float()
        xt = scheduler.step(pred, timestep, xt).prev_sample
        if callback is not None:
            updates = callback(index, timestep, xt)
            if updates is not None:
                if not isinstance(updates, dict):
                    raise TypeError("Step callback must return a dict or None")
                replacement = updates.get("latents", xt)
                if replacement.shape != xt.shape or replacement.device != xt.device or replacement.dtype != xt.dtype:
                    raise ValueError("Callback latents must preserve shape, device and dtype")
                xt = replacement

    return transformer.denormalize_latents(xt)
