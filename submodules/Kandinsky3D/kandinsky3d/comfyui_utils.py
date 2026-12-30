"""Small ComfyUI image conversion helpers, independent of ComfyUI imports."""

import torch
from PIL import Image


def conditioning_image(image: torch.Tensor, mask: torch.Tensor) -> tuple[Image.Image, bool]:
    """Return a PIL image and whether RGB background removal is needed.

    ComfyUI's placeholder mask for images without alpha is a zero-valued 64×64
    tensor. Treat that sentinel as missing even when the source image is 64×64.
    For a real mask, white means transparent.
    """
    if image.shape[0] != 1 or mask.shape[0] != 1:
        raise ValueError("Kandinsky3D requires one image and one mask.")
    rgb, mask = image[0].detach().cpu(), mask[0].detach().cpu()
    placeholder_mask = mask.shape == (64, 64) and not bool(mask.any())
    if placeholder_mask:
        pil = Image.fromarray(rgb.clamp(0, 1).mul(255).round().byte().numpy())
        return pil, True
    if mask.shape != rgb.shape[:2]:
        raise ValueError("The mask must match the image dimensions.")
    rgba = torch.cat((rgb, 1 - mask[..., None]), dim=-1)
    pil = Image.fromarray(rgba.clamp(0, 1).mul(255).round().byte().numpy())
    return pil, False
