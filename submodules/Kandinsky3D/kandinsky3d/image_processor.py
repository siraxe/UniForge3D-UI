"""Conditioning image preparation and DINOv3 token extraction for the hybrid DiTs."""

from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.utils import BaseOutput
from PIL import Image

from .runtime.flash_attn_backend import sdpa_context


def prepare_canvas(rgba: np.ndarray, res: int, *, recenter: bool, obj_scale: float,
                   augmented: Optional[bool] = None) -> np.ndarray:
    """RGBA uint8 [H, W, 4] to a float32 [res, res, 4] canvas: white background, alpha last.

    With recenter, the alpha bounding box is rescaled to obj_scale of the canvas and centered
    (only when the object does not touch the border). Prod uses the aug training layout only.

    `augmented` is accepted for callers that pass it explicitly (`hybrid_mesh_gen` reports it),
    but it does not change the layout: this port only implements the prod path, so the two
    branches are the same code. Kept as a keyword so the signature matches its callers.
    """
    img, mask = rgba[..., :3], rgba[..., -1:]
    if img.shape[:2] != (res, res):
        img = cv2.resize(img, (res, res), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (res, res), interpolation=cv2.INTER_LINEAR)[..., None]

    img, mask = img.astype(np.float32) / 255, mask.astype(np.float32) / 255
    img = np.concatenate([img * mask + (1 - mask), mask], axis=-1)

    coords = np.nonzero(mask[..., 0] > 0)
    if len(coords[0]) == 0:
        raise ValueError("Conditioning image has an empty alpha mask")
    x0, x1 = coords[1].min(), coords[1].max()
    y0, y1 = coords[0].min(), coords[0].max()
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        raise ValueError("Invalid foreground mask")

    if recenter and x0 > 0 and y0 > 0 and x1 < res - 1 and y1 < res - 1:
        result = np.full((res, res, 3), 255, dtype=np.uint8)
        result = np.concatenate([result, np.zeros((res, res, 1), dtype=np.uint8)], axis=-1)
        obj_res = int(res * obj_scale)
        scale = obj_res / max(y1 - y0, x1 - x0)
        hh, ww = max(1, int((y1 - y0) * scale)), max(1, int((x1 - x0) * scale))
        if hh < 1 or ww < 1:
            raise ValueError("Conditioning alpha crop is degenerate")
        xx0, yy0 = (res - ww) // 2, (res - hh) // 2
        result[yy0 : yy0 + hh, xx0 : xx0 + ww] = cv2.resize(
            np.round(img[y0 : y1 + 1, x0 : x1 + 1] * 255).astype(np.uint8),
            (ww, hh),
            interpolation=cv2.INTER_AREA,
        )
        img = result.astype(np.float32) / 255
    return img


@dataclass
class Kandinsky3DImageCondition(BaseOutput):
    """DINOv3 conditioning of one transformer.

    features: per item [5 + kept patches, 1280] layer-normed last hidden state.
    positions: per item [5 + kept patches, 2] patch centers in [-1, 1], zeros for the 5 leading tokens.
    token: [B, 1280] CLS token of the last hidden state.
    """

    features: List[torch.Tensor]
    positions: List[torch.Tensor]
    token: torch.Tensor


@torch.no_grad()
def encode_dino_condition(
    image: torch.Tensor,
    image_encoder,
    feature_extractor,
    *,
    img_res: int,
    mask_image: bool,
    luma: bool,
    dino_dtype: Optional[torch.dtype] = None,
) -> Kandinsky3DImageCondition:
    """Tokens of a canvas [B, 4, H, W]; patches with empty alpha are dropped when mask_image.

    ``image`` must already be on the device where ``image_encoder`` runs.
    """
    image = F.interpolate(image.float(), size=(img_res, img_res), mode="bilinear", align_corners=False)
    dev = image.device

    if mask_image:
        mask = image[:, 3] >= 1 / 255
    else:
        mask = torch.ones_like(image[:, 3]).to(dtype=torch.bool)
    patches = img_res // 16
    lat_masks = [mask[b].view(patches, 16, patches, 16).any(dim=[1, 3]).view(-1) for b in range(len(mask))]

    if luma:
        gray = 0.299 * image[:, 0] + 0.587 * image[:, 1] + 0.114 * image[:, 2]
        image = torch.stack([gray, gray, gray, image[:, 3]], dim=1)

    inputs = feature_extractor(
        images=image[:, :3], return_tensors="pt", do_resize=False, do_rescale=False, do_center_crop=False
    )
    if dino_dtype is None:
        dino_dtype = next(image_encoder.parameters()).dtype
    inputs = {key: value.to(device=dev, dtype=dino_dtype) for key, value in inputs.items()}
    with torch.amp.autocast(enabled=True, dtype=torch.bfloat16, device_type="cuda"), sdpa_context(image.device):
        output = image_encoder(**inputs, output_hidden_states=True)
    tokens = output.hidden_states[-1]
    tokens = F.layer_norm(tokens.float(), tokens.shape[-1:], eps=1e-6)

    grid = torch.stack(
        torch.meshgrid(
            torch.arange(patches, device=dev, dtype=torch.float32) + 0.5,
            torch.arange(patches, device=dev, dtype=torch.float32) + 0.5,
            indexing="ij",
        ),
        dim=-1,
    ).view(-1, 2)
    features = [torch.cat([tokens[b, :5], tokens[b, 5:][lat_masks[b]]]) for b in range(len(image))]
    positions = [
        torch.cat([
            torch.zeros((5, 2), device=dev, dtype=torch.float32),
            grid[lat_masks[b]] / patches * 2 - 1,
        ])
        for b in range(len(image))
    ]
    return Kandinsky3DImageCondition(
        features=features, positions=positions, token=output.last_hidden_state[:, 0].float()
    )


class Kandinsky3DImageProcessor(ConfigMixin):
    """RGBA image to the conditioning canvas [1, 4, resolution, resolution] in [0, 1].

    The background must already be removed (alpha channel); RGB is composited onto white.
    """

    config_name = "preprocessor_config.json"

    @register_to_config
    def __init__(self, resolution: int = 1024, obj_scale: float = 0.975, recenter: bool = True):
        super().__init__()

    def preprocess(
        self,
        image: Image.Image,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        if not isinstance(image, Image.Image) or image.mode != "RGBA":
            raise ValueError("Kandinsky3DImageProcessor expects an RGBA PIL image with the background removed")
        canvas = prepare_canvas(
            np.asarray(image, dtype=np.uint8),
            int(self.config.resolution),
            recenter=bool(self.config.recenter),
            obj_scale=float(self.config.obj_scale),
        )
        return torch.from_numpy(canvas).to(device=device, dtype=dtype).movedim(-1, 0)[None]
