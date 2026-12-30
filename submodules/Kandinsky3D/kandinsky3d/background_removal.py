"""Optional RGB preparation; RGBA inputs retain their original alpha channel."""
from contextlib import nullcontext

import torch
from PIL import Image


RMBG_MODEL_ID = "briaai/RMBG-2.0"
RMBG_REVISION = "21d558afe7050ed1d07bf7302ed77e1f440c81ab"


class RMBGBackgroundRemover:
    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(cls, model_id, *, revision=None, device="cuda", **kwargs):
        from transformers import AutoModelForImageSegmentation

        model = AutoModelForImageSegmentation.from_pretrained(
            model_id, revision=revision, **kwargs,
        )
        return cls(model.to(device))

    @torch.no_grad()
    def __call__(self, image: Image.Image) -> Image.Image:
        if image.mode == "RGBA":
            return image.copy()
        from torchvision import transforms

        rgb = image.convert("RGB")
        transform = transforms.Compose([
            transforms.Resize((1024, 1024)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        device = next(self.model.parameters()).device
        context = torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
        with context:
            prediction = self.model(transform(rgb).unsqueeze(0).to(device))[-1].sigmoid().cpu()
        mask = transforms.ToPILImage()(prediction[0].squeeze()).resize(rgb.size)
        rgb.putalpha(mask)
        return rgb
