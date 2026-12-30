"""CogView4 transformer variant used by the Kandinsky 3D texture model."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from diffusers import CogView4Transformer2DModel
from diffusers.models.transformers.transformer_cogview4 import Transformer2DModelOutput
from diffusers.utils import USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers


class Kandinsky3DTextureTransformer(CogView4Transformer2DModel):
    """CogView4 DiT with the trained image-conditioning token prefix."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        img_cond_states: torch.Tensor,
        timestep: torch.LongTensor,
        original_size: torch.Tensor,
        target_size: torch.Tensor,
        crop_coords: torch.Tensor,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        return_dict: bool = True,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[Union[Tuple[torch.Tensor, torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]] = None,
    ):
        attention_kwargs = {} if attention_kwargs is None else attention_kwargs.copy()
        lora_scale = attention_kwargs.pop("scale", 1.0)
        if USE_PEFT_BACKEND:
            scale_lora_layers(self, lora_scale)

        batch_size, _, height, width = hidden_states.shape
        if image_rotary_emb is None:
            # RoPE is computed for both the conditioning image and generated canvas.
            rotary_input = torch.cat(
                [torch.cat([img_cond_states, img_cond_states], dim=-1), hidden_states], dim=-2
            )
            image_rotary_emb = self.rope(rotary_input)

        patch_size = self.config.patch_size
        post_patch_height, post_patch_width = height // patch_size, width // patch_size
        hidden_states, encoder_hidden_states = self.patch_embed(hidden_states, encoder_hidden_states)
        img_cond_states, _ = self.patch_embed(img_cond_states, encoder_hidden_states)
        cond_len = img_cond_states.shape[1]
        hidden_states_cat = torch.cat([img_cond_states, hidden_states], dim=1)
        image_rotary_emb = (
            torch.cat([image_rotary_emb[0][:cond_len], image_rotary_emb[0][2 * cond_len :]], dim=0),
            torch.cat([image_rotary_emb[1][:cond_len], image_rotary_emb[1][2 * cond_len :]], dim=0),
        )

        temb = F.silu(self.time_condition_embed(
            timestep, original_size, target_size, crop_coords, hidden_states.dtype
        ))
        for block in self.transformer_blocks:
            hidden_states_cat, encoder_hidden_states = block(
                hidden_states_cat, encoder_hidden_states, temb, image_rotary_emb,
                attention_mask, attention_kwargs,
            )
        output = self.proj_out(self.norm_out(hidden_states_cat, temb))[:, cond_len:]
        output = output.reshape(batch_size, post_patch_height, post_patch_width, -1, patch_size, patch_size)
        output = output.permute(0, 3, 1, 4, 2, 5).flatten(4, 5).flatten(2, 3)
        if USE_PEFT_BACKEND:
            unscale_lora_layers(self, lora_scale)
        return (output,) if not return_dict else Transformer2DModelOutput(sample=output)
