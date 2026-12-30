"""Dense attention with the [batch, sequence, heads, channels] VAE layout."""
import torch.nn.functional as F


def sdpa_cross(q, k, v):
    return F.scaled_dot_product_attention(
        q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2),
        dropout_p=0.0,
    ).transpose(-3, -2).contiguous()


def sdpa_self(qkv):
    return sdpa_cross(*qkv.unbind(dim=-3))
