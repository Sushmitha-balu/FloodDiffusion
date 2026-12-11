"""Replace the model's FlashAttention call with PyTorch's built-in attention.

FlashAttention was not available in our Colab environment, so the model's
`flash_attention` function (in the `ldf_models` package that ships with the
model) is replaced by one built on `torch.nn.functional.scaled_dot_product_attention`.
Call `apply_sdpa_patch()` after the model is loaded and before the first
generation. This is the same function we used in the notebook.
"""
import torch
import torch.nn.functional as F


def flash_attention_sdpa(q, k, v, q_lens=None, k_lens=None, dropout_p=0.0,
                         softmax_scale=None, q_scale=None, causal=False,
                         window_size=(-1, -1), deterministic=False, dtype=None,
                         version=None, **kwargs):
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    if q_scale is not None:
        q = q * q_scale
    if softmax_scale is not None:
        q = q * (softmax_scale * (q.shape[-1] ** 0.5))

    mask = None
    if q_lens is not None:
        q_lens = q_lens.to(device=q.device)
        positions = torch.arange(q.shape[-2], device=q.device)
        mask = (positions[None, :] < q_lens[:, None])[:, None, None, :]
    if k_lens is not None:
        k_lens = k_lens.to(device=k.device)
        positions = torch.arange(k.shape[-2], device=k.device)
        key_mask = (positions[None, :] < k_lens[:, None])[:, None, None, :]
        mask = key_mask if mask is None else mask & key_mask

    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=dropout_p,
        is_causal=causal and mask is None)
    return out.transpose(1, 2)


def apply_sdpa_patch():
    """Patch both places that hold a reference to flash_attention."""
    import ldf_models.tools.attention as attn
    import ldf_models.tools.wan_model as wan
    attn.flash_attention = flash_attention_sdpa
    wan.flash_attention = flash_attention_sdpa
    print("SDPA attention patch applied")
