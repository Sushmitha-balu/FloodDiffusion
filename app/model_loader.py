"""Load the pretrained FloodDiffusion model from Hugging Face."""
import gc

DEFAULT_MODEL = "ShandaAI/FloodDiffusionTiny"   # "ShandaAI/FloodDiffusion" is the full model


def load_model(name=DEFAULT_MODEL):
    """Return (model, device).

    Notes from our runs:
    - The full model needs more RAM than a free Colab runtime offers (about
      13 GB), so we used the Tiny variant on a High-RAM T4 runtime.
    - The model's flash_attention call is replaced with PyTorch attention
      (app/attention_patch.py); without this the first generation fails.
    - Importing transformers.utils.import_utils first avoids an AttributeError
      raised by the model's remote code on newer transformers versions.
    """
    import torch
    import transformers.utils.import_utils  # noqa: F401
    from transformers import AutoModel

    model = AutoModel.from_pretrained(name, trust_remote_code=True)
    gc.collect()

    # FlashAttention was not available on our Colab runtime, so use PyTorch attention.
    from .attention_patch import apply_sdpa_patch
    apply_sdpa_patch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        model = model.to(device)
    except Exception as exc:  # some remote-code models manage their own device
        print("model.to(device) note:", exc)
    return model, device
