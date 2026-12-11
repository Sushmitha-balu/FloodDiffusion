# Challenges and solutions (summary)

The full write-up is in the project report. Short version:

| Challenge | Solution |
|---|---|
| Skeleton lay on its side and looked tiny | HumanML3D is Y-up, Matplotlib is Z-up: swap Y and Z; use the standard 22-joint chains; camera follows the root; 20 fps playback |
| Model crashed free Colab while loading (about 13 GB RAM) | Use `FloodDiffusionTiny`, a fresh runtime, and a High-RAM T4 runtime (paid Colab). Kaggle was not usable for us (GPU needed phone verification) |
| Missing packages and version conflicts (`lightning`, `transformers.utils.import_utils`, broken `gradio`/`huggingface_hub`) | Install the required packages, import `transformers.utils.import_utils` before loading, pin `transformers<5`, drop Gradio and serve our own page from FastAPI |
| The model calls FlashAttention, which was not available in our Colab environment | After loading the model, replace its `flash_attention` function with PyTorch's `scaled_dot_product_attention` (`app/attention_patch.py`, notebook section 4) |
| Output is 263 features, not joints | Implemented the HumanML3D `recover_from_ric` conversion (`app/motion_utils.py`) |
| Cloudflare tunnel returned HTTP 530; a port-cleanup command killed the kernel | Pick a free port instead of killing processes; serve the GUI in the notebook through Colab's kernel callback |
| Slow MP4 rendering, Gradio errors in Safari, tab conflicts | Render in the browser with Three.js; one tab; test in Chrome |
| Walk looked like marching in place; stick figure hard to read | World-fixed floor grid and path trail; solid character with a face |

Validation numbers: walking prompt travels about 5.55 m, jumping prompt about
0.05 m, mean joint difference between them about 1.03 m. A 4 s request returns
77 frames in roughly 3 to 6 s on a T4.