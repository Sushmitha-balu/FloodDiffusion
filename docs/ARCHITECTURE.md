# Architecture

```mermaid
flowchart LR
    A[Browser GUI: prompt, presets, 3D viewer] -- POST /generate --> B[FastAPI service on a T4 GPU]
    B --> C[FloodDiffusion model]
    C -- 263 HumanML3D features per frame --> D[features_to_joints]
    D -- 22 joints x 3 per frame --> B
    B -- JSON joints --> A
```

| Part | File | Role |
|---|---|---|
| Model loading | `app/model_loader.py` | Loads `ShandaAI/FloodDiffusionTiny` from Hugging Face |
| Motion conversion | `app/motion_utils.py` | HumanML3D features to joint positions; skeleton chains |
| Cloud API | `app/server.py` | FastAPI: `/health`, `/generate`, serves the GUI |
| Client GUI | `app/client/index.html` | Three.js character, prompt box, presets |
| Notebook glue | `app/colab_demo.py` | Shows the GUI inside Colab via a kernel callback |

Design choices
- The server returns joint positions only; the browser renders them. Our first
  version rendered MP4 files with Matplotlib on the server, which took tens of
  seconds per request.
- The server takes the generator as a function (`create_app(generate_fn)`), so
  it can be tested without a GPU.
- The character is a mannequin built from the 22 joints. A realistic body would
  need the SMPL model, whose files are licensed separately.
