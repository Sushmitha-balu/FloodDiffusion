# FloodDiffusion as a Service

Team 8 **FloodDiffusion, "Tailored Diffusion Forcing for Streaming Motion Generation"**.
Members: Sushmitha Balu, Ramya Reddy Kunala  
Course: ITCS 6166/8166, Computer Communications and Networks, UNC Charlotte

We turned the pretrained FloodDiffusion text-to-motion model into a cloud-hosted
generative AI service with a client-side GUI. You type a prompt in the browser,
the request goes to a FastAPI server running the model on a GPU, and the joint
positions that come back are played as a 3D animated character.

- Project report: [`FloodDiffusion_Final_Report_PPT.docx`](FloodDiffusion_Final_Report_PPT.docx)
- Final presentation: [`PPT/Team_8_FloodDiffusion_Final_Submission.pptx`](PPT/Team_8_FloodDiffusion_Final_Submission.pptx)
- Demo video: [`FloodDiffusion_Output.mov`](FloodDiffusion_Output.mov)
- Upstream model and paper code: https://github.com/AlayaLab/FloodDiffusion

## How it works

```mermaid
flowchart LR
    A[Browser GUI] -- POST /generate --> B[FastAPI service, T4 GPU]
    B --> C[FloodDiffusion model]
    C -- 263 HumanML3D features per frame --> D[features_to_joints]
    D -- 22 joints per frame --> B
    B -- JSON joints --> A
```

The server returns joint positions only. The browser renders them with Three.js
(a character with a face, a floor grid, shadows and a path trail). More detail
in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Repository layout

```
app/
  motion_utils.py   HumanML3D features -> joints (22 x 3), skeleton chains
  model_loader.py   loads the pretrained model from Hugging Face
  attention_patch.py  replaces FlashAttention with PyTorch attention
  server.py         FastAPI: /health, /generate, serves the GUI
  colab_demo.py     shows the GUI inside a Colab notebook
  client/index.html the 3D web client (Three.js)
  tests/            pytest tests (no model or GPU needed)
notebooks/
  FloodDiffusion_Final.ipynb   run everything in Colab
docs/
  API.md  ARCHITECTURE.md  CHALLENGES.md
requirements.txt
```

The upstream FloodDiffusion code is credited and linked above. The code we wrote for
this project (service, motion processing, browser client, notebook, tests and
documentation) is in `app/`, `notebooks/` and `docs/`. The notebook is the main way to
run the project; `app/` holds the same code organized into modules. The model weights
are loaded from Hugging Face when the notebook or service runs.

## Run it (Google Colab, recommended)

1. Open `notebooks/FloodDiffusion_Final.ipynb` in Colab.
2. **Runtime > Change runtime type**: choose **T4 GPU** and turn **High-RAM** on.
   The model does not fit in the roughly 13 GB of RAM on the free runtime, and
   we saw the session crash while the text encoder loaded. High-RAM is a paid
   Colab feature.
3. Run the cells in order (the notebook is self-contained and needs no clone).
4. Section 5 should print `SUCCESS!` and a motion shape of about (frames, 263).
   Section 6 should print shapes `(frames, 22, 3)` with a root height of about 0.9 m,
   and section 7 should show that the walk travels much further than the jump.
   Section 11 opens the GUI: type a prompt and press Enter.

The first run downloads the model weights and takes a few minutes. We used
`ShandaAI/FloodDiffusionTiny`. The full model (`ShandaAI/FloodDiffusion`) needs
more memory; change `MODEL` in section 3 of the notebook to try it.

## Run it (your own GPU machine)

```bash
git clone <this repo> && cd <this repo>
python -m venv .venv && source .venv/bin/activate
pip install torch            # pick the build for your CUDA version
pip install -r requirements.txt
python -m app.server         # serves http://127.0.0.1:8000
```

Open http://127.0.0.1:8000/ for the GUI and http://127.0.0.1:8000/docs for the
interactive API docs. Call the API directly:

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a person walks forward", "seconds": 4}'
```

Full request and response format: [`docs/API.md`](docs/API.md).
We ran the service on Colab only; the local path above is untested on our side.

## Tests

```bash
pip install pytest httpx
python -m pytest app/tests -q
```

The tests cover the feature-to-joint conversion and the API with a fake
generator, so they need no model download or GPU.

## Results

| Check | Result |
|---|---|
| Output shape for a 4 s request | 77 frames x 22 joints x 3, root height about 0.94 m |
| Server time for a 4 s request on a T4 | about 3 to 6 s (2.67 s and 6.43 s in two observed requests) |
| Prompt "a person walks forward" | root travels about 5.55 m |
| Prompt "a person jumps up and down" | root travels about 0.05 m |
| Mean joint difference between the two motions | about 1.03 m |

Prompts we tried in the GUI: walking, jumping, waving with the right hand,
walking then sitting down, running, dancing.

## Limitations

- In Colab the GUI is shown inside the notebook through a kernel callback, so it
  has no permanent public URL. A public deployment needs a tunnel or a host.
- Colab sessions time out and lose state; re-run the notebook cells afterwards.
- We used the Tiny model because of memory limits.
- The character is a mannequin built from 22 joints (no fingers, cloth or skin).
- One generation runs at a time.

## Challenges

Memory limits, package version conflicts, FlashAttention being unavailable (we replaced
it with PyTorch attention, see `app/attention_patch.py`), tunnel failures and rendering
speed took most of our time. A summary is in [`docs/CHALLENGES.md`](docs/CHALLENGES.md)
and the full account is in the report.

## Credits

- FloodDiffusion: "Tailored Diffusion Forcing for Streaming Motion Generation",
  Cai et al., arXiv:2512.03520. Code: https://github.com/AlayaLab/FloodDiffusion.
  Pretrained weights: https://huggingface.co/AlayaLab/FloodDiffusion (the small
  variant is `FloodDiffusionTiny`). The model card lists the Apache-2.0 license.
  Our notebook loads the model as `ShandaAI/FloodDiffusionTiny`, the name we used
  when we ran it.
- HumanML3D motion representation and skeleton conventions.
- Three.js for the 3D viewer, FastAPI and Uvicorn for the service.
