# API reference

Base URL: `http://127.0.0.1:<port>` (printed by the server cell / `python -m app.server`).

## GET /health
Liveness check.

```json
{"status": "ok", "gpu": true}
```

## POST /generate
Generate motion from a text prompt.

Request body

| Field | Type | Rules | Default |
|---|---|---|---|
| `prompt` | string | 1 to 300 characters | required |
| `seconds` | number | 1 to 10 | 4 |

Example

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a person walks forward", "seconds": 4}'
```

Response

```json
{
  "prompt": "a person walks forward",
  "fps": 20,
  "shape": [77, 22, 3],
  "seconds": 2.67,
  "joints": [[[x, y, z], "... 22 joints ..."], "... one entry per frame ..."]
}
```

`joints` holds world-space joint positions in metres. **Y is the up axis**
(HumanML3D convention). The 22 joints follow the HumanML3D skeleton; the bone
chains are listed in `app/motion_utils.py` (`CHAINS`).

Invalid input (empty prompt, `seconds` outside 1 to 10) returns HTTP 422.
Requests are processed one at a time (a lock guards the GPU).

## GET /
Serves the 3D web client (`app/client/index.html`). FastAPI's own interactive
docs are at `/docs`.
