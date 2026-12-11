"""Show the 3D GUI inside a Colab notebook.

Colab's proxied iframes were unreliable for us, so the page's fetch("generate")
call is routed through Colab's kernel callback, which forwards it to the
FastAPI service over HTTP. The model, the API and the page are the same ones
used outside Colab.
"""
import requests

from .server import PAGE_PATH

_SHIM = """<script>
const _origFetch = window.fetch;
window.fetch = async (url, opts) => {
  if (url === "generate") {
    const body = JSON.parse(opts.body);
    const res = await google.colab.kernel.invokeFunction("fd_generate", [body.prompt, body.seconds], {});
    const data = res.data["application/json"];
    return {ok: true, json: async () => data, text: async () => ""};
  }
  return _origFetch(url, opts);
};
</script>"""


def show_gui(api_url):
    from google.colab import output
    from IPython.display import HTML, JSON, display

    def fd_generate(prompt, seconds):
        r = requests.post(api_url + "/generate",
                          json={"prompt": prompt, "seconds": float(seconds)}, timeout=600)
        r.raise_for_status()
        return JSON(r.json())

    output.register_callback("fd_generate", fd_generate)
    page = PAGE_PATH.read_text(encoding="utf-8")
    display(HTML(page.replace("<script>", _SHIM + "<script>", 1)))
