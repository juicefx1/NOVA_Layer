"""ComfyUI as an external inference runtime, reached only through its HTTP API.

ComfyUI (GPL-3.0) runs as its own process. NOVA never imports ComfyUI code or vendors
nodes; it sends API-format workflow graphs to a running server and reads the results
back, so the same NOVA code drives ComfyUI on the Mac (MPS) and on Windows (CUDA).
"""

from nova_layer.adapters.comfyui.client import (
    DEFAULT_COMFYUI_URL,
    ENV_COMFYUI_TIMEOUT,
    ENV_COMFYUI_URL,
    ComfyUICancelled,
    ComfyUIClient,
    ComfyUIError,
    ComfyUIOutputImage,
    HttpResponse,
    HttpTransport,
    UrllibTransport,
    comfyui_url_from_env,
)
from nova_layer.adapters.comfyui.workflows import (
    BIREFNET_MODEL_FOLDER,
    birefnet_mask_graph,
)

__all__ = [
    "BIREFNET_MODEL_FOLDER",
    "DEFAULT_COMFYUI_URL",
    "ENV_COMFYUI_TIMEOUT",
    "ENV_COMFYUI_URL",
    "ComfyUICancelled",
    "ComfyUIClient",
    "ComfyUIError",
    "ComfyUIOutputImage",
    "HttpResponse",
    "HttpTransport",
    "UrllibTransport",
    "birefnet_mask_graph",
    "comfyui_url_from_env",
]
