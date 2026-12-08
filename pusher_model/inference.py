import os
from contextlib import contextmanager
import torch
from .flow_matching import FLOW_MODULES, FLOW_SETTINGS, FlowMatchingGenerator
from .phonon_diffusion import AdapterConfig
from .saddle_modes import MODE_FEATURES


WEIGHTS_SHA256 = "01d88b79001a81eae54e6cd635abaf48643f4c6310a197544205ec75f7b5200d"


FLOW_CUDA_NUMERICS = dict(deterministic_algorithms=True, cublas_workspace_config=":4096:8")


@contextmanager
def flow_numerics(device):
    """Use reproducible CUDA reductions/GEMMs for this flow run, restoring the caller's settings."""
    if device.type != "cuda":
        yield
        return
    workspace_key = "CUBLAS_WORKSPACE_CONFIG"
    previous_workspace = os.environ.get(workspace_key)
    previous_mode = torch.get_deterministic_debug_mode()
    try:
        os.environ[workspace_key] = FLOW_CUDA_NUMERICS["cublas_workspace_config"]
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(previous_mode)
        if previous_workspace is None:
            os.environ.pop(workspace_key, None)
        else:
            os.environ[workspace_key] = previous_workspace


def load_flow(path, protocol, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if (state["format"] != "pusher-inference-v1" or state["reference_protocol"] != protocol
            or state["flow_settings"] != FLOW_SETTINGS or state["mode_features"] != list(MODE_FEATURES)):
        raise ValueError("Checkpoint and inference protocol disagree")
    weights = state["modules"]
    embedding = torch.nn.Embedding.from_pretrained(weights["backbone"]["weight"])
    model = FlowMatchingGenerator(embedding, AdapterConfig(**state["adapter_config"]))
    for name in FLOW_MODULES:
        getattr(model, name).load_state_dict(weights[name], strict=True)
    return model.to(device).eval()
