"""Runtime integration for MiDaS DPT-Hybrid."""

from engine.adapters.depth_midas_dpt import MidasDPTAdapter


def build_runtime(device: Optional[str] = None) -> MidasDPTAdapter:
    return MidasDPTAdapter(device=device)
