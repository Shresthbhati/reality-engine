"""Runtime integration for Depth Anything V2."""

from engine.adapters.depth_anything_v2 import DepthAnythingV2Adapter


def build_runtime(checkpoint: Optional[str] = None, device: Optional[str] = None) -> DepthAnythingV2Adapter:
    return DepthAnythingV2Adapter(checkpoint=checkpoint, device=device)
