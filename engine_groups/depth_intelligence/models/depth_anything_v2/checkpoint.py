"""Checkpoint requirements for Depth Anything V2."""

CHECKPOINT_FILES: list = []  # HuggingFace-hosted; downloaded at load time
CHECKPOINT_HASHES: dict = {}  # recorded after verified download

def checkpoint_location() -> str:
    return "huggingface://depth-anything/Depth-Anything-V2-Small-hf"
