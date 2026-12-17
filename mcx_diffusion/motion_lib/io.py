"""Motion file loading. Only glTF binary (.glb) and .gltf are supported."""
from pathlib import Path


def load(filepath, *args, **kwargs):
    suffix = Path(filepath).suffix.lower()
    if suffix in ('.glb', '.gltf'):
        from . import GLB
        return GLB.load(filepath, *args, **kwargs)
    raise ValueError(f'Unsupported motion format: {suffix} (expected .glb or .gltf)')
