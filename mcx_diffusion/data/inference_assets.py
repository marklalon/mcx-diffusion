"""The inference assets that ship beside a checkpoint (``inference_assets.pt``).

Preprocessing a new skeleton needs two things from the training data, both
stored here as derived values only:

* the global canonical standardization statistics, and
* the joint-name text -> vector table of the checkpoint's text encoder (a joint
  name the table lacks is blanked).

Generation also needs the largest joint count and the joint-name embedding
width. The file holds tensors and primitives only, so it loads with
``torch.load(weights_only=True)``.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

ASSETS_FILE = "inference_assets.pt"
ASSETS_FORMAT = "anycross-inference-assets"
ASSETS_VERSION = 1


class InferenceAssetsError(RuntimeError):
    """A missing or malformed inference asset file."""


def require_assets_path(checkpoint_path) -> Path:
    """The ``inference_assets.pt`` beside *checkpoint_path*; raises when absent."""
    path = Path(checkpoint_path).expanduser().resolve().parent / ASSETS_FILE
    if not path.is_file():
        raise InferenceAssetsError(f"inference assets not found beside {checkpoint_path}: {path}")
    return path


def _read_data(path, kind: str = "diffusion") -> dict:
    import torch

    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format") != ASSETS_FORMAT:
        raise InferenceAssetsError(f"{path} is not an inference asset file")
    if payload.get("version") != ASSETS_VERSION:
        raise InferenceAssetsError(
            f"{path} has inference asset version {payload.get('version')}, expected {ASSETS_VERSION}")
    if payload.get("kind") != kind:
        raise InferenceAssetsError(f"{path} holds {payload.get('kind')!r} assets, expected {kind!r}")
    return dict(payload["data"])


def _array(tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


@dataclass(frozen=True)
class CanonicalStats:
    """The checkpoint's global canonical standardization stats."""

    mean: np.ndarray
    std: np.ndarray
    dpos_std: Any


@dataclass(frozen=True)
class JointTextTable:
    """Joint-name texts encoded under one text encoder, and their vectors.

    ``known`` is every text the table encodes: a new skeleton's joint names are
    checked against it, and unseen ones are blanked.
    """

    t5_name: str
    vectors: "OrderedDict[str, np.ndarray]"
    known: Optional[frozenset]
    known_error: str = ""

    def known_texts(self) -> frozenset:
        if self.known is None:
            raise ValueError(self.known_error)
        return self.known


@dataclass(frozen=True)
class SkeletonReference:
    """What preprocessing a new skeleton reads from the assets."""

    stats: Optional[CanonicalStats]
    joint_texts: JointTextTable
    source: str


def _unpack_reference(data: Mapping, source: str) -> SkeletonReference:
    stats = data.get("stats")
    if stats is not None:
        dpos = _array(stats["dpos_std"])
        stats = CanonicalStats(mean=_array(stats["mean"]), std=_array(stats["std"]),
                               dpos_std=dpos.reshape(())[()])
    vectors = _array(data["vectors"])
    table = OrderedDict((text, vectors[i]) for i, text in enumerate(data["texts"]))
    return SkeletonReference(
        stats=stats,
        joint_texts=JointTextTable(str(data["t5_name"]), table, frozenset(data["known_texts"])),
        source=source,
    )


@lru_cache(maxsize=4)
def _load_reference(path: str, size: int, mtime_ns: int) -> SkeletonReference:
    data = _read_data(path)
    if "reference" not in data:
        raise InferenceAssetsError(f"{path} holds no skeleton reference")
    return _unpack_reference(data["reference"], path)


def load_skeleton_reference(path) -> SkeletonReference:
    """The skeleton reference in an ``inference_assets.pt`` (memoized per file version)."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"skeleton reference not found at '{path}'")
    stat = path.stat()
    return _load_reference(str(path), stat.st_size, stat.st_mtime_ns)


@dataclass(frozen=True)
class InferenceAssets:
    """The loaded assets of a diffusion checkpoint."""

    path: str
    reference: SkeletonReference
    max_joints: int
    joint_embedding_dim: int


def load_inference_assets(path) -> InferenceAssets:
    data = _read_data(path)
    return InferenceAssets(
        path=str(Path(path).resolve()),
        reference=_unpack_reference(data["reference"], str(path)),
        max_joints=int(data["max_joints"]),
        joint_embedding_dim=int(data["joint_embedding_dim"]),
    )
