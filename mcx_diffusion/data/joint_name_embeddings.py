"""Validation of a cond's precomputed joint-name embeddings against the
joint-name embedding schema this code reads."""
from typing import Optional

import numpy as np

from mcx_diffusion.data.joint_embedding_text import (
    JOINT_NAME_EMBEDDING_SCHEMA_VERSION,
)


def ensure_joint_name_embeddings(
    cond_dict: dict,
    expected_embedding_dim: Optional[int] = None,
    cond_source: str = 'cond.npy',
) -> dict:
    for object_type, cond in cond_dict.items():
        joints_names_embs = cond.get('joints_names_embs')
        if joints_names_embs is None:
            raise RuntimeError(
                f"{cond_source} for '{object_type}' is missing joints_names_embs. "
                "Re-run preprocessing with the updated pipeline."
            )

        joints_names_embs = np.asarray(joints_names_embs, dtype=np.float32)
        if joints_names_embs.ndim != 2:
            raise RuntimeError(
                f"{cond_source} for '{object_type}' has invalid joints_names_embs shape {joints_names_embs.shape}."
            )

        if expected_embedding_dim is not None and int(joints_names_embs.shape[1]) != int(expected_embedding_dim):
            raise RuntimeError(
                f"{cond_source} for '{object_type}' has embedding dim {joints_names_embs.shape[1]} "
                f"but the model expects {expected_embedding_dim}."
            )

        parents = cond.get('parents')
        joint_count = len(parents) if parents is not None else 0
        if joint_count and joints_names_embs.shape[0] != joint_count:
            raise RuntimeError(
                f"{cond_source} for '{object_type}' has {joints_names_embs.shape[0]} joint-name embeddings "
                f"but {joint_count} joints in parents."
            )

        # A hard failure, not a warning. The vectors of an older schema load
        # perfectly -- same shape, same dtype -- and simply mean something else:
        # a pre-v14 row spells "Left Hand Thumb Segment Third Of 3 ChainEnd
        # EndEffector" where this code's model expects "Left Hand Thumb" plus a
        # structural channel. That mismatch is invisible at every later step and
        # surfaces only as worse motion.
        meta = cond.get('joints_names_embs_meta')
        if not isinstance(meta, dict):
            raise RuntimeError(
                f"{cond_source} for '{object_type}' has no joints_names_embs_meta, so its "
                f"joint-name embedding schema cannot be checked against the expected "
                f"{JOINT_NAME_EMBEDDING_SCHEMA_VERSION}. Re-run preprocessing."
            )
        schema_version = meta.get('schema_version')
        if schema_version is None or int(schema_version) != JOINT_NAME_EMBEDDING_SCHEMA_VERSION:
            raise RuntimeError(
                f"{cond_source} for '{object_type}' carries joint-name embedding schema "
                f"{schema_version!r}, this code expects {JOINT_NAME_EMBEDDING_SCHEMA_VERSION}. "
                f"The vectors would load and quietly mean something else; use inference "
                f"assets exported with this checkpoint."
            )

        cond['joints_names_embs'] = joints_names_embs
    return cond_dict
